"""Build causal multi-turn SFT and preference data from human control trajectories."""
from __future__ import annotations

import argparse
import bisect
import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent_core.control_sequence import (
    CONTROL_SEQUENCE_SEMANTICS_PROMPT,
    CONTROL_CHANNELS,
    MAX_PLAN_TICKS,
    PLAN_TICK_HZ,
    RAMP_CHANNEL_TOLERANCES,
    control_sequence_max_errors,
    decode_control_plan,
    encode_control_records,
    quantize_controls,
)
from agent_core.copilot_core import FlightSnapshot
from agent_core.state_summarizer import summarize

SYSTEM_PROMPT = (
    "You are an X-Plane co-pilot control planner. Given only past observable state trends, the "
    "authorized training task, and previous control plans, output the next execute_control_sequence_plan "
    "call. Never use future state. Plans use 10 Hz quantized multi-channel controls. "
    + CONTROL_SEQUENCE_SEMANTICS_PROMPT
)

_DREFS = {
    "altitude_ft": ("sim/cockpit2/gauges/indicators/altitude_ft_pilot",),
    "altitude_msl_m": ("sim/flightmodel/position/elevation",),
    "airspeed_kts": ("sim/cockpit2/gauges/indicators/airspeed_kts_pilot",),
    "ground_speed_kts": ("sim/cockpit2/gauges/indicators/ground_speed_kt",),
    "vertical_speed_fpm": ("sim/cockpit2/gauges/indicators/vvi_fpm_pilot",),
    "pitch_deg": ("sim/flightmodel/position/theta",),
    "roll_deg": ("sim/flightmodel/position/phi",),
    "heading_true_deg": (
        "sim/cockpit2/gauges/indicators/heading_AHARS_deg_mag_pilot",
        "sim/flightmodel/position/psi",
    ),
    "gear_ratio": ("sim/flightmodel2/gear/gear_deploy_ratio",),
    "wind_speed_kt": ("sim/weather/aircraft/wind_speed_kt",),
    "wind_direction_deg": ("sim/weather/aircraft/wind_direction_degt",),
}


def _number(raw: dict[str, Any], names: tuple[str, ...], default: float = 0.0) -> float:
    for name in names:
        if name not in raw:
            continue
        value = raw[name]
        if isinstance(value, list):
            value = value[0] if value else default
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return float(default)


def _control_at(records: list[dict[str, Any]], times: list[int], t_ms: int) -> dict[str, Any]:
    if not records:
        return {}
    index = bisect.bisect_right(times, t_ms) - 1
    if index < 0:
        index = 0
    raw = records[index].get("controls")
    return raw if isinstance(raw, dict) else {}


def _snapshots(event: dict[str, Any]) -> list[FlightSnapshot]:
    controls = sorted(event.get("control_trajectory") or [], key=lambda item: int(item.get("t_ms", 0)))
    control_times = [int(item.get("t_ms", 0)) for item in controls]
    out: list[FlightSnapshot] = []
    for record in event.get("state_trajectory") or []:
        t_ms = int(record.get("t_ms", 0))
        snapshot = record.get("snapshot")
        if isinstance(snapshot, dict):
            try:
                out.append(FlightSnapshot(**snapshot))
            except (TypeError, ValueError):
                pass
            continue
        datarefs = record.get("datarefs")
        if not isinstance(datarefs, dict):
            continue
        ctrl = _control_at(controls, control_times, t_ms)
        altitude_m = _number(datarefs, _DREFS["altitude_msl_m"])
        altitude_ft = _number(datarefs, _DREFS["altitude_ft"], altitude_m * 3.28084)
        out.append(
            FlightSnapshot(
                timestamp_s=t_ms / 1000.0,
                altitude_ft=altitude_ft,
                altitude_msl_m=altitude_m if altitude_m else altitude_ft / 3.28084,
                airspeed_kts=_number(datarefs, _DREFS["airspeed_kts"]),
                ground_speed_kts=_number(datarefs, _DREFS["ground_speed_kts"]),
                vertical_speed_fpm=_number(datarefs, _DREFS["vertical_speed_fpm"]),
                pitch_deg=_number(datarefs, _DREFS["pitch_deg"]),
                roll_deg=_number(datarefs, _DREFS["roll_deg"]),
                heading_true_deg=_number(datarefs, _DREFS["heading_true_deg"]),
                gear_ratio=_number(datarefs, _DREFS["gear_ratio"], float(ctrl.get("set_gear", 0.0) or 0.0)),
                throttle_cmd=float(ctrl.get("set_throttle", 0.0) or 0.0),
                throttle_used_ratio=float(ctrl.get("set_throttle", 0.0) or 0.0),
                flaps_ratio=float(ctrl.get("set_flaps", 0.0) or 0.0),
                speedbrake_ratio=float(ctrl.get("set_speedbrake", 0.0) or 0.0),
                park_brake_ratio=float(ctrl.get("parkbrake", 0.0) or 0.0),
                left_brake_ratio=0.0,
                right_brake_ratio=0.0,
                wind_speed_kt=_number(datarefs, _DREFS["wind_speed_kt"]),
                wind_direction_deg=_number(datarefs, _DREFS["wind_direction_deg"]),
            )
        )
    return sorted(out, key=lambda item: item.timestamp_s)


def _resample_controls(records: list[dict[str, Any]], start_ms: int, ticks: int) -> list[dict[str, Any]]:
    ordered = sorted(records, key=lambda item: int(item.get("t_ms", 0)))
    times = [int(item.get("t_ms", 0)) for item in ordered]
    if not ordered:
        return []
    out = []
    period_ms = int(1000 / PLAN_TICK_HZ)
    for tick in range(ticks):
        target = start_ms + tick * period_ms
        index = bisect.bisect_right(times, target) - 1
        if index < 0:
            if times[0] - target > period_ms:
                return []
            index = 0
        if target - times[index] > period_ms * 2:
            return []
        out.append(ordered[index])
    return out


def _state_context(snapshots: list[FlightSnapshot], decision_ms: int) -> dict[str, Any] | None:
    decision_s = decision_ms / 1000.0
    history = [item for item in snapshots if decision_s - 10.0 <= item.timestamp_s <= decision_s]
    if not history:
        return None
    return {"summary": summarize(history, window_s=10.0).to_prompt_dict()}


def _task_context(event: dict[str, Any], decision_ms: int) -> dict[str, Any]:
    metadata = event.get("control_metadata") if isinstance(event.get("control_metadata"), dict) else {}
    session = metadata.get("session_context") if isinstance(metadata.get("session_context"), dict) else {}
    task = {
        "task_text": str(session.get("task_text") or session.get("authorized_task") or ""),
        "mission_brief": str(session.get("mission_brief") or ""),
        "training_subject": str(session.get("training_subject") or session.get("scenario") or ""),
    }
    prior_pilot_turns = [
        item for item in (event.get("dialogue") or [])
        if int(item.get("t_ms", 0) or 0) <= decision_ms
        and str(item.get("role") or "").lower().startswith("pilot")
        and bool(item.get("is_final", True))
        and str(item.get("text") or "").strip()
    ]
    if not task["task_text"] and prior_pilot_turns:
        task["task_text"] = str(prior_pilot_turns[-1]["text"]).strip()
    if session.get("event_type_observable") is True:
        task["observable_event_type"] = str(event.get("event_type") or "")
    return task


def build_conversation(event: dict[str, Any], *, allow_legacy_controls: bool = False) -> dict[str, Any] | None:
    metadata = event.get("control_metadata") if isinstance(event.get("control_metadata"), dict) else {}
    quality = str(metadata.get("quality") or "legacy_mixed_control_semantics")
    if quality != "verified_command_semantics" and not allow_legacy_controls:
        return None
    controls = event.get("control_trajectory") if isinstance(event.get("control_trajectory"), list) else []
    snapshots = _snapshots(event)
    if not controls or not snapshots:
        return None
    t0 = int(event.get("t_start_ms", 0))
    t1 = int(event.get("t_end_ms", 0))
    if t1 - t0 < 1000:
        return None
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    windows: list[dict[str, Any]] = []
    cursor = t0
    window_index = 0
    while cursor < t1:
        remaining_ms = t1 - cursor
        if remaining_ms < 1000:
            break
        ticks = min(MAX_PLAN_TICKS, remaining_ms // int(1000 / PLAN_TICK_HZ))
        if ticks < MAX_PLAN_TICKS and ticks < 10:
            break
        continue_after = remaining_ms > 5000 and remaining_ms - 5000 >= 1000
        if continue_after:
            ticks = MAX_PLAN_TICKS
        records = _resample_controls(controls, cursor, int(ticks))
        if len(records) != ticks:
            return None
        plan = encode_control_records(records, continue_after=continue_after)
        expected_vectors = [quantize_controls(record["controls"]) for record in records]
        reconstruction_errors = control_sequence_max_errors(expected_vectors, decode_control_plan(plan))
        context = _state_context(snapshots, cursor)
        if context is None:
            return None
        user_payload = {
            "decision_t_ms": cursor,
            "task": _task_context(event, cursor),
            "state_context": context,
        }
        if window_index > 0:
            user_payload["observation"] = "Resulting state trend after the previous control plan."
        messages.append({"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)})
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(
                    {"tool": "execute_control_sequence_plan", "arguments": plan.to_dict(include_runtime_id=False)},
                    ensure_ascii=False,
                ),
            }
        )
        windows.append(
            {
                "start_ms": cursor,
                "ticks": ticks,
                "maximum_reconstruction_error": dict(zip(CONTROL_CHANNELS, reconstruction_errors)),
                "ramp_channel_tolerances": dict(zip(CONTROL_CHANNELS, RAMP_CHANNEL_TOLERANCES)),
            }
        )
        cursor += ticks * int(1000 / PLAN_TICK_HZ)
        window_index += 1
        if not continue_after:
            break
    if not windows:
        return None
    return {
        "schema_version": 5,
        "messages": messages,
        "metadata": {
            "event_id": event.get("event_id"),
            "session_id": event.get("session_id"),
            "event_type": event.get("event_type"),
            "instructor_score": event.get("instructor_score"),
            "instructor_comment": event.get("instructor_comment"),
            "control_quality": quality,
            "windows": windows,
        },
    }


def _bucket(score: Any) -> str:
    if score is None:
        return "review"
    numeric = float(score)
    if numeric >= 4.0:
        return "sft"
    if numeric <= 2.0:
        return "negative"
    return "review"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events-dir", type=Path, default=Path(os.getenv("DATA_COLLECTION_DIR") or PROJECT_ROOT / "data_collection") / "events")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data_collection" / "sft")
    parser.add_argument("--allow-legacy-controls", action="store_true")
    args = parser.parse_args(argv)
    if not args.events_dir.exists():
        print(f"[error] events directory not found: {args.events_dir}")
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "sft": args.out_dir / "control_sequence_sft.jsonl",
        "negative": args.out_dir / "control_sequence_negative.jsonl",
        "review": args.out_dir / "control_sequence_review.jsonl",
    }
    handles = {name: path.open("w", encoding="utf-8") for name, path in paths.items()}
    counts = {name: 0 for name in paths}
    try:
        for path in sorted(args.events_dir.glob("*.json")):
            event = json.loads(path.read_text(encoding="utf-8"))
            sample = build_conversation(event, allow_legacy_controls=args.allow_legacy_controls)
            if sample is None:
                continue
            bucket = _bucket(event.get("instructor_score"))
            handles[bucket].write(json.dumps(sample, ensure_ascii=False) + "\n")
            counts[bucket] += 1
    finally:
        for handle in handles.values():
            handle.close()
    print("[done] " + ", ".join(f"{name}={count}" for name, count in counts.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
