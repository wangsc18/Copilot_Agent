"""Profile one collector session and verify ControlSequencePlan reconstruction."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent_core.control_sequence import (
    CONTROL_CHANNELS,
    MAX_PLAN_TICKS,
    RAMP_CHANNEL_TOLERANCES,
    control_sequence_max_errors,
    control_sequences_within_codec_tolerance,
    decode_control_plan,
    encode_control_records,
    quantize_controls,
)


def _percentile(values: list[int], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return float(ordered[index])


def _load_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    malformed = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if isinstance(value, dict):
            records.append(value)
        else:
            malformed += 1
    return records, malformed


def verify_session(session_dir: Path) -> dict[str, Any]:
    manifest_path = session_dir / "manifest.json"
    controls_path = session_dir / "controls.jsonl"
    if not manifest_path.exists() or not controls_path.exists():
        raise FileNotFoundError("session must contain manifest.json and controls.jsonl")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records, malformed = _load_jsonl(controls_path)
    expected = set(CONTROL_CHANNELS)
    missing_counts: Counter[str] = Counter()
    invalid_records = 0
    timestamps: list[int] = []
    valid_records: list[dict[str, Any]] = []
    ranges = {name: [float("inf"), float("-inf")] for name in CONTROL_CHANNELS}

    for record in records:
        try:
            timestamp = int(record["t_ms"])
            controls = record["controls"]
            if not isinstance(controls, dict):
                raise ValueError("controls is not an object")
        except (KeyError, TypeError, ValueError):
            invalid_records += 1
            continue
        observed_values: dict[str, float] = {}
        try:
            for name in CONTROL_CHANNELS:
                if name in controls:
                    observed_values[name] = float(controls[name])
        except (TypeError, ValueError):
            invalid_records += 1
            continue
        for name, value in observed_values.items():
            ranges[name][0] = min(ranges[name][0], value)
            ranges[name][1] = max(ranges[name][1], value)
        missing = expected - set(controls)
        missing_counts.update(missing)
        if missing:
            continue
        try:
            quantize_controls(controls)
        except ValueError:
            invalid_records += 1
            continue
        timestamps.append(timestamp)
        valid_records.append(record)

    raw_timestamps = [int(item.get("t_ms", 0) or 0) for item in records]
    deltas = [b - a for a, b in zip(raw_timestamps, raw_timestamps[1:]) if b > a]
    duplicate_timestamps = len(raw_timestamps) - len(set(raw_timestamps))
    non_monotonic = sum(b <= a for a, b in zip(raw_timestamps, raw_timestamps[1:]))
    gaps_over_250_ms = sum(delta > 250 for delta in deltas)
    timing_eligible_windows = 0
    timing_cursor = 0
    while timing_cursor + MAX_PLAN_TICKS <= len(raw_timestamps):
        window_times = raw_timestamps[timing_cursor : timing_cursor + MAX_PLAN_TICKS]
        if all(0 < b - a <= 250 for a, b in zip(window_times, window_times[1:])):
            timing_eligible_windows += 1
            timing_cursor += MAX_PLAN_TICKS
        else:
            timing_cursor += 1

    windows_checked = 0
    reconstruction_failures = 0
    maximum_reconstruction_error = [0] * len(CONTROL_CHANNELS)
    if not missing_counts:
        cursor = 0
        while cursor + MAX_PLAN_TICKS <= len(valid_records):
            window = valid_records[cursor : cursor + MAX_PLAN_TICKS]
            window_times = timestamps[cursor : cursor + MAX_PLAN_TICKS]
            if all(0 < b - a <= 250 for a, b in zip(window_times, window_times[1:])):
                plan = encode_control_records(window)
                expected_vectors = [quantize_controls(item["controls"]) for item in window]
                windows_checked += 1
                decoded_vectors = decode_control_plan(plan)
                errors = control_sequence_max_errors(expected_vectors, decoded_vectors)
                maximum_reconstruction_error = [
                    max(current, observed)
                    for current, observed in zip(maximum_reconstruction_error, errors)
                ]
                if not control_sequences_within_codec_tolerance(expected_vectors, decoded_vectors):
                    reconstruction_failures += 1
                cursor += MAX_PLAN_TICKS
            else:
                cursor += 1

    manifest_channels = manifest.get("control_datarefs")
    manifest_channels = set(manifest_channels) if isinstance(manifest_channels, dict) else set()
    manifest_ok = (
        int(manifest.get("control_schema_version", 0) or 0) >= 2
        and int(manifest.get("control_sample_hz", 0) or 0) == 10
        and manifest.get("control_semantics") == "commanded_controls"
        and int(manifest.get("control_count", 0) or 0) == len(CONTROL_CHANNELS)
        and expected.issubset(manifest_channels)
    )
    complete_controls = bool(records) and not missing_counts and invalid_records == 0
    codec_ok = windows_checked > 0 and reconstruction_failures == 0
    return {
        "session_id": manifest.get("session_id") or session_dir.name,
        "record_count": len(records),
        "malformed_json_records": malformed,
        "invalid_control_records": invalid_records,
        "duplicate_timestamps": duplicate_timestamps,
        "non_monotonic_timestamps": non_monotonic,
        "missing_channel_counts": dict(sorted(missing_counts.items())),
        "cadence_ms": {
            "median": statistics.median(deltas) if deltas else None,
            "p95": _percentile(deltas, 0.95),
            "max": max(deltas) if deltas else None,
            "gaps_over_250_ms": gaps_over_250_ms,
        },
        "channel_ranges": {
            name: values if values[0] != float("inf") else None for name, values in ranges.items()
        },
        "timing_eligible_windows": timing_eligible_windows,
        "windows_checked": windows_checked,
        "reconstruction_failures": reconstruction_failures,
        "maximum_reconstruction_error": dict(zip(CONTROL_CHANNELS, maximum_reconstruction_error)),
        "ramp_channel_tolerances": dict(zip(CONTROL_CHANNELS, RAMP_CHANNEL_TOLERANCES)),
        "manifest_ok": manifest_ok,
        "complete_controls": complete_controls,
        "codec_ok": codec_ok,
        "train_ready": manifest_ok and complete_controls and codec_ok,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("session_dir", type=Path)
    args = parser.parse_args(argv)
    result = verify_session(args.session_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["train_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
