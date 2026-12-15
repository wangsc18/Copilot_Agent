"""Read-only, pose-only replay of an adaptive collector session into StateSummarizer.

This profile is for reviewed visual-computer recordings, not full aircraft telemetry.
Derived rates use acquisition time; they are not recovered cockpit indications.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
import csv
from dataclasses import asdict, dataclass
import html
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_core.copilot_core import FlightSnapshot
from agent_core.state_summarizer import heading_delta, summarize

FT_PER_M = 1 / 0.3048
KTS_PER_MPS = 3600 / 1852
EARTH_RADIUS_M = 6371000.0
POSE_FIELDS = ("pitch_deg", "roll_deg", "heading_deg", "elevation_m", "latitude_deg", "longitude_deg")
SOURCES = {
    "altitude_ft": "geometric: elevation_m / 0.3048; NOT indicated altitude",
    "altitude_msl_m": "recorded: elevation_m",
    "ground_speed_kts": "derived: recent horizontal trajectory / acquisition time; NOT airspeed",
    "vertical_speed_fpm": "derived: causal geometric-height slope / acquisition time",
    "pitch_deg": "recorded: pitch_deg",
    "roll_deg": "recorded: roll_deg",
    "heading_true_deg": "recorded: heading_deg",
    "airspeed_kts": "unavailable: frozen cockpit indication in reviewed visual feed",
    "controls": "unavailable: no observed pilot-input stream",
    "navigation": "unavailable: not validated as live cockpit indications",
    "on_ground_any": "unavailable: frozen visual-computer flag",
}


@dataclass(frozen=True)
class ReplayConfig:
    gap_s: float = 0.5
    max_horizontal_mps: float = 180.0
    max_vertical_mps: float = 100.0
    derivative_window_s: float = 3.0
    derivative_min_s: float = 1.0
    summary_step_s: float = 1.0
    windows_s: tuple[float, ...] = (10.0, 30.0)
    vertical_enter_fpm: float = 150.0
    vertical_exit_fpm: float = 80.0
    turn_enter_deg_s: float = 1.0
    turn_exit_deg_s: float = 0.5
    bank_enter_deg: float = 5.0
    bank_exit_deg: float = 3.0
    dwell_s: float = 3.0
    stationary_kts: float = 2.0


def read_jsonl(path: Path) -> tuple[list[dict], int]:
    rows, truncated_tail = [], 0
    with path.open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # Only an interrupted last line may be salvaged, never a corrupt middle.
                if line.endswith("\n") or any(rest.strip() for rest in handle):
                    raise ValueError(f"Invalid JSON at {path.name}:{number}") from None
                truncated_tail = 1
                break
            rows.append(row)
    if not rows:
        raise ValueError(f"No complete records in {path.name}")
    return rows, truncated_tail


def channel_profile(rows: list[dict], channels: list[dict], key: str) -> list[dict]:
    stats = []
    width = len(channels)
    for r in rows:
        if len(r[key]) != width or ("valid" in r and len(r["valid"]) != width):
            raise ValueError(f"Wrong {key} vector width at seq={r.get('seq')}")
    for c in sorted(channels, key=lambda c: c["index"]):
        i = c["index"]
        values = [r[key][i] for r in rows if
                  r.get("valid", [True] * width)[i] is True and
                  isinstance(r[key][i], (float, int)) and math.isfinite(r[key][i])]
        stats.append({"stream": key, "name": c["name"], "valid_rows": len(values),
                      "invalid_rows": len(rows) - len(values),
                      "min": min(values) if values else None,
                      "max": max(values) if values else None,
                      "changes": sum(a != b for a, b in zip(values, values[1:]))})
    return stats


def distance_m(a: dict, b: dict) -> float:
    lat1, lat2 = math.radians(a["latitude_deg"]), math.radians(b["latitude_deg"])
    dlat = lat2 - lat1
    dlon = math.radians(b["longitude_deg"] - a["longitude_deg"])
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1, math.sqrt(h)))


class MotionRules:
    """Independent motion dimensions with hysteresis and causal dwell time."""

    def __init__(self, config: ReplayConfig):
        self.config = config
        self.labels = {"vertical_motion": "unknown", "turn": "unknown", "bank": "unknown"}
        self.pending: dict[str, tuple[str, float]] = {}

    def update(self, t: float, vsi: float | None, turn_rate: float | None, roll: float) -> dict:
        c = self.config
        wanted = {}
        for key, value, enter, leave, positive, negative, neutral in (
            ("vertical_motion", vsi, c.vertical_enter_fpm, c.vertical_exit_fpm, "climb", "descent", "level"),
            ("turn", turn_rate, c.turn_enter_deg_s, c.turn_exit_deg_s, "right_turn", "left_turn", "straight"),
            ("bank", roll, c.bank_enter_deg, c.bank_exit_deg, "right_bank", "left_bank", "wings_level"),
        ):
            old = self.labels[key]
            if value is None:
                label = "unknown"
            elif value >= enter or (old == positive and value > leave):
                label = positive
            elif value <= -enter or (old == negative and value < -leave):
                label = negative
            else:
                label = neutral
            wanted[key] = label
        for key, label in wanted.items():
            if label == self.labels[key]:
                self.pending.pop(key, None)
            elif label == "unknown":
                self.labels[key] = label
                self.pending.pop(key, None)
            else:
                pending, since = self.pending.get(key, (None, t))
                if pending != label:
                    self.pending[key] = (label, t)
                elif t - since >= c.dwell_s:
                    self.labels[key] = label
        return dict(self.labels)


def build_trajectory(rows: list[dict], channels: list[dict], c: ReplayConfig):
    indices = {v["name"]: v["index"] for v in channels}
    if any(name not in indices for name in POSE_FIELDS):
        raise ValueError("Visual replay requires all six pose channels")
    trajectory, breaks = [], []
    history: deque[dict] = deque()
    segment, previous, rules = -1, None, MotionRules(c)
    for raw in rows:
        t = raw["elapsed_us"] / 1e6
        pose = {name: raw["x"][indices[name]] for name in POSE_FIELDS}
        valid = raw.get("valid", [True] * len(channels))
        if not all(valid[indices[n]] is True and isinstance(v, (int, float)) and math.isfinite(v)
                   for n, v in pose.items()):
            breaks.append({"t_s": t, "reason": "invalid_pose", "seq": raw["seq"]})
            previous = None
            continue
        if not (-90 <= pose["latitude_deg"] <= 90 and -180 <= pose["longitude_deg"] <= 180):
            raise ValueError(f"Invalid coordinates at seq={raw['seq']}")
        reasons = []
        if previous is not None:
            dt = t - previous["t_s"]
            if dt <= 0:
                raise ValueError("Acquisition timestamps must increase")
            if dt > c.gap_s:
                reasons.append("sampling_gap")
            if (distance_m(previous, pose) / dt > c.max_horizontal_mps or
                    abs(pose["elevation_m"] - previous["elevation_m"]) / dt > c.max_vertical_mps):
                reasons.append("position_reset")
            if raw["seq"] != previous["seq"] + 1:
                reasons.append("sequence_gap")
        if previous is None or reasons:
            segment += 1
            history.clear()
            rules = MotionRules(c)
            if reasons:
                breaks.append({"t_s": t, "reason": "+".join(reasons), "gap_s": dt,
                               "distance_m": distance_m(previous, pose), "seq": raw["seq"]})
        point = {"t_s": t, "seq": raw["seq"], "segment": segment, **pose}
        history.append(point)
        while history and history[0]["t_s"] < t - c.derivative_window_s:
            history.popleft()
        first = history[0]
        span = t - first["t_s"]
        vsi = speed = turn_rate = None
        if span >= c.derivative_min_s:
            # Trailing least-squares height slope uses no future observations.
            xs = [p["t_s"] - t for p in history]
            mean_x = statistics.fmean(xs)
            mean_z = statistics.fmean(p["elevation_m"] for p in history)
            slope = sum((x - mean_x) * (p["elevation_m"] - mean_z) for x, p in zip(xs, history))
            slope /= sum((x - mean_x) ** 2 for x in xs)
            vsi = slope * FT_PER_M * 60
            speed = distance_m(first, point) / span * KTS_PER_MPS
            turn_rate = sum(heading_delta(a["heading_deg"], b["heading_deg"])
                            for a, b in zip(history, list(history)[1:])) / span
        point.update({"vertical_speed_fpm_est": vsi, "ground_speed_kts_est": speed,
                      "turn_rate_deg_s_est": turn_rate, **rules.update(t, vsi, turn_rate, pose["roll_deg"])})
        point["motion"] = ("unknown" if speed is None or vsi is None else
                           "stationary" if speed < c.stationary_kts and abs(vsi) < c.vertical_exit_fpm
                           else "moving")
        trajectory.append(point)
        previous = point
    return trajectory, breaks


def snapshot(p: dict) -> FlightSnapshot:
    return FlightSnapshot(
        timestamp_s=p["t_s"], altitude_ft=p["elevation_m"] * FT_PER_M,
        altitude_msl_m=p["elevation_m"], airspeed_kts=None,
        ground_speed_kts=p["ground_speed_kts_est"], vertical_speed_fpm=p["vertical_speed_fpm_est"],
        pitch_deg=p["pitch_deg"], roll_deg=p["roll_deg"], heading_true_deg=p["heading_deg"],
        latitude_deg=p["latitude_deg"], longitude_deg=p["longitude_deg"],
        gear_ratio=None, throttle_cmd=None, throttle_used_ratio=None, flaps_ratio=None,
        speedbrake_ratio=None, park_brake_ratio=None, left_brake_ratio=None, right_brake_ratio=None,
    )


def replay(trajectory: list[dict], c: ReplayConfig) -> tuple[list[dict], dict]:
    outputs, window = [], deque()
    segment, next_time = None, 0.0
    checks = Counter()
    for p in trajectory:
        if p["segment"] != segment:
            window.clear()
            next_time = p["t_s"]
            segment = p["segment"]
        window.append(snapshot(p))
        while window[0].timestamp_s < p["t_s"] - max(c.windows_s):
            window.popleft()
        if p["t_s"] + 1e-6 < next_time:
            continue
        next_time += c.summary_step_s
        output = {k: p[k] for k in ("t_s", "segment", "seq", "vertical_motion", "turn", "bank", "motion")}
        output["summaries"] = {}
        for seconds in c.windows_s:
            samples = [s for s in window if s.timestamp_s >= p["t_s"] - seconds]
            actual = samples[-1].timestamp_s - samples[0].timestamp_s
            result = summarize(samples, actual, field_sources=SOURCES).to_prompt_dict()
            result["requested_window_s"] = seconds
            output["summaries"][str(int(seconds))] = result
            checks["windows"] += 1
            assert result["current"]["airspeed_kts"] is None
            assert result["current"]["throttle_used_ratio"] is None
            assert samples[-1].timestamp_s <= p["t_s"]
            checks["missing_fields_preserved"] += 1
            checks["causal_windows"] += 1
            if result["trend"] is not None:
                expected = (samples[-1].altitude_msl_m - samples[0].altitude_msl_m) * FT_PER_M
                assert math.isclose(result["trend"]["delta_altitude_ft"], expected, abs_tol=1e-8)
                unwrapped = np.unwrap(np.radians([s.heading_true_deg for s in samples]))
                expected_heading = math.degrees(unwrapped[-1] - unwrapped[0])
                assert math.isclose(result["window_metrics"]["delta_heading_deg"], expected_heading, abs_tol=1e-8)
                checks["altitude_delta_matches_source"] += 1
                checks["heading_delta_matches_unwrapped_source"] += 1
        outputs.append(output)
    return outputs, dict(checks)


def intervals(trajectory: list[dict], field: str) -> list[dict]:
    result = []
    for p in trajectory:
        if not result or result[-1]["label"] != p[field] or result[-1]["segment"] != p["segment"]:
            if result and result[-1]["segment"] == p["segment"]:
                result[-1]["end_s"] = p["t_s"]
            result.append({"segment": p["segment"], "label": p[field], "start_s": p["t_s"], "end_s": p["t_s"]})
        else:
            result[-1]["end_s"] = p["t_s"]
    return result


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_review(out: Path, trajectory: list[dict], summaries: list[dict], report: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(5, 1, figsize=(13, 10), sharex=True, height_ratios=[2, 1.5, 1.5, 1.5, 0.8])
    fields = [("elevation_m", "Geometric altitude (m)", "#167d78"),
              ("vertical_speed_fpm_est", "Vertical rate estimate (ft/min)", "#375d91"),
              ("roll_deg", "Roll (deg)", "#b85b44"), ("pitch_deg", "Pitch (deg)", "#75678a")]
    for segment in sorted({p["segment"] for p in trajectory}):
        points = [p for p in trajectory if p["segment"] == segment]
        for ax, (key, label, color) in zip(axes, fields):
            ax.plot([p["t_s"] / 60 for p in points], [p[key] for p in points], color=color, linewidth=0.8)
            ax.set_ylabel(label)
            ax.grid(alpha=0.18)
    for ax in axes[1:4]:
        ax.axhline(0, color="#888888", linewidth=0.6)
    colors = {"climb": "#167d78", "descent": "#bd6546", "level": "#4d72a1", "unknown": "#b8bec4"}
    for span in report["motion_intervals"]["vertical_motion"]:
        axes[4].broken_barh([(span["start_s"] / 60, (span["end_s"] - span["start_s"]) / 60)],
                            (0, 1), facecolors=colors[span["label"]])
    from matplotlib.patches import Patch
    axes[4].legend(handles=[Patch(color=v, label=k) for k, v in colors.items()], loc="lower right", ncol=4)
    axes[4].set_yticks([])
    axes[4].set_ylabel("Motion")
    axes[4].set_xlabel("Session elapsed time (min)")
    axes[4].set_xlim(trajectory[0]["t_s"] / 60, trajectory[-1]["t_s"] / 60)
    for boundary in report["boundaries"]:
        for ax in axes:
            ax.axvline(boundary["t_s"] / 60, color="#a66626", linestyle=":", linewidth=0.8)
    fig.suptitle(f"{report['session_id']} | DA42 visual-feed replay", fontsize=14)
    fig.tight_layout()
    fig.savefig(out / "trajectory.png", dpi=130)
    plt.close(fig)
    template = Path(__file__).with_name("visual_session_review.html").read_text(encoding="utf-8")
    # Embed inspected data, never source paths or participant identifiers.
    payload = {"report": report, "rows": summaries}
    serialized = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    (out / "review.html").write_text(template.replace("__SESSION__", html.escape(report["session_id"]))
                                   .replace("__DATA__", serialized), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gap-s", type=float, default=ReplayConfig.gap_s)
    args = parser.parse_args()
    source, out = args.session.resolve(), args.output.resolve()
    if out == source or out.is_relative_to(source):
        parser.error("Output must be outside the original session")
    if args.gap_s <= 0:
        parser.error("--gap-s must be positive")
    c = ReplayConfig(gap_s=args.gap_s)
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8-sig"))
    states, state_tail = read_jsonl(source / "states.jsonl")
    controls, control_tail = read_jsonl(source / "controls.jsonl")
    state_stats = channel_profile(states, manifest["state_channels"], "x")
    control_stats = channel_profile(controls, manifest["control_channels"], "u")
    trajectory, boundaries = build_trajectory(states, manifest["state_channels"], c)
    if len(trajectory) < 2:
        raise ValueError("Too few valid pose records")
    summaries, checks = replay(trajectory, c)
    motion = {key: intervals(trajectory, key) for key in ("vertical_motion", "turn", "bank", "motion")}
    durations = {}
    for key, spans in motion.items():
        totals = Counter()
        for span in spans:
            totals[span["label"]] += span["end_s"] - span["start_s"]
        durations[key] = dict(totals)
    dt = [(b["elapsed_us"] - a["elapsed_us"]) / 1e6 for a, b in zip(states, states[1:])]
    wraps = sum(abs(b["heading_deg"] - a["heading_deg"]) > 180
                for a, b in zip(trajectory, trajectory[1:]) if a["segment"] == b["segment"])
    report = {
        "session_id": manifest["session_id"], "aircraft": manifest["aircraft"]["description"],
        "source_profile": "visual_pose_only", "field_sources": SOURCES, "config": asdict(c),
        "state_rows": len(states), "control_rows": len(controls), "pose_rows": len(trajectory),
        "duration_s": trajectory[-1]["t_s"] - trajectory[0]["t_s"],
        "median_state_interval_s": statistics.median(dt), "maximum_state_interval_s": max(dt),
        "truncated_tail_rows": {"states": state_tail, "controls": control_tail},
        "changing_control_channels": [s["name"] for s in control_stats if s["changes"]],
        "changing_state_channels": [s["name"] for s in state_stats if s["changes"]],
        "heading_wrap_crossings": wraps, "boundaries": boundaries,
        "continuous_segments": len({p["segment"] for p in trajectory}),
        "summary_rows": len(summaries), "verification": checks,
        "motion_duration_s": durations, "motion_intervals": motion,
        "limitations": ["Motion labels are rule-based, not instructor ground truth or full flight phases.",
                        "Geometric altitude is not indicated altitude; estimated ground speed is not IAS.",
                        "Rates use acquisition time; external simulator pause/speed is not independently verified.",
                        "No pilot controls, reliable instrument feed, or fault labels are recovered.",
                        "Stationary observations do not distinguish waiting from simulator pause."],
    }
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "trajectory.csv", trajectory)
    write_csv(out / "channel_quality.csv", state_stats + control_stats)
    with (out / "summaries.jsonl").open("w", encoding="utf-8") as f:
        for r in summaries:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    (out / "analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    write_review(out, trajectory, summaries, report)
    print(json.dumps({k: v for k, v in report.items() if k not in
                      ("motion_intervals", "field_sources", "config")}, ensure_ascii=False, indent=2))
    print(f"Review: {out / 'review.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
