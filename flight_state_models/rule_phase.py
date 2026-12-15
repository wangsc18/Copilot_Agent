"""State-only C172 phase baseline; outputs review candidates, not training labels."""

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from session_data import DEFAULT_IDS, DEFAULT_SESSIONS, ROOT, read_session, save_json

STATES = ["unknown", "ground_hold", "taxi", "ground_roll", "climb", "level", "descent", "paused"]
COLORS = dict(zip(STATES, ["#a3a3a3", "#64748b", "#ca8a04", "#db2777", "#16a34a", "#0891b2", "#7c3aed", "#e5e7eb"]))


@dataclass(frozen=True)
class RuleConfig:
    smoothing_samples: int = 5
    transition_samples: int = 3
    vertical_enter_fpm: float = 150
    vertical_exit_fpm: float = 75
    stopped_kt: float = 2
    ground_roll_kt: float = 35
    ground_band_ft: float = 12
    ground_vertical_fpm: float = 100
    calibration_span_ft: float = 6
    low_height_ft: float = 1000


def classify(frame, config=RuleConfig()):
    result = frame.copy()
    result["alt_ft"] = frame.elevation_m / .3048
    result["ground_speed_kt"] = frame.ground_speed_mps / .5144444444444445
    result["state"] = "unknown"
    result["phase_candidate"] = ""
    result["ground_evidence"] = "unavailable"
    result["smoothed_vs_fpm"] = np.nan
    result["height_reference_ft"] = np.nan
    history = deque(maxlen=config.smoothing_samples)
    ground_alt = None
    current, pending, pending_count = "unknown", None, 0
    last_second, was_airborne = None, False
    for index, row in result.iterrows():
        valid = all(np.isfinite(row[name]) for name in ("alt_ft", "ground_speed_kt", "vertical_speed_fpm"))
        contiguous = last_second is not None and row.second == last_second + 1
        if not contiguous or not row.active or not valid:
            history.clear()
            current, pending, pending_count = "unknown", None, 0
        last_second = row.second
        if not row.active:
            result.at[index, "state"] = "paused"
            continue
        if not valid:
            continue
        history.append((row.alt_ft, row.ground_speed_kt, row.vertical_speed_fpm))
        samples = np.asarray(history)
        vs = float(np.median(samples[:, 2]))
        result.at[index, "smoothed_vs_fpm"] = vs
        measured = row.get("on_ground", np.nan)
        agl = row.get("agl_m", np.nan)
        ground, evidence = None, "unavailable"
        if np.isfinite(measured):
            ground, evidence = measured >= .5, "on_ground"
            if ground:
                ground_alt = row.alt_ft
        elif np.isfinite(agl):
            ground = agl / .3048 <= config.ground_band_ft and abs(vs) <= config.ground_vertical_fpm
            evidence = "agl_estimate"
        else:
            # Older profiles lack ground contact: calibrate only a stable, slow interval.
            # This is height above a ground reference, NOT terrain-aware AGL.
            if ground_alt is None and not was_airborne and len(history) == config.smoothing_samples:
                if (np.ptp(samples[:, 0]) <= config.calibration_span_ft
                        and np.max(samples[:, 1]) < config.ground_roll_kt
                        and np.max(np.abs(samples[:, 2])) <= config.ground_vertical_fpm):
                    ground_alt = float(np.median(samples[:, 0]))
            if ground_alt is not None:
                ground = abs(row.alt_ft - ground_alt) <= config.ground_band_ft and abs(vs) <= config.ground_vertical_fpm
                evidence = "inferred_ground_reference"
        result.at[index, "ground_evidence"] = evidence
        height = agl / .3048 if np.isfinite(agl) else row.alt_ft - ground_alt if ground_alt is not None else np.nan
        result.at[index, "height_reference_ft"] = height
        if ground is not None and ground:
            wanted = ("ground_hold" if row.ground_speed_kt < config.stopped_kt else
                      "taxi" if row.ground_speed_kt < config.ground_roll_kt else "ground_roll")
        elif vs >= config.vertical_enter_fpm or (current == "climb" and vs > config.vertical_exit_fpm):
            wanted = "climb"
        elif vs <= -config.vertical_enter_fpm or (current == "descent" and vs < -config.vertical_exit_fpm):
            wanted = "descent"
        elif (ground is not None and not ground) or was_airborne:
            wanted = "level"
        else:
            wanted = "unknown"
        if wanted == current:
            pending, pending_count = None, 0
        else:
            pending_count = pending_count + 1 if wanted == pending else 1
            pending = wanted
            if current == "unknown" or pending_count >= config.transition_samples:
                current, pending, pending_count = wanted, None, 0
        result.at[index, "state"] = current
        candidate = ""
        if current == "ground_roll":
            candidate = "landing_roll_candidate" if was_airborne else "takeoff_roll_candidate"
        elif current == "climb" and np.isfinite(height) and 0 <= height <= config.low_height_ft:
            candidate = "initial_climb_candidate"
        elif current == "descent" and np.isfinite(height) and 0 <= height <= config.low_height_ft:
            candidate = "approach_candidate"
        result.at[index, "phase_candidate"] = candidate
        if (ground is not None and not ground) or wanted in ("climb", "descent"):
            was_airborne = True
    return result


def run(path, output, config):
    frame, manifest = read_session(path)
    if manifest["aircraft"].get("icao") != "C172":
        raise ValueError("These initial thresholds are for C172; review them before using another aircraft")
    frame = classify(frame, config)
    folder = output / path.name
    folder.mkdir(parents=True, exist_ok=True)
    columns = ["elapsed_s", "second", "alt_ft", "ground_speed_kt", "vertical_speed_fpm",
               "smoothed_vs_fpm", "active", "state", "phase_candidate", "ground_evidence", "height_reference_ft"]
    frame[columns].to_csv(folder / "phase_predictions.csv", index=False)
    groups = (frame.state.ne(frame.state.shift()) | frame.second.diff().ne(1)).cumsum()
    intervals = []
    for _, part in frame.groupby(groups):
        intervals.append({"start_s": int(part.second.iloc[0]), "end_s": int(part.second.iloc[-1]) + 1,
                          "state": part.state.iloc[0], "samples": len(part)})
    save_json(folder / "phase_intervals.json", intervals)
    summary = {"session": path.name, "config": asdict(config), "state_sample_counts": frame.state.value_counts().to_dict(),
               "ground_evidence_counts": frame.ground_evidence.value_counts().to_dict(),
               "candidate_counts": frame.phase_candidate.value_counts().to_dict(),
               "ground_truth_available": False, "accuracy": None,
               "notes": ["State-only causal baseline; no controls, annotations or future samples used.",
                         "Level is not necessarily cruise; approach/takeoff/landing candidates require review.",
                         "Older profiles use inferred origin elevation, not measured ground contact or terrain AGL.",
                         "Sample counts are occupied wall-clock second bins; paused samples are not flight states."]}
    save_json(folder / "summary.json", summary)
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    for ax, column, label in zip(axes, ["alt_ft", "ground_speed_kt", "smoothed_vs_fpm"],
                              ["MSL altitude (ft)", "Ground speed (kt)", "Smoothed V/S (ft/min)"]):
        ax.plot(frame.elapsed_s, frame[column], color="#111827", linewidth=.9)
        for part in intervals:
            ax.axvspan(part["start_s"], part["end_s"], color=COLORS[part["state"]], alpha=.25)
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    axes[0].set_title(path.name + " | state-only rule baseline (unreviewed)")
    axes[-1].set_xlabel("Session elapsed time (s)")
    fig.legend(handles=[Patch(color=COLORS[s], label=s) for s in STATES], loc="lower center", ncol=8)
    fig.tight_layout(rect=(0, .045, 1, 1))
    fig.savefig(folder / "phase_timeline.png", dpi=130)
    plt.close(fig)
    print(path.name, summary["state_sample_counts"], flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="*", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/phase_rules")
    parser.add_argument("--config", type=Path, help="JSON object overriding RuleConfig thresholds")
    args = parser.parse_args()
    config = RuleConfig(**json.loads(args.config.read_text(encoding="utf-8-sig"))) if args.config else RuleConfig()
    if (config.smoothing_samples < 1 or config.transition_samples < 1
            or not 0 <= config.vertical_exit_fpm < config.vertical_enter_fpm):
        parser.error("Invalid smoothing/transition counts or vertical-rate hysteresis thresholds")
    reports = [run(path, args.output, config) for path in (args.sessions or [DEFAULT_SESSIONS / sid for sid in DEFAULT_IDS])]
    save_json(args.output / "summary.json", reports)


if __name__ == "__main__":
    main()
