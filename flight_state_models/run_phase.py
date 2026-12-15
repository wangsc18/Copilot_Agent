"""Run the untrained-on-local-data DLR checkpoint on C172 collector sessions."""

import argparse
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch

from dlr_model import LSTMTagger, PHASES, predict
from session_data import DEFAULT_IDS, DEFAULT_SESSIONS, ROOT, read_session, save_json

COLORS = ["#6b7280", "#eab308", "#22c55e", "#15803d", "#0891b2", "#2563eb", "#a855f7", "#dc2626"]


def run(path, model, output):
    started = time.perf_counter()
    frame, manifest = read_session(path)
    if manifest["aircraft"].get("icao") != "C172":
        raise ValueError(f"Expected C172, got {manifest['aircraft']}")
    required = ["elevation_m", "ground_speed_mps", "vertical_speed_fpm"]
    missing = [name for name in required if name not in frame]
    if missing:
        raise ValueError(f"Required DLR channels missing: {missing}")
    frame["alt"] = frame.elevation_m / 0.3048
    frame["spd"] = frame.ground_speed_mps / 0.5144444444444445
    frame["roc"] = frame.vertical_speed_fpm
    frame["phase"] = "unavailable"
    frame["confidence"] = np.nan
    frame["cluster"] = -1
    frame["block"] = -1
    valid = frame.active & frame[["alt", "spd", "roc"]].notna().all(axis=1)
    # Preserve session timestamps and restart inference across pauses and missing seconds.
    boundaries = (~valid | ~valid.shift(fill_value=False) | frame.second.diff().ne(1)).cumsum()
    blocks = []
    for block_id, indices in frame[valid].groupby(boundaries[valid]).groups.items():
        indices = np.asarray(indices)
        if len(indices) < 2:
            continue
        probabilities, clusters, count = predict(model, frame.loc[indices])
        frame.loc[indices, "phase"] = [PHASES[i] for i in probabilities.argmax(axis=1)]
        frame.loc[indices, "confidence"] = probabilities.max(axis=1)
        frame.loc[indices, "cluster"] = clusters
        frame.loc[indices, "block"] = block_id
        blocks.append({"start_s": float(frame.loc[indices[0], "elapsed_s"]), "samples": len(indices), "clusters": count})
    if not blocks:
        raise ValueError("No usable continuous state interval")
    folder = output / path.name
    folder.mkdir(parents=True, exist_ok=True)
    columns = ["elapsed_s", "second", "alt", "spd", "roc", "active", "block", "cluster", "phase", "confidence"]
    frame[columns].to_csv(folder / "phase_predictions.csv", index=False)
    intervals = []
    grouping = (frame.phase.ne(frame.phase.shift()) | frame.second.diff().ne(1) | frame.block.ne(frame.block.shift())).cumsum()
    for _, part in frame.groupby(grouping):
        confidence = part.confidence.mean()
        intervals.append({"start_s": float(part.second.iloc[0]), "end_s": float(part.second.iloc[-1] + 1),
                          "phase": part.phase.iloc[0], "confidence": float(confidence) if np.isfinite(confidence) else None})
    save_json(folder / "phase_intervals.json", intervals)
    stats = {
        "session": path.name, "source": str(path), "aircraft": manifest["aircraft"],
        "model": "DLR pretrained; no local training", "phase_postprocessing": "raw argmax; forced one-flight transition order disabled",
        "timebase": "last valid-mask-preserving snapshot per elapsed second; pauses/gaps split inference blocks",
        "sample_count": len(frame), "classified_seconds": int(frame.phase.ne("unavailable").sum()),
        "phase_seconds": {str(k): int(v) for k, v in frame.phase.value_counts().items()},
        "blocks": blocks, "accuracy": None, "ground_truth_available": False,
        "warnings": ["Unreviewed predictions, not ground truth.", "C172 and short sessions differ from the Boeing training distribution."],
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    save_json(folder / "summary.json", stats)
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    for ax, column, label in zip(axes, ["alt", "spd", "roc"], ["MSL altitude (ft)", "Ground speed (kt)", "Vertical speed (ft/min)"]):
        ax.plot(frame.elapsed_s, frame[column], color="#111827", linewidth=1)
        for interval in intervals:
            if interval["phase"] in PHASES:
                ax.axvspan(interval["start_s"], interval["end_s"], color=COLORS[PHASES.index(interval["phase"])], alpha=0.25)
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[0].set_title(f"{path.name} | DLR pretrained phase predictions (unreviewed)")
    axes[-1].set_xlabel("Session elapsed time (s)")
    fig.legend(handles=[Patch(color=color, label=phase) for phase, color in zip(PHASES, COLORS)], loc="lower center", ncol=8)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(folder / "phase_timeline.png", dpi=130)
    plt.close(fig)
    print(f"{path.name}: {stats['phase_seconds']}", flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="*", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "phase")
    args = parser.parse_args()
    checkpoints = list((ROOT / "vendor").glob("*/results/models/*.pt"))
    if len(checkpoints) != 1:
        raise ValueError("Run download_resources.py dlr first; expected one upstream checkpoint")
    torch.set_num_threads(2)
    model = LSTMTagger()
    model.load_state_dict(torch.load(checkpoints[0], map_location="cpu", weights_only=True))
    model.eval()
    sessions = args.sessions or [DEFAULT_SESSIONS / sid for sid in DEFAULT_IDS]
    reports = [run(path, model, args.output) for path in sessions]
    save_json(args.output / "summary.json", {"checkpoint": str(checkpoints[0]), "sessions": reports})


if __name__ == "__main__":
    main()
