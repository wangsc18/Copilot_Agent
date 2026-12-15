"""Reproduce the published DLR inference functions and diagnose local transfer.

Upstream functions are loaded from the pinned MIT source, not reimplemented.
Only removed NumPy/Pandas APIs are replaced. Original files stay unchanged.
"""

import argparse
import ast
from datetime import timedelta
import math
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from dlr_model import CLUSTERS, LSTMTagger, PHASES, WEIGHTS, norm, predict
from session_data import DEFAULT_IDS, DEFAULT_SESSIONS, ROOT, read_session, save_json

COMPATIBILITY = {
    "np.int)": "int)",
    "pd.value_counts(new_c)": "pd.Series(new_c).value_counts()",
    ".dropna().head(1)": ".dropna().iloc[0]",
    ".dropna().tail(1)": ".dropna().iloc[-1]",
    "angles[idx] = 0.": "angles = angles.copy()\n    angles[idx] = 0.",
}


def load_definitions(path, namespace, names=None, class_method=None):
    source = path.read_text(encoding="utf-8").expandtabs(4)
    # The unused upstream training __main__ block contains mixed indentation.
    source = source.split("if __name__ == '__main__':")[0]
    for old, new in COMPATIBILITY.items():
        source = source.replace(old, new)
    tree = ast.parse(source, filename=str(path))
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    if class_method:
        cls, method = class_method
        nodes = [n for c in nodes if c.name == cls for n in c.body
                 if isinstance(n, ast.FunctionDef) and n.name == method]
    elif names is not None:
        nodes = [n for n in nodes if n.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


def load_upstream(root, checkpoint):
    scope = dict(np=np, pd=pd, torch=torch, nn=nn, F=F, math=math,
                 re=re, Union=Union, timedelta=timedelta,
                 number_to_label=dict(enumerate(PHASES)))
    src = root / "src"
    load_definitions(src / "pof_functions/network.py", scope, {"LSTMTagger"})
    load_definitions(src / "pof_functions/create_dataset.py", scope,
                     {"norm", "extract_cluster_features"})
    load_definitions(src / "pof_functions/weighted_kmeans_optimizer.py", scope,
                     {"kmeans_segmentation"})
    load_definitions(src / "evaluation.py", scope, class_method=("eval", "output_prediction"))
    load_definitions(src / "pof_functions/flight_phase_finder_core.py", scope)
    load_definitions(src / "pof_functions/flight_phase_finder_xplane.py", scope)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    original = scope["LSTMTagger"](7, 16, 8, 2).eval()
    original.load_state_dict(weights)
    adapted = LSTMTagger().eval()
    adapted.load_state_dict(weights)
    return scope, original, adapted


def original_sample(root, scope):
    raw = pd.read_csv(root / "data/samples/xplane_raw_sample.txt", sep="|").dropna()
    engine = raw["   rpm_1,engin "].eq(0).astype(int)
    starts = np.flatnonzero(np.diff(engine) == -1)
    stops = np.flatnonzero(np.diff(engine) == 1)
    # Follow the author's engine-on flight extraction; use one complete sample.
    for start in starts:
        later = stops[stops > start]
        if not len(later) or later[0] - start <= 1200:
            continue
        part = raw.iloc[start:later[0] + 1].copy().reset_index(drop=True)
        if part["   __alt,ftmsl "].max() < 7500:
            continue
        part["   hobbs,_time "] -= raw["   hobbs,_time "].iloc[start - 1]
        processed = scope["process_file"](part)
        reference_error = None
        try:
            processed = scope["find_flight_phases"](processed.copy())
            taxi = np.flatnonzero(processed.FLIGHT_PHASES_DETECTED.eq(0))
            processed = processed.iloc[taxi[0]:taxi[-1] + 1].copy()
        except Exception as exc:
            reference_error = f"{type(exc).__name__}: {exc}"
        frame = processed.rename(columns={"DATE_TIME": "ts", "ALTITUDE_PRESSURE": "alt",
            "GROUND_SPEED": "spd", "ALTITUDE_RATE": "roc", "FLIGHT_PHASES_DETECTED": "reference"})
        frame["ts"] = np.floor((frame.ts - frame.ts.iloc[0]).dt.total_seconds())
        frame = frame[frame.ts.diff().gt(0)].reset_index(drop=True)
        frame["elapsed_s"] = frame.ts
        return frame, reference_error
    raise ValueError("No complete eligible upstream X-Plane flight found")


def features_for(trajectory, clusters, scope):
    return np.asarray([scope["extract_cluster_features"](trajectory.iloc[np.flatnonzero(clusters == i)])
                       for i in range(int(clusters.max()) + 1)])


def paper_features(trajectory, clusters):
    """Section 3.3.2 hypothesis only; keep clustering fixed to isolate scaling."""
    scaled = trajectory[["alt", "spd", "roc"]].copy()
    for name in ("alt", "spd"):
        scaled[name] /= max(float(scaled[name].max()), 1e-9)
    low, high = float(scaled.roc.min()), float(scaled.roc.max())
    scaled["roc"] = (scaled.roc - low) / (high - low) if high > low else 0.5
    result = []
    for i in range(int(clusters.max()) + 1):
        part = scaled.iloc[np.flatnonzero(clusters == i)]
        result.append([(len(part) - 4) / 1800] +
                      [part[name].iloc[j] for name in ("alt", "spd", "roc") for j in (0, -1)])
    return np.asarray(result)


def counts(labels):
    return {PHASES[int(k)]: int(v) for k, v in pd.Series(labels).value_counts().items()}


def compare(trajectory, scope, original, adapted, verify_adapter):
    scaled = np.column_stack([norm(trajectory[name].to_numpy(), name) for name in ("alt", "spd", "roc")])
    n = min(CLUSTERS, len(trajectory))
    _, clusters = scope["kmeans_segmentation"](scaled, n, WEIGHTS)
    features = features_for(trajectory, clusters, scope)
    with torch.inference_mode():
        log_probs = original(torch.tensor(features, dtype=torch.float32)).numpy()
        paper = original(torch.tensor(paper_features(trajectory, clusters), dtype=torch.float32)).numpy()
        context = SimpleNamespace(data=pd.DataFrame({"idx": [0]}), params={"n_clusters": n}, model=original)
        try:
            forced = scope["output_prediction"](context, torch.tensor(features[None], dtype=torch.float32))[0]
            forced_error = None
        except Exception as exc:
            forced, forced_error = log_probs.argmax(1), f"{type(exc).__name__}: {exc}"
    result = trajectory[["elapsed_s", "alt", "spd", "roc"]].copy()
    result["upstream_argmax"] = log_probs.argmax(1)[clusters]
    result["upstream_forced"] = forced[clusters]
    result["paper_scaling_hypothesis"] = paper.argmax(1)[clusters]
    if "reference" in trajectory:
        result["reference"] = trajectory.reference.to_numpy()
    report = {"samples": len(result), "clusters": n, "forced_error": forced_error,
              "phase_samples": {c: counts(result[c]) for c in result.columns if c.startswith(("upstream", "paper", "reference"))}}
    if "reference" in result:
        report["agreement_with_upstream_rule_labels_not_paper_accuracy"] = {
            c: float(result[c].eq(result.reference).mean())
            for c in ("upstream_argmax", "upstream_forced", "paper_scaling_hypothesis")}
    if verify_adapter:
        probabilities, adapted_clusters, _ = predict(adapted, trajectory)
        report["adapter_clusters_identical"] = bool(np.array_equal(clusters, adapted_clusters))
        report["adapter_probability_max_abs_difference"] = float(np.max(np.abs(probabilities - np.exp(log_probs)[clusters])))
        assert report["adapter_clusters_identical"]
        np.testing.assert_allclose(probabilities, np.exp(log_probs)[clusters], atol=1e-6, rtol=1e-6)
    return result, report


def store_result(folder, frame, report):
    folder.mkdir(parents=True, exist_ok=True)
    labels = [c for c in frame.columns if c.startswith(("upstream", "paper", "reference"))]
    exported = frame.copy()
    for column in labels:
        exported[column] = exported[column].map(dict(enumerate(PHASES)))
    exported.to_csv(folder / "comparison.csv", index=False)
    save_json(folder / "summary.json", report)
    fig, axes = plt.subplots(2 + len(labels), 1, figsize=(14, 3 + len(labels)), sharex=True)
    for ax, column, title in zip(axes, ["alt", "roc"], ["MSL altitude (ft)", "V/S (ft/min)"]):
        ax.plot(frame.elapsed_s, frame[column], linewidth=1)
        ax.set_ylabel(title)
        ax.grid(alpha=.2)
    for ax, column in zip(axes[2:], labels):
        ax.scatter(frame.elapsed_s, frame[column], c=frame[column], cmap="tab10", vmin=0, vmax=9, s=3)
        ax.set_yticks(range(8), PHASES, fontsize=6)
        ax.set_ylim(-.5, 7.5)
        ax.set_ylabel(column.replace("_", "\n"), fontsize=7)
    axes[0].set_title(folder.name + " | source reproduction / scaling diagnostic")
    axes[-1].set_xlabel("Session elapsed time (s)")
    fig.tight_layout()
    fig.savefig(folder / "comparison.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-only", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/phase_reproduction")
    args = parser.parse_args()
    checkpoint = next((ROOT / "vendor").glob("*/results/models/*.pt"))
    vendor = checkpoint.parents[2]
    torch.set_num_threads(2)
    scope, original, adapted = load_upstream(vendor, checkpoint)
    frame, error = original_sample(vendor, scope)
    compared, report = compare(frame, scope, original, adapted, True)
    report["reference_generation_error"] = error
    store_result(args.output / "upstream_xplane", compared, report)
    reports = {"upstream_xplane": report}
    print("upstream_xplane:", report, flush=True)
    if not args.original_only:
        for sid in DEFAULT_IDS:
            frame, _ = read_session(DEFAULT_SESSIONS / sid)
            frame["alt"] = frame.elevation_m / .3048
            frame["spd"] = frame.ground_speed_mps / .5144444444444445
            frame["roc"] = frame.vertical_speed_fpm
            valid = frame.active & frame[["alt", "spd", "roc"]].notna().all(axis=1)
            boundaries = (~valid | ~valid.shift(fill_value=False) | frame.second.diff().ne(1)).cumsum()
            parts, block_reports = [], []
            for _, part in frame[valid].groupby(boundaries[valid]):
                if len(part) < 2:
                    continue
                compared, stats = compare(part, scope, original, adapted, False)
                parts.append(compared)
                block_reports.append(stats)
            combined = pd.concat(parts)
            report = {"blocks": block_reports, "phase_samples": {c: counts(combined[c]) for c in
                      ("upstream_argmax", "upstream_forced", "paper_scaling_hypothesis")},
                      "excluded_paused_or_invalid_samples": int((~valid).sum()), "ground_truth_available": False}
            store_result(args.output / sid, combined, report)
            reports[sid] = report
            print(sid, report["phase_samples"], flush=True)
    save_json(args.output / "summary.json", {"checkpoint": str(checkpoint),
        "upstream_commit": "edad523fd359764acc56c3bde9abe40ef8578d6f", "compatibility_replacements": COMPATIBILITY,
        "note": "Inference reproduction, not reproduction of the paper's held-out accuracy. Paper scaling is a diagnostic hypothesis, not an established fix.",
        "results": reports})


if __name__ == "__main__":
    main()
