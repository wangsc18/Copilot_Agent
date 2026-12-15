"""Train two small random-forest baselines on paired CAFUC2 C172 sorties."""

import argparse
from pathlib import Path
import re
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from anomaly_features import CLASSES, FAULT_FOLDERS, FEATURE_SETS, anomaly_mask, public_features, window_features
from session_data import ROOT, save_json


def inventory(root, task="all"):
    groups = {}
    if task == "throttle":
        for model in ("C172R", "C172S"):
            location = root / "abnormal_data" / "accelerrator_operation" / f"clean_data_{model}"
            for path in sorted(location.glob("cleaned_*.csv")):
                match = re.fullmatch(r"cleaned_(\d+)", path.stem)
                if match:
                    groups[f"{model}:{int(match.group(1))}"] = {1: path}
        if len(groups) < 4:
            raise ValueError("Need at least four labelled C172 sorties for throttle-only training")
        return groups
    for model in ("C172R", "C172S"):
        for normal in sorted((root / "normal_data" / model).glob("*.csv")):
            match = re.search(r"\d+", normal.stem)
            if not match:
                continue
            number = int(match.group())
            files = {0: normal}
            for folder, label in FAULT_FOLDERS.items():
                location = root / "abnormal_data" / folder / f"clean_data_{model}"
                # The release contains both old cleaned_* and newer numeric engine files.
                candidates = [location / f"{number}.csv", location / f"cleaned_{number}.csv"]
                existing = next((p for p in candidates if p.exists()), None)
                if existing is not None:
                    files[label] = existing
            if len(files) == len(CLASSES):
                groups[f"{model}:{number}"] = files
    if len(groups) < 4:
        raise ValueError(f"Only {len(groups)} complete paired sorties; download CAFUC2 C172 data first")
    return groups


def load_windows(groups, window, stride, task="all"):
    data = {name: {"x": [], "y": [], "group": []} for name in FEATURE_SETS}
    sources = []
    for group, files in groups.items():
        for fault, path in sorted(files.items()):
            frame = pd.read_csv(path)
            frame.columns = frame.columns.str.strip()
            if fault:
                if "label" not in frame:
                    raise ValueError(f"No timestamp-level label in {path}")
                labels = anomaly_mask(frame.label)
                target = (labels * fault).astype(int)
            else:
                target = np.zeros(len(frame), dtype=int)
            features = public_features(frame)
            sources.append({"group": group, "file": str(path), "rows": len(frame), "fault_class": CLASSES[fault], "positive_seconds": int(np.count_nonzero(target))})
            for name, columns in FEATURE_SETS.items():
                x, ends = window_features(features, columns, window, stride)
                # Normal windows come only from the baseline, not four duplicate fault copies.
                keep = target[ends] != 0 if fault and task == "all" else np.ones(len(ends), dtype=bool)
                data[name]["x"].append(x[keep])
                data[name]["y"].append(target[ends][keep])
                data[name]["group"].extend([group] * int(keep.sum()))
    for name in data:
        data[name]["x"] = np.concatenate(data[name]["x"])
        data[name]["y"] = np.concatenate(data[name]["y"])
        data[name]["group"] = np.asarray(data[name]["group"])
    return data, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "cafuc2" / "CAFUC2")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task", choices=["all", "throttle"], default="throttle")
    args = parser.parse_args()
    args.output = args.output or ROOT / "outputs" / ("anomaly_throttle" if args.task == "throttle" else "anomaly")
    groups = inventory(args.data, args.task)
    active_labels = np.arange(2 if args.task == "throttle" else len(CLASSES))
    active_names = [CLASSES[i] for i in active_labels]
    rng = np.random.default_rng(args.seed)
    test_groups = []
    for model in ("C172R", "C172S"):
        candidates = sorted(g for g in groups if g.startswith(model + ":"))
        if len(candidates) < 2:
            raise ValueError(f"Need at least two paired sorties for {model}")
        rng.shuffle(candidates)
        test_groups.extend(candidates[:max(1, int(np.ceil(len(candidates) * 0.25)))])
    train_groups = sorted(set(groups) - set(test_groups))
    save_json(args.output / "split.json", {"seed": args.seed, "train": train_groups, "test": sorted(test_groups), "grouping": "Aircraft model + original sortie ID; all synthetic variants stay together"})
    data, sources = load_windows(groups, args.window, args.stride, args.task)
    save_json(args.output / "source_files.json", sources)
    reports = {}
    for name, columns in FEATURE_SETS.items():
        x, y, group = data[name]["x"], data[name]["y"], data[name]["group"]
        test = np.isin(group, test_groups)
        train = ~test
        if not len(x) or not np.array_equal(np.unique(y[train]), active_labels) or not np.array_equal(np.unique(y[test]), active_labels):
            reports[name] = {"status": "unavailable", "reason": "Missing complete features or class coverage", "columns": columns}
            continue
        model = RandomForestClassifier(n_estimators=args.trees, max_depth=12, min_samples_leaf=3, class_weight="balanced", n_jobs=2, random_state=args.seed)
        started = time.perf_counter()
        model.fit(x[train], y[train])
        duration = time.perf_counter() - started
        predictions = model.predict(x[test])
        metrics = classification_report(y[test], predictions, labels=active_labels, target_names=active_names, output_dict=True, zero_division=0)
        artifact = {"model": model, "columns": columns, "window": args.window, "stride": args.stride, "classes": CLASSES, "source": "CAFUC2 synthetic anomalies; not validated on school faults"}
        joblib.dump(artifact, args.output / f"{name}_model.joblib", compress=3)
        report = {"status": "trained", "task": args.task, "active_classes": active_names, "raw_channels": columns, "input_dimensions": x.shape[1], "window_seconds": args.window, "stride_seconds": args.stride,
                  "train_windows": int(train.sum()), "test_windows": int(test.sum()), "train_seconds": round(duration, 3), "metrics": metrics,
                  "train_class_windows": np.bincount(y[train], minlength=len(CLASSES)).tolist(), "test_class_windows": np.bincount(y[test], minlength=len(CLASSES)).tolist(),
                  "model_bytes": (args.output / f"{name}_model.joblib").stat().st_size,
                  "evaluation_scope": "Held-out public sorties and synthetic mutation labels. Not verified real school failures.",
                  "label_encoding": "0=normal; 1 or nonzero affected-column index list=synthetic anomaly"}
        save_json(args.output / f"{name}_metrics.json", report)
        pd.DataFrame({"group": group[test], "truth": [CLASSES[i] for i in y[test]], "prediction": [CLASSES[i] for i in predictions]}).to_csv(args.output / f"{name}_test_predictions.csv", index=False)
        matrix = confusion_matrix(y[test], predictions, labels=active_labels)
        fig, ax = plt.subplots(figsize=(9, 7))
        ConfusionMatrixDisplay(matrix, display_labels=active_names).plot(ax=ax, xticks_rotation=30, colorbar=False)
        ax.set_title(f"CAFUC2 C172 | {name} features | held-out sorties")
        fig.tight_layout()
        fig.savefig(args.output / f"{name}_confusion.png", dpi=130)
        plt.close(fig)
        reports[name] = report
        print(f"{name}: macro F1={metrics['macro avg']['f1-score']:.3f}, train={duration:.2f}s", flush=True)
    save_json(args.output / "summary.json", reports)
    if not any(report["status"] == "trained" for report in reports.values()):
        raise ValueError("No model could be trained; see summary.json")


if __name__ == "__main__":
    main()
