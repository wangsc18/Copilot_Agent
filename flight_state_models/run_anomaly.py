"""Run a locally trained CAFUC2 baseline on an unlabelled collector session."""

import argparse
from pathlib import Path

import joblib
import numpy as np

from anomaly_features import local_features, window_features
from session_data import DEFAULT_IDS, DEFAULT_SESSIONS, ROOT, read_session, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", nargs="*", type=Path)
    parser.add_argument("--model", type=Path, default=ROOT / "outputs" / "anomaly_throttle" / "shared_model.joblib")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "anomaly_local")
    args = parser.parse_args()
    artifact = joblib.load(args.model)
    reports = []
    for path in args.sessions or [DEFAULT_SESSIONS / sid for sid in DEFAULT_IDS]:
        frame, manifest = read_session(path)
        if manifest["aircraft"].get("icao") != "C172":
            raise ValueError("This experiment only supports C172 sessions")
        features = local_features(frame)
        missing = [name for name in artifact["columns"] if features[name].isna().all()]
        if missing:
            reports.append({"session": path.name, "status": "unavailable", "missing_channels": missing})
            continue
        x, ends = window_features(features, artifact["columns"], artifact["window"], 1, frame.second, frame.active)
        frame["prediction"] = "unavailable"
        frame["confidence"] = np.nan
        if len(x):
            probabilities = artifact["model"].predict_proba(x)
            labels = artifact["model"].classes_[probabilities.argmax(axis=1)]
            frame.loc[ends, "prediction"] = [artifact["classes"][i] for i in labels]
            frame.loc[ends, "confidence"] = probabilities.max(axis=1)
        folder = args.output / path.name
        folder.mkdir(parents=True, exist_ok=True)
        frame[["elapsed_s", "second", "prediction", "confidence"]].to_csv(folder / "anomaly_predictions.csv", index=False)
        summary = {"session": path.name, "status": "predicted", "model": str(args.model), "channels": artifact["columns"], "predicted_windows": len(x),
                   "label_counts": {str(k): int(v) for k, v in frame.prediction.value_counts().items()}, "accuracy": None,
                   "warning": "Unreviewed transfer predictions, not ground truth. Missing engine channels limit fault observability."}
        save_json(folder / "summary.json", summary)
        reports.append(summary)
        print(f"{path.name}: {summary['label_counts']}", flush=True)
    save_json(args.output / "summary.json", reports)


if __name__ == "__main__":
    main()
