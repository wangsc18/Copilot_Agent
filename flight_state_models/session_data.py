"""Read adaptive collector states without copying or modifying a session."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_SESSIONS = Path(r"E:\SteamLibrary\steamapps\common\X-Plane 11\CoPilotAdaptiveDataCollector\sessions")
DEFAULT_IDS = ["20260903-105331-472", "20260908-100617-889", "20260909-103956-614"]


def read_session(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8-sig"))
    channels = sorted(manifest["state_channels"], key=lambda item: item["index"])
    names = [item["name"] for item in channels]
    rows = []
    with (path / "states.jsonl").open(encoding="utf-8-sig") as source:
        for line in source:
            if not line.strip():
                continue
            item = json.loads(line)
            values = item["x"]
            if len(values) != len(names):
                raise ValueError(f"State dimension mismatch in {path.name}")
            valid = item.get("valid", [True] * len(names))
            if len(valid) != len(names):
                raise ValueError("State validity mask dimension mismatch")
            rows.append([item["elapsed_us"] / 1e6] + [
                v if ok and v is not None and np.isfinite(v) else np.nan
                for v, ok in zip(values, valid)
            ])
    frame = pd.DataFrame(rows, columns=["elapsed_s"] + names)
    if frame.empty:
        raise ValueError(f"No state samples in {path}")
    frame = frame.sort_values("elapsed_s").drop_duplicates("elapsed_s", keep="last")
    # Select the last complete snapshot in each elapsed second; never fill a missing channel.
    frame["second"] = np.floor(frame.elapsed_s).astype(int)
    frame = frame.drop_duplicates("second", keep="last").reset_index(drop=True)
    frame["active"] = True
    for name in ("sim_paused", "sim_in_replay"):
        if name in frame:
            frame["active"] &= frame[name].fillna(0).lt(0.5)
    return frame, manifest


def runs(mask):
    indices = np.flatnonzero(np.asarray(mask))
    return np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1) if len(indices) else []


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
