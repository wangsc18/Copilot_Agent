"""Small, causal state feature sets shared by training and local inference."""

import numpy as np
import pandas as pd

DYNAMICS = ["Pitch", "Roll", "VSpd", "NormAc", "LatAc"]
SHARED = ["Pitch", "Roll", "VSpd", "RPM"]
FULL = DYNAMICS + ["RPM", "FFlow", "OilT", "CHT", "EGT"]
FEATURE_SETS = {"shared": SHARED, "full": FULL}
CLASSES = ["normal", "throttle_surge", "course_deviation", "engine_power_loss", "pitch_excursion"]
FAULT_FOLDERS = {
    "accelerator_operation": 1,
    "accelerrator_operation": 1,
    "course_deviation": 2,
    "engine_power_loss": 3,
    "pitch_attitude": 4,
}
LOCAL_CHANNELS = {"Pitch": "pitch_deg", "Roll": "roll_deg", "VSpd": "vertical_speed_fpm",
                  "NormAc": "normal_load_g", "LatAc": "side_load_g", "RPM": "engine_rpm_1"}


def public_features(frame):
    frame = frame.rename(columns=lambda name: name.strip())
    result = frame.reindex(columns=DYNAMICS).apply(pd.to_numeric, errors="coerce")
    for short, original in [("RPM", "E1 RPM"), ("FFlow", "E1 FFlow"), ("OilT", "E1 OilT")]:
        result[short] = pd.to_numeric(frame[original], errors="coerce") if original in frame else np.nan
    for short in ("CHT", "EGT"):
        names = [f"E1 {short}{i}" for i in range(1, 5)]
        result[short] = frame.reindex(columns=names).apply(pd.to_numeric, errors="coerce").mean(axis=1, skipna=False)
    return result


def local_features(frame):
    result = pd.DataFrame(index=frame.index)
    for target, source in LOCAL_CHANNELS.items():
        result[target] = frame[source] if source in frame else np.nan
    # Fuel mass flow cannot be equated with gallons/hour without a density assumption.
    # Unrecorded engine temperatures remain missing, not zero-filled.
    return result.reindex(columns=FULL)


def anomaly_mask(labels):
    """The archive uses both binary labels and comma-separated affected-column IDs."""
    result = []
    for value in labels:
        text = str(value).strip()
        if text in ("0", "0.0"):
            result.append(False)
        elif text in ("1", "1.0"):
            result.append(True)
        else:
            tokens = text.split(",")
            if not tokens or not all(token.strip().isdigit() and 0 <= int(token) <= 21 for token in tokens):
                raise ValueError(f"Unknown CAFUC2 label encoding: {value!r}")
            result.append(True)
    return np.asarray(result, dtype=bool)


def window_features(frame, columns, window=10, stride=5, seconds=None, active=None):
    values = frame[columns].to_numpy(dtype=np.float64)
    if window < 2 or stride < 1:
        raise ValueError("window must be >= 2 and stride >= 1")
    if len(values) < window:
        return np.empty((0, 6 * len(columns)), dtype=np.float32), np.array([], dtype=int)
    ends = np.arange(window - 1, len(values), stride)
    offsets = ends[:, None] - np.arange(window - 1, -1, -1)
    windows = values[offsets]
    valid = np.isfinite(windows).all(axis=(1, 2))
    if seconds is not None:
        valid &= (np.diff(np.asarray(seconds)[offsets], axis=1) == 1).all(axis=1)
    if active is not None:
        valid &= np.asarray(active)[offsets].all(axis=1)
    windows, ends = windows[valid], ends[valid]
    if not len(ends):
        return np.empty((0, 6 * len(columns)), dtype=np.float32), ends
    features = np.concatenate([
        windows[:, -1], windows.mean(axis=1), windows.std(axis=1),
        windows[:, -1] - windows[:, 0], windows.min(axis=1), windows.max(axis=1),
    ], axis=1)
    return features.astype(np.float32), ends
