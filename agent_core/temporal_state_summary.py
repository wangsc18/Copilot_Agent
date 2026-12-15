"""Versioned numerical evidence windows; no flight diagnosis or control decisions."""
from __future__ import annotations

import numpy as np


SCHEMA_VERSION = 2
FIELD_SPECS = {
    "altitude_geometric_ft": {"unit": "ft", "source": "elevation_m / 0.3048", "kind": "geometric", "tolerance": 5.0},
    "heading_unwrapped_deg": {"unit": "deg", "source": "heading_deg, circular increments", "kind": "measured_unwrapped", "tolerance": 1.0},
    "pitch_deg": {"unit": "deg", "source": "pitch_deg", "kind": "measured", "tolerance": 0.5},
    "roll_deg": {"unit": "deg", "source": "roll_deg", "kind": "measured", "tolerance": 1.0},
    "ground_speed_est_kts": {"unit": "kt", "source": "retained causal 3s horizontal displacement / acquisition time", "kind": "derived_not_IAS", "tolerance": 1.0},
    "vertical_speed_est_fpm": {"unit": "ft/min", "source": "retained causal 3s geometric height slope / acquisition time", "kind": "derived_not_instrument", "tolerance": 50.0},
}
UNAVAILABLE = {
    "airspeed_indicated_kts": "Frozen/unvalidated cockpit feed; not replaced with ground speed",
    "altitude_indicated_ft": "Frozen/unvalidated cockpit feed; geometric height is a distinct field",
    "height_agl_ft": "No validated terrain-relative height",
    "on_ground": "Frozen/unvalidated visual-computer flag",
    "controls_configuration": "No reliable pilot-input or configuration stream",
    "autopilot_execution": "No validated controller feedback",
    "navigation": "No validated NDB/VOR/ILS/GPS indications",
    "aircraft_systems": "No validated engine/fuel/electrical/anti-ice indications",
    "weather": "Not validated in this pose-only profile",
    "sim_clock": "Pause/replay/simulation speed not independently verified",
}


def polyline_indices(times, values, tolerance):
    """Simplify at observed timestamps with a bounded vertical interpolation error."""
    if len(times) < 2:
        return [0] if len(times) else []
    keep, pending = {0, len(times) - 1}, [(0, len(times) - 1)]
    while pending:
        start, end = pending.pop()
        if end - start < 2:
            continue
        predicted = values[start] + (values[end] - values[start]) * (
            (times[start + 1:end] - times[start]) / (times[end] - times[start]))
        error = np.abs(values[start + 1:end] - predicted)
        split = int(error.argmax()) + start + 1
        if float(error.max()) > tolerance:
            keep.add(split)
            pending.extend(((start, split), (split, end)))
    return sorted(keep)


def summarize_signal(times, values, tolerance):
    finite = np.isfinite(values)
    valid_count = int(finite.sum())
    current = float(values[-1]) if finite[-1] else None
    result = {"current": current, "sample_time_s": float(times[-1]), "age_s": 0.0 if finite[-1] else None,
              "quality": "valid" if finite.all() else ("partial" if valid_count else "unavailable"),
              "valid_samples": valid_count}
    if not finite.all():
        # Never interpolate across missing samples or report a full-window trend for partial data.
        return result
    low, high = int(values.argmin()), int(values.argmax())
    duration = float(times[-1] - times[0])
    indices = polyline_indices(times, values, tolerance)
    segments = []
    for a, b in zip(indices, indices[1:]):
        delta = float(values[b] - values[a])
        segments.append({"start_s": float(times[a]), "end_s": float(times[b]),
            "start": float(values[a]), "end": float(values[b]),
            "delta": delta, "rate_per_s": delta / float(times[b] - times[a]),
            "trend": "increasing" if delta > tolerance else "decreasing" if delta < -tolerance else "small_change"})
    result.update(start=float(values[0]), delta=float(values[-1] - values[0]),
                  min=float(values[low]), max=float(values[high]), mean=float(values.mean()),
                  min_at_s=float(times[low]), max_at_s=float(times[high]),
                  net_rate_per_s=float(values[-1] - values[0]) / duration if duration else None,
                  segments=segments)
    return result


def summarize_window(times, fields, requested_window_s):
    times = np.asarray(times, dtype=float)
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Window requires finite, strictly increasing timestamps")
    signals = {}
    for name, values in fields.items():
        values = np.asarray(values, dtype=float)
        if len(values) != len(times):
            raise ValueError("Signal and timestamp length mismatch")
        signals[name] = summarize_signal(times, values, FIELD_SPECS[name]["tolerance"])
    return {"requested_window_s": requested_window_s, "start_s": float(times[0]), "end_s": float(times[-1]),
            "coverage_s": float(times[-1] - times[0]), "n_samples": len(times), "signals": signals}
