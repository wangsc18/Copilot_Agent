"""Online projection of the same temporal evidence used by offline evaluation."""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from .temporal_state_summary import SCHEMA_VERSION, summarize_signal


# These are live instruments, not the geometric estimates in the pose-only dataset.
LIVE_FIELDS = {
    "altitude_ft": ("ft", "indicated_altitude", 5.0),
    "airspeed_kts": ("kt", "indicated_airspeed", 1.0),
    "ground_speed_kts": ("kt", "ground_speed", 1.0),
    "vertical_speed_fpm": ("ft/min", "vertical_speed_indicator", 50.0),
    "pitch_deg": ("deg", "attitude", 0.5),
    "roll_deg": ("deg", "attitude", 1.0),
    "heading_magnetic_deg": ("deg", "magnetic_heading_unwrapped", 1.0),
    "throttle_cmd": ("ratio", "throttle_command_not_engine_output", 0.02),
}
WINDOWS_S = (10.0, 30.0)
REFRESH_S = 1.0
MAX_SEGMENTS = 12
MAX_SAMPLE_GAP_S = 1.0


def build_live_summary(samples):
    samples = sorted({s.timestamp_s: s for s in samples if math.isfinite(s.timestamp_s)}.values(),
                     key=lambda s: s.timestamp_s)
    if not samples:
        return {"schema_version": SCHEMA_VERSION, "source": "live_xpc", "available": False}
    end = samples[-1].timestamp_s
    result = {
        "schema_version": SCHEMA_VERSION, "source": "live_xpc", "available": True,
        "end_timestamp_s": end,
        "time_basis": "wall-clock seconds relative to end_timestamp_s; <=0 is past",
        "segment_columns": ["start_s", "end_s", "start_value", "end_value"],
        "fields": {name: {"unit": unit, "source": source, "tolerance": tolerance}
                   for name, (unit, source, tolerance) in LIVE_FIELDS.items()},
        "windows": [],
    }
    for duration in WINDOWS_S:
        window = [s for s in samples if end - duration <= s.timestamp_s <= end]
        times = np.asarray([s.timestamp_s - end for s in window])
        gap = float(np.diff(times).max()) if len(times) > 1 else 0.0
        discontinuous = gap > MAX_SAMPLE_GAP_S
        signals = {}
        for name, (_, _, tolerance) in LIVE_FIELDS.items():
            values = np.asarray([getattr(s, name, None) for s in window], dtype=float)
            if name == "heading_magnetic_deg" and np.isfinite(values).all():
                values = np.degrees(np.unwrap(np.radians(values)))
            evidence = summarize_signal(times, values, tolerance)
            signal = {key: round(value, 3) if isinstance(value, float) else value
                      for key, value in evidence.items()
                      if key in {"current", "quality", "valid_samples", "start", "delta", "min", "max",
                                 "min_at_s", "max_at_s"}}
            segments = evidence.get("segments", [])
            # Never claim a continuous trajectory across gaps or a complete ordering after truncation.
            signal["trajectory_complete"] = not discontinuous and evidence["quality"] == "valid" and len(segments) <= MAX_SEGMENTS
            if signal["trajectory_complete"]:
                signal["segments"] = [[round(part[key], 3) for key in ("start_s", "end_s", "start", "end")]
                                      for part in segments]
            else:
                signal["segments"] = []
            signals[name] = signal
        result["windows"].append({"requested_window_s": duration, "coverage_s": round(float(-times[0]), 3),
                                  "n_samples": len(window), "max_gap_s": round(gap, 3), "signals": signals})
    return result


class LiveStateSummary:
    """Cache numerical work off the control tick; both reasoning consumers share it."""

    def __init__(self, monitor):
        self.monitor = monitor
        self._lock = threading.Lock()
        self._built_at = float("-inf")
        self._value = None

    def read(self):
        with self._lock:
            now = time.monotonic()
            if self._value is None or now - self._built_at >= REFRESH_S:
                self._value = build_live_summary(self.monitor.get_window(max(WINDOWS_S)))
                self._built_at = now
            end = self._value.get("end_timestamp_s")
            return {**self._value, "age_s": round(max(0.0, time.time() - end), 3) if end is not None else None}
