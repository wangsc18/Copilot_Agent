from __future__ import annotations

import time

from agent_core.copilot_core import FlightSnapshot


def make_snapshot(**overrides) -> FlightSnapshot:
    values = {
        "timestamp_s": time.time(),
        "altitude_ft": 4000.0,
        "altitude_msl_m": 1219.0,
        "airspeed_kts": 90.0,
        "ground_speed_kts": 88.0,
        "vertical_speed_fpm": 0.0,
        "pitch_deg": 0.0,
        "roll_deg": 0.0,
        "heading_true_deg": 90.0,
        "gear_ratio": 1.0,
        "throttle_cmd": 0.5,
        "throttle_used_ratio": 0.5,
        "flaps_ratio": 0.0,
        "speedbrake_ratio": 0.0,
        "park_brake_ratio": 0.0,
        "left_brake_ratio": 0.0,
        "right_brake_ratio": 0.0,
    }
    values.update(overrides)
    return FlightSnapshot(**values)
