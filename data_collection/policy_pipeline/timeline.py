from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import fields

import numpy as np

from agent_core.copilot_core import FlightSnapshot

from .schema import CanonicalSession, PolicyGrid


def _ceil_to_period(value: int, period: int) -> int:
    return ((value + period - 1) // period) * period


def build_policy_grid(session: CanonicalSession, tick_hz: int = 10) -> PolicyGrid:
    if not isinstance(tick_hz, int) or isinstance(tick_hz, bool) or tick_hz <= 0:
        raise ValueError("tick_hz must be a positive integer")
    if 1_000_000 % tick_hz:
        raise ValueError("tick_hz must divide 1,000,000 exactly")
    if not session.controls or not session.states:
        raise ValueError("session must contain controls and states")
    control_times = np.asarray([sample.elapsed_us for sample in session.controls], dtype=np.int64)
    state_times = np.asarray([sample.elapsed_us for sample in session.states], dtype=np.int64)
    if np.any(np.diff(control_times) <= 0) or np.any(np.diff(state_times) <= 0):
        raise ValueError("input elapsed_us values must be strictly increasing")

    period_us = 1_000_000 // tick_hz
    first_tick = _ceil_to_period(int(max(control_times[0], state_times[0])), period_us)
    # A control label represents [tick, tick + period).  Requiring a source
    # sample at or beyond the right boundary avoids treating a partial tail
    # window as a complete demonstration.
    last_tick = int(min(control_times[-1] - period_us, state_times[-1]))
    if first_tick > last_tick:
        raise ValueError("control and state timelines do not overlap")
    ticks = np.arange(first_tick, last_tick + 1, period_us, dtype=np.int64)
    control_values = np.stack([sample.values for sample in session.controls])
    control_source_valid = np.stack([sample.valid for sample in session.controls])
    state_values = np.stack([sample.values for sample in session.states])
    state_source_valid = np.stack([sample.valid for sample in session.states])
    controls = np.full((len(ticks), len(session.control_channels)), np.nan, dtype=np.float64)
    control_valid = np.zeros(controls.shape, dtype=np.bool_)
    states = np.full((len(ticks), len(session.state_channels)), np.nan, dtype=np.float64)
    state_valid = np.zeros(states.shape, dtype=np.bool_)
    state_source_elapsed_us = np.full(len(ticks), -1, dtype=np.int64)
    state_age_us = np.full(len(ticks), -1, dtype=np.int64)

    continuous = np.asarray(
        [channel.kind == "continuous" for channel in session.control_channels], dtype=np.bool_
    )
    command_phase = np.asarray(
        [channel.kind == "command_phase" for channel in session.control_channels],
        dtype=np.bool_,
    )
    sampling = session.manifest.get("sampling", {})
    state_hz = sampling.get("state_hz") if isinstance(sampling, dict) else None
    if not isinstance(state_hz, int) or isinstance(state_hz, bool) or state_hz <= 0:
        raise ValueError("manifest sampling.state_hz must be a positive integer")
    max_gap_periods = sampling.get("max_gap_periods", 3)
    if not isinstance(max_gap_periods, int) or isinstance(max_gap_periods, bool) or max_gap_periods <= 0:
        raise ValueError("manifest sampling.max_gap_periods must be a positive integer")
    maximum_state_age_us = math.ceil(max_gap_periods * 1_000_000.0 / state_hz)
    for row, tick in enumerate(ticks):
        start = int(np.searchsorted(control_times, tick, side="left"))
        end = int(np.searchsorted(control_times, tick + period_us, side="left"))
        if start < end:
            interval_values = control_values[start:end]
            interval_valid = control_source_valid[start:end]
            for column in range(controls.shape[1]):
                valid_rows = interval_valid[:, column]
                if not np.any(valid_rows):
                    continue
                selected = interval_values[valid_rows, column]
                if continuous[column]:
                    controls[row, column] = float(np.mean(selected))
                elif command_phase[column]:
                    # A short press may return to idle inside this 100 ms
                    # window.  The highest phase code preserves that event.
                    controls[row, column] = float(np.max(selected))
                else:
                    controls[row, column] = float(selected[-1])
                control_valid[row, column] = True

        state_index = int(np.searchsorted(state_times, tick, side="right")) - 1
        if state_index >= 0:
            source_us = int(state_times[state_index])
            age_us = int(tick) - source_us
            state_source_elapsed_us[row] = source_us
            state_age_us[row] = age_us
            if age_us <= maximum_state_age_us:
                states[row] = state_values[state_index]
                state_valid[row] = state_source_valid[state_index]
                states[row, ~state_valid[row]] = np.nan

    return PolicyGrid(
        tick_hz=tick_hz,
        elapsed_us=ticks,
        control_names=session.control_names,
        state_names=session.state_names,
        controls=controls,
        control_valid=control_valid,
        states=states,
        state_valid=state_valid,
        control_channels=session.control_channels,
        state_channels=session.state_channels,
        state_source_elapsed_us=state_source_elapsed_us,
        state_age_us=state_age_us,
    )


def snapshot_from_values(
    *,
    elapsed_us: int,
    states: Mapping[str, float],
    controls: Mapping[str, float] | None = None,
    strict: bool = True,
) -> FlightSnapshot:
    controls = controls or {}

    def first(*names: str, default: float | None = None) -> float | None:
        for name in names:
            if name in states:
                return float(states[name])
            if name in controls:
                return float(controls[name])
        return default

    altitude_ft = first("altitude_ft")
    altitude_msl_m = first("altitude_msl_m")
    if altitude_ft is None and altitude_msl_m is not None:
        altitude_ft = altitude_msl_m * 3.280839895
    if altitude_msl_m is None and altitude_ft is not None:
        altitude_msl_m = altitude_ft / 3.280839895
    required = {
        "altitude_ft": altitude_ft,
        "airspeed_kts": first("airspeed_kts"),
        "ground_speed_kts": first("ground_speed_kts"),
        "vertical_speed_fpm": first("vertical_speed_fpm"),
        "pitch_deg": first("pitch_deg"),
        "roll_deg": first("roll_deg"),
        "heading_true_deg": first("heading_true_deg"),
    }
    missing = [name for name, value in required.items() if value is None]
    if strict and missing:
        raise ValueError(f"cannot build FlightSnapshot; missing: {', '.join(missing)}")
    resolved = {name: float(value or 0.0) for name, value in required.items()}
    kwargs: dict[str, float | None] = {
        "timestamp_s": elapsed_us / 1_000_000.0,
        **resolved,
        "altitude_msl_m": float(altitude_msl_m or 0.0),
        "gear_ratio": first("gear_ratio", "set_gear", default=0.0),
        "throttle_cmd": first("set_throttle", default=0.0),
        "throttle_used_ratio": first("set_throttle", default=0.0),
        "flaps_ratio": first("actual_flap_ratio", "set_flaps", default=0.0),
        "speedbrake_ratio": first("actual_speedbrake_ratio", "set_speedbrake", default=0.0),
        "park_brake_ratio": first("parkbrake", "set_park_brake", default=0.0),
        "left_brake_ratio": first("left_brake_ratio", default=0.0),
        "right_brake_ratio": first("right_brake_ratio", default=0.0),
        # FlightSnapshot currently exposes a generic wind direction field;
        # keep the canonical channel's magnetic reference explicit elsewhere.
        "wind_direction_deg": first("wind_direction_deg", "wind_direction_deg_mag"),
    }
    excluded = set(kwargs)
    for item in fields(FlightSnapshot):
        if item.name in excluded or item.name not in states:
            continue
        kwargs[item.name] = float(states[item.name])
    return FlightSnapshot(**kwargs)
