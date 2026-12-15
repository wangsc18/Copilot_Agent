"""Offline, causal state/control observations. No connection to the live agent."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import copy
from dataclasses import dataclass
import math

import numpy as np

from agent_core.temporal_state_summary import polyline_indices


OBSERVATION_VERSION = "state-control-observation-v1"
ALIASES = {"set_pitch_cmd": "pitch_input", "set_roll_cmd": "roll_input",
           "set_rudder_cmd": "rudder_input", "set_throttle": "throttle_1",
           "set_speedbrake": "speedbrake_handle", "set_flaps": "flap_handle",
           "set_gear": "gear_handle", "parkbrake": "parking_brake"}
PHASES = {0: "idle", 1: "begin", 2: "held", 3: "end", 4: "once"}
TOLERANCES = {"pitch_input": .05, "roll_input": .05, "rudder_input": .05,
              "throttle_1": .03, "throttle_2": .03, "mixture_1": .03,
              "prop_1": .03, "reverse_1": .03, "pitch_trim": .02,
              "roll_trim": .02, "yaw_trim": .02, "flap_handle": .02,
              "speedbrake_handle": .05, "gear_handle": .1, "parking_brake": .1,
              "left_toe_brake": .05, "right_toe_brake": .05}
LABELS = {"pitch_input": "俯仰操纵输入", "roll_input": "横滚操纵输入",
          "rudder_input": "方向舵输入", "throttle_1": "一号油门指令",
          "throttle_2": "二号油门指令", "mixture_1": "混合比设定",
          "prop_1": "螺旋桨设定", "reverse_1": "正反推合并油门",
          "pitch_trim": "俯仰配平位置", "roll_trim": "横滚配平位置",
          "yaw_trim": "方向配平位置", "flap_handle": "襟翼手柄",
          "speedbrake_handle": "减速板手柄", "gear_handle": "起落架手柄",
          "parking_brake": "驻车刹车", "left_toe_brake": "左刹车",
          "right_toe_brake": "右刹车", "ap_disconnect_cmd": "自动驾驶断开命令",
          "pitch_trim_up_cmd": "向上配平命令", "pitch_trim_down_cmd": "向下配平命令"}


@dataclass(frozen=True)
class ObservationConfig:
    history_s: float = 30.0
    edge_tolerance_s: float = .5
    maximum_control_gap_s: float = .5
    maximum_segments: int = 6
    maximum_phase_runs: int = 8
    order_tolerance_s: float = 1.0


def rounded(value):
    return round(float(value), 4) if value is not None and math.isfinite(value) else None


def departure(times, values, tolerance):
    if len(values) < 2 or not np.isfinite(values).all():
        return None
    positions = np.flatnonzero(np.abs(values - values[0]) > tolerance)
    return rounded(times[positions[0]]) if len(positions) else None


class ControlHistory:
    """Decode each profile once; never interpolate inputs, button phases or gaps."""

    def __init__(self, rows, channels, config=ObservationConfig()):
        self.config = config
        self.times = [row["elapsed_us"] / 1e6 for row in rows]
        if any(not math.isfinite(t) for t in self.times) or any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("Controls require increasing acquisition times")
        width = len(channels)
        if any(len(r["u"]) != width or len(r.get("valid", [True] * width)) != width for r in rows):
            raise ValueError("Control vector/mask width differs from profile")
        matrix = np.asarray([r["u"] for r in rows], dtype=float).reshape(len(rows), width)
        masks = np.asarray([r.get("valid", [True] * width) for r in rows], dtype=bool).reshape(matrix.shape)
        self.values, self.fields = {}, {}
        for channel in channels:
            name = ALIASES.get(channel["name"], channel["name"])
            if name in self.values:
                raise ValueError(f"Ambiguous canonical control: {name}")
            index, kind = channel["index"], channel["kind"]
            if kind not in {"continuous", "latched", "command_phase"}:
                continue
            limits = channel.get("normalization", {})
            raw = channel.get("raw", {})
            lo = limits.get("output_min", raw.get("min", -math.inf))
            hi = limits.get("output_max", raw.get("max", math.inf))
            values = matrix[:, index].copy()
            invalid = ~masks[:, index] | ~np.isfinite(values) | (values < lo - 1e-6) | (values > hi + 1e-6)
            if kind == "command_phase":
                codes = channel.get("command_phase_codes", {v: k for k, v in PHASES.items()})
                if codes != {v: k for k, v in PHASES.items()}:
                    raise ValueError(f"Unrecognized command phase codes: {name}")
                invalid |= ~np.isin(values, list(PHASES))
            values[invalid] = np.nan
            self.values[name] = np.round(values, 4)
            source = channel.get("selected_source", "unavailable")
            self.fields[name] = {
                "kind": kind, "unit": "command_phase" if kind == "command_phase" else "ratio",
                "tolerance": TOLERANCES.get(name, .03),
                "value_role": ("recorded_command_phase" if kind == "command_phase" else
                               "input_axis" if source.startswith("sim/joystick/") else "setting_or_handle"),
                "source": source, "source_name": channel["name"],
            }

    def window(self, as_of_s):
        start = bisect_left(self.times, as_of_s - self.config.history_s)
        end = bisect_right(self.times, as_of_s)
        times = np.round(np.asarray(self.times[start:end]) - as_of_s, 4)
        complete = bool(len(times) >= 2 and times[0] <= -self.config.history_s + self.config.edge_tolerance_s
                        and times[-1] >= -self.config.edge_tolerance_s
                        and np.max(np.diff(times)) <= self.config.maximum_control_gap_s)
        return {"times": times, "values": {k: v[start:end] for k, v in self.values.items()},
                "coverage_complete": complete, "end_s": as_of_s,
                "source_start_s": self.times[start] if end > start else None,
                "source_end_s": self.times[end - 1] if end > start else None}

    def summarize(self, window):
        times, signals = window["times"], {}
        for name, values in window["values"].items():
            field = self.fields[name]
            valid = bool(len(values) and np.isfinite(values).all())
            complete = valid and window["coverage_complete"]
            fresh = bool(len(times) and times[-1] >= -self.config.edge_tolerance_s)
            signal = {"quality": "valid" if complete else "partial" if np.isfinite(values).any() else "unavailable",
                      "current": rounded(values[-1]) if fresh and len(values) else None}
            if field["kind"] == "command_phase":
                active = np.flatnonzero(np.isfinite(values) & (values != 0))
                signal.update(observed_activity=bool(len(active)) if complete else None,
                              last_nonidle_at_s=rounded(times[active[-1]]) if complete and len(active) else None,
                              last_phase=PHASES.get(signal.pop("current")))
                if complete:
                    breaks = [0] + (np.flatnonzero(values[1:] != values[:-1]) + 1).tolist() + [len(values)]
                    runs = [[rounded(times[a]), rounded(times[b - 1]), PHASES[int(values[a])]]
                            for a, b in zip(breaks, breaks[1:])]
                    signal["phase_history_complete"] = len(runs) <= self.config.maximum_phase_runs
                    signal["phase_runs"] = runs if signal["phase_history_complete"] else []
            elif complete:
                tolerance = field["tolerance"]
                signal.update(start=rounded(values[0]), delta=rounded(values[-1] - values[0]),
                              min=rounded(values.min()), max=rounded(values.max()),
                              first_change_at_s=departure(times, values, tolerance))
                if field["kind"] == "latched":
                    transitions, previous = [], values[0]
                    for time, value in zip(times[1:], values[1:]):
                        if abs(value - previous) > tolerance:
                            transitions.append([rounded(time), rounded(previous), rounded(value)])
                            previous = value
                    signal["trajectory_complete"] = len(transitions) <= self.config.maximum_segments
                    signal["transitions"] = transitions if signal["trajectory_complete"] else []
                else:
                    keep = polyline_indices(times, values, tolerance)
                    signal["trajectory_complete"] = len(keep) - 1 <= self.config.maximum_segments
                    signal["segments"] = ([[rounded(times[a]), rounded(times[b]), rounded(values[a]), rounded(values[b])]
                                           for a, b in zip(keep, keep[1:])] if signal["trajectory_complete"] else [])
            signals[name] = signal
        return {"end_timestamp_s": window["end_s"], "requested_window_s": self.config.history_s,
                "coverage_complete": window["coverage_complete"], "n_samples": len(times),
                "first_sample_at_s": rounded(times[0]) if len(times) else None,
                "last_sample_at_s": rounded(times[-1]) if len(times) else None,
                "max_gap_s": rounded(np.max(np.diff(times))) if len(times) > 1 else None,
                "segment_columns": ["start_s", "end_s", "start_value", "end_value"],
                "transition_columns": ["sample_at_s", "previous_value", "new_value"],
                "phase_run_columns": ["first_sample_s", "last_sample_s", "phase"],
                "fields": {k: {key: value for key, value in v.items() if key not in {"source", "source_name"}}
                           for k, v in self.fields.items()}, "signals": signals}


def state_series(rows, field):
    column = {"ground_speed_kts": "ground_speed_mps", "throttle_cmd": "control_throttle_1"}.get(field, field)
    values = np.asarray([float(r[column]) if r.get(column) not in (None, "") else np.nan for r in rows])
    if field == "ground_speed_kts":
        values *= 3600 / 1852
    elif field == "airspeed_kts":
        values[values < 0] = np.nan
    elif field == "heading_magnetic_deg" and np.isfinite(values).all():
        values = np.degrees(np.unwrap(np.radians(values)))
    return np.round(values, 3)


def build_observation(state_context, state_rows, controls, window):
    """State summary stays unchanged; new evidence shares its exact cutoff time."""
    end = state_context["temporal_evidence"]["end_timestamp_s"]
    if abs(end - window["end_s"]) > 1e-6:
        raise ValueError("State and controls must share the observation cutoff")
    if not state_rows or any(not end - controls.config.history_s <= float(r["t_s"]) <= end for r in state_rows):
        raise ValueError("State history outside the causal window")
    result = copy.deepcopy(state_context)
    result["observation_version"] = OBSERVATION_VERSION
    result["control_evidence"] = controls.summarize(window)
    times = np.round(np.asarray([float(r["t_s"]) - end for r in state_rows]), 4)
    continuous = bool(len(times) >= 2 and np.all(np.diff(times) > 0) and np.max(np.diff(times)) <= 1
                      and times[0] <= -controls.config.history_s + controls.config.edge_tolerance_s
                      and times[-1] >= -controls.config.edge_tolerance_s)
    markers = {}
    for field, definition in result["temporal_evidence"]["fields"].items():
        values = state_series(state_rows, field)
        complete = continuous and np.isfinite(values).all()
        markers[field] = {"available": bool(complete),
                          "first_change_at_s": departure(times, values, definition["tolerance"]) if complete else None}
    result["state_change_markers"] = {"requested_window_s": controls.config.history_s, "signals": markers}
    result["interpretation"] = {
        "first_change": "First recorded departure from window-start value beyond channel tolerance; not an intention or physical onset.",
        "ordering": "Acquisition-clock ordering only, not a measured causal response delay.",
        "actor": "unknown; inputs or settings do not identify the pilot versus automation",
        "configuration_feedback": "Handle positions do not confirm actual surface positions.",
        "autopilot_feedback": "not included; do not infer engagement or target adoption from inputs",
    }
    return result
