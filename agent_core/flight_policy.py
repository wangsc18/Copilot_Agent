from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from typing import Any

from .aircraft_profile import (
    DEFAULT_REACTIVE_POLICY_TUNING,
    FeedbackGainLimits,
    NumericRange,
    ReactivePolicyTuning,
)
from .control_sequence import (
    CHANNEL_LIMITS,
    CONTROL_CHANNELS,
    ControlVector,
    dequantize_controls,
    quantize_controls,
)

SCHEMA_VERSION = 1
COMPACT_WIRE_SCHEMA_VERSION = 2
POLICY_TICK_HZ = 10
MAX_POLICY_STAGES = DEFAULT_REACTIVE_POLICY_TUNING.max_policy_stages
MAX_STAGE_TICKS = DEFAULT_REACTIVE_POLICY_TUNING.max_stage_ticks
MAX_CONDITIONS_PER_STAGE = DEFAULT_REACTIVE_POLICY_TUNING.max_conditions_per_stage

# Compatibility aliases for existing imports. Production validation resolves values
# from the ReactivePolicyTuning passed to parser, schema, and runtime.
DEFAULT_FEEDBACK_DEADBAND_BY_STATE = DEFAULT_REACTIVE_POLICY_TUNING.default_deadbands_by_state

STATE_FIELDS = frozenset(
    {
        "altitude_ft",
        "altitude_msl_m",
        "airspeed_kts",
        "ground_speed_kts",
        "vertical_speed_fpm",
        "pitch_deg",
        "roll_deg",
        "heading_true_deg",
        "gear_ratio",
        "throttle_cmd",
        "throttle_used_ratio",
        "flaps_ratio",
        "speedbrake_ratio",
        "park_brake_ratio",
        "left_brake_ratio",
        "right_brake_ratio",
        "radio_altitude_ft",
        "on_ground_any",
    }
)
CONDITION_OPERATORS = frozenset({"gte", "lte", "gt", "lt", "within"})
CONTINUOUS_CHANNELS = frozenset(CONTROL_CHANNELS[:6])
DISCRETE_CHANNELS = frozenset(CONTROL_CHANNELS[6:])
PRIMARY_AXIS_CHANNELS = frozenset(CONTROL_CHANNELS[:3])
PRIMARY_AXIS_OUTPUT_LIMITS = {
    channel: (limits.minimum, limits.maximum)
    for channel, limits in DEFAULT_REACTIVE_POLICY_TUNING.axis_output_limits.items()
}
PRIMARY_AXIS_SLEW_LIMITS_PER_S = dict(
    DEFAULT_REACTIVE_POLICY_TUNING.axis_slew_limits_per_s
)
_default_pitch_airspeed = DEFAULT_REACTIVE_POLICY_TUNING.gain_limits(
    "set_pitch_cmd", "airspeed_kts"
)
_default_pitch_attitude = DEFAULT_REACTIVE_POLICY_TUNING.gain_limits(
    "set_pitch_cmd", "pitch_deg"
)
assert _default_pitch_airspeed is not None and _default_pitch_attitude is not None
PITCH_AIRSPEED_KP_MIN = _default_pitch_airspeed.kp.minimum
PITCH_ATTITUDE_KP_MAX = _default_pitch_attitude.kp.maximum
PRIMARY_AXIS_KP_LIMITS = {
    channel: (limits.kp.minimum, limits.kp.maximum)
    for channel, limits in DEFAULT_REACTIVE_POLICY_TUNING.axis_gain_limits.items()
}


def _finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be a finite number")
    return number


def _require_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer")
    return value


def _channel_bounds(channel: str) -> tuple[float, float]:
    index = CONTROL_CHANNELS.index(channel)
    lo, hi = CHANNEL_LIMITS[index]
    return (float(lo) / 100.0, float(hi) / 100.0) if index < 6 else (float(lo), float(hi))


def _resolve_tuning(tuning: ReactivePolicyTuning | None) -> ReactivePolicyTuning:
    return DEFAULT_REACTIVE_POLICY_TUNING if tuning is None else tuning


def _range_schema(limits: NumericRange) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "number"}
    limits.apply_to_schema(schema)
    return schema


def _gain_error(field_name: str, gain_name: str, limits: NumericRange) -> str:
    return (
        f"{field_name}.{gain_name} outside tuning range "
        f"[{limits.minimum},{limits.maximum}]"
    )


@dataclass(frozen=True)
class ConstantLaw:
    value: float | int
    kind: str = field(default="constant", init=False)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "value": self.value}


@dataclass(frozen=True)
class FeedbackLaw:
    state: str
    target: float
    kp: float
    ki: float
    kd: float
    bias: float
    output_min: float
    output_max: float
    integral_limit: float
    error_mode: str
    deadband: float
    slew_rate: float | None
    kind: str = field(default="feedback", init=False)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": self.kind,
            "state": self.state,
            "target": self.target,
            "kp": self.kp,
            "ki": self.ki,
            "kd": self.kd,
            "bias": self.bias,
            "min": self.output_min,
            "max": self.output_max,
            "integral_limit": self.integral_limit,
            "error_mode": self.error_mode,
            "deadband": self.deadband,
        }
        if self.slew_rate is not None:
            payload["slew_rate"] = self.slew_rate
        return payload


ControlLaw = ConstantLaw | FeedbackLaw


@dataclass(frozen=True)
class ExitCondition:
    state: str
    op: str
    value: float
    tolerance: float | None
    stable_ticks: int

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "state": self.state,
            "op": self.op,
            "value": self.value,
            "stable_ticks": self.stable_ticks,
        }
        if self.tolerance is not None:
            payload["tolerance"] = self.tolerance
        return payload


@dataclass(frozen=True)
class PolicyStage:
    name: str
    controls: dict[str, ControlLaw]
    duration_ticks: int | None
    conditions: tuple[ExitCondition, ...]
    condition_mode: str
    timeout_ticks: int | None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "controls": {name: self.controls[name].to_dict() for name in CONTROL_CHANNELS},
        }
        if self.duration_ticks is not None:
            payload["duration_ticks"] = self.duration_ticks
        else:
            payload["until"] = {
                "mode": self.condition_mode,
                "conditions": [item.to_dict() for item in self.conditions],
            }
            payload["timeout_ticks"] = self.timeout_ticks
        return payload


@dataclass(frozen=True)
class FlightPolicyPlan:
    name: str
    stages: tuple[PolicyStage, ...]
    on_complete: ControlVector
    on_timeout: ControlVector
    tick_hz: int = POLICY_TICK_HZ
    schema_version: int = SCHEMA_VERSION
    tuning_id: str = DEFAULT_REACTIVE_POLICY_TUNING.tuning_id
    plan_id: str = field(default_factory=lambda: "policy-" + uuid.uuid4().hex[:12])

    def to_dict(self, *, include_runtime_id: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "tick_hz": self.tick_hz,
            "name": self.name,
            "stages": [stage.to_dict() for stage in self.stages],
            "on_complete": dequantize_controls(self.on_complete),
            "on_timeout": dequantize_controls(self.on_timeout),
        }
        if include_runtime_id:
            payload["plan_id"] = self.plan_id
        return payload


def _parse_constant(
    channel: str,
    raw: dict[str, Any],
    field_name: str,
    tuning: ReactivePolicyTuning,
) -> ConstantLaw:
    if set(raw) != {"kind", "value"}:
        raise ValueError(f"{field_name} constant fields are invalid")
    value = _finite_number(raw.get("value"), f"{field_name}.value")
    lo, hi = _channel_bounds(channel)
    if not lo <= value <= hi:
        raise ValueError(f"{field_name}.value outside [{lo},{hi}]")
    axis_limits = tuning.axis_output_limits.get(channel)
    if axis_limits is not None and not axis_limits.contains(value):
        raise ValueError(
            f"{field_name}.value outside reactive-policy tuning "
            f"{tuning.tuning_id} axis envelope "
            f"[{axis_limits.minimum},{axis_limits.maximum}]"
        )
    if channel in DISCRETE_CHANNELS:
        if value not in {0.0, 1.0}:
            raise ValueError(f"{field_name}.value must be 0 or 1")
        return ConstantLaw(int(value))
    return ConstantLaw(value)


def _parse_feedback(
    channel: str,
    raw: dict[str, Any],
    field_name: str,
    tuning: ReactivePolicyTuning,
    *,
    default_bias: float = 0.0,
) -> FeedbackLaw:
    if channel not in CONTINUOUS_CHANNELS:
        raise ValueError(f"{field_name} cannot use feedback on a discrete channel")
    allowed = {
        "kind", "state", "target", "kp", "ki", "kd", "bias", "min", "max",
        "integral_limit", "error_mode", "deadband", "slew_rate",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{field_name} has unknown fields: " + ", ".join(unknown))
    state = raw.get("state")
    if not isinstance(state, str) or state not in STATE_FIELDS:
        raise ValueError(f"{field_name}.state is not supported")
    if (
        not tuning.allow_unlisted_feedback_pairs
        and state not in tuning.feedback_pair_gain_limits.get(channel, {})
    ):
        raise ValueError(
            f"{field_name} feedback pair {channel} <- {state} is not allowed by "
            f"tuning {tuning.tuning_id}"
        )
    target = _finite_number(raw.get("target"), f"{field_name}.target")
    target_limits = tuning.target_limits_by_state.get(state)
    if target_limits is not None and not target_limits.contains(target):
        raise ValueError(
            f"{field_name}.target outside tuning {tuning.tuning_id} range "
            f"[{target_limits.minimum},{target_limits.maximum}]"
        )
    kp = _finite_number(raw.get("kp"), f"{field_name}.kp")
    ki = _finite_number(raw.get("ki", 0.0), f"{field_name}.ki")
    kd = _finite_number(raw.get("kd", 0.0), f"{field_name}.kd")
    bias = _finite_number(raw.get("bias", default_bias), f"{field_name}.bias")
    output_min = _finite_number(raw.get("min"), f"{field_name}.min")
    output_max = _finite_number(raw.get("max"), f"{field_name}.max")
    channel_min, channel_max = _channel_bounds(channel)
    if output_min > output_max:
        raise ValueError(f"{field_name}.min must not exceed max")
    if output_min < channel_min or output_max > channel_max:
        raise ValueError(f"{field_name} output limits exceed channel range [{channel_min},{channel_max}]")
    if max(abs(kp), abs(ki), abs(kd)) > 10.0:
        raise ValueError(f"{field_name} gain magnitude must not exceed 10")
    integral_limit = _finite_number(raw.get("integral_limit", 1000.0), f"{field_name}.integral_limit")
    if not 0.0 <= integral_limit <= 1_000_000.0:
        raise ValueError(f"{field_name}.integral_limit outside supported range")
    error_mode = raw.get("error_mode", "linear")
    if error_mode not in {"linear", "circular_deg"}:
        raise ValueError(f"{field_name}.error_mode must be linear or circular_deg")
    if error_mode == "circular_deg" and state != "heading_true_deg":
        raise ValueError(f"{field_name}.error_mode circular_deg requires heading_true_deg")
    deadband = _finite_number(
        raw.get("deadband", tuning.default_deadbands_by_state[state]),
        f"{field_name}.deadband",
    )
    if not 0.0 <= deadband <= 10_000.0:
        raise ValueError(f"{field_name}.deadband outside [0,10000]")
    slew_raw = raw.get("slew_rate")
    slew_rate = None if slew_raw is None else _finite_number(slew_raw, f"{field_name}.slew_rate")
    if slew_rate is not None and not 0.0 < slew_rate <= 10.0:
        raise ValueError(f"{field_name}.slew_rate outside (0,10]")
    axis_limits = tuning.axis_output_limits.get(channel)
    if axis_limits is not None:
        if not axis_limits.contains(output_min) or not axis_limits.contains(output_max):
            raise ValueError(
                f"{field_name} output limits exceed reactive-policy tuning "
                f"{tuning.tuning_id} axis envelope "
                f"[{axis_limits.minimum},{axis_limits.maximum}]"
            )
        if not axis_limits.contains(bias):
            raise ValueError(
                f"{field_name}.bias outside reactive-policy tuning "
                f"{tuning.tuning_id} axis envelope "
                f"[{axis_limits.minimum},{axis_limits.maximum}]"
            )
        maximum_slew = tuning.axis_slew_limits_per_s.get(channel)
        if slew_rate is not None and slew_rate > maximum_slew:
            raise ValueError(
                f"{field_name}.slew_rate must not exceed {maximum_slew} for tuning "
                f"{tuning.tuning_id}"
            )
    gain_limits = tuning.gain_limits(channel, state)
    if gain_limits is not None:
        for gain_name, value, limits in (
            ("kp", kp, gain_limits.kp),
            ("ki", ki, gain_limits.ki),
            ("kd", kd, gain_limits.kd),
        ):
            if not limits.contains(value):
                raise ValueError(
                    _gain_error(field_name, gain_name, limits)
                    + f" for tuning {tuning.tuning_id}"
                )
    return FeedbackLaw(
        state=state,
        target=target,
        kp=kp,
        ki=ki,
        kd=kd,
        bias=bias,
        output_min=output_min,
        output_max=output_max,
        integral_limit=integral_limit,
        error_mode=error_mode,
        deadband=deadband,
        slew_rate=slew_rate,
    )


def _parse_controls(
    raw: Any,
    field_name: str,
    tuning: ReactivePolicyTuning,
    *,
    baseline: dict[str, ConstantLaw] | None = None,
) -> dict[str, ControlLaw]:
    if not isinstance(raw, dict):
        raise TypeError(f"{field_name} must be an object")

    if baseline is not None:
        unknown = sorted(set(raw) - set(CONTROL_CHANNELS))
        if unknown:
            raise ValueError(f"{field_name} has unknown channels: " + ", ".join(unknown))
        controls: dict[str, ControlLaw] = dict(baseline)
        for channel, law in raw.items():
            if isinstance(law, (int, float)) and not isinstance(law, bool):
                controls[channel] = _parse_constant(
                    channel,
                    {"kind": "constant", "value": law},
                    f"{field_name}.{channel}",
                    tuning,
                )
                continue
            if not isinstance(law, dict):
                raise TypeError(f"{field_name}.{channel} must be a number or law object")
            kind = law.get("kind")
            if kind == "constant":
                controls[channel] = _parse_constant(
                    channel,
                    law,
                    f"{field_name}.{channel}",
                    tuning,
                )
            elif kind == "feedback":
                controls[channel] = _parse_feedback(
                    channel,
                    law,
                    f"{field_name}.{channel}",
                    tuning,
                    default_bias=float(baseline[channel].value),
                )
            else:
                raise ValueError(f"{field_name}.{channel} has unsupported law kind: {kind}")
        return controls

    missing = [name for name in CONTROL_CHANNELS if name not in raw]
    unknown = sorted(set(raw) - set(CONTROL_CHANNELS))
    if missing:
        raise ValueError(f"{field_name} missing channels: " + ", ".join(missing))
    if unknown:
        raise ValueError(f"{field_name} has unknown channels: " + ", ".join(unknown))
    controls: dict[str, ControlLaw] = {}
    for channel in CONTROL_CHANNELS:
        law = raw[channel]
        if not isinstance(law, dict):
            raise TypeError(f"{field_name}.{channel} must be an object")
        kind = law.get("kind")
        if kind == "constant":
            controls[channel] = _parse_constant(
                channel,
                law,
                f"{field_name}.{channel}",
                tuning,
            )
        elif kind == "feedback":
            controls[channel] = _parse_feedback(
                channel,
                law,
                f"{field_name}.{channel}",
                tuning,
            )
        else:
            raise ValueError(f"{field_name}.{channel} has unsupported law kind: {kind}")
    return controls


def _parse_baseline_controls(
    raw: Any,
    field_name: str,
    tuning: ReactivePolicyTuning,
) -> dict[str, ConstantLaw]:
    if not isinstance(raw, list) or len(raw) != len(CONTROL_CHANNELS):
        raise ValueError(
            f"{field_name} must contain exactly {len(CONTROL_CHANNELS)} values"
        )
    return {
        channel: _parse_constant(
            channel,
            {"kind": "constant", "value": raw[index]},
            f"{field_name}[{index}]",
            tuning,
        )
        for index, channel in enumerate(CONTROL_CHANNELS)
    }


def _parse_condition(
    raw: Any,
    field_name: str,
    tuning: ReactivePolicyTuning,
) -> ExitCondition:
    if not isinstance(raw, dict):
        raise TypeError(f"{field_name} must be an object")
    allowed = {"state", "op", "value", "tolerance", "stable_ticks"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{field_name} has unknown fields: " + ", ".join(unknown))
    state = raw.get("state")
    if not isinstance(state, str) or state not in STATE_FIELDS:
        raise ValueError(f"{field_name}.state is not supported")
    op = raw.get("op")
    if op not in CONDITION_OPERATORS:
        raise ValueError(f"{field_name}.op is not supported")
    value = _finite_number(raw.get("value"), f"{field_name}.value")
    target_limits = tuning.target_limits_by_state.get(state)
    if target_limits is not None and not target_limits.contains(value):
        raise ValueError(
            f"{field_name}.value outside tuning {tuning.tuning_id} range "
            f"[{target_limits.minimum},{target_limits.maximum}]"
        )
    stable_ticks = _require_int(raw.get("stable_ticks", 1), f"{field_name}.stable_ticks")
    if not 1 <= stable_ticks <= 100:
        raise ValueError(f"{field_name}.stable_ticks outside [1,100]")
    tolerance_raw = raw.get("tolerance")
    tolerance = None if tolerance_raw is None else _finite_number(tolerance_raw, f"{field_name}.tolerance")
    if op == "within":
        if tolerance is None or tolerance <= 0.0:
            raise ValueError(f"{field_name}.tolerance must be positive for within")
    elif tolerance is not None:
        raise ValueError(f"{field_name}.tolerance is only valid for within")
    return ExitCondition(state, op, value, tolerance, stable_ticks)


def _parse_stage(
    raw: Any,
    index: int,
    tuning: ReactivePolicyTuning,
    *,
    baseline: dict[str, ConstantLaw] | None = None,
) -> PolicyStage:
    field_name = f"stages[{index}]"
    if not isinstance(raw, dict):
        raise TypeError(f"{field_name} must be an object")
    allowed = {"name", "controls", "duration_ticks", "until", "timeout_ticks"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{field_name} has unknown fields: " + ", ".join(unknown))
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip() or len(name) > 64:
        raise ValueError(f"{field_name}.name must be a non-empty string up to 64 characters")
    controls = _parse_controls(
        raw.get("controls"),
        f"{field_name}.controls",
        tuning,
        baseline=baseline,
    )
    has_duration = "duration_ticks" in raw
    has_until = "until" in raw
    if has_duration == has_until:
        raise ValueError(f"{field_name} must define exactly one of duration_ticks or until")
    if has_duration:
        if "timeout_ticks" in raw:
            raise ValueError(f"{field_name}.timeout_ticks is only valid with until")
        duration = _require_int(raw.get("duration_ticks"), f"{field_name}.duration_ticks")
        if not 1 <= duration <= tuning.max_stage_ticks:
            raise ValueError(
                f"{field_name}.duration_ticks outside [1,{tuning.max_stage_ticks}] "
                f"for tuning {tuning.tuning_id}"
            )
        return PolicyStage(name.strip(), controls, duration, (), "all", None)

    if tuning.require_feedback_or_neutral_primary_until:
        for channel in PRIMARY_AXIS_CHANNELS:
            law = controls[channel]
            if isinstance(law, ConstantLaw) and abs(float(law.value)) > 1e-9:
                raise ValueError(
                    f"{field_name}.controls.{channel} must use feedback or neutral input "
                    f"in an until stage for tuning {tuning.tuning_id}"
                )

    until = raw.get("until")
    if not isinstance(until, dict) or set(until) != {"mode", "conditions"}:
        raise ValueError(f"{field_name}.until fields are invalid")
    mode = until.get("mode")
    if mode not in {"all", "any"}:
        raise ValueError(f"{field_name}.until.mode must be all or any")
    raw_conditions = until.get("conditions")
    if (
        not isinstance(raw_conditions, list)
        or not 1 <= len(raw_conditions) <= tuning.max_conditions_per_stage
    ):
        raise ValueError(
            f"{field_name}.until.conditions must contain "
            f"1-{tuning.max_conditions_per_stage} items"
        )
    conditions = tuple(
        _parse_condition(
            item,
            f"{field_name}.until.conditions[{condition_index}]",
            tuning,
        )
        for condition_index, item in enumerate(raw_conditions)
    )
    timeout = _require_int(raw.get("timeout_ticks"), f"{field_name}.timeout_ticks")
    if not 1 <= timeout <= tuning.max_stage_ticks:
        raise ValueError(
            f"{field_name}.timeout_ticks outside [1,{tuning.max_stage_ticks}] "
            f"for tuning {tuning.tuning_id}"
        )
    return PolicyStage(name.strip(), controls, None, conditions, mode, timeout)


def _parse_terminal_controls(
    raw: Any,
    field_name: str,
    tuning: ReactivePolicyTuning,
) -> ControlVector:
    if isinstance(raw, list):
        if len(raw) != len(CONTROL_CHANNELS):
            raise ValueError(
                f"{field_name} must contain exactly {len(CONTROL_CHANNELS)} values"
            )
        values = dict(zip(CONTROL_CHANNELS, raw, strict=True))
    elif isinstance(raw, dict):
        values = raw
    else:
        raise TypeError(f"{field_name} must be an eight-value vector or control object")
    missing = [channel for channel in CONTROL_CHANNELS if channel not in values]
    unknown = sorted(set(values) - set(CONTROL_CHANNELS))
    if missing:
        raise ValueError("missing control channels: " + ", ".join(missing))
    if unknown:
        raise ValueError(f"{field_name} has unknown channels: " + ", ".join(unknown))
    normalized = {
        channel: _parse_constant(
            channel,
            {"kind": "constant", "value": values[channel]},
            f"{field_name}.{channel}",
            tuning,
        ).value
        for channel in CONTROL_CHANNELS
    }
    return quantize_controls(normalized)


def parse_flight_policy(
    arguments: dict[str, Any],
    tuning: ReactivePolicyTuning | None = None,
) -> FlightPolicyPlan:
    tuning = _resolve_tuning(tuning)
    if not isinstance(arguments, dict):
        raise TypeError("flight policy must be an object")
    allowed = {
        "schema_version",
        "tick_hz",
        "name",
        "baseline",
        "stages",
        "on_complete",
        "on_timeout",
    }
    unknown = sorted(set(arguments) - allowed)
    if unknown:
        raise ValueError("unknown flight policy fields: " + ", ".join(unknown))
    wire_schema_version = _require_int(arguments.get("schema_version"), "schema_version")
    if wire_schema_version not in {SCHEMA_VERSION, COMPACT_WIRE_SCHEMA_VERSION}:
        raise ValueError("unsupported schema_version")
    if wire_schema_version == SCHEMA_VERSION and "baseline" in arguments:
        raise ValueError("baseline is only valid for schema_version 2")
    if wire_schema_version == COMPACT_WIRE_SCHEMA_VERSION and "baseline" not in arguments:
        raise ValueError("schema_version 2 requires baseline")
    if _require_int(arguments.get("tick_hz"), "tick_hz") != POLICY_TICK_HZ:
        raise ValueError(f"tick_hz must be {POLICY_TICK_HZ}")
    name = arguments.get("name")
    if not isinstance(name, str) or not name.strip() or len(name) > 80:
        raise ValueError("name must be a non-empty string up to 80 characters")
    raw_stages = arguments.get("stages")
    if (
        not isinstance(raw_stages, list)
        or not 1 <= len(raw_stages) <= tuning.max_policy_stages
    ):
        raise ValueError(
            f"stages must contain 1-{tuning.max_policy_stages} items for tuning "
            f"{tuning.tuning_id}"
        )
    baseline = (
        _parse_baseline_controls(arguments.get("baseline"), "baseline", tuning)
        if wire_schema_version == COMPACT_WIRE_SCHEMA_VERSION
        else None
    )
    stages = tuple(
        _parse_stage(raw, index, tuning, baseline=baseline)
        for index, raw in enumerate(raw_stages)
    )
    on_complete = arguments.get("on_complete")
    on_timeout = arguments.get("on_timeout", on_complete)
    return FlightPolicyPlan(
        name=name.strip(),
        stages=stages,
        on_complete=_parse_terminal_controls(on_complete, "on_complete", tuning),
        on_timeout=_parse_terminal_controls(on_timeout, "on_timeout", tuning),
        tuning_id=tuning.tuning_id,
    )


def _control_value_schema(
    tuning: ReactivePolicyTuning | None = None,
) -> dict[str, Any]:
    tuning = _resolve_tuning(tuning)
    properties: dict[str, Any] = {
        "set_pitch_cmd": {"type": "number", "minimum": -1.0, "maximum": 1.0},
        "set_roll_cmd": {"type": "number", "minimum": -1.0, "maximum": 1.0},
        "set_rudder_cmd": {"type": "number", "minimum": -1.0, "maximum": 1.0},
        "set_throttle": {"type": "number", "minimum": -1.0, "maximum": 1.0},
        "set_speedbrake": {"type": "number", "minimum": -0.5, "maximum": 1.5},
        "set_flaps": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "set_gear": {"type": "integer", "enum": [0, 1]},
        "parkbrake": {"type": "integer", "enum": [0, 1]},
    }
    for channel, limits in tuning.axis_output_limits.items():
        properties[channel] = _range_schema(limits)
    return {
        "type": "object",
        "properties": properties,
        "required": list(CONTROL_CHANNELS),
        "additionalProperties": False,
    }


def _gain_schema(limits: NumericRange | None) -> dict[str, Any]:
    if limits is None:
        return {"type": "number", "minimum": -10.0, "maximum": 10.0}
    return _range_schema(limits)


def _feedback_state_branches(
    channel: str,
    tuning: ReactivePolicyTuning,
) -> list[dict[str, Any]]:
    configured_states = tuning.feedback_pair_gain_limits.get(channel, {})
    states = (
        sorted(STATE_FIELDS)
        if tuning.allow_unlisted_feedback_pairs
        else sorted(configured_states)
    )
    grouped: dict[
        tuple[FeedbackGainLimits | None, NumericRange | None, tuple[str, ...]],
        list[str],
    ] = {}
    for state in states:
        gain_limits = tuning.gain_limits(channel, state)
        target_limits = tuning.target_limits_by_state.get(state)
        error_modes = (
            ("linear", "circular_deg")
            if state == "heading_true_deg"
            else ("linear",)
        )
        grouped.setdefault((gain_limits, target_limits, error_modes), []).append(state)

    branches: list[dict[str, Any]] = []
    for (gain_limits, target_limits, error_modes), grouped_states in grouped.items():
        branches.append(
            {
                "properties": {
                    "state": {"type": "string", "enum": grouped_states},
                    "target": (
                        {"type": "number"}
                        if target_limits is None
                        else _range_schema(target_limits)
                    ),
                    "kp": _gain_schema(None if gain_limits is None else gain_limits.kp),
                    "ki": _gain_schema(None if gain_limits is None else gain_limits.ki),
                    "kd": _gain_schema(None if gain_limits is None else gain_limits.kd),
                    "error_mode": {
                        "type": "string",
                        "enum": list(error_modes),
                    },
                }
            }
        )
    return branches


def _law_schema(
    channel: str,
    tuning: ReactivePolicyTuning | None = None,
) -> dict[str, Any]:
    tuning = _resolve_tuning(tuning)
    lo, hi = _channel_bounds(channel)
    axis_limits = tuning.axis_output_limits.get(channel)
    value_lo = lo if axis_limits is None else axis_limits.minimum
    value_hi = hi if axis_limits is None else axis_limits.maximum
    constant = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["constant"]},
            "value": (
                {"type": "integer", "enum": [0, 1]}
                if channel in DISCRETE_CHANNELS
                else {"type": "number", "minimum": value_lo, "maximum": value_hi}
            ),
        },
        "required": ["kind", "value"],
        "additionalProperties": False,
    }
    if channel in DISCRETE_CHANNELS:
        return constant
    feedback = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["feedback"]},
            "state": {"type": "string", "enum": sorted(STATE_FIELDS)},
            "target": {"type": "number"},
            "kp": {"type": "number", "minimum": -10.0, "maximum": 10.0},
            "ki": {"type": "number", "minimum": -10.0, "maximum": 10.0},
            "kd": {"type": "number", "minimum": -10.0, "maximum": 10.0},
            "bias": (
                {"type": "number", "minimum": value_lo, "maximum": value_hi}
                if axis_limits is None
                else _range_schema(axis_limits)
            ),
            "min": (
                {"type": "number", "minimum": value_lo, "maximum": value_hi}
                if axis_limits is None
                else _range_schema(axis_limits)
            ),
            "max": (
                {"type": "number", "minimum": value_lo, "maximum": value_hi}
                if axis_limits is None
                else _range_schema(axis_limits)
            ),
            "integral_limit": {"type": "number", "minimum": 0.0, "maximum": 1000000.0},
            "error_mode": {"type": "string", "enum": ["linear", "circular_deg"]},
            "deadband": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 10000.0,
                "description": "Symmetric error deadband in the selected state's native unit.",
            },
            "slew_rate": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "maximum": tuning.axis_slew_limits_per_s.get(channel, 10.0),
            },
        },
        "required": ["kind", "state", "target", "kp", "min", "max"],
        "additionalProperties": False,
    }
    branches = _feedback_state_branches(channel, tuning)
    if not branches:
        return constant
    feedback["properties"]["state"] = {
        "type": "string",
        "enum": sorted(
            state
            for branch in branches
            for state in branch["properties"]["state"]["enum"]
        ),
    }
    feedback["allOf"] = [{"oneOf": branches}]
    return {"oneOf": [constant, feedback]}


def flight_policy_tool_schema(
    tuning: ReactivePolicyTuning | None = None,
) -> dict[str, Any]:
    tuning = _resolve_tuning(tuning)
    vector_bounds: list[str] = []
    for channel in CONTROL_CHANNELS:
        limits = tuning.axis_output_limits.get(channel)
        lo, hi = (
            (limits.minimum, limits.maximum)
            if limits is not None
            else _channel_bounds(channel)
        )
        vector_bounds.append(
            f"{channel}={{0,1}}"
            if channel in DISCRETE_CHANNELS
            else f"{channel}=[{lo:g},{hi:g}]"
        )
    base_vector_schema = {
        "type": "array",
        "description": (
            "Exactly eight baseline control values in fixed order: pitch, roll, rudder, "
            "throttle, speedbrake, flaps, gear, parkbrake. Continuous values use native "
            "[-1,1] style ratios; gear and parkbrake must be 0 or 1. Parser applies the "
            "profile-specific bound for each position: " + ", ".join(vector_bounds) + "."
        ),
        "items": {"type": "number", "minimum": -1.0, "maximum": 1.5},
        "minItems": len(CONTROL_CHANNELS),
        "maxItems": len(CONTROL_CHANNELS),
    }
    compact_control_properties: dict[str, Any] = {}
    for channel in CONTROL_CHANNELS:
        expanded = _law_schema(channel, tuning)
        if "oneOf" in expanded:
            scalar = expanded["oneOf"][0]["properties"]["value"]
            compact_control_properties[channel] = {
                "oneOf": [scalar, expanded["oneOf"][1]],
            }
        else:
            compact_control_properties[channel] = expanded["properties"]["value"]
    controls_schema = {
        "type": "object",
        "description": (
            "Sparse per-stage overrides. Omitted channels deterministically use the root baseline; "
            "no previous feedback law or controller memory is inherited. A feedback override that "
            "omits bias uses that channel's root baseline value."
        ),
        "properties": compact_control_properties,
        "additionalProperties": False,
    }
    condition_schema = {
        "type": "object",
        "properties": {
            "state": {"type": "string", "enum": sorted(STATE_FIELDS)},
            "op": {"type": "string", "enum": sorted(CONDITION_OPERATORS)},
            "value": {"type": "number"},
            "tolerance": {"type": "number", "exclusiveMinimum": 0.0},
            "stable_ticks": {"type": "integer", "minimum": 1, "maximum": 100},
        },
        "required": ["state", "op", "value", "stable_ticks"],
        "additionalProperties": False,
    }
    stage_schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1, "maxLength": 64},
            "controls": controls_schema,
            "duration_ticks": {
                "type": "integer",
                "minimum": 1,
                "maximum": tuning.max_stage_ticks,
            },
            "until": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["all", "any"]},
                    "conditions": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": tuning.max_conditions_per_stage,
                        "items": condition_schema,
                    },
                },
                "required": ["mode", "conditions"],
                "additionalProperties": False,
            },
            "timeout_ticks": {
                "type": "integer",
                "minimum": 1,
                "maximum": tuning.max_stage_ticks,
            },
        },
        "required": ["name", "controls"],
        "additionalProperties": False,
    }
    terminal_controls = {
        **base_vector_schema,
        "description": base_vector_schema["description"].replace(
            "baseline control values",
            "terminal control values",
            1,
        ),
    }
    return {
        "type": "function",
        "function": {
            "name": "execute_flight_policy",
            "description": (
                "Submit one bounded feedback policy. The local 10 Hz runtime reads fresh aircraft state, "
                "expands the root baseline plus sparse stage overrides into eight parallel channel laws, "
                "advances stages on stable conditions, and "
                "stops without another model call. Feedback uses signed gain times (target - observed). "
                f"All bounds come from reactive tuning {tuning.tuning_id}."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "schema_version": {
                        "type": "integer",
                        "enum": [COMPACT_WIRE_SCHEMA_VERSION],
                    },
                    "tick_hz": {"type": "integer", "enum": [10]},
                    "name": {"type": "string", "minLength": 1, "maxLength": 80},
                    "baseline": base_vector_schema,
                    "stages": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": tuning.max_policy_stages,
                        "items": stage_schema,
                    },
                    "on_complete": terminal_controls,
                    "on_timeout": terminal_controls,
                },
                "required": [
                    "schema_version",
                    "tick_hz",
                    "name",
                    "baseline",
                    "stages",
                    "on_complete",
                ],
                "additionalProperties": False,
            },
        },
    }
