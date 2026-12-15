from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any

_CONTINUOUS_CONTROL_CHANNELS = frozenset(
    {
        "set_pitch_cmd",
        "set_roll_cmd",
        "set_rudder_cmd",
        "set_throttle",
        "set_speedbrake",
        "set_flaps",
    }
)
_CONTINUOUS_CONTROL_RANGES = {
    "set_pitch_cmd": (-1.0, 1.0),
    "set_roll_cmd": (-1.0, 1.0),
    "set_rudder_cmd": (-1.0, 1.0),
    "set_throttle": (-1.0, 1.0),
    "set_speedbrake": (-0.5, 1.5),
    "set_flaps": (0.0, 1.0),
}
_STATE_FIELDS = frozenset(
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


@dataclass(frozen=True)
class NumericRange:
    minimum: float
    maximum: float
    exclusive_minimum: bool = False
    exclusive_maximum: bool = False

    def __post_init__(self) -> None:
        for name, value in (("minimum", self.minimum), ("maximum", self.maximum)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"numeric range {name} must be a number")
        minimum = float(self.minimum)
        maximum = float(self.maximum)
        if not math.isfinite(minimum) or not math.isfinite(maximum):
            raise ValueError("numeric range must be finite")
        if minimum > maximum:
            raise ValueError("numeric range minimum must not exceed maximum")
        if minimum == maximum and (self.exclusive_minimum or self.exclusive_maximum):
            raise ValueError("exclusive numeric range must have non-zero width")
        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)

    def contains(self, value: float) -> bool:
        lower_ok = value > self.minimum if self.exclusive_minimum else value >= self.minimum
        upper_ok = value < self.maximum if self.exclusive_maximum else value <= self.maximum
        return lower_ok and upper_ok

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "minimum": self.minimum,
            "maximum": self.maximum,
        }
        if self.exclusive_minimum:
            payload["exclusive_minimum"] = True
        if self.exclusive_maximum:
            payload["exclusive_maximum"] = True
        return payload

    def apply_to_schema(self, schema: dict[str, Any]) -> None:
        schema["exclusiveMinimum" if self.exclusive_minimum else "minimum"] = self.minimum
        schema["exclusiveMaximum" if self.exclusive_maximum else "maximum"] = self.maximum


@dataclass(frozen=True)
class FeedbackGainLimits:
    kp: NumericRange
    ki: NumericRange = NumericRange(-10.0, 10.0)
    kd: NumericRange = NumericRange(-10.0, 10.0)

    def __post_init__(self) -> None:
        if not all(isinstance(item, NumericRange) for item in (self.kp, self.ki, self.kd)):
            raise TypeError("feedback gain limits must be NumericRange instances")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kp": self.kp.to_dict(),
            "ki": self.ki.to_dict(),
            "kd": self.kd.to_dict(),
        }


@dataclass(frozen=True)
class ReactivePolicyTuning:
    """Immutable aircraft-specific bounds for the generic policy interpreter."""

    tuning_id: str
    axis_output_limits: Mapping[str, NumericRange]
    axis_slew_limits_per_s: Mapping[str, float]
    axis_gain_limits: Mapping[str, FeedbackGainLimits]
    feedback_pair_gain_limits: Mapping[str, Mapping[str, FeedbackGainLimits]]
    default_deadbands_by_state: Mapping[str, float]
    target_limits_by_state: Mapping[str, NumericRange]
    allow_unlisted_feedback_pairs: bool = False
    require_feedback_or_neutral_primary_until: bool = True
    max_policy_stages: int = 8
    max_stage_ticks: int = 1200
    max_conditions_per_stage: int = 8
    max_state_age_s: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.tuning_id, str) or not self.tuning_id.strip():
            raise ValueError("reactive policy tuning_id is required")
        object.__setattr__(self, "tuning_id", self.tuning_id.strip())
        object.__setattr__(self, "axis_output_limits", MappingProxyType(dict(self.axis_output_limits)))
        slew_limits = dict(self.axis_slew_limits_per_s)
        deadbands = dict(self.default_deadbands_by_state)
        for field_name, values in (
            ("axis_slew_limits_per_s", slew_limits),
            ("default_deadbands_by_state", deadbands),
        ):
            for key, value in values.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError(f"{field_name}.{key} must be a number")
        if isinstance(self.max_state_age_s, bool) or not isinstance(
            self.max_state_age_s,
            (int, float),
        ):
            raise TypeError("max_state_age_s must be a number")
        object.__setattr__(
            self,
            "axis_slew_limits_per_s",
            MappingProxyType({key: float(value) for key, value in slew_limits.items()}),
        )
        object.__setattr__(self, "axis_gain_limits", MappingProxyType(dict(self.axis_gain_limits)))
        object.__setattr__(
            self,
            "feedback_pair_gain_limits",
            MappingProxyType(
                {
                    channel: MappingProxyType(dict(per_state))
                    for channel, per_state in self.feedback_pair_gain_limits.items()
                }
            ),
        )
        object.__setattr__(
            self,
            "default_deadbands_by_state",
            MappingProxyType(
                {key: float(value) for key, value in deadbands.items()}
            ),
        )
        object.__setattr__(
            self,
            "target_limits_by_state",
            MappingProxyType(dict(self.target_limits_by_state)),
        )
        self._validate()

    def _validate(self) -> None:
        unknown_channels = (
            set(self.axis_output_limits)
            | set(self.axis_slew_limits_per_s)
            | set(self.axis_gain_limits)
            | set(self.feedback_pair_gain_limits)
        ) - _CONTINUOUS_CONTROL_CHANNELS
        if unknown_channels:
            raise ValueError("unknown reactive control channels: " + ", ".join(sorted(unknown_channels)))
        unknown_states = (
            set(self.default_deadbands_by_state) | set(self.target_limits_by_state)
        ) - _STATE_FIELDS
        for per_state in self.feedback_pair_gain_limits.values():
            unknown_states |= set(per_state) - _STATE_FIELDS
        if unknown_states:
            raise ValueError("unknown reactive state fields: " + ", ".join(sorted(unknown_states)))
        missing_deadbands = _STATE_FIELDS - set(self.default_deadbands_by_state)
        if missing_deadbands:
            raise ValueError(
                "reactive tuning missing state deadbands: "
                + ", ".join(sorted(missing_deadbands))
            )
        if any(not isinstance(value, NumericRange) for value in self.axis_output_limits.values()):
            raise TypeError("axis_output_limits values must be NumericRange instances")
        for channel, limits in self.axis_output_limits.items():
            channel_min, channel_max = _CONTINUOUS_CONTROL_RANGES[channel]
            if limits.minimum < channel_min or limits.maximum > channel_max:
                raise ValueError(
                    f"reactive output range for {channel} exceeds channel range "
                    f"[{channel_min},{channel_max}]"
                )
        if any(not isinstance(value, FeedbackGainLimits) for value in self.axis_gain_limits.values()):
            raise TypeError("axis_gain_limits values must be FeedbackGainLimits instances")
        if any(
            not isinstance(value, FeedbackGainLimits)
            for per_state in self.feedback_pair_gain_limits.values()
            for value in per_state.values()
        ):
            raise TypeError("feedback_pair_gain_limits values must be FeedbackGainLimits instances")
        for limits in (
            list(self.axis_gain_limits.values())
            + [
                item
                for per_state in self.feedback_pair_gain_limits.values()
                for item in per_state.values()
            ]
        ):
            for gain_range in (limits.kp, limits.ki, limits.kd):
                if gain_range.minimum < -10.0 or gain_range.maximum > 10.0:
                    raise ValueError("reactive feedback gains must stay within [-10,10]")
        if any(not isinstance(value, NumericRange) for value in self.target_limits_by_state.values()):
            raise TypeError("target_limits_by_state values must be NumericRange instances")
        if any(
            not math.isfinite(value) or not 0.0 < value <= 10.0
            for value in self.axis_slew_limits_per_s.values()
        ):
            raise ValueError("axis slew limits must be finite and within (0,10]")
        if set(self.axis_output_limits) - set(self.axis_slew_limits_per_s):
            raise ValueError("every bounded reactive axis requires a slew limit")
        if any(not math.isfinite(value) or value < 0.0 for value in self.default_deadbands_by_state.values()):
            raise ValueError("default deadbands must be finite and non-negative")
        if not isinstance(self.allow_unlisted_feedback_pairs, bool):
            raise TypeError("allow_unlisted_feedback_pairs must be a boolean")
        if not self.allow_unlisted_feedback_pairs:
            feedback_channels = {
                channel
                for channel, per_state in self.feedback_pair_gain_limits.items()
                if per_state
            }
            missing_axis_limits = feedback_channels - set(self.axis_output_limits)
            missing_slew_limits = feedback_channels - set(self.axis_slew_limits_per_s)
            missing_gain_limits = feedback_channels - set(self.axis_gain_limits)
            if missing_axis_limits or missing_slew_limits or missing_gain_limits:
                missing: list[str] = []
                if missing_axis_limits:
                    missing.append("output=" + ",".join(sorted(missing_axis_limits)))
                if missing_slew_limits:
                    missing.append("slew=" + ",".join(sorted(missing_slew_limits)))
                if missing_gain_limits:
                    missing.append("gain=" + ",".join(sorted(missing_gain_limits)))
                raise ValueError(
                    "listed reactive feedback channels require axis limits: "
                    + "; ".join(missing)
                )
            feedback_states = {
                state
                for per_state in self.feedback_pair_gain_limits.values()
                for state in per_state
            }
            missing_target_limits = feedback_states - set(self.target_limits_by_state)
            if missing_target_limits:
                raise ValueError(
                    "listed reactive feedback states require target limits: "
                    + ", ".join(sorted(missing_target_limits))
                )
        for name in ("max_policy_stages", "max_stage_ticks", "max_conditions_per_stage"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.max_state_age_s) or not 0.1 <= self.max_state_age_s <= 10.0:
            raise ValueError("max_state_age_s must be within [0.1,10]")

    def gain_limits(self, channel: str, state: str) -> FeedbackGainLimits | None:
        pair_limits = self.feedback_pair_gain_limits.get(channel, {}).get(state)
        return pair_limits or self.axis_gain_limits.get(channel)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tuning_id": self.tuning_id,
            "axis_output_limits": {
                key: value.to_dict() for key, value in self.axis_output_limits.items()
            },
            "axis_slew_limits_per_s": dict(self.axis_slew_limits_per_s),
            "axis_gain_limits": {
                key: value.to_dict() for key, value in self.axis_gain_limits.items()
            },
            "feedback_pair_gain_limits": {
                channel: {state: limits.to_dict() for state, limits in per_state.items()}
                for channel, per_state in self.feedback_pair_gain_limits.items()
            },
            "default_deadbands_by_state": dict(self.default_deadbands_by_state),
            "target_limits_by_state": {
                key: value.to_dict() for key, value in self.target_limits_by_state.items()
            },
            "allow_unlisted_feedback_pairs": self.allow_unlisted_feedback_pairs,
            "require_feedback_or_neutral_primary_until": (
                self.require_feedback_or_neutral_primary_until
            ),
            "max_policy_stages": self.max_policy_stages,
            "max_stage_ticks": self.max_stage_ticks,
            "max_conditions_per_stage": self.max_conditions_per_stage,
            "max_state_age_s": self.max_state_age_s,
        }


def default_reactive_policy_tuning() -> ReactivePolicyTuning:
    zero = NumericRange(0.0, 0.0)

    def _p_only(minimum: float, maximum: float, **range_options: bool) -> FeedbackGainLimits:
        return FeedbackGainLimits(
            kp=NumericRange(minimum, maximum, **range_options),
            ki=zero,
            kd=zero,
        )

    p_only = FeedbackGainLimits(
        kp=NumericRange(-0.03, 0.08),
        ki=zero,
        kd=zero,
    )
    lateral_p_only = FeedbackGainLimits(
        kp=NumericRange(-0.10, 0.10),
        ki=zero,
        kd=zero,
    )
    power_p_only = FeedbackGainLimits(
        kp=NumericRange(-0.10, 0.10),
        ki=NumericRange(0.0, 0.10),
        kd=zero,
    )
    return ReactivePolicyTuning(
        tuning_id="xp11-default-c172sp-reactive-v1",
        axis_output_limits={
            "set_pitch_cmd": NumericRange(-0.20, 0.20),
            "set_roll_cmd": NumericRange(-0.30, 0.30),
            "set_rudder_cmd": NumericRange(-0.30, 0.30),
            "set_throttle": NumericRange(0.0, 1.0),
            "set_speedbrake": NumericRange(0.0, 1.0),
            "set_flaps": NumericRange(0.0, 1.0),
        },
        axis_slew_limits_per_s={
            "set_pitch_cmd": 0.12,
            "set_roll_cmd": 0.18,
            "set_rudder_cmd": 0.18,
            "set_throttle": 0.30,
            "set_speedbrake": 0.50,
            "set_flaps": 0.20,
        },
        axis_gain_limits={
            "set_pitch_cmd": p_only,
            "set_roll_cmd": lateral_p_only,
            "set_rudder_cmd": lateral_p_only,
            "set_throttle": power_p_only,
            "set_speedbrake": power_p_only,
            "set_flaps": power_p_only,
        },
        feedback_pair_gain_limits={
            "set_pitch_cmd": {
                "airspeed_kts": _p_only(-0.03, 0.0, exclusive_maximum=True),
                "pitch_deg": _p_only(0.0, 0.08, exclusive_minimum=True),
                "vertical_speed_fpm": _p_only(0.0, 0.0005, exclusive_minimum=True),
            },
            "set_roll_cmd": {
                "roll_deg": _p_only(0.0, 0.10, exclusive_minimum=True),
                "heading_true_deg": _p_only(0.0, 0.02, exclusive_minimum=True),
            },
            "set_rudder_cmd": {
                "heading_true_deg": _p_only(0.0, 0.01, exclusive_minimum=True),
            },
            "set_throttle": {
                "airspeed_kts": FeedbackGainLimits(
                    kp=NumericRange(0.0, 0.08),
                    ki=NumericRange(0.0, 0.10),
                    kd=zero,
                ),
                "ground_speed_kts": _p_only(0.0, 0.08, exclusive_minimum=True),
                "vertical_speed_fpm": _p_only(0.0, 0.001, exclusive_minimum=True),
            },
            "set_speedbrake": {
                "airspeed_kts": _p_only(-0.08, 0.0, exclusive_maximum=True),
                "ground_speed_kts": _p_only(-0.08, 0.0, exclusive_maximum=True),
            },
            "set_flaps": {
                "airspeed_kts": _p_only(0.0, 0.05, exclusive_minimum=True),
            },
        },
        default_deadbands_by_state={
            "altitude_ft": 5.0,
            "altitude_msl_m": 1.5,
            "airspeed_kts": 1.0,
            "ground_speed_kts": 0.5,
            "vertical_speed_fpm": 25.0,
            "pitch_deg": 0.25,
            "roll_deg": 0.25,
            "heading_true_deg": 0.5,
            "gear_ratio": 0.01,
            "throttle_cmd": 0.01,
            "throttle_used_ratio": 0.01,
            "flaps_ratio": 0.01,
            "speedbrake_ratio": 0.01,
            "park_brake_ratio": 0.01,
            "left_brake_ratio": 0.01,
            "right_brake_ratio": 0.01,
            "radio_altitude_ft": 5.0,
            "on_ground_any": 0.01,
        },
        target_limits_by_state={
            "altitude_ft": NumericRange(-1500.0, 20000.0),
            "altitude_msl_m": NumericRange(-500.0, 6100.0),
            "airspeed_kts": NumericRange(55.0, 155.0),
            "ground_speed_kts": NumericRange(0.0, 160.0),
            "vertical_speed_fpm": NumericRange(-1200.0, 1200.0),
            "pitch_deg": NumericRange(-10.0, 12.0),
            "roll_deg": NumericRange(-30.0, 30.0),
            "heading_true_deg": NumericRange(0.0, 360.0),
            "gear_ratio": NumericRange(0.0, 1.0),
            "throttle_cmd": NumericRange(0.0, 1.0),
            "throttle_used_ratio": NumericRange(0.0, 1.0),
            "flaps_ratio": NumericRange(0.0, 1.0),
            "speedbrake_ratio": NumericRange(0.0, 1.0),
            "park_brake_ratio": NumericRange(0.0, 1.0),
            "left_brake_ratio": NumericRange(0.0, 1.0),
            "right_brake_ratio": NumericRange(0.0, 1.0),
            "radio_altitude_ft": NumericRange(-1500.0, 20000.0),
            "on_ground_any": NumericRange(0.0, 1.0),
        },
        allow_unlisted_feedback_pairs=False,
        require_feedback_or_neutral_primary_until=True,
        max_policy_stages=8,
        max_stage_ticks=1200,
        max_conditions_per_stage=8,
        max_state_age_s=1.0,
    )


DEFAULT_REACTIVE_POLICY_TUNING = default_reactive_policy_tuning()


@dataclass(frozen=True)
class AircraftProfile:
    profile_id: str = "xp11-default-c172sp-v1"
    aircraft_name: str = "X-Plane 11 Default Cessna 172SP"
    allowed_phases: tuple[str, ...] = ("initial_climb", "cruise")
    min_airspeed_kts: float = 55.0
    max_airspeed_kts: float = 155.0
    normal_max_bank_deg: float = 20.0
    protection_bank_deg: float = 30.0
    min_pitch_deg: float = -10.0
    max_pitch_deg: float = 12.0
    max_vertical_speed_fpm: float = 1200.0
    climb_airspeed_kts: float = 75.0
    descent_airspeed_kts: float = 95.0
    cruise_throttle: float = 0.55
    climb_throttle: float = 0.85
    descent_throttle: float = 0.35
    heading_tolerance_deg: float = 3.0
    altitude_tolerance_ft: float = 100.0
    airspeed_tolerance_kts: float = 5.0
    stable_for_s: float = 5.0
    max_step_timeout_s: float = 120.0
    max_plan_steps: int = 6
    max_plan_state_age_s: float = 3.0
    reactive_policy: ReactivePolicyTuning = DEFAULT_REACTIVE_POLICY_TUNING

    def to_dict(self) -> dict[str, Any]:
        payload = {field.name: getattr(self, field.name) for field in fields(self)}
        payload["reactive_policy"] = self.reactive_policy.to_dict()
        return payload


def _parse_numeric_range(raw: Any, field_name: str) -> NumericRange:
    if not isinstance(raw, dict):
        raise TypeError(f"{field_name} must be an object")
    allowed = {"minimum", "maximum", "exclusive_minimum", "exclusive_maximum"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"{field_name} has unknown fields: {', '.join(unknown)}")
    if "minimum" not in raw or "maximum" not in raw:
        raise ValueError(f"{field_name} requires minimum and maximum")
    for key in ("exclusive_minimum", "exclusive_maximum"):
        if key in raw and not isinstance(raw[key], bool):
            raise TypeError(f"{field_name}.{key} must be a boolean")
    return NumericRange(
        minimum=raw["minimum"],
        maximum=raw["maximum"],
        exclusive_minimum=raw.get("exclusive_minimum", False),
        exclusive_maximum=raw.get("exclusive_maximum", False),
    )


def _parse_gain_limits(raw: Any, field_name: str) -> FeedbackGainLimits:
    if not isinstance(raw, dict) or set(raw) != {"kp", "ki", "kd"}:
        raise ValueError(f"{field_name} must define exactly kp, ki, and kd")
    return FeedbackGainLimits(
        kp=_parse_numeric_range(raw["kp"], f"{field_name}.kp"),
        ki=_parse_numeric_range(raw["ki"], f"{field_name}.ki"),
        kd=_parse_numeric_range(raw["kd"], f"{field_name}.kd"),
    )


def _parse_reactive_policy_tuning(raw: Any) -> ReactivePolicyTuning:
    if not isinstance(raw, dict):
        raise TypeError("reactive_policy must be an object")
    allowed = set(DEFAULT_REACTIVE_POLICY_TUNING.to_dict())
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError("reactive_policy has unknown fields: " + ", ".join(unknown))
    defaults = DEFAULT_REACTIVE_POLICY_TUNING.to_dict()
    merged = {**defaults, **raw}
    output_limits_raw = merged["axis_output_limits"]
    gain_limits_raw = merged["axis_gain_limits"]
    pair_limits_raw = merged["feedback_pair_gain_limits"]
    target_limits_raw = merged["target_limits_by_state"]
    for name, value in (
        ("axis_output_limits", output_limits_raw),
        ("axis_gain_limits", gain_limits_raw),
        ("feedback_pair_gain_limits", pair_limits_raw),
        ("target_limits_by_state", target_limits_raw),
        ("axis_slew_limits_per_s", merged["axis_slew_limits_per_s"]),
        ("default_deadbands_by_state", merged["default_deadbands_by_state"]),
    ):
        if not isinstance(value, dict):
            raise TypeError(f"reactive_policy.{name} must be an object")
    pair_limits: dict[str, dict[str, FeedbackGainLimits]] = {}
    for channel, per_state in pair_limits_raw.items():
        if not isinstance(per_state, dict):
            raise TypeError(
                f"reactive_policy.feedback_pair_gain_limits.{channel} must be an object"
            )
        pair_limits[channel] = {
            state: _parse_gain_limits(
                limits,
                f"reactive_policy.feedback_pair_gain_limits.{channel}.{state}",
            )
            for state, limits in per_state.items()
        }
    allow_unlisted_pairs = merged["allow_unlisted_feedback_pairs"]
    require_closed_loop = merged["require_feedback_or_neutral_primary_until"]
    for name, value in (
        ("allow_unlisted_feedback_pairs", allow_unlisted_pairs),
        ("require_feedback_or_neutral_primary_until", require_closed_loop),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"reactive_policy.{name} must be a boolean")
    return ReactivePolicyTuning(
        tuning_id=merged["tuning_id"],
        axis_output_limits={
            channel: _parse_numeric_range(
                limits,
                f"reactive_policy.axis_output_limits.{channel}",
            )
            for channel, limits in output_limits_raw.items()
        },
        axis_slew_limits_per_s=merged["axis_slew_limits_per_s"],
        axis_gain_limits={
            channel: _parse_gain_limits(
                limits,
                f"reactive_policy.axis_gain_limits.{channel}",
            )
            for channel, limits in gain_limits_raw.items()
        },
        feedback_pair_gain_limits=pair_limits,
        default_deadbands_by_state=merged["default_deadbands_by_state"],
        target_limits_by_state={
            state: _parse_numeric_range(
                limits,
                f"reactive_policy.target_limits_by_state.{state}",
            )
            for state, limits in target_limits_raw.items()
        },
        allow_unlisted_feedback_pairs=allow_unlisted_pairs,
        require_feedback_or_neutral_primary_until=require_closed_loop,
        max_policy_stages=merged["max_policy_stages"],
        max_stage_ticks=merged["max_stage_ticks"],
        max_conditions_per_stage=merged["max_conditions_per_stage"],
        max_state_age_s=merged["max_state_age_s"],
    )


def load_aircraft_profile(base_dir: Path, profile_id: str = "xp11-default-c172sp-v1") -> AircraftProfile:
    path = base_dir / "aircraft_profiles" / f"{profile_id}.json"
    if not path.exists():
        if profile_id == AircraftProfile().profile_id:
            return AircraftProfile()
        raise FileNotFoundError(f"aircraft profile not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError("profile must contain a JSON object")
        allowed = {field.name for field in fields(AircraftProfile)}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(f"unknown profile fields: {', '.join(unknown)}")
        declared_profile_id = raw.get("profile_id")
        if declared_profile_id is not None and declared_profile_id != profile_id:
            raise ValueError(
                f"profile_id {declared_profile_id!r} does not match requested {profile_id!r}"
            )
        values = {key: value for key, value in raw.items() if key in allowed}
        if "allowed_phases" in values:
            values["allowed_phases"] = tuple(str(item) for item in values["allowed_phases"])
        if "reactive_policy" in values:
            values["reactive_policy"] = _parse_reactive_policy_tuning(values["reactive_policy"])
        default_profile_id = AircraftProfile().profile_id
        if profile_id != default_profile_id:
            missing_profile_fields = sorted(allowed - set(raw))
            if missing_profile_fields:
                raise ValueError(
                    "non-default aircraft profile requires explicit fields: "
                    + ", ".join(missing_profile_fields)
                )
            reactive_raw = raw.get("reactive_policy")
            assert isinstance(reactive_raw, dict)
            missing_tuning_fields = sorted(
                set(DEFAULT_REACTIVE_POLICY_TUNING.to_dict()) - set(reactive_raw)
            )
            if missing_tuning_fields:
                raise ValueError(
                    "non-default aircraft reactive_policy requires explicit fields: "
                    + ", ".join(missing_tuning_fields)
                )
        profile = AircraftProfile(**values)
        _validate_profile(profile)
        return profile
    except Exception as exc:
        raise ValueError(f"invalid aircraft profile {path}: {type(exc).__name__}: {exc}") from exc


def _validate_profile(profile: AircraftProfile) -> None:
    if not profile.profile_id.strip():
        raise ValueError("profile_id is required")
    if profile.min_airspeed_kts <= 0 or profile.max_airspeed_kts <= profile.min_airspeed_kts:
        raise ValueError("airspeed envelope is invalid")
    if profile.normal_max_bank_deg <= 0 or profile.protection_bank_deg <= profile.normal_max_bank_deg:
        raise ValueError("bank limits are invalid")
    if profile.min_pitch_deg >= profile.max_pitch_deg:
        raise ValueError("pitch limits are invalid")
    if profile.max_step_timeout_s <= 0 or profile.max_plan_steps <= 0:
        raise ValueError("plan limits are invalid")
    if not profile.allowed_phases:
        raise ValueError("at least one allowed phase is required")
    numeric = [
        float(getattr(profile, field.name))
        for field in fields(AircraftProfile)
        if field.name not in {"profile_id", "aircraft_name", "allowed_phases", "reactive_policy"}
    ]
    if not all(math.isfinite(value) for value in numeric):
        raise ValueError("profile contains a non-finite value")
    if not all(
        0.0 <= value <= 1.0
        for value in (profile.descent_throttle, profile.cruise_throttle, profile.climb_throttle)
    ):
        raise ValueError("throttle targets are invalid")
    if not profile.min_airspeed_kts <= profile.climb_airspeed_kts <= profile.max_airspeed_kts:
        raise ValueError("climb airspeed is outside the envelope")
    if not profile.min_airspeed_kts <= profile.descent_airspeed_kts <= profile.max_airspeed_kts:
        raise ValueError("descent airspeed is outside the envelope")
    if min(
        profile.heading_tolerance_deg,
        profile.altitude_tolerance_ft,
        profile.airspeed_tolerance_kts,
        profile.stable_for_s,
        profile.max_vertical_speed_fpm,
        profile.max_plan_state_age_s,
    ) <= 0.0:
        raise ValueError("profile tolerances must be positive")
