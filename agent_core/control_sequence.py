from __future__ import annotations

import math
import uuid
from dataclasses import asdict, dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Iterable, Sequence


SCHEMA_VERSION = 1
PLAN_TICK_HZ = 10
MAX_PLAN_TICKS = 50
MIN_TERMINAL_TICKS = 10
CONTROL_CHANNELS = (
    "set_pitch_cmd",
    "set_roll_cmd",
    "set_rudder_cmd",
    "set_throttle",
    "set_speedbrake",
    "set_flaps",
    "set_gear",
    "parkbrake",
)

CONTROL_SEQUENCE_SEMANTICS_PROMPT = (
    "Pitch, roll, and rudder channels are sustained physical control inputs, not attitude angles, "
    "angular rates, or target setpoints. A pitch value of 17 means a 0.17 control input is held for "
    "that decoded tick; it never means 17 degrees. Never copy a requested angle into a control channel. "
    "As the observed aircraft state approaches a target, taper the relevant input toward neutral. "
    "When the target is reached, arrest the previous trend and settle the controls near neutral instead "
    "of continuing the prior climb, descent, or turn input. A new pilot update supersedes the prior task."
)
CHANNEL_LIMITS = (
    (-100, 100),
    (-100, 100),
    (-100, 100),
    (-100, 100),
    (-50, 150),
    (0, 100),
    (0, 1),
    (0, 1),
)
ANALOG_CHANNEL_COUNT = 6
RAMP_CHANNEL_TOLERANCES = (2, 2, 2, 2, 2, 2, 0, 0)

ControlVector = tuple[int, int, int, int, int, int, int, int]


def _round_half_up(value: float | Decimal) -> int:
    return int(Decimal(str(value)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _require_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer")
    return value


def quantize_controls(raw: dict[str, Any]) -> ControlVector:
    missing = [name for name in CONTROL_CHANNELS if name not in raw]
    if missing:
        raise ValueError("missing control channels: " + ", ".join(missing))
    values: list[int] = []
    for index, name in enumerate(CONTROL_CHANNELS):
        value = raw[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"invalid control value: {name}")
        quantized = _round_half_up(float(value) * 100.0) if index < ANALOG_CHANNEL_COUNT else int(float(value) >= 0.5)
        lo, hi = CHANNEL_LIMITS[index]
        if not lo <= quantized <= hi:
            raise ValueError(f"control value out of range: {name}={value}")
        values.append(quantized)
    return tuple(values)  # type: ignore[return-value]


def dequantize_controls(vector: Sequence[int]) -> dict[str, float | int]:
    normalized = validate_control_vector(vector)
    return {
        name: (value / 100.0 if index < ANALOG_CHANNEL_COUNT else value)
        for index, (name, value) in enumerate(zip(CONTROL_CHANNELS, normalized))
    }


def validate_control_vector(vector: Sequence[Any]) -> ControlVector:
    if not isinstance(vector, (list, tuple)) or len(vector) != len(CONTROL_CHANNELS):
        raise ValueError(f"control vector must contain {len(CONTROL_CHANNELS)} integers")
    values: list[int] = []
    for index, value in enumerate(vector):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"control vector item {index} must be an integer")
        lo, hi = CHANNEL_LIMITS[index]
        if not lo <= value <= hi:
            raise ValueError(f"control vector item {index} outside [{lo},{hi}]")
        values.append(value)
    return tuple(values)  # type: ignore[return-value]


def control_sequence_max_errors(
    reference: Sequence[Sequence[int]],
    reconstructed: Sequence[Sequence[int]],
) -> ControlVector:
    if len(reference) != len(reconstructed):
        raise ValueError("control sequences must have the same length")
    maxima = [0] * len(CONTROL_CHANNELS)
    for expected, actual in zip(reference, reconstructed):
        expected_vector = validate_control_vector(expected)
        actual_vector = validate_control_vector(actual)
        for index, (expected_value, actual_value) in enumerate(zip(expected_vector, actual_vector)):
            maxima[index] = max(maxima[index], abs(expected_value - actual_value))
    return tuple(maxima)  # type: ignore[return-value]


def control_sequences_within_codec_tolerance(
    reference: Sequence[Sequence[int]],
    reconstructed: Sequence[Sequence[int]],
) -> bool:
    if len(reference) != len(reconstructed):
        return False
    errors = control_sequence_max_errors(reference, reconstructed)
    return all(error <= tolerance for error, tolerance in zip(errors, RAMP_CHANNEL_TOLERANCES))


@dataclass(frozen=True)
class HoldSegment:
    ticks: int
    u: ControlVector
    kind: str = field(default="hold", init=False)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "ticks": self.ticks, "u": list(self.u)}


@dataclass(frozen=True)
class RampSegment:
    ticks: int
    start: ControlVector
    end: ControlVector
    kind: str = field(default="ramp", init=False)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "ticks": self.ticks, "from": list(self.start), "to": list(self.end)}


@dataclass(frozen=True)
class SamplesSegment:
    values: tuple[ControlVector, ...]
    kind: str = field(default="samples", init=False)

    @property
    def ticks(self) -> int:
        return len(self.values)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "values": [list(item) for item in self.values]}


ControlSegment = HoldSegment | RampSegment | SamplesSegment


@dataclass(frozen=True)
class ControlSequencePlan:
    segments: tuple[ControlSegment, ...]
    duration_ticks: int
    continue_after: bool = True
    tick_hz: int = PLAN_TICK_HZ
    schema_version: int = SCHEMA_VERSION
    plan_id: str = field(default_factory=lambda: "ctrl-" + uuid.uuid4().hex[:12])

    def to_dict(self, *, include_runtime_id: bool = True) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "tick_hz": self.tick_hz,
            "duration_ticks": self.duration_ticks,
            "continue_after": self.continue_after,
            "segments": [segment.to_dict() for segment in self.segments],
        }
        if include_runtime_id:
            payload["plan_id"] = self.plan_id
        return payload


def _decode_ramp(start: ControlVector, end: ControlVector, ticks: int) -> list[ControlVector]:
    if ticks < 2:
        raise ValueError("ramp ticks must be at least 2")
    out: list[ControlVector] = []
    denominator = Decimal(ticks - 1)
    for tick in range(ticks):
        ratio = Decimal(tick) / denominator
        out.append(
            tuple(
                _round_half_up(Decimal(a) + (Decimal(b) - Decimal(a)) * ratio)
                for a, b in zip(start, end)
            )  # type: ignore[arg-type]
        )
    return out


def decode_control_plan(plan: ControlSequencePlan) -> list[ControlVector]:
    validate_control_plan(plan)
    out: list[ControlVector] = []
    for segment in plan.segments:
        if isinstance(segment, HoldSegment):
            out.extend([segment.u] * segment.ticks)
        elif isinstance(segment, RampSegment):
            out.extend(_decode_ramp(segment.start, segment.end, segment.ticks))
        else:
            out.extend(segment.values)
    if len(out) != plan.duration_ticks:
        raise AssertionError("validated plan decoded to an unexpected length")
    return out


def _hold_length(values: Sequence[ControlVector], start: int) -> int:
    end = start + 1
    while end < len(values) and values[end] == values[start]:
        end += 1
    return end - start


def _ramp_length(values: Sequence[ControlVector], start: int) -> int:
    best = 0
    for end in range(start + 2, len(values)):
        ticks = end - start + 1
        reconstructed = _decode_ramp(values[start], values[end], ticks)
        if control_sequences_within_codec_tolerance(values[start : end + 1], reconstructed):
            best = ticks
    return best


def encode_control_vectors(values: Iterable[Sequence[int]], *, continue_after: bool = True) -> ControlSequencePlan:
    normalized = [validate_control_vector(value) for value in values]
    if not normalized:
        raise ValueError("at least one control vector is required")
    if len(normalized) > MAX_PLAN_TICKS:
        raise ValueError(f"control sequence exceeds {MAX_PLAN_TICKS} ticks")
    if continue_after and len(normalized) != MAX_PLAN_TICKS:
        raise ValueError(f"non-terminal plans must contain exactly {MAX_PLAN_TICKS} ticks")
    if not continue_after and len(normalized) < MIN_TERMINAL_TICKS:
        raise ValueError(f"terminal plans must contain at least {MIN_TERMINAL_TICKS} ticks")

    segments: list[ControlSegment] = []
    cursor = 0
    pending: list[ControlVector] = []

    def flush_samples() -> None:
        if pending:
            segments.append(SamplesSegment(tuple(pending)))
            pending.clear()

    while cursor < len(normalized):
        hold = _hold_length(normalized, cursor)
        ramp = _ramp_length(normalized, cursor)
        if hold >= 2 and hold >= ramp:
            flush_samples()
            segments.append(HoldSegment(hold, normalized[cursor]))
            cursor += hold
        elif ramp >= 3:
            flush_samples()
            segments.append(RampSegment(ramp, normalized[cursor], normalized[cursor + ramp - 1]))
            cursor += ramp
        else:
            pending.append(normalized[cursor])
            cursor += 1
    flush_samples()
    plan = ControlSequencePlan(tuple(segments), len(normalized), continue_after=continue_after)
    if not control_sequences_within_codec_tolerance(normalized, decode_control_plan(plan)):
        raise AssertionError("control codec reconstruction exceeded tolerance")
    return plan


def encode_control_records(records: Iterable[dict[str, Any]], *, continue_after: bool = True) -> ControlSequencePlan:
    vectors = []
    for record in records:
        raw = record.get("controls") if isinstance(record.get("controls"), dict) else record
        if not isinstance(raw, dict):
            raise ValueError("control record must contain a controls object")
        vectors.append(quantize_controls(raw))
    return encode_control_vectors(vectors, continue_after=continue_after)


def parse_control_plan(arguments: dict[str, Any]) -> ControlSequencePlan:
    allowed = {"schema_version", "tick_hz", "duration_ticks", "continue_after", "segments"}
    unknown = sorted(set(arguments) - allowed)
    if unknown:
        raise ValueError("unknown plan fields: " + ", ".join(unknown))
    raw_segments = arguments.get("segments")
    if not isinstance(raw_segments, list):
        raise ValueError("segments must be a list")
    segments: list[ControlSegment] = []
    for raw in raw_segments:
        if not isinstance(raw, dict):
            raise ValueError("each segment must be an object")
        kind = raw.get("kind")
        if kind == "hold":
            if set(raw) != {"kind", "ticks", "u"}:
                raise ValueError("hold segment fields are invalid")
            segments.append(HoldSegment(_require_int(raw["ticks"], "hold.ticks"), validate_control_vector(raw["u"])))
        elif kind == "ramp":
            if set(raw) != {"kind", "ticks", "from", "to"}:
                raise ValueError("ramp segment fields are invalid")
            segments.append(
                RampSegment(
                    _require_int(raw["ticks"], "ramp.ticks"),
                    validate_control_vector(raw["from"]),
                    validate_control_vector(raw["to"]),
                )
            )
        elif kind == "samples":
            if set(raw) != {"kind", "values"} or not isinstance(raw.get("values"), list):
                raise ValueError("samples segment fields are invalid")
            segments.append(SamplesSegment(tuple(validate_control_vector(item) for item in raw["values"])))
        else:
            raise ValueError(f"unsupported segment kind: {kind}")
    continue_after = arguments.get("continue_after")
    if not isinstance(continue_after, bool):
        raise ValueError("continue_after must be a boolean")
    plan = ControlSequencePlan(
        tuple(segments),
        duration_ticks=_require_int(arguments.get("duration_ticks"), "duration_ticks"),
        continue_after=continue_after,
        tick_hz=_require_int(arguments.get("tick_hz"), "tick_hz"),
        schema_version=_require_int(arguments.get("schema_version"), "schema_version"),
    )
    validate_control_plan(plan)
    return plan


def validate_control_plan(plan: ControlSequencePlan) -> None:
    _require_int(plan.schema_version, "schema_version")
    _require_int(plan.tick_hz, "tick_hz")
    _require_int(plan.duration_ticks, "duration_ticks")
    if not isinstance(plan.continue_after, bool):
        raise ValueError("continue_after must be a boolean")
    if plan.schema_version != SCHEMA_VERSION:
        raise ValueError("unsupported schema_version")
    if plan.tick_hz != PLAN_TICK_HZ:
        raise ValueError(f"tick_hz must be {PLAN_TICK_HZ}")
    if not 1 <= plan.duration_ticks <= MAX_PLAN_TICKS:
        raise ValueError("duration_ticks outside supported range")
    if plan.continue_after and plan.duration_ticks != MAX_PLAN_TICKS:
        raise ValueError(f"non-terminal plans must contain exactly {MAX_PLAN_TICKS} ticks")
    if not plan.continue_after and plan.duration_ticks < MIN_TERMINAL_TICKS:
        raise ValueError(f"terminal plans must contain at least {MIN_TERMINAL_TICKS} ticks")
    if not plan.segments:
        raise ValueError("segments are required")
    decoded_ticks = 0
    for segment in plan.segments:
        if isinstance(segment, HoldSegment):
            if segment.ticks < 1:
                raise ValueError("hold ticks must be positive")
            validate_control_vector(segment.u)
            decoded_ticks += segment.ticks
        elif isinstance(segment, RampSegment):
            if segment.ticks < 2:
                raise ValueError("ramp ticks must be at least 2")
            validate_control_vector(segment.start)
            validate_control_vector(segment.end)
            decoded_ticks += segment.ticks
        elif isinstance(segment, SamplesSegment):
            if not segment.values:
                raise ValueError("samples values are required")
            for value in segment.values:
                validate_control_vector(value)
            decoded_ticks += len(segment.values)
        else:
            raise ValueError("unsupported segment type")
    if decoded_ticks != plan.duration_ticks:
        raise ValueError("segments do not match duration_ticks")
