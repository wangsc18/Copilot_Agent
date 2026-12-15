from __future__ import annotations

from typing import Any

from .control_sequence import (
    CONTROL_CHANNELS,
    ControlSequencePlan,
    HoldSegment,
    RampSegment,
    quantize_controls,
    validate_control_plan,
)

SCHEMA_VERSION = 1
TICK_HZ = 10


def _require_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer")
    return value


def compile_timed_control_program(arguments: dict[str, Any]) -> ControlSequencePlan:
    """Compile code-shaped, open-loop statements into the existing sequence format."""

    if not isinstance(arguments, dict):
        raise TypeError("timed control program must be an object")
    allowed = {"schema_version", "tick_hz", "continue_after", "statements"}
    unknown = sorted(set(arguments) - allowed)
    if unknown:
        raise ValueError("unknown timed program fields: " + ", ".join(unknown))
    if _require_int(arguments.get("schema_version"), "schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported schema_version")
    if _require_int(arguments.get("tick_hz"), "tick_hz") != TICK_HZ:
        raise ValueError(f"tick_hz must be {TICK_HZ}")
    continue_after = arguments.get("continue_after")
    if not isinstance(continue_after, bool):
        raise TypeError("continue_after must be a boolean")
    raw_statements = arguments.get("statements")
    if not isinstance(raw_statements, list) or not raw_statements:
        raise ValueError("statements must be a non-empty list")

    segments = []
    duration_ticks = 0
    for index, raw in enumerate(raw_statements):
        if not isinstance(raw, dict):
            raise TypeError(f"statement {index} must be an object")
        op = raw.get("op")
        if op == "hold_for":
            if set(raw) != {"op", "duration_ticks", "controls"}:
                raise ValueError(f"hold_for statement {index} fields are invalid")
            ticks = _require_int(raw.get("duration_ticks"), f"statement[{index}].duration_ticks")
            controls = raw.get("controls")
            if not isinstance(controls, dict):
                raise ValueError(f"statement[{index}].controls must be an object")
            segment = HoldSegment(ticks, quantize_controls(controls))
        elif op == "ramp_for":
            if set(raw) != {"op", "duration_ticks", "from", "to"}:
                raise ValueError(f"ramp_for statement {index} fields are invalid")
            ticks = _require_int(raw.get("duration_ticks"), f"statement[{index}].duration_ticks")
            start = raw.get("from")
            end = raw.get("to")
            if not isinstance(start, dict) or not isinstance(end, dict):
                raise ValueError(f"statement[{index}] ramp endpoints must be objects")
            segment = RampSegment(ticks, quantize_controls(start), quantize_controls(end))
        else:
            raise ValueError(f"unsupported timed statement op: {op}")
        segments.append(segment)
        duration_ticks += segment.ticks

    plan = ControlSequencePlan(
        tuple(segments),
        duration_ticks=duration_ticks,
        continue_after=continue_after,
        tick_hz=TICK_HZ,
        schema_version=SCHEMA_VERSION,
    )
    validate_control_plan(plan)
    return plan


def _controls_object_schema() -> dict[str, Any]:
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
    return {
        "type": "object",
        "properties": properties,
        "required": list(CONTROL_CHANNELS),
        "additionalProperties": False,
    }


def timed_control_tool_schema() -> dict[str, Any]:
    controls = _controls_object_schema()
    return {
        "type": "function",
        "function": {
            "name": "execute_timed_control_program",
            "description": (
                "Submit an open-loop 10 Hz program. Each statement deterministically compiles to the existing "
                "multi-channel sequence runtime; it cannot read aircraft state while running."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "schema_version": {"type": "integer", "enum": [1]},
                    "tick_hz": {"type": "integer", "enum": [10]},
                    "continue_after": {"type": "boolean"},
                    "statements": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 16,
                        "items": {
                            "oneOf": [
                                {
                                    "type": "object",
                                    "properties": {
                                        "op": {"type": "string", "enum": ["hold_for"]},
                                        "duration_ticks": {"type": "integer", "minimum": 1, "maximum": 50},
                                        "controls": controls,
                                    },
                                    "required": ["op", "duration_ticks", "controls"],
                                    "additionalProperties": False,
                                },
                                {
                                    "type": "object",
                                    "properties": {
                                        "op": {"type": "string", "enum": ["ramp_for"]},
                                        "duration_ticks": {"type": "integer", "minimum": 2, "maximum": 50},
                                        "from": controls,
                                        "to": controls,
                                    },
                                    "required": ["op", "duration_ticks", "from", "to"],
                                    "additionalProperties": False,
                                },
                            ]
                        },
                    },
                },
                "required": ["schema_version", "tick_hz", "continue_after", "statements"],
                "additionalProperties": False,
            },
        },
    }
