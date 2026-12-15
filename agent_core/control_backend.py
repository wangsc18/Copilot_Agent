from __future__ import annotations

import os
from enum import Enum


class ControlBackend(str, Enum):
    """Planner/runtime pair used for an architecture experiment."""

    SEQUENCE = "sequence"
    TIMED_CODE = "timed_code"
    REACTIVE_POLICY = "reactive_policy"
    JEV_CONTROL = "jev_control"

    @classmethod
    def from_value(cls, value: str | ControlBackend | None = None) -> ControlBackend:
        if isinstance(value, cls):
            return value
        raw = (value if value is not None else os.getenv("COPILOT_CONTROL_BACKEND", "sequence"))
        normalized = str(raw).strip().lower().replace("-", "_")
        aliases = {
            "policy": cls.REACTIVE_POLICY.value,
            "reactive": cls.REACTIVE_POLICY.value,
            "timed": cls.TIMED_CODE.value,
            "code": cls.TIMED_CODE.value,
            "jev": cls.JEV_CONTROL.value,
        }
        normalized = aliases.get(normalized, normalized)
        try:
            return cls(normalized)
        except ValueError as exc:
            supported = ", ".join(item.value for item in cls)
            raise ValueError(f"unsupported control backend {raw!r}; expected one of: {supported}") from exc

    @property
    def tool_name(self) -> str:
        return {
            self.SEQUENCE: "execute_control_sequence_plan",
            self.TIMED_CODE: "execute_timed_control_program",
            self.REACTIVE_POLICY: "execute_flight_policy",
            self.JEV_CONTROL: "execute_jev_goal",
        }[self]
