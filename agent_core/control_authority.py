from __future__ import annotations

import os
from enum import Enum


class ControlRuntimeMode(str, Enum):
    MANUAL = "manual"
    SHADOW = "shadow"
    ACTIVE = "active"

    @classmethod
    def from_env(cls) -> "ControlRuntimeMode":
        raw = (os.getenv("COPILOT_CONTROL_MODE") or "active").strip().lower()
        try:
            return cls(raw)
        except ValueError:
            return cls.ACTIVE
