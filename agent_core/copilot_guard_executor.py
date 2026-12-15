from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import xpc

from .copilot_core import Action, ActionPlan, ActionType, ExecResult, FlightSnapshot, GuardResult
from .sop_policy import SopPolicy


class ActionGuard:
    def __init__(self, sop_policy: SopPolicy | None = None) -> None:
        self.sop_policy = sop_policy

    def check(self, plan: ActionPlan, latest: FlightSnapshot, situation: Any | None = None) -> GuardResult:
        # 守卫层：所有写操作先做参数范围和场景约束校验
        violations: list[str] = []
        for action in plan.actions:
            if action.type == ActionType.SET_THROTTLE:
                if not isinstance(action.value, (int, float)) or float(action.value) < -1.0 or float(action.value) > 1.0:
                    violations.append("SET_THROTTLE value out of range [-1,1]")
            elif action.type == ActionType.SET_ROLL_CMD:
                if not isinstance(action.value, (int, float)) or float(action.value) < -1.0 or float(action.value) > 1.0:
                    violations.append("SET_ROLL_CMD value out of range [-1,1]")
            elif action.type == ActionType.SET_PITCH_CMD:
                if not isinstance(action.value, (int, float)) or float(action.value) < -1.0 or float(action.value) > 1.0:
                    violations.append("SET_PITCH_CMD value out of range [-1,1]")
            elif action.type == ActionType.SET_RUDDER_CMD:
                if not isinstance(action.value, (int, float)) or float(action.value) < -1.0 or float(action.value) > 1.0:
                    violations.append("SET_RUDDER_CMD value out of range [-1,1]")
            elif action.type == ActionType.SET_SPEEDBRAKE:
                if not isinstance(action.value, (int, float)) or float(action.value) < -0.5 or float(action.value) > 1.5:
                    violations.append("SET_SPEEDBRAKE value out of range [-0.5,1.5]")
            elif action.type == ActionType.SET_GEAR:
                if action.value not in (0, 1):
                    violations.append("SET_GEAR value must be 0 or 1")
                if latest.ground_speed_kts > 160 and action.value == 0:
                    violations.append("cannot retract gear at high ground speed")
            elif action.type == ActionType.SET_FLAPS:
                if not isinstance(action.value, (int, float)) or float(action.value) < 0.0 or float(action.value) > 1.0:
                    violations.append("SET_FLAPS value out of range [0,1]")
            elif action.type == ActionType.RELEASE_BRAKES:
                if latest.ground_speed_kts > 80:
                    violations.append("brake release command blocked at high speed")
            elif action.type == ActionType.SET_PARK_BRAKE:
                if action.value not in (0, 1):
                    violations.append("SET_PARK_BRAKE value must be 0 or 1")
            else:
                violations.append(f"unsupported action type: {action.type}")
            violations.extend(self._check_sop(action, situation))
        return GuardResult(allowed=len(violations) == 0, violations=violations)

    def _check_sop(self, action: Action, situation: Any | None) -> list[str]:
        if self.sop_policy is None:
            return []
        phase = str(getattr(situation, "phase", "") or "")
        risks = getattr(situation, "risks", None) or []
        return self.sop_policy.check_action(
            action.type.value,
            value=action.value,
            phase=phase,
            risks=risks,
        )


class ActionExecutor:
    def __init__(
        self,
        xp_host: str = "127.0.0.1",
        xp_port: int = 49009,
        timeout_ms: int = 1000,
        *,
        roll_cmd_sign: float = 1.0,
        pitch_cmd_sign: float = 1.0,
        rudder_cmd_sign: float = 1.0,
    ):
        self.xp_host = xp_host
        self.xp_port = xp_port
        self.timeout_ms = timeout_ms
        self.roll_cmd_sign = float(roll_cmd_sign)
        self.pitch_cmd_sign = float(pitch_cmd_sign)
        self.rudder_cmd_sign = float(rudder_cmd_sign)
        self._client: xpc.XPlaneConnect | None = None
        self._client_lock = threading.Lock()

    @classmethod
    def from_axis_config(
        cls,
        *,
        xp_host: str = "127.0.0.1",
        xp_port: int = 49009,
        timeout_ms: int = 1000,
        config_path: Path | None = None,
    ) -> "ActionExecutor":
        roll = 1.0
        pitch = -1.0
        rudder = 1.0
        if config_path is not None and config_path.exists():
            try:
                raw = json.loads(config_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    roll = float(raw.get("roll_cmd_sign", roll))
                    pitch = float(raw.get("pitch_cmd_sign", pitch))
                    rudder = float(raw.get("rudder_cmd_sign", rudder))
            except Exception:
                pass
        return cls(
            xp_host=xp_host,
            xp_port=xp_port,
            timeout_ms=timeout_ms,
            roll_cmd_sign=roll,
            pitch_cmd_sign=pitch,
            rudder_cmd_sign=rudder,
        )

    def execute(self, plan: ActionPlan, allowed: GuardResult) -> ExecResult:
        # 未通过守卫时直接拒绝执行，避免不安全动作下发到 X-Plane
        if not allowed.allowed:
            return ExecResult(success=False, executed=[], error="guard_blocked: " + "; ".join(allowed.violations))

        return self.execute_direct(plan)

    def execute_direct(self, plan: ActionPlan) -> ExecResult:
        executed: list[str] = []
        with self._client_lock:
            try:
                client = self._get_client()
                self._apply_plan(client, plan.actions)
                executed.extend(action.type.value for action in plan.actions)
                return ExecResult(success=True, executed=executed)
            except Exception as exc:
                self._close_client_locked()
                return ExecResult(success=False, executed=executed, error=f"{type(exc).__name__}: {exc}")

    def close(self) -> None:
        with self._client_lock:
            self._close_client_locked()

    def _get_client(self) -> xpc.XPlaneConnect:
        if self._client is None:
            self._client = xpc.XPlaneConnect(
                xpHost=self.xp_host,
                xpPort=self.xp_port,
                timeout=self.timeout_ms,
            )
        return self._client

    def _close_client_locked(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def _apply_plan(self, client: xpc.XPlaneConnect, actions: list[Action]) -> None:
        ctrl: list[float | int] = [-998, -998, -998, -998, -998, -998, -998]
        has_ctrl = False
        seen: set[ActionType] = set()
        for action in actions:
            if action.type in seen:
                raise ValueError(f"Duplicate action channel: {action.type.value}")
            seen.add(action.type)
            if action.type == ActionType.SET_PITCH_CMD:
                ctrl[0] = float(action.value) * self.pitch_cmd_sign
            elif action.type == ActionType.SET_ROLL_CMD:
                ctrl[1] = float(action.value) * self.roll_cmd_sign
            elif action.type == ActionType.SET_RUDDER_CMD:
                ctrl[2] = float(action.value) * self.rudder_cmd_sign
            elif action.type == ActionType.SET_THROTTLE:
                ctrl[3] = float(action.value)
            elif action.type == ActionType.SET_GEAR:
                ctrl[4] = int(action.value)
            elif action.type == ActionType.SET_FLAPS:
                ctrl[5] = float(action.value)
            elif action.type == ActionType.SET_SPEEDBRAKE:
                ctrl[6] = float(action.value)
            elif action.type == ActionType.RELEASE_BRAKES:
                continue
            elif action.type == ActionType.SET_PARK_BRAKE:
                continue
            else:
                raise ValueError(f"Unsupported action type: {action.type}")
            has_ctrl = True
        if has_ctrl:
            client.sendCTRL(ctrl)
        if any(action.type == ActionType.RELEASE_BRAKES for action in actions):
            client.sendDREFs(
                [
                    "sim/flightmodel/controls/parkbrake",
                    "sim/cockpit2/controls/left_brake_ratio",
                    "sim/cockpit2/controls/right_brake_ratio",
                ],
                [0.0, 0.0, 0.0],
            )
        park = next((action for action in actions if action.type == ActionType.SET_PARK_BRAKE), None)
        if park is not None:
            client.sendDREFs(["sim/flightmodel/controls/parkbrake"], [float(park.value)])

    def _apply_action(self, client: xpc.XPlaneConnect, action: Action) -> None:
        # 与 XPC 的唯一动作映射入口，便于后续统一审计和扩展
        if action.type == ActionType.SET_THROTTLE:
            client.sendCTRL([-998, -998, -998, float(action.value), -998, -998, -998])
            return
        if action.type == ActionType.SET_ROLL_CMD:
            # XPC CTRL packet order is [pitch, roll, yaw, throttle, gear, flaps, speedbrake]
            client.sendCTRL([-998, float(action.value) * self.roll_cmd_sign, -998, -998, -998, -998, -998])
            return
        if action.type == ActionType.SET_PITCH_CMD:
            client.sendCTRL([float(action.value) * self.pitch_cmd_sign, -998, -998, -998, -998, -998, -998])
            return
        if action.type == ActionType.SET_RUDDER_CMD:
            client.sendCTRL([-998, -998, float(action.value) * self.rudder_cmd_sign, -998, -998, -998, -998])
            return
        if action.type == ActionType.SET_SPEEDBRAKE:
            client.sendCTRL([-998, -998, -998, -998, -998, -998, float(action.value)])
            return
        if action.type == ActionType.SET_GEAR:
            client.sendCTRL([-998, -998, -998, -998, int(action.value), -998, -998])
            return
        if action.type == ActionType.SET_FLAPS:
            client.sendCTRL([-998, -998, -998, -998, -998, float(action.value), -998])
            return
        if action.type == ActionType.RELEASE_BRAKES:
            client.sendDREFs(
                [
                    "sim/flightmodel/controls/parkbrake",
                    "sim/cockpit2/controls/left_brake_ratio",
                    "sim/cockpit2/controls/right_brake_ratio",
                ],
                [0.0, 0.0, 0.0],
            )
            return
        if action.type == ActionType.SET_PARK_BRAKE:
            client.sendDREFs(["sim/flightmodel/controls/parkbrake"], [float(action.value)])
            return
        raise ValueError(f"Unsupported action type: {action.type}")
