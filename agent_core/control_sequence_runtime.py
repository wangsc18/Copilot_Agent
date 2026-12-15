from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from .control_authority import ControlRuntimeMode
from .control_sequence import (
    CONTROL_CHANNELS,
    PLAN_TICK_HZ,
    ControlSequencePlan,
    decode_control_plan,
    dequantize_controls,
    validate_control_plan,
)
from .copilot_core import Action, ActionPlan, ActionType, ControlMode


TICK_BOUNDARY_EPSILON_S = 1e-9


@dataclass(frozen=True)
class ControlTaskAuthorization:
    task_id: str
    description: str
    source: str
    created_at_s: float
    expires_at_s: float
    generation: int
    previous_description: str | None = None
    previous_plan: dict[str, Any] | None = None

    def is_valid(self, now_s: float | None = None) -> bool:
        return (time.time() if now_s is None else now_s) <= self.expires_at_s


@dataclass(frozen=True)
class ControlSequenceRuntimeEvent:
    status: str
    reason: str
    plan_id: str | None = None
    task_id: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    timestamp_s: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ControlSequenceRuntime:
    def __init__(
        self,
        *,
        write_action: Callable[[ActionPlan], dict[str, Any]],
        mode: ControlRuntimeMode | None = None,
        control_hz: float = PLAN_TICK_HZ,
        replan_lead_s: float = 3.0,
        grace_s: float = 0.5,
        on_event: Callable[[ControlSequenceRuntimeEvent], None] | None = None,
    ) -> None:
        self.write_action = write_action
        self.mode = mode or ControlRuntimeMode.from_env()
        if float(control_hz) != float(PLAN_TICK_HZ):
            raise ValueError(f"control_hz must match plan tick rate ({PLAN_TICK_HZ} Hz)")
        self.control_hz = float(PLAN_TICK_HZ)
        self.replan_lead_s = max(0.5, min(float(replan_lead_s), 4.0))
        self.grace_s = max(0.0, min(float(grace_s), 2.0))
        self._reason = "startup"
        self._listeners = [on_event] if on_event is not None else []
        self._lock = threading.RLock()
        self._authorization: ControlTaskAuthorization | None = None
        self._generation = 0
        self._active: ControlSequencePlan | None = None
        self._active_vectors: list[tuple[int, ...]] = []
        self._queued: ControlSequencePlan | None = None
        self._started_monotonic: float | None = None
        self._replan_emitted = False
        self._last_vector: tuple[int, ...] | None = None
        self._last_write_result: dict[str, Any] | None = None
        self._events: deque[ControlSequenceRuntimeEvent] = deque(maxlen=200)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="control_sequence_runtime")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.cancel("runtime_stopped", release_controls=False)

    def add_event_listener(self, listener: Callable[[ControlSequenceRuntimeEvent], None]) -> None:
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def authorize_task(self, description: str, *, source: str = "pilot", ttl_s: float = 300.0) -> ControlTaskAuthorization:
        now = time.time()
        with self._lock:
            previous = self._authorization
            previous_plan = None if self._active is None else self._active.to_dict()
            self._generation += 1
            authorization = ControlTaskAuthorization(
                task_id="task-" + uuid.uuid4().hex[:12],
                description=description.strip(),
                source=source,
                created_at_s=now,
                expires_at_s=now + max(10.0, float(ttl_s)),
                generation=self._generation,
                previous_description=None if previous is None else previous.description,
                previous_plan=previous_plan,
            )
            had_plan = self._active is not None
            self._authorization = authorization
        if had_plan:
            self.cancel(
                "task_replaced",
                event_task_id=None if previous is None else previous.task_id,
            )
        event_reason = "task_updated" if previous is not None else "task_authorized"
        self._emit("authorized", event_reason, task_id=authorization.task_id)
        return authorization

    def current_task(self) -> ControlTaskAuthorization | None:
        with self._lock:
            auth = self._authorization
            return auth if auth is not None and auth.is_valid() else None

    def authorize_and_submit(
        self,
        description: str,
        plan: ControlSequencePlan,
        *,
        source: str = "pilot",
        expected_current_generation: int | None,
        ttl_s: float = 300.0,
    ) -> dict[str, Any]:
        """Atomically replace the task only after the new plan is fully valid."""

        validate_control_plan(plan)
        vectors = decode_control_plan(plan)
        if self.mode == ControlRuntimeMode.MANUAL:
            return {"ok": False, "error": "control_mode_manual"}
        now = time.time()
        started = time.monotonic()
        with self._lock:
            previous_auth = self._authorization
            current_generation = (
                previous_auth.generation
                if previous_auth is not None and previous_auth.is_valid(now)
                else None
            )
            if expected_current_generation != current_generation:
                return {
                    "ok": False,
                    "error": "stale_task_generation",
                    "expected_generation": expected_current_generation,
                    "current_generation": current_generation,
                }
            previous_plan = self._active
            previous_plan_payload = (
                None if previous_plan is None else previous_plan.to_dict()
            )
            self._generation += 1
            authorization = ControlTaskAuthorization(
                task_id="task-" + uuid.uuid4().hex[:12],
                description=description.strip(),
                source=source,
                created_at_s=now,
                expires_at_s=now + max(10.0, float(ttl_s)),
                generation=self._generation,
                previous_description=(
                    None if previous_auth is None else previous_auth.description
                ),
                previous_plan=previous_plan_payload,
            )
            self._authorization = authorization
            self._active = plan
            self._active_vectors = vectors
            self._queued = None
            self._started_monotonic = started
            self._replan_emitted = False
            self._last_vector = None
            disposition = "replaced" if previous_plan is not None else "active"
            self._reason = f"plan_{disposition}"
        if previous_plan is not None:
            self._emit(
                "aborted",
                "task_replaced",
                plan_id=previous_plan.plan_id,
                task_id=None if previous_auth is None else previous_auth.task_id,
            )
        self._emit(
            "authorized",
            "task_updated" if previous_auth is not None else "task_authorized",
            task_id=authorization.task_id,
        )
        self._emit(
            "accepted",
            f"plan_{disposition}",
            plan_id=plan.plan_id,
            task_id=authorization.task_id,
            details={
                "disposition": disposition,
                "replaced_plan_id": (
                    None if previous_plan is None else previous_plan.plan_id
                ),
                "plan": plan.to_dict(),
            },
        )
        return {
            "ok": True,
            "accepted": True,
            "mode": self.mode.value,
            "disposition": disposition,
            "plan_id": plan.plan_id,
            "task_id": authorization.task_id,
            "task_generation": authorization.generation,
        }

    def submit(
        self,
        plan: ControlSequencePlan,
        *,
        expected_task_generation: int | None = None,
        predecessor_plan_id: str | None = None,
        replace_active: bool = False,
    ) -> dict[str, Any]:
        validate_control_plan(plan)
        with self._lock:
            auth = self._authorization
            if auth is None or not auth.is_valid():
                return {"ok": False, "error": "task_not_authorized"}
            if expected_task_generation is not None and expected_task_generation != auth.generation:
                return {"ok": False, "error": "stale_task_generation"}
            if predecessor_plan_id is not None:
                active_id = None if self._active is None else self._active.plan_id
                if predecessor_plan_id != active_id:
                    return {"ok": False, "error": "stale_predecessor_plan"}
            if self.mode == ControlRuntimeMode.MANUAL:
                return {"ok": False, "error": "control_mode_manual"}
            replaced_plan_id = None
            if self._active is None:
                self._activate(plan, time.monotonic())
                disposition = "active"
            elif replace_active:
                replaced_plan_id = self._active.plan_id
                self._queued = None
                self._activate(plan, time.monotonic())
                disposition = "replaced"
            else:
                self._queued = plan
                disposition = "queued"
            self._reason = f"plan_{disposition}"
        self._emit(
            "accepted",
            f"plan_{disposition}",
            plan_id=plan.plan_id,
            task_id=auth.task_id,
            details={
                "disposition": disposition,
                "replaced_plan_id": replaced_plan_id if disposition == "replaced" else None,
                "plan": plan.to_dict(),
            },
        )
        return {
            "ok": True,
            "accepted": True,
            "mode": self.mode.value,
            "disposition": disposition,
            "plan_id": plan.plan_id,
            "task_id": auth.task_id,
        }

    def request_cancel(self, source: str = "explicit") -> None:
        reason = f"explicit_cancel:{source}"
        self.cancel(reason)
        with self._lock:
            self._authorization = None
            self._reason = reason

    def cancel(
        self,
        reason: str,
        *,
        release_controls: bool = True,
        event_task_id: str | None = None,
    ) -> None:
        with self._lock:
            plan = self._active
            self._active = None
            self._active_vectors = []
            self._queued = None
            self._started_monotonic = None
            self._replan_emitted = False
            self._last_vector = None
        if plan is None:
            return
        if release_controls and self.mode == ControlRuntimeMode.ACTIVE:
            self._release_primary_axes()
        self._reason = reason
        self._emit(
            "aborted",
            reason,
            plan_id=plan.plan_id,
            task_id=event_task_id or self._task_id(),
        )

    def status(self) -> dict[str, Any]:
        with self._lock:
            auth = self._authorization
            active = self._active
            queued = self._queued
            return {
                "runtime_mode": self.mode.value,
                "authority": "agent_active" if active is not None and self.mode == ControlRuntimeMode.ACTIVE else self.mode.value,
                "reason": self._reason,
                "task": None if auth is None else {
                    "task_id": auth.task_id,
                    "description": auth.description,
                    "generation": auth.generation,
                    "expires_at_s": auth.expires_at_s,
                    "valid": auth.is_valid(),
                    "previous_description": auth.previous_description,
                    "previous_plan": auth.previous_plan,
                },
                "active_plan": None if active is None else active.to_dict(),
                "queued_plan_id": None if queued is None else queued.plan_id,
                "last_write_result": self._last_write_result,
                "last_event": None if not self._events else self._events[-1].to_dict(),
            }

    def drain_events(self) -> list[ControlSequenceRuntimeEvent]:
        with self._lock:
            events = list(self._events)
            self._events.clear()
            return events

    def _activate(self, plan: ControlSequencePlan, started: float) -> None:
        self._active = plan
        self._active_vectors = decode_control_plan(plan)
        self._started_monotonic = started
        self._replan_emitted = False
        self._last_vector = None

    def _run_loop(self) -> None:
        period = 1.0 / self.control_hz
        while not self._stop_event.is_set():
            tick = time.monotonic()
            try:
                self._tick(tick)
            except Exception as exc:
                self.cancel(f"runtime_error:{type(exc).__name__}")
                self._emit("failed", f"{type(exc).__name__}: {exc}")
            self._stop_event.wait(max(0.0, period - (time.monotonic() - tick)))

    def _tick(self, now_monotonic: float) -> None:
        with self._lock:
            plan = self._active
            if plan is None or self._started_monotonic is None:
                return
            auth = self._authorization
            if auth is None or not auth.is_valid():
                self.cancel("task_authorization_expired")
                return
            elapsed = max(0.0, now_monotonic - self._started_monotonic)
            duration_s = plan.duration_ticks / plan.tick_hz
            if plan.continue_after and not self._replan_emitted and elapsed >= max(0.0, duration_s - self.replan_lead_s):
                self._replan_emitted = True
                self._emit(
                    "replan_required",
                    "plan_near_boundary",
                    plan_id=plan.plan_id,
                    task_id=auth.task_id,
                    details={"task_generation": auth.generation, "deadline_monotonic": self._started_monotonic + duration_s + self.grace_s},
                )
            if elapsed >= duration_s:
                if self._queued is not None:
                    next_plan = self._queued
                    self._queued = None
                    self._activate(next_plan, now_monotonic)
                    self._emit("running", "queued_plan_started", plan_id=next_plan.plan_id, task_id=auth.task_id)
                    plan = next_plan
                    elapsed = 0.0
                elif not plan.continue_after:
                    completed_id = plan.plan_id
                    self._active = None
                    self._active_vectors = []
                    self._started_monotonic = None
                    self._release_primary_axes()
                    self._reason = "terminal_plan_completed"
                    self._emit("completed", "terminal_plan_completed", plan_id=completed_id, task_id=auth.task_id)
                    return
                elif elapsed > duration_s + self.grace_s:
                    self.cancel("planner_timeout")
                    self._emit("failed", "planner_timeout", plan_id=plan.plan_id, task_id=auth.task_id)
                    return
            source_index = min(
                int((elapsed + TICK_BOUNDARY_EPSILON_S) * plan.tick_hz),
                plan.duration_ticks - 1,
            )
            vector = self._active_vectors[source_index]
            self._last_vector = vector
            if self.mode == ControlRuntimeMode.ACTIVE:
                result = self._write_vector(vector)
                self._last_write_result = result
                if not result.get("ok"):
                    self.cancel("control_write_failed")
                    self._emit("failed", "control_write_failed", plan_id=plan.plan_id, task_id=auth.task_id, details={"result": result})

    def _write_vector(self, vector: tuple[int, ...]) -> dict[str, Any]:
        controls = dequantize_controls(vector)
        mapping = {
            "set_pitch_cmd": ActionType.SET_PITCH_CMD,
            "set_roll_cmd": ActionType.SET_ROLL_CMD,
            "set_rudder_cmd": ActionType.SET_RUDDER_CMD,
            "set_throttle": ActionType.SET_THROTTLE,
            "set_speedbrake": ActionType.SET_SPEEDBRAKE,
            "set_flaps": ActionType.SET_FLAPS,
            "set_gear": ActionType.SET_GEAR,
            "parkbrake": ActionType.SET_PARK_BRAKE,
        }
        actions = [
            Action(mapping[name], controls[name], "control_sequence")
            for name in CONTROL_CHANNELS
        ]
        return self.write_action(ActionPlan("control_sequence_runtime", ControlMode.SUPERVISED_AUTO, actions))

    def _release_primary_axes(self) -> None:
        if self.mode != ControlRuntimeMode.ACTIVE:
            return
        plan = ActionPlan(
            "control_sequence_handoff",
            ControlMode.SUPERVISED_AUTO,
            [
                Action(ActionType.SET_PITCH_CMD, 0.0, "handoff"),
                Action(ActionType.SET_ROLL_CMD, 0.0, "handoff"),
                Action(ActionType.SET_RUDDER_CMD, 0.0, "handoff"),
            ],
        )
        self._last_write_result = self.write_action(plan)

    def _task_id(self) -> str | None:
        return None if self._authorization is None else self._authorization.task_id

    def _emit(
        self,
        status: str,
        reason: str,
        *,
        plan_id: str | None = None,
        task_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        event = ControlSequenceRuntimeEvent(status, reason, plan_id, task_id, details or {})
        with self._lock:
            self._events.append(event)
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:
                pass
