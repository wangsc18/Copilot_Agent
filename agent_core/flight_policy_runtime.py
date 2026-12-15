from __future__ import annotations

import math
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from typing import Any

from .aircraft_profile import DEFAULT_REACTIVE_POLICY_TUNING, ReactivePolicyTuning
from .control_authority import ControlRuntimeMode
from .control_sequence import (
    CONTROL_CHANNELS,
    ControlVector,
    dequantize_controls,
    quantize_controls,
)
from .control_sequence_runtime import (
    ControlSequenceRuntimeEvent,
    ControlTaskAuthorization,
)
from .copilot_core import Action, ActionPlan, ActionType, ControlMode, FlightSnapshot
from .flight_policy import (
    POLICY_TICK_HZ,
    PRIMARY_AXIS_CHANNELS,
    ExitCondition,
    FeedbackLaw,
    FlightPolicyPlan,
    PolicyStage,
)

SNAPSHOT_TIMESTAMP_EPSILON_S = 1e-6
MAX_FUTURE_STATE_SKEW_S = 0.5
TERMINAL_WRITE_CHANNELS = tuple(CONTROL_CHANNELS[:4])
TERMINAL_PRESERVE_CHANNELS = (
    "set_speedbrake",
    "set_flaps",
    "set_gear",
    "parkbrake",
)


class FlightPolicyRuntime:
    """Cooperative, bounded policy interpreter. It never executes model-authored Python."""

    def __init__(
        self,
        *,
        read_state: Callable[[], FlightSnapshot | None],
        write_action: Callable[[ActionPlan], dict[str, Any]],
        mode: ControlRuntimeMode | None = None,
        control_hz: float = POLICY_TICK_HZ,
        max_state_age_s: float | None = None,
        tuning: ReactivePolicyTuning | None = None,
        on_event: Callable[[ControlSequenceRuntimeEvent], None] | None = None,
    ) -> None:
        if float(control_hz) != float(POLICY_TICK_HZ):
            raise ValueError(f"control_hz must match policy tick rate ({POLICY_TICK_HZ} Hz)")
        self.read_state = read_state
        self.write_action = write_action
        self.mode = mode or ControlRuntimeMode.from_env()
        self.tuning = DEFAULT_REACTIVE_POLICY_TUNING if tuning is None else tuning
        self.control_hz = float(POLICY_TICK_HZ)
        configured_state_age = (
            self.tuning.max_state_age_s
            if max_state_age_s is None
            else float(max_state_age_s)
        )
        self.max_state_age_s = max(0.1, min(configured_state_age, 10.0))
        self._listeners = [on_event] if on_event is not None else []
        self._lock = threading.RLock()
        self._authorization: ControlTaskAuthorization | None = None
        self._generation = 0
        self._active: FlightPolicyPlan | None = None
        self._stage_index = 0
        self._stage_started_monotonic: float | None = None
        self._policy_started_monotonic: float | None = None
        self._condition_counts: dict[int, int] = {}
        self._condition_true_since: dict[int, float] = {}
        self._last_condition_snapshot_timestamp: float | None = None
        self._last_snapshot_timestamp: float | None = None
        self._pid_memory: dict[str, dict[str, float | None]] = {}
        self._last_outputs: dict[str, float] = {}
        self._last_vector: ControlVector | None = None
        self._last_write_result: dict[str, Any] | None = None
        self._last_frame: dict[str, Any] | None = None
        self._last_tick_duration_ms = 0.0
        self._deadline_misses = 0
        self._last_listener_error: str | None = None
        self._reason = "startup"
        self._events: deque[ControlSequenceRuntimeEvent] = deque(maxlen=200)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="flight_policy_runtime")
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

    def authorize_task(
        self,
        description: str,
        *,
        source: str = "pilot",
        ttl_s: float = 300.0,
    ) -> ControlTaskAuthorization:
        now = time.time()
        with self._lock:
            previous = self._authorization
            previous_policy = self._active
            previous_plan = None if previous_policy is None else previous_policy.to_dict()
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
            self._authorization = authorization
            if previous_policy is not None:
                self._clear_active()
                self._reason = "task_replaced"
        if previous_policy is not None:
            if self.mode == ControlRuntimeMode.ACTIVE:
                self._release_primary_axes()
            self._emit(
                "aborted",
                "task_replaced",
                plan_id=previous_policy.plan_id,
                task_id=None if previous is None else previous.task_id,
            )
        self._emit(
            "authorized",
            "task_updated" if previous is not None else "task_authorized",
            task_id=authorization.task_id,
        )
        return authorization

    def current_task(self) -> ControlTaskAuthorization | None:
        with self._lock:
            authorization = self._authorization
            return authorization if authorization is not None and authorization.is_valid() else None

    def authorize_and_submit(
        self,
        description: str,
        policy: FlightPolicyPlan,
        *,
        source: str = "pilot",
        expected_current_generation: int | None,
        ttl_s: float = 300.0,
    ) -> dict[str, Any]:
        """Atomically install a validated policy and its task authorization."""

        if not isinstance(policy, FlightPolicyPlan):
            raise TypeError("policy must be a FlightPolicyPlan")
        if policy.tuning_id != self.tuning.tuning_id:
            return {
                "ok": False,
                "error": "policy_tuning_mismatch",
                "policy_tuning_id": policy.tuning_id,
                "runtime_tuning_id": self.tuning.tuning_id,
            }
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
            previous_policy = self._active
            previous_policy_payload = (
                None if previous_policy is None else previous_policy.to_dict()
            )
            previous_outputs = dict(self._last_outputs)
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
                previous_plan=previous_policy_payload,
            )
            self._authorization = authorization
            self._activate(policy, started)
            if previous_policy is not None:
                self._last_outputs = previous_outputs
            disposition = "replaced" if previous_policy is not None else "active"
            self._reason = f"policy_{disposition}"
        if previous_policy is not None:
            self._emit(
                "aborted",
                "task_replaced",
                plan_id=previous_policy.plan_id,
                task_id=None if previous_auth is None else previous_auth.task_id,
            )
        self._emit(
            "authorized",
            "task_updated" if previous_auth is not None else "task_authorized",
            task_id=authorization.task_id,
        )
        self._emit(
            "accepted",
            f"policy_{disposition}",
            plan_id=policy.plan_id,
            task_id=authorization.task_id,
            details={
                "backend": "reactive_policy",
                "reactive_tuning_id": self.tuning.tuning_id,
                "disposition": disposition,
                "replaced_plan_id": (
                    None if previous_policy is None else previous_policy.plan_id
                ),
                "plan": policy.to_dict(),
            },
        )
        return {
            "ok": True,
            "accepted": True,
            "mode": self.mode.value,
            "backend": "reactive_policy",
            "reactive_tuning_id": self.tuning.tuning_id,
            "disposition": disposition,
            "plan_id": policy.plan_id,
            "task_id": authorization.task_id,
            "task_generation": authorization.generation,
        }

    def submit(
        self,
        policy: FlightPolicyPlan,
        *,
        expected_task_generation: int | None = None,
        predecessor_plan_id: str | None = None,
        replace_active: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(policy, FlightPolicyPlan):
            raise TypeError("policy must be a FlightPolicyPlan")
        if policy.tuning_id != self.tuning.tuning_id:
            return {
                "ok": False,
                "error": "policy_tuning_mismatch",
                "policy_tuning_id": policy.tuning_id,
                "runtime_tuning_id": self.tuning.tuning_id,
            }
        with self._lock:
            authorization = self._authorization
            if authorization is None or not authorization.is_valid():
                return {"ok": False, "error": "task_not_authorized"}
            if expected_task_generation is not None and expected_task_generation != authorization.generation:
                return {"ok": False, "error": "stale_task_generation"}
            active_id = None if self._active is None else self._active.plan_id
            if predecessor_plan_id is not None and predecessor_plan_id != active_id:
                return {"ok": False, "error": "stale_predecessor_plan"}
            if self.mode == ControlRuntimeMode.MANUAL:
                return {"ok": False, "error": "control_mode_manual"}
            if self._active is not None and not replace_active:
                return {"ok": False, "error": "policy_already_active"}
            replaced_plan_id = active_id
            previous_outputs = dict(self._last_outputs)
            self._activate(policy, time.monotonic())
            if replaced_plan_id is not None:
                self._last_outputs = previous_outputs
            disposition = "replaced" if replaced_plan_id is not None else "active"
            self._reason = f"policy_{disposition}"
        self._emit(
            "accepted",
            f"policy_{disposition}",
            plan_id=policy.plan_id,
            task_id=authorization.task_id,
            details={
                "backend": "reactive_policy",
                "reactive_tuning_id": self.tuning.tuning_id,
                "disposition": disposition,
                "replaced_plan_id": replaced_plan_id,
                "plan": policy.to_dict(),
            },
        )
        return {
            "ok": True,
            "accepted": True,
            "mode": self.mode.value,
            "backend": "reactive_policy",
            "reactive_tuning_id": self.tuning.tuning_id,
            "disposition": disposition,
            "plan_id": policy.plan_id,
            "task_id": authorization.task_id,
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
            policy = self._active
            self._clear_active()
        if policy is None:
            return
        if release_controls and self.mode == ControlRuntimeMode.ACTIVE:
            self._release_primary_axes()
        self._reason = reason
        self._emit(
            "aborted",
            reason,
            plan_id=policy.plan_id,
            task_id=event_task_id or self._task_id(),
        )

    def status(self) -> dict[str, Any]:
        with self._lock:
            authorization = self._authorization
            active = self._active
            active_payload = None if active is None else active.to_dict()
            return {
                "backend": "reactive_policy",
                "reactive_tuning_id": self.tuning.tuning_id,
                "runtime_mode": self.mode.value,
                "authority": (
                    "agent_active"
                    if active is not None and self.mode == ControlRuntimeMode.ACTIVE
                    else self.mode.value
                ),
                "reason": self._reason,
                "task": None if authorization is None else {
                    "task_id": authorization.task_id,
                    "description": authorization.description,
                    "generation": authorization.generation,
                    "expires_at_s": authorization.expires_at_s,
                    "valid": authorization.is_valid(),
                    "previous_description": authorization.previous_description,
                    "previous_plan": authorization.previous_plan,
                },
                "active_plan": active_payload,
                "active_artifact": active_payload,
                "active_stage_index": None if active is None else self._stage_index,
                "active_stage_name": (
                    None if active is None else active.stages[self._stage_index].name
                ),
                "queued_plan_id": None,
                "last_vector": None if self._last_vector is None else list(self._last_vector),
                "last_frame": self._last_frame,
                "last_write_result": self._last_write_result,
                "last_tick_duration_ms": self._last_tick_duration_ms,
                "deadline_misses": self._deadline_misses,
                "last_listener_error": self._last_listener_error,
                "last_event": None if not self._events else self._events[-1].to_dict(),
            }

    def drain_events(self) -> list[ControlSequenceRuntimeEvent]:
        with self._lock:
            events = list(self._events)
            self._events.clear()
            return events

    def _activate(self, policy: FlightPolicyPlan, started: float) -> None:
        self._active = policy
        self._stage_index = 0
        self._stage_started_monotonic = started
        self._policy_started_monotonic = started
        self._condition_counts = {}
        self._condition_true_since = {}
        self._last_condition_snapshot_timestamp = None
        self._last_snapshot_timestamp = None
        self._pid_memory = {}
        self._last_outputs = {}
        self._last_vector = None

    def _clear_active(self) -> None:
        self._active = None
        self._stage_index = 0
        self._stage_started_monotonic = None
        self._policy_started_monotonic = None
        self._condition_counts = {}
        self._condition_true_since = {}
        self._last_condition_snapshot_timestamp = None
        self._last_snapshot_timestamp = None
        self._pid_memory = {}
        self._last_outputs = {}
        self._last_vector = None

    def _run_loop(self) -> None:
        period = 1.0 / self.control_hz
        while not self._stop_event.is_set():
            tick_started = time.monotonic()
            try:
                self._tick(tick_started)
            except Exception as exc:  # noqa: BLE001 - runtime boundary must contain policy failures
                active_id = None if self._active is None else self._active.plan_id
                task_id = self._task_id()
                self.cancel(f"runtime_error:{type(exc).__name__}")
                self._emit(
                    "failed",
                    f"{type(exc).__name__}: {exc}",
                    plan_id=active_id,
                    task_id=task_id,
                )
            duration = time.monotonic() - tick_started
            self._last_tick_duration_ms = duration * 1000.0
            if duration > period:
                self._deadline_misses += 1
            self._stop_event.wait(max(0.0, period - duration))

    def _tick(self, now_monotonic: float) -> None:
        with self._lock:
            policy = self._active
            if policy is None or self._stage_started_monotonic is None:
                return
            authorization = self._authorization
            if authorization is None or not authorization.is_valid():
                self.cancel("task_authorization_expired")
                return
            snapshot = self.read_state()
            if snapshot is None:
                self._fail_active("state_unavailable")
                return
            snapshot_timestamp = float(snapshot.timestamp_s)
            if not math.isfinite(snapshot_timestamp):
                self._fail_active(
                    "state_timestamp_invalid",
                    details={"snapshot_timestamp_s": snapshot.timestamp_s},
                )
                return
            now_wall = time.time()
            future_skew = snapshot_timestamp - now_wall
            if future_skew > MAX_FUTURE_STATE_SKEW_S:
                self._fail_active(
                    "state_timestamp_future",
                    details={
                        "snapshot_timestamp_s": snapshot_timestamp,
                        "future_skew_s": future_skew,
                        "maximum_future_skew_s": MAX_FUTURE_STATE_SKEW_S,
                    },
                )
                return
            if (
                self._last_snapshot_timestamp is not None
                and snapshot_timestamp < self._last_snapshot_timestamp - SNAPSHOT_TIMESTAMP_EPSILON_S
            ):
                self._fail_active(
                    "state_timestamp_regressed",
                    details={
                        "snapshot_timestamp_s": snapshot_timestamp,
                        "previous_snapshot_timestamp_s": self._last_snapshot_timestamp,
                    },
                )
                return
            if (
                self._last_snapshot_timestamp is None
                or snapshot_timestamp > self._last_snapshot_timestamp + SNAPSHOT_TIMESTAMP_EPSILON_S
            ):
                self._last_snapshot_timestamp = snapshot_timestamp
            state_age = max(0.0, now_wall - snapshot_timestamp)
            if state_age > self.max_state_age_s:
                self._fail_active(
                    "state_stale",
                    details={"state_age_s": state_age, "max_state_age_s": self.max_state_age_s},
                )
                return

            while self._active is policy:
                stage = policy.stages[self._stage_index]
                elapsed_ticks = int(
                    max(0.0, now_monotonic - self._stage_started_monotonic) * policy.tick_hz + 1e-9
                )
                if stage.duration_ticks is not None:
                    if elapsed_ticks >= stage.duration_ticks:
                        if not self._advance_stage(policy, now_monotonic, authorization.task_id):
                            return
                        continue
                else:
                    if self._conditions_satisfied(stage, snapshot):
                        if not self._advance_stage(policy, now_monotonic, authorization.task_id):
                            return
                        continue
                    if stage.timeout_ticks is not None and elapsed_ticks >= stage.timeout_ticks:
                        self._finish_with_vector(
                            policy,
                            policy.on_timeout,
                            status="failed",
                            reason="stage_timeout",
                            task_id=authorization.task_id,
                            details={"stage_index": self._stage_index, "stage_name": stage.name},
                        )
                        return
                break

            if self._active is not policy:
                return
            stage = policy.stages[self._stage_index]
            vector, diagnostics = self._compute_vector(stage, snapshot)
            self._last_vector = vector
            self._last_frame = {
                "timestamp_s": time.time(),
                "snapshot_timestamp_s": snapshot.timestamp_s,
                "state_age_s": state_age,
                "stage_index": self._stage_index,
                "stage_name": stage.name,
                "vector": list(vector),
                "feedback": diagnostics,
            }
            if self.mode == ControlRuntimeMode.ACTIVE:
                result = self._write_vector(vector, reason="flight_policy")
                self._last_write_result = result
                if not result.get("ok"):
                    self._fail_active("control_write_failed", details={"result": result})

    def _conditions_satisfied(self, stage: PolicyStage, snapshot: FlightSnapshot) -> bool:
        snapshot_timestamp = float(snapshot.timestamp_s)
        is_new_snapshot = (
            self._last_condition_snapshot_timestamp is None
            or snapshot_timestamp > self._last_condition_snapshot_timestamp + SNAPSHOT_TIMESTAMP_EPSILON_S
        )
        if is_new_snapshot:
            self._last_condition_snapshot_timestamp = snapshot_timestamp
        reached: list[bool] = []
        for index, condition in enumerate(stage.conditions):
            is_true = self._condition_true(condition, snapshot)
            count = self._condition_counts.get(index, 0)
            if is_new_snapshot:
                if is_true:
                    if count == 0:
                        self._condition_true_since[index] = snapshot_timestamp
                    count += 1
                else:
                    count = 0
                    self._condition_true_since.pop(index, None)
                self._condition_counts[index] = count
            true_since = self._condition_true_since.get(index)
            required_duration_s = max(0.0, (condition.stable_ticks - 1) / self.control_hz)
            reached.append(
                count >= 1
                and true_since is not None
                and snapshot_timestamp - true_since + SNAPSHOT_TIMESTAMP_EPSILON_S >= required_duration_s
            )
        return all(reached) if stage.condition_mode == "all" else any(reached)

    @staticmethod
    def _condition_true(condition: ExitCondition, snapshot: FlightSnapshot) -> bool:
        raw = getattr(snapshot, condition.state)
        if raw is None:
            return False
        observed = float(raw)
        if condition.op == "gte":
            return observed >= condition.value
        if condition.op == "lte":
            return observed <= condition.value
        if condition.op == "gt":
            return observed > condition.value
        if condition.op == "lt":
            return observed < condition.value
        if condition.op == "within":
            assert condition.tolerance is not None
            error = (
                (condition.value - observed + 540.0) % 360.0 - 180.0
                if condition.state == "heading_true_deg"
                else condition.value - observed
            )
            return abs(error) <= condition.tolerance
        raise AssertionError(f"validated condition has unsupported op: {condition.op}")

    @staticmethod
    def _apply_deadband(error: float, deadband: float) -> float:
        magnitude = abs(error)
        if magnitude <= deadband:
            return 0.0
        return math.copysign(magnitude - deadband, error)

    def _initial_output(self, channel: str, snapshot: FlightSnapshot) -> float:
        if channel in PRIMARY_AXIS_CHANNELS:
            return 0.0
        state_fields = {
            "set_throttle": ("throttle_cmd", "throttle_used_ratio"),
            "set_speedbrake": ("speedbrake_ratio",),
            "set_flaps": ("flaps_ratio",),
        }
        for state_field in state_fields.get(channel, ()):
            value = getattr(snapshot, state_field, None)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                initial = float(value)
                limits = self.tuning.axis_output_limits.get(channel)
                if limits is not None:
                    initial = max(limits.minimum, min(limits.maximum, initial))
                return initial
        return 0.0

    def _apply_slew(
        self,
        channel: str,
        desired: float,
        snapshot: FlightSnapshot,
        explicit_rate: float | None,
    ) -> tuple[float, float | None, float]:
        axis_slew_limit = self.tuning.axis_slew_limits_per_s.get(channel)
        if axis_slew_limit is None:
            slew_rate = explicit_rate
        elif explicit_rate is None:
            slew_rate = axis_slew_limit
        else:
            slew_rate = min(explicit_rate, axis_slew_limit)
        bounded_desired = desired
        axis_limits = self.tuning.axis_output_limits.get(channel)
        if axis_limits is not None:
            bounded_desired = max(
                axis_limits.minimum,
                min(axis_limits.maximum, desired),
            )
        previous_output = self._last_outputs.get(channel)
        if previous_output is None:
            previous_output = self._initial_output(channel, snapshot)
        output = bounded_desired
        if slew_rate is not None:
            maximum_delta = slew_rate / self.control_hz
            output = max(
                previous_output - maximum_delta,
                min(previous_output + maximum_delta, bounded_desired),
            )
        self._last_outputs[channel] = output
        return output, slew_rate, bounded_desired

    def _compute_vector(
        self,
        stage: PolicyStage,
        snapshot: FlightSnapshot,
    ) -> tuple[ControlVector, dict[str, Any]]:
        raw_controls: dict[str, float | int] = {}
        diagnostics: dict[str, Any] = {}
        for channel in CONTROL_CHANNELS:
            law = stage.controls[channel]
            if not isinstance(law, FeedbackLaw):
                output, slew_rate, bounded_desired = self._apply_slew(
                    channel,
                    float(law.value),
                    snapshot,
                    None,
                )
                raw_controls[channel] = int(output) if channel in {"set_gear", "parkbrake"} else output
                if slew_rate is not None:
                    diagnostics[channel] = {
                        "kind": "constant",
                        "desired_output": float(law.value),
                        "bounded_desired_output": bounded_desired,
                        "output": output,
                        "slew_rate": slew_rate,
                    }
                continue
            observed_raw = getattr(snapshot, law.state)
            if observed_raw is None:
                raise ValueError(f"state field unavailable for feedback: {law.state}")
            observed = float(observed_raw)
            raw_error = law.target - observed
            if law.error_mode == "circular_deg":
                raw_error = (raw_error + 540.0) % 360.0 - 180.0
            error = self._apply_deadband(raw_error, law.deadband)
            memory = self._pid_memory.setdefault(
                channel,
                {
                    "integral": 0.0,
                    "previous_error": None,
                    "previous_sample_timestamp": None,
                    "derivative": 0.0,
                },
            )
            previous_error = memory["previous_error"]
            previous_integral = float(memory["integral"] or 0.0)
            previous_sample_timestamp = memory["previous_sample_timestamp"]
            is_new_snapshot = (
                previous_sample_timestamp is None
                or float(snapshot.timestamp_s) > float(previous_sample_timestamp) + SNAPSHOT_TIMESTAMP_EPSILON_S
            )
            if not is_new_snapshot and channel in self._last_outputs:
                output = self._last_outputs[channel]
                raw_controls[channel] = output
                diagnostics[channel] = {
                    "state": law.state,
                    "observed": observed,
                    "target": law.target,
                    "raw_error": raw_error,
                    "error": error,
                    "deadband": law.deadband,
                    "integral": previous_integral,
                    "derivative": float(memory["derivative"] or 0.0),
                    "new_snapshot": False,
                    "sample_dt": None,
                    "held_previous_output": True,
                    "output": output,
                    "slew_rate": (
                        min(law.slew_rate, self.tuning.axis_slew_limits_per_s[channel])
                        if law.slew_rate is not None
                        and channel in self.tuning.axis_slew_limits_per_s
                        else law.slew_rate
                        or self.tuning.axis_slew_limits_per_s.get(channel)
                    ),
                }
                continue
            sample_dt = None
            if is_new_snapshot:
                if previous_sample_timestamp is None or previous_error is None:
                    derivative = 0.0
                    integration_dt = 0.0
                else:
                    raw_dt = float(snapshot.timestamp_s) - float(previous_sample_timestamp)
                    integration_dt = max(0.0, min(raw_dt, 2.0))
                    derivative = (
                        (error - float(previous_error)) / integration_dt
                        if integration_dt > 1e-6
                        else 0.0
                    )
                    sample_dt = integration_dt
                candidate_integral = max(
                    -law.integral_limit,
                    min(law.integral_limit, previous_integral + error * integration_dt),
                )
            else:
                derivative = 0.0
                candidate_integral = previous_integral
            unconstrained = law.bias + law.kp * error + law.ki * candidate_integral + law.kd * derivative
            saturated = max(law.output_min, min(law.output_max, unconstrained))
            pushes_high = unconstrained > law.output_max and law.ki * error > 0.0
            pushes_low = unconstrained < law.output_min and law.ki * error < 0.0
            integral = previous_integral if pushes_high or pushes_low else candidate_integral
            if integral != candidate_integral:
                unconstrained = law.bias + law.kp * error + law.ki * integral + law.kd * derivative
                saturated = max(law.output_min, min(law.output_max, unconstrained))
            output, slew_rate, bounded_desired = self._apply_slew(
                channel,
                saturated,
                snapshot,
                law.slew_rate,
            )
            memory["integral"] = integral
            if is_new_snapshot:
                memory["previous_error"] = error
                memory["previous_sample_timestamp"] = float(snapshot.timestamp_s)
                memory["derivative"] = derivative
            raw_controls[channel] = output
            diagnostics[channel] = {
                "state": law.state,
                "observed": observed,
                "target": law.target,
                "raw_error": raw_error,
                "error": error,
                "deadband": law.deadband,
                "integral": integral,
                "derivative": derivative,
                "new_snapshot": is_new_snapshot,
                "sample_dt": sample_dt,
                "desired_output": saturated,
                "bounded_desired_output": bounded_desired,
                "output": output,
                "slew_rate": slew_rate,
            }
        return quantize_controls(raw_controls), diagnostics

    def _advance_stage(
        self,
        policy: FlightPolicyPlan,
        now_monotonic: float,
        task_id: str,
    ) -> bool:
        completed_stage = policy.stages[self._stage_index]
        next_index = self._stage_index + 1
        if next_index >= len(policy.stages):
            self._finish_with_vector(
                policy,
                policy.on_complete,
                status="completed",
                reason="policy_completed",
                task_id=task_id,
                details={"completed_stage": completed_stage.name},
            )
            return False
        self._stage_index = next_index
        self._stage_started_monotonic = now_monotonic
        self._condition_counts = {}
        self._condition_true_since = {}
        self._last_condition_snapshot_timestamp = None
        self._pid_memory = {}
        self._emit(
            "running",
            "stage_advanced",
            plan_id=policy.plan_id,
            task_id=task_id,
            details={
                "completed_stage": completed_stage.name,
                "stage_index": next_index,
                "stage_name": policy.stages[next_index].name,
            },
        )
        return True

    def _finish_with_vector(
        self,
        policy: FlightPolicyPlan,
        vector: ControlVector,
        *,
        status: str,
        reason: str,
        task_id: str,
        details: dict[str, Any],
    ) -> None:
        requested_vector = vector
        if self._last_vector is not None:
            preserved = list(vector)
            for channel in TERMINAL_PRESERVE_CHANNELS:
                index = CONTROL_CHANNELS.index(channel)
                preserved[index] = self._last_vector[index]
            vector = tuple(preserved)
        result: dict[str, Any] | None = None
        if self.mode == ControlRuntimeMode.ACTIVE:
            result = self._write_vector(
                requested_vector,
                reason=reason,
                channels=TERMINAL_WRITE_CHANNELS,
            )
            self._last_write_result = result
        self._last_vector = vector
        self._active = None
        self._stage_started_monotonic = None
        self._policy_started_monotonic = None
        self._condition_counts = {}
        self._condition_true_since = {}
        self._last_condition_snapshot_timestamp = None
        self._pid_memory = {}
        self._reason = reason
        event_details = {
            **details,
            "terminal_vector": list(vector),
            "terminal_write_channels": list(TERMINAL_WRITE_CHANNELS),
            "preserved_channels": list(TERMINAL_PRESERVE_CHANNELS),
        }
        if requested_vector != vector:
            event_details["requested_terminal_vector"] = list(requested_vector)
        if result is not None:
            event_details["write_result"] = result
            if not result.get("ok"):
                status = "failed"
                reason = "terminal_write_failed"
                self._reason = reason
        self._emit(status, reason, plan_id=policy.plan_id, task_id=task_id, details=event_details)

    def _fail_active(self, reason: str, *, details: dict[str, Any] | None = None) -> None:
        policy = self._active
        if policy is None:
            return
        task_id = self._task_id()
        self._finish_with_vector(
            policy,
            policy.on_timeout,
            status="failed",
            reason=reason,
            task_id=task_id or "",
            details=details or {},
        )

    def _write_vector(
        self,
        vector: ControlVector,
        *,
        reason: str,
        channels: tuple[str, ...] = CONTROL_CHANNELS,
    ) -> dict[str, Any]:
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
        actions = [Action(mapping[name], controls[name], reason) for name in channels]
        return self.write_action(ActionPlan("flight_policy_runtime", ControlMode.SUPERVISED_AUTO, actions))

    def _release_primary_axes(self) -> None:
        if self.mode != ControlRuntimeMode.ACTIVE:
            return
        self._last_write_result = self.write_action(
            ActionPlan(
                "flight_policy_handoff",
                ControlMode.SUPERVISED_AUTO,
                [
                    Action(ActionType.SET_PITCH_CMD, 0.0, "handoff"),
                    Action(ActionType.SET_ROLL_CMD, 0.0, "handoff"),
                    Action(ActionType.SET_RUDDER_CMD, 0.0, "handoff"),
                ],
            )
        )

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
            except Exception as exc:  # noqa: BLE001 - listeners cannot stop the control loop
                self._last_listener_error = f"{type(exc).__name__}: {exc}"
