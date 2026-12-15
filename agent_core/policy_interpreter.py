from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .aircraft_profile import DEFAULT_REACTIVE_POLICY_TUNING, ReactivePolicyTuning
from .control_sequence import (
    CHANNEL_LIMITS,
    CONTROL_CHANNELS,
    ControlVector,
    quantize_controls,
)
from .copilot_core import FlightSnapshot
from .flight_policy import (
    POLICY_TICK_HZ,
    PRIMARY_AXIS_CHANNELS,
    ExitCondition,
    FeedbackLaw,
    FlightPolicyPlan,
    PolicyStage,
)

SNAPSHOT_TIMESTAMP_EPSILON_S = 1e-6
TERMINAL_PRESERVE_CHANNELS = frozenset(CONTROL_CHANNELS[4:])


@dataclass(frozen=True)
class InterpreterFrame:
    status: str
    stage_index: int | None
    stage_name: str | None
    vector: ControlVector
    feedback: dict[str, Any]
    reason: str | None = None

    @property
    def terminal(self) -> bool:
        return self.status in {"completed", "failed"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "stage_index": self.stage_index,
            "stage_name": self.stage_name,
            "vector": list(self.vector),
            "feedback": self.feedback,
            "reason": self.reason,
        }


class PolicyInterpreter:
    """Pure deterministic interpreter shared by offline replay and policy QA.

    Each call to :meth:`step` represents one policy control tick. The class has no
    clock, thread, simulator write, or authorization side effects.
    """

    def __init__(
        self,
        policy: FlightPolicyPlan,
        tuning: ReactivePolicyTuning | None = None,
        *,
        control_hz: float = POLICY_TICK_HZ,
        initial_outputs: Mapping[str, Any] | Sequence[Any] | None = None,
    ) -> None:
        if not isinstance(policy, FlightPolicyPlan):
            raise TypeError("policy must be a FlightPolicyPlan")
        if float(control_hz) != float(policy.tick_hz):
            raise ValueError("control_hz must match the policy tick rate")
        self.policy = policy
        self.tuning = DEFAULT_REACTIVE_POLICY_TUNING if tuning is None else tuning
        if policy.tuning_id != self.tuning.tuning_id:
            raise ValueError(
                f"policy tuning {policy.tuning_id} does not match {self.tuning.tuning_id}"
            )
        self.control_hz = float(control_hz)
        self._seed_outputs = self._normalize_initial_outputs(initial_outputs)
        self.reset()

    def reset(self) -> None:
        self._status = "running"
        self._reason: str | None = None
        self._stage_index = 0
        self._stage_elapsed_ticks = 0
        self._condition_counts: dict[int, int] = {}
        self._condition_true_since: dict[int, float] = {}
        self._last_condition_snapshot_timestamp: float | None = None
        self._last_snapshot_timestamp: float | None = None
        self._pid_memory: dict[str, dict[str, float | None]] = {}
        self._last_outputs: dict[str, float] = dict(self._seed_outputs)
        self._last_vector: ControlVector | None = None
        self._last_frame: InterpreterFrame | None = None

    @staticmethod
    def _normalize_initial_outputs(
        outputs: Mapping[str, Any] | Sequence[Any] | None,
    ) -> dict[str, float]:
        if outputs is None:
            return {}
        if isinstance(outputs, Mapping):
            unknown = sorted(set(outputs) - set(CONTROL_CHANNELS))
            if unknown:
                raise ValueError(
                    "initial_outputs has unknown channels: " + ", ".join(unknown)
                )
            items = [(channel, outputs[channel]) for channel in CONTROL_CHANNELS if channel in outputs]
        elif isinstance(outputs, Sequence) and not isinstance(
            outputs, (str, bytes, bytearray)
        ):
            if len(outputs) != len(CONTROL_CHANNELS):
                raise ValueError(
                    f"initial_outputs must contain exactly {len(CONTROL_CHANNELS)} values"
                )
            items = list(zip(CONTROL_CHANNELS, outputs, strict=True))
        else:
            raise TypeError(
                "initial_outputs must be a control mapping or eight-value vector"
            )

        normalized: dict[str, float] = {}
        for channel, raw in items:
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise TypeError(f"initial_outputs.{channel} must be a finite number")
            value = float(raw)
            if not math.isfinite(value):
                raise ValueError(f"initial_outputs.{channel} must be a finite number")
            index = CONTROL_CHANNELS.index(channel)
            lo, hi = CHANNEL_LIMITS[index]
            minimum = lo / 100.0 if index < 6 else float(lo)
            maximum = hi / 100.0 if index < 6 else float(hi)
            if not minimum <= value <= maximum:
                raise ValueError(
                    f"initial_outputs.{channel} outside [{minimum},{maximum}]"
                )
            if index >= 6 and value not in {0.0, 1.0}:
                raise ValueError(f"initial_outputs.{channel} must be 0 or 1")
            normalized[channel] = value
        return normalized

    @property
    def status(self) -> str:
        return self._status

    @property
    def stage_index(self) -> int | None:
        return None if self._status != "running" else self._stage_index

    def step(self, snapshot: FlightSnapshot) -> InterpreterFrame:
        if self._status != "running":
            assert self._last_frame is not None
            return self._last_frame
        timestamp = float(snapshot.timestamp_s)
        if not math.isfinite(timestamp):
            return self._finish("failed", "state_timestamp_invalid", self.policy.on_timeout)
        if (
            self._last_snapshot_timestamp is not None
            and timestamp < self._last_snapshot_timestamp - SNAPSHOT_TIMESTAMP_EPSILON_S
        ):
            return self._finish("failed", "state_timestamp_regressed", self.policy.on_timeout)
        if (
            self._last_snapshot_timestamp is None
            or timestamp > self._last_snapshot_timestamp + SNAPSHOT_TIMESTAMP_EPSILON_S
        ):
            self._last_snapshot_timestamp = timestamp

        while self._status == "running":
            stage = self.policy.stages[self._stage_index]
            if stage.duration_ticks is not None:
                if self._stage_elapsed_ticks >= stage.duration_ticks:
                    terminal = self._advance_stage()
                    if terminal is not None:
                        return terminal
                    continue
            else:
                if self._conditions_satisfied(stage, snapshot):
                    terminal = self._advance_stage()
                    if terminal is not None:
                        return terminal
                    continue
                if (
                    stage.timeout_ticks is not None
                    and self._stage_elapsed_ticks >= stage.timeout_ticks
                ):
                    return self._finish("failed", "stage_timeout", self.policy.on_timeout)
            break

        stage = self.policy.stages[self._stage_index]
        try:
            vector, diagnostics = self._compute_vector(stage, snapshot)
        except (TypeError, ValueError) as exc:
            return self._finish(
                "failed",
                f"control_computation_failed: {type(exc).__name__}: {exc}",
                self.policy.on_timeout,
            )
        self._last_vector = vector
        self._stage_elapsed_ticks += 1
        frame = InterpreterFrame(
            status="running",
            stage_index=self._stage_index,
            stage_name=stage.name,
            vector=vector,
            feedback=diagnostics,
        )
        self._last_frame = frame
        return frame

    def replay(self, snapshots: list[FlightSnapshot]) -> list[InterpreterFrame]:
        frames: list[InterpreterFrame] = []
        for snapshot in snapshots:
            frame = self.step(snapshot)
            frames.append(frame)
            if frame.terminal:
                break
        return frames

    def _advance_stage(self) -> InterpreterFrame | None:
        next_index = self._stage_index + 1
        if next_index >= len(self.policy.stages):
            return self._finish("completed", "policy_completed", self.policy.on_complete)
        self._stage_index = next_index
        self._stage_elapsed_ticks = 0
        self._condition_counts = {}
        self._condition_true_since = {}
        self._last_condition_snapshot_timestamp = None
        self._pid_memory = {}
        return None

    def _finish(
        self,
        status: str,
        reason: str,
        requested_vector: ControlVector,
    ) -> InterpreterFrame:
        vector = requested_vector
        if self._last_vector is not None:
            values = list(requested_vector)
            for channel in TERMINAL_PRESERVE_CHANNELS:
                index = CONTROL_CHANNELS.index(channel)
                values[index] = self._last_vector[index]
            vector = tuple(values)  # type: ignore[assignment]
        self._status = status
        self._reason = reason
        self._last_vector = vector
        frame = InterpreterFrame(
            status=status,
            stage_index=None,
            stage_name=None,
            vector=vector,
            feedback={},
            reason=reason,
        )
        self._last_frame = frame
        return frame

    def _conditions_satisfied(self, stage: PolicyStage, snapshot: FlightSnapshot) -> bool:
        timestamp = float(snapshot.timestamp_s)
        is_new_snapshot = (
            self._last_condition_snapshot_timestamp is None
            or timestamp
            > self._last_condition_snapshot_timestamp + SNAPSHOT_TIMESTAMP_EPSILON_S
        )
        if is_new_snapshot:
            self._last_condition_snapshot_timestamp = timestamp
        reached: list[bool] = []
        for index, condition in enumerate(stage.conditions):
            is_true = self._condition_true(condition, snapshot)
            count = self._condition_counts.get(index, 0)
            if is_new_snapshot:
                if is_true:
                    if count == 0:
                        self._condition_true_since[index] = timestamp
                    count += 1
                else:
                    count = 0
                    self._condition_true_since.pop(index, None)
                self._condition_counts[index] = count
            true_since = self._condition_true_since.get(index)
            required_duration_s = max(
                0.0, (condition.stable_ticks - 1) / self.control_hz
            )
            reached.append(
                count >= 1
                and true_since is not None
                and timestamp - true_since + SNAPSHOT_TIMESTAMP_EPSILON_S
                >= required_duration_s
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
            bounded_desired = max(axis_limits.minimum, min(axis_limits.maximum, desired))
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
                    channel, float(law.value), snapshot, None
                )
                raw_controls[channel] = (
                    int(output) if channel in {"set_gear", "parkbrake"} else output
                )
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
                or float(snapshot.timestamp_s)
                > float(previous_sample_timestamp) + SNAPSHOT_TIMESTAMP_EPSILON_S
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
                    "slew_rate": self._effective_slew(channel, law.slew_rate),
                }
                continue

            sample_dt: float | None = None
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
            unconstrained = (
                law.bias
                + law.kp * error
                + law.ki * candidate_integral
                + law.kd * derivative
            )
            saturated = max(law.output_min, min(law.output_max, unconstrained))
            pushes_high = unconstrained > law.output_max and law.ki * error > 0.0
            pushes_low = unconstrained < law.output_min and law.ki * error < 0.0
            integral = previous_integral if pushes_high or pushes_low else candidate_integral
            if integral != candidate_integral:
                unconstrained = (
                    law.bias + law.kp * error + law.ki * integral + law.kd * derivative
                )
                saturated = max(law.output_min, min(law.output_max, unconstrained))
            output, slew_rate, bounded_desired = self._apply_slew(
                channel, saturated, snapshot, law.slew_rate
            )
            memory["integral"] = integral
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
                "new_snapshot": True,
                "sample_dt": sample_dt,
                "desired_output": saturated,
                "bounded_desired_output": bounded_desired,
                "output": output,
                "slew_rate": slew_rate,
            }
        return quantize_controls(raw_controls), diagnostics

    def _effective_slew(self, channel: str, explicit_rate: float | None) -> float | None:
        configured = self.tuning.axis_slew_limits_per_s.get(channel)
        if configured is None:
            return explicit_rate
        if explicit_rate is None:
            return configured
        return min(explicit_rate, configured)
