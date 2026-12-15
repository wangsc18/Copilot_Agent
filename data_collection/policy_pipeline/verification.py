from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from agent_core.aircraft_profile import (
    DEFAULT_REACTIVE_POLICY_TUNING,
    ReactivePolicyTuning,
)
from agent_core.control_sequence import (
    CHANNEL_LIMITS,
    CONTROL_CHANNELS,
    ControlVector,
    quantize_controls,
    validate_control_vector,
)
from agent_core.copilot_core import FlightSnapshot
from agent_core.flight_policy import parse_flight_policy
from agent_core.policy_interpreter import PolicyInterpreter

from .records import PolicyFitMetrics


@dataclass(frozen=True)
class PolicyVerificationResult:
    valid: bool
    metrics: PolicyFitMetrics | None
    predicted_vectors: tuple[ControlVector, ...]
    rejection_reasons: tuple[str, ...]
    diagnostics: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "metrics": None if self.metrics is None else self.metrics.to_dict(),
            "predicted_vectors": [list(vector) for vector in self.predicted_vectors],
            "rejection_reasons": list(self.rejection_reasons),
            "diagnostics": dict(self.diagnostics),
        }


def _reference_vector(raw: Mapping[str, Any] | Sequence[int]) -> ControlVector:
    if isinstance(raw, Mapping):
        values = raw.get("controls")
        if isinstance(values, Mapping):
            raw = values
        return quantize_controls(dict(raw))
    return validate_control_vector(raw)


def _total_variation(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.abs(np.diff(values, axis=0)).sum())


def _direction_agreement(predicted: np.ndarray, reference: np.ndarray) -> float:
    if len(reference) < 2:
        return 1.0
    expected_delta = np.diff(reference, axis=0)
    predicted_delta = np.diff(predicted, axis=0)
    mask = np.abs(expected_delta) >= 1.0
    if not bool(mask.any()):
        return 1.0
    matches = np.sign(expected_delta[mask]) == np.sign(predicted_delta[mask])
    return float(matches.mean())


def _saturation_rate(predicted: np.ndarray) -> float:
    if predicted.size == 0:
        return 0.0
    continuous = predicted[:, :6]
    lower = np.asarray([bounds[0] for bounds in CHANNEL_LIMITS[:6]], dtype=float)
    upper = np.asarray([bounds[1] for bounds in CHANNEL_LIMITS[:6]], dtype=float)
    saturated = np.logical_or(continuous <= lower, continuous >= upper)
    return float(saturated.mean())


def verify_policy_on_recorded_states(
    wire_policy: Mapping[str, Any],
    snapshots: Sequence[FlightSnapshot],
    reference_controls: Sequence[Mapping[str, Any] | Sequence[int]],
    *,
    tuning: ReactivePolicyTuning | None = None,
    minimum_samples: int = 5,
    maximum_normalized_rmse: float = 0.35,
    minimum_direction_agreement: float = 0.35,
) -> PolicyVerificationResult:
    """Teacher-force a policy on recorded states and compare its control output.

    This verifies reconstruction under the observed state trajectory. It does not
    claim that the same policy will produce that state trajectory in a simulator.
    """

    if len(snapshots) != len(reference_controls):
        return PolicyVerificationResult(
            False,
            None,
            (),
            ("state_control_length_mismatch",),
            {"state_count": len(snapshots), "control_count": len(reference_controls)},
        )
    if len(snapshots) < minimum_samples:
        return PolicyVerificationResult(
            False,
            None,
            (),
            ("insufficient_samples",),
            {"sample_count": len(snapshots), "minimum_samples": minimum_samples},
        )

    active_tuning = tuning or DEFAULT_REACTIVE_POLICY_TUNING
    try:
        policy = parse_flight_policy(dict(wire_policy), active_tuning)
        reference = tuple(_reference_vector(item) for item in reference_controls)
        interpreter = PolicyInterpreter(policy, active_tuning)
        predicted: list[ControlVector] = []
        completed_tick: int | None = None
        terminal_status: str | None = None
        for index, snapshot in enumerate(snapshots):
            frame = interpreter.step(snapshot)
            predicted.append(frame.vector)
            terminal_status = frame.status
            if completed_tick is None and frame.status in {"completed", "failed"}:
                completed_tick = index
    except (TypeError, ValueError) as exc:
        return PolicyVerificationResult(
            False,
            None,
            (),
            ("policy_execution_failed",),
            {"error": f"{type(exc).__name__}: {exc}"},
        )

    compared_count = min(len(predicted), len(reference))
    predicted_array = np.asarray(predicted[:compared_count], dtype=float)
    reference_array = np.asarray(reference[:compared_count], dtype=float)
    errors = predicted_array - reference_array
    spans = np.asarray(
        [max(1, upper - lower) for lower, upper in CHANNEL_LIMITS],
        dtype=float,
    )
    normalized_errors = errors / spans
    channel_mae = np.mean(np.abs(errors), axis=0)
    channel_rmse = np.sqrt(np.mean(np.square(errors), axis=0))
    normalized_rmse = float(np.sqrt(np.mean(np.square(normalized_errors))))
    direction_agreement = _direction_agreement(predicted_array, reference_array)
    predicted_tv = _total_variation(predicted_array)
    reference_tv = _total_variation(reference_array)
    if predicted_tv == 0.0 and reference_tv == 0.0:
        total_variation_ratio = 1.0
        variation_score = 1.0
    else:
        total_variation_ratio = predicted_tv / max(reference_tv, 1e-9)
        variation_score = math.exp(-abs(math.log(max(total_variation_ratio, 1e-9))))
    fit_score = max(0.0, 1.0 - min(1.0, normalized_rmse))
    score = max(
        0.0,
        min(1.0, 0.65 * fit_score + 0.20 * direction_agreement + 0.15 * variation_score),
    )
    boundary_error = (
        None
        if completed_tick is None
        else abs(len(reference) - 1 - completed_tick) / float(policy.tick_hz)
    )
    metrics = PolicyFitMetrics(
        sample_count=compared_count,
        per_channel_mae={
            channel: float(channel_mae[index])
            for index, channel in enumerate(CONTROL_CHANNELS)
        },
        per_channel_rmse={
            channel: float(channel_rmse[index])
            for index, channel in enumerate(CONTROL_CHANNELS)
        },
        normalized_rmse=normalized_rmse,
        direction_agreement=direction_agreement,
        total_variation_ratio=total_variation_ratio,
        saturation_rate=_saturation_rate(predicted_array),
        completed_tick=completed_tick,
        stage_boundary_error_s=boundary_error,
        score=score,
    )
    reasons: list[str] = []
    if normalized_rmse > maximum_normalized_rmse:
        reasons.append("control_reconstruction_error")
    if direction_agreement < minimum_direction_agreement:
        reasons.append("control_direction_mismatch")
    if completed_tick is not None and completed_tick < minimum_samples - 1:
        reasons.append("policy_completed_too_early")
    if terminal_status == "failed":
        reasons.append("policy_failed_during_replay")
    return PolicyVerificationResult(
        not reasons,
        metrics,
        tuple(predicted),
        tuple(reasons),
        {
            "teacher_forced": True,
            "terminal_status": terminal_status,
            "compared_count": compared_count,
            "reference_count": len(reference),
            "policy_tick_hz": policy.tick_hz,
            "initialization": "runtime_default",
        },
    )
