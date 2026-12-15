from __future__ import annotations

import math
import re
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
)
from agent_core.copilot_core import FlightSnapshot
from agent_core.policy_artifacts import PolicyCompiler, PolicyTemplateRegistry

from .config import DEFAULT_PIPELINE_CONFIG, PipelineConfig
from .context import CausalContext, build_causal_context
from .records import PolicyCandidate, stable_identifier
from .schema import CanonicalSession, PolicyGrid
from .segmenter import DecisionEpisode
from .verification import verify_policy_on_recorded_states

_NUMBER = r"[-+]?\d+(?:\.\d+)?"
_TARGET_PATTERNS: dict[str, tuple[tuple[re.Pattern[str], bool], ...]] = {
    "target_airspeed_kts": (
        (
            re.compile(
                rf"(?:airspeed|target\s+speed|hold\s+speed|maintain\s+speed|空速|速度)"
                rf"\D{{0,16}}(?P<value>{_NUMBER})",
                re.IGNORECASE,
            ),
            False,
        ),
        (
            re.compile(
                rf"(?P<value>{_NUMBER})\s*(?:kt|kts|knots?|节)\b",
                re.IGNORECASE,
            ),
            True,
        ),
    ),
    "target_altitude_ft": (
        (
            re.compile(
                rf"(?:altitude|height|climb\s+to|descend\s+to|高度)"
                rf"\D{{0,16}}(?P<value>{_NUMBER})",
                re.IGNORECASE,
            ),
            False,
        ),
        (
            re.compile(
                rf"(?P<value>{_NUMBER})\s*(?:ft|feet|foot|英尺)\b",
                re.IGNORECASE,
            ),
            True,
        ),
    ),
    "target_vertical_speed_fpm": (
        (
            re.compile(
                rf"(?:vertical\s*speed|climb\s*rate|descent\s*rate|升降率)"
                rf"\D{{0,16}}(?P<value>{_NUMBER})",
                re.IGNORECASE,
            ),
            False,
        ),
        (
            re.compile(
                rf"(?P<value>{_NUMBER})\s*(?:fpm|ft\s*/\s*min|英尺每分(?:钟)?)\b",
                re.IGNORECASE,
            ),
            True,
        ),
    ),
    "target_heading_deg": (
        (
            re.compile(
                rf"(?:heading|course|turn(?:\s+(?:left|right))?\s+to|航向|转向|转到)"
                rf"\D{{0,16}}(?P<value>{_NUMBER})",
                re.IGNORECASE,
            ),
            False,
        ),
    ),
}


@dataclass(frozen=True)
class EpisodeDemonstration:
    elapsed_us: tuple[int, ...]
    snapshots: tuple[FlightSnapshot, ...]
    reference_controls: tuple[ControlVector, ...]
    raw_controls: tuple[Mapping[str, float], ...]
    skipped_ticks: int = 0
    tick_hz: int = 10

    @property
    def duration_s(self) -> float:
        if not self.elapsed_us:
            return 0.0
        if self.tick_hz <= 0:
            raise ValueError("tick_hz must be positive")
        return len(self.elapsed_us) / self.tick_hz


@dataclass(frozen=True)
class InductionResult:
    episode_id: str
    candidates: tuple[PolicyCandidate, ...]
    selected: PolicyCandidate | None
    diagnostics: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "selected_candidate_id": None if self.selected is None else self.selected.candidate_id,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "diagnostics": dict(self.diagnostics),
        }


def extract_episode_demonstration(
    grid: PolicyGrid,
    episode: DecisionEpisode,
) -> EpisodeDemonstration:
    """Extract synchronized, representable 10 Hz supervision for one episode."""

    channel_indexes = {name: index for index, name in enumerate(grid.control_names)}
    missing = [name for name in CONTROL_CHANNELS if name not in channel_indexes]
    if missing:
        raise ValueError("policy controls unavailable: " + ", ".join(missing))

    selected = np.flatnonzero(
        (grid.elapsed_us >= episode.demonstration_start_us)
        & (grid.elapsed_us < episode.demonstration_end_us)
    )
    elapsed: list[int] = []
    snapshots: list[FlightSnapshot] = []
    vectors: list[ControlVector] = []
    raw_controls: list[Mapping[str, float]] = []
    skipped = 0
    for raw_index in selected:
        index = int(raw_index)
        state = grid.state_dict_at(index)
        if state.get("sim_paused", 0.0) > 0.5 or state.get("sim_in_replay", 0.0) > 0.5:
            skipped += 1
            continue
        if any(not bool(grid.control_valid[index, channel_indexes[name]]) for name in CONTROL_CHANNELS):
            skipped += 1
            continue
        controls = {
            name: float(grid.controls[index, channel_indexes[name]])
            for name in CONTROL_CHANNELS
        }
        try:
            snapshot = grid.flight_snapshot_at(index, strict=True)
            vector = quantize_controls(controls)
        except (TypeError, ValueError):
            skipped += 1
            continue
        elapsed.append(int(grid.elapsed_us[index]))
        snapshots.append(snapshot)
        vectors.append(vector)
        raw_controls.append(controls)
    return EpisodeDemonstration(
        elapsed_us=tuple(elapsed),
        snapshots=tuple(snapshots),
        reference_controls=tuple(vectors),
        raw_controls=tuple(raw_controls),
        skipped_ticks=skipped,
        tick_hz=grid.tick_hz,
    )


def _causal_baseline_controls(
    session: CanonicalSession,
    decision_elapsed_us: int,
) -> tuple[int, dict[str, float]]:
    indexes = {name: index for index, name in enumerate(session.control_names)}
    missing = [name for name in CONTROL_CHANNELS if name not in indexes]
    if missing:
        raise ValueError("causal baseline controls unavailable: " + ", ".join(missing))
    for sample in reversed(session.controls):
        if sample.elapsed_us > decision_elapsed_us:
            continue
        if any(not bool(sample.valid[indexes[name]]) for name in CONTROL_CHANNELS):
            continue
        sampling = session.manifest.get("sampling")
        control_hz = sampling.get("control_hz") if isinstance(sampling, Mapping) else None
        max_gap_periods = (
            sampling.get("max_gap_periods", 3) if isinstance(sampling, Mapping) else None
        )
        if (
            not isinstance(control_hz, int)
            or isinstance(control_hz, bool)
            or control_hz <= 0
            or not isinstance(max_gap_periods, int)
            or isinstance(max_gap_periods, bool)
            or max_gap_periods <= 0
        ):
            raise ValueError("control sampling metadata is invalid")
        maximum_age_us = math.ceil(max_gap_periods * 1_000_000.0 / control_hz)
        if decision_elapsed_us - sample.elapsed_us > maximum_age_us:
            raise ValueError("causal baseline controls are stale")
        return sample.elapsed_us, {
            name: float(sample.values[indexes[name]]) for name in CONTROL_CHANNELS
        }
    raise ValueError("no complete causal baseline controls precede the decision")


def _flatten_text(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        result: list[str] = []
        for child in value.values():
            result.extend(_flatten_text(child))
        return result
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        result = []
        for child in value:
            result.extend(_flatten_text(child))
        return result
    return []


def _observable_text(context: CausalContext) -> str:
    parts: list[str] = []
    parts.extend(_flatten_text(context.task))
    parts.extend(_flatten_text(context.observable_events))
    parts.extend(_flatten_text(context.past_dialogue))
    return " ".join(part.strip() for part in parts if part.strip())


def _text_target(text: str, parameter: str) -> float | None:
    for pattern, require_unique in _TARGET_PATTERNS.get(parameter, ()):
        matches = [
            float(match.group("value"))
            for match in pattern.finditer(text)
            if math.isfinite(float(match.group("value")))
        ]
        if not matches:
            continue
        if require_unique and len(matches) != 1:
            return None
        return matches[-1]
    return None


def _tail_values(
    snapshots: Sequence[FlightSnapshot],
    field: str,
    tick_hz: int,
    window_s: float,
) -> np.ndarray:
    count = max(1, round(tick_hz * window_s))
    values = [getattr(snapshot, field, None) for snapshot in snapshots[-count:]]
    return np.asarray(
        [float(value) for value in values if isinstance(value, (int, float)) and math.isfinite(float(value))],
        dtype=np.float64,
    )


def _circular_tail_heading(snapshots: Sequence[FlightSnapshot], tick_hz: int, window_s: float) -> float:
    values = _tail_values(snapshots, "heading_true_deg", tick_hz, window_s)
    if not values.size:
        raise ValueError("heading is unavailable")
    radians = np.deg2rad(values)
    angle = math.degrees(math.atan2(float(np.sin(radians).mean()), float(np.cos(radians).mean())))
    return angle % 360.0


def _bounded_parameter(
    value: float,
    spec: Mapping[str, Any],
    name: str,
) -> float | int:
    if not math.isfinite(value):
        raise ValueError(f"{name} is not finite")
    minimum = float(spec.get("minimum", -math.inf))
    maximum = float(spec.get("maximum", math.inf))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} outside template bounds [{minimum}, {maximum}]")
    return round(value) if spec.get("type") == "integer" else float(value)


def _infer_parameters(
    template_id: str,
    registry: PolicyTemplateRegistry,
    demonstration: EpisodeDemonstration,
    context: CausalContext,
    config: PipelineConfig,
    tick_hz: int,
) -> tuple[dict[str, float | int], dict[str, str]]:
    text = _observable_text(context)
    parameters: dict[str, float | int] = {}
    sources: dict[str, str] = {}
    for name, spec in registry.parameter_specs(template_id).items():
        textual = _text_target(text, name)
        if textual is not None:
            value = textual
            source = "observable_text"
        elif name == "target_altitude_ft":
            values = _tail_values(
                demonstration.snapshots, "altitude_ft", tick_hz, config.target_tail_window_s
            )
            if not values.size:
                raise ValueError("altitude target unavailable")
            value = float(np.median(values))
            source = "demonstration_tail"
        elif name == "target_airspeed_kts":
            values = _tail_values(
                demonstration.snapshots, "airspeed_kts", tick_hz, config.target_tail_window_s
            )
            if not values.size:
                raise ValueError("airspeed target unavailable")
            value = float(np.median(values))
            source = "demonstration_tail"
        elif name == "target_vertical_speed_fpm":
            values = _tail_values(
                demonstration.snapshots,
                "vertical_speed_fpm",
                tick_hz,
                config.target_tail_window_s,
            )
            if not values.size:
                raise ValueError("vertical-speed target unavailable")
            value = float(np.median(values))
            source = "demonstration_tail"
        elif name == "target_heading_deg":
            value = _circular_tail_heading(
                demonstration.snapshots, tick_hz, config.target_tail_window_s
            )
            source = "demonstration_tail"
        elif name == "duration_s":
            value = max(1.0 / tick_hz, demonstration.duration_s)
            source = "episode_duration"
        else:
            raise ValueError(f"no inference rule for template parameter {name}")
        parameters[name] = _bounded_parameter(value, spec, name)
        sources[name] = source
    return parameters, sources


def _shortest_heading_delta(end: float, start: float) -> float:
    return (end - start + 540.0) % 360.0 - 180.0


def _episode_dynamics(demonstration: EpisodeDemonstration, config: PipelineConfig, tick_hz: int) -> dict[str, float]:
    if not demonstration.snapshots:
        return {}
    start = demonstration.snapshots[0]
    tail = demonstration.snapshots[-1]
    vertical_speed = _tail_values(
        demonstration.snapshots, "vertical_speed_fpm", tick_hz, config.target_tail_window_s
    )
    return {
        "altitude_delta_ft": float(tail.altitude_ft - start.altitude_ft),
        "airspeed_delta_kts": float(tail.airspeed_kts - start.airspeed_kts),
        "heading_delta_deg": _shortest_heading_delta(tail.heading_true_deg, start.heading_true_deg),
        "start_vertical_speed_fpm": float(start.vertical_speed_fpm),
        "tail_vertical_speed_fpm": float(np.median(vertical_speed)) if vertical_speed.size else 0.0,
    }


def _eligible_templates(
    registry: PolicyTemplateRegistry,
    demonstration: EpisodeDemonstration,
    context: CausalContext,
    config: PipelineConfig,
    tick_hz: int,
) -> tuple[tuple[str, ...], Mapping[str, float]]:
    available = set(registry.template_ids)
    dynamics = _episode_dynamics(demonstration, config, tick_hz)
    text = _observable_text(context).lower()
    selected: set[str] = set()
    altitude_delta = dynamics.get("altitude_delta_ft", 0.0)
    speed_delta = dynamics.get("airspeed_delta_kts", 0.0)
    heading_delta = dynamics.get("heading_delta_deg", 0.0)
    tail_vs = dynamics.get("tail_vertical_speed_fpm", 0.0)
    start_vs = dynamics.get("start_vertical_speed_fpm", 0.0)

    if altitude_delta >= config.altitude_change_threshold_ft or any(
        word in text for word in ("climb", "爬升", "上升")
    ):
        selected.add("climb_to_altitude_at_airspeed")
    if altitude_delta <= -config.altitude_change_threshold_ft or any(
        word in text for word in ("descend", "descent", "下降")
    ):
        selected.add("descend_to_altitude_at_airspeed")
    if (
        abs(start_vs) >= config.vertical_speed_active_fpm
        and abs(tail_vs) < 0.65 * config.vertical_speed_active_fpm
    ) or any(word in text for word in ("level off", "level flight", "改平", "平飞", "压平")):
        selected.add("level_off")
    if abs(tail_vs) >= config.vertical_speed_active_fpm:
        selected.add("hold_vertical_speed")
    if speed_delta >= config.airspeed_change_threshold_kts or any(
        word in text for word in ("accelerate", "加速", "加油门")
    ):
        selected.add("accelerate_to_airspeed")
    if abs(heading_delta) >= config.heading_change_threshold_deg or any(
        word in text for word in ("heading", "course", "turn", "航向", "转弯", "转向")
    ):
        selected.add("track_heading")
    if any(word in text for word in ("airspeed", "speed", "空速", "速度", "节", "knot")):
        selected.add("hold_airspeed")

    # These two generic stabilizers remain candidates when no explicit cue is
    # present; recorded-state replay decides whether either fits the controls.
    selected.update(("hold_airspeed", "hold_wings_level"))
    return tuple(template_id for template_id in registry.template_ids if template_id in selected & available), dynamics


def _control_stability(demonstration: EpisodeDemonstration) -> float:
    if len(demonstration.reference_controls) < 2:
        return 0.0
    values = np.asarray(demonstration.reference_controls, dtype=np.float64)
    spans = np.asarray([max(1, hi - lo) for lo, hi in CHANNEL_LIMITS], dtype=np.float64)
    normalized_delta = np.diff(values, axis=0) / spans
    rms = float(np.sqrt(np.mean(np.square(normalized_delta))))
    return math.exp(-12.0 * rms)


def _ranked_candidate(
    candidate: PolicyCandidate,
    *,
    rank: int,
    accepted: bool,
    extra_reason: str | None = None,
) -> PolicyCandidate:
    reasons = list(candidate.rejection_reasons)
    if extra_reason is not None and extra_reason not in reasons:
        reasons.append(extra_reason)
    return PolicyCandidate(
        candidate_id=candidate.candidate_id,
        template_id=candidate.template_id,
        artifact=candidate.artifact,
        wire_policy=candidate.wire_policy,
        metrics=candidate.metrics,
        confidence=candidate.confidence,
        accepted=accepted,
        rejection_reasons=tuple(reasons),
        rank=rank,
        evidence=candidate.evidence,
    )


def induce_policy_candidates(
    session: CanonicalSession,
    grid: PolicyGrid,
    episode: DecisionEpisode,
    *,
    previous_policy: Mapping[str, Any] | None = None,
    registry: PolicyTemplateRegistry | None = None,
    tuning: ReactivePolicyTuning | None = None,
    config: PipelineConfig = DEFAULT_PIPELINE_CONFIG,
) -> InductionResult:
    """Infer auditable policy candidates from one future demonstration span."""

    active_registry = registry or PolicyTemplateRegistry.load()
    active_tuning = tuning or DEFAULT_REACTIVE_POLICY_TUNING
    compiler = PolicyCompiler(active_registry, active_tuning)
    context = build_causal_context(
        session,
        episode.decision_elapsed_us,
        config=config,
        previous_policy=previous_policy,
    )
    demonstration = extract_episode_demonstration(grid, episode)
    diagnostics: dict[str, Any] = {
        "sample_count": len(demonstration.snapshots),
        "skipped_ticks": demonstration.skipped_ticks,
        "teacher_forced_replay": True,
    }
    if len(demonstration.snapshots) < 5:
        diagnostics["reason"] = "insufficient_representable_samples"
        return InductionResult(episode.episode_id, (), None, diagnostics)

    try:
        baseline_elapsed_us, baseline_controls = _causal_baseline_controls(
            session,
            episode.decision_elapsed_us,
        )
    except ValueError as exc:
        diagnostics["reason"] = "causal_baseline_unavailable"
        diagnostics["baseline_error"] = str(exc)
        return InductionResult(episode.episode_id, (), None, diagnostics)
    diagnostics["causal_baseline_elapsed_us"] = baseline_elapsed_us
    diagnostics["causal_baseline_controls"] = dict(baseline_controls)

    if episode.candidate_kind == "no_action_candidate":
        stability = _control_stability(demonstration)
        confidence = min(1.0, 0.5 * episode.boundary_confidence + 0.5 * stability)
        reasons = ["stateful_policy_continuation_unverified"]
        if previous_policy is None:
            reasons.append("active_policy_missing")
        if demonstration.skipped_ticks:
            reasons.append("supervision_ticks_excluded")
        if stability < 0.80:
            reasons.append("controls_not_stable")
        if episode.boundary_confidence < config.minimum_boundary_confidence:
            reasons.append("boundary_confidence_low")
        artifact = {
            "schema_version": 1,
            "kind": "no_action",
            "reason": "active policy remains appropriate",
        }
        candidate = PolicyCandidate(
            candidate_id=stable_identifier(episode.episode_id, artifact, prefix="candidate"),
            template_id=None,
            artifact=artifact,
            wire_policy=None,
            metrics=None,
            confidence=confidence,
            accepted=False,
            rejection_reasons=tuple(reasons),
            rank=1,
            evidence={"control_stability": stability, "requires_active_policy": True},
        )
        return InductionResult(
            episode.episode_id,
            (candidate,),
            None,
            diagnostics,
        )

    eligible, dynamics = _eligible_templates(
        active_registry, demonstration, context, config, grid.tick_hz
    )
    diagnostics["eligible_templates"] = list(eligible)
    diagnostics["dynamics"] = dict(dynamics)
    provisional: list[PolicyCandidate] = []
    for template_id in eligible:
        try:
            parameters, parameter_sources = _infer_parameters(
                template_id,
                active_registry,
                demonstration,
                context,
                config,
                grid.tick_hz,
            )
            artifact = {
                "schema_version": 1,
                "kind": "template",
                "template_id": template_id,
                "template_version": active_registry.template_version(template_id),
                "parameters": parameters,
            }
            wire = compiler.compile_wire(
                artifact,
                baseline_controls=baseline_controls,
            )
            assert wire is not None
            verification = verify_policy_on_recorded_states(
                wire,
                demonstration.snapshots,
                demonstration.reference_controls,
                tuning=active_tuning,
                maximum_normalized_rmse=config.maximum_normalized_rmse,
                minimum_direction_agreement=config.minimum_direction_agreement,
            )
            score = 0.0 if verification.metrics is None else verification.metrics.score
            confidence = min(1.0, 0.35 * episode.boundary_confidence + 0.65 * score)
            reasons = list(verification.rejection_reasons)
            if demonstration.skipped_ticks:
                reasons.append("supervision_ticks_excluded")
            if score < config.minimum_policy_fit_score:
                reasons.append("policy_fit_score_low")
            if episode.boundary_confidence < config.minimum_boundary_confidence:
                reasons.append("boundary_confidence_low")
            provisional.append(
                PolicyCandidate(
                    candidate_id=stable_identifier(episode.episode_id, artifact, prefix="candidate"),
                    template_id=template_id,
                    artifact=artifact,
                    wire_policy=wire,
                    metrics=verification.metrics,
                    confidence=confidence,
                    accepted=False,
                    rejection_reasons=tuple(dict.fromkeys(reasons)),
                    evidence={
                        "parameter_sources": parameter_sources,
                        "verification_initialization": "runtime_default",
                        "verification": dict(verification.diagnostics),
                    },
                )
            )
        except (AssertionError, TypeError, ValueError) as exc:
            artifact = {
                "schema_version": 1,
                "kind": "template",
                "template_id": template_id,
                "template_version": active_registry.template_version(template_id),
                "parameters": {},
            }
            provisional.append(
                PolicyCandidate(
                    candidate_id=stable_identifier(episode.episode_id, template_id, prefix="candidate"),
                    template_id=template_id,
                    artifact=artifact,
                    wire_policy=None,
                    metrics=None,
                    confidence=0.0,
                    accepted=False,
                    rejection_reasons=("candidate_construction_failed",),
                    evidence={"error": f"{type(exc).__name__}: {exc}"},
                )
            )

    provisional.sort(
        key=lambda candidate: (
            -1.0 if candidate.metrics is None else candidate.metrics.score,
            candidate.confidence,
            candidate.template_id or "",
        ),
        reverse=True,
    )
    best_score = -1.0 if not provisional or provisional[0].metrics is None else provisional[0].metrics.score
    second_score = -1.0 if len(provisional) < 2 or provisional[1].metrics is None else provisional[1].metrics.score
    margin = best_score - second_score
    ranked: list[PolicyCandidate] = []
    selected_candidate: PolicyCandidate | None = None
    for index, candidate in enumerate(provisional, start=1):
        can_accept = index == 1 and not candidate.rejection_reasons
        extra_reason: str | None = None
        if index == 1 and can_accept and len(provisional) > 1 and margin < config.minimum_candidate_margin:
            can_accept = False
            extra_reason = "candidate_margin_low"
        elif index > 1:
            extra_reason = "not_best_candidate"
        ranked_candidate = _ranked_candidate(
            candidate,
            rank=index,
            accepted=can_accept,
            extra_reason=extra_reason,
        )
        ranked.append(ranked_candidate)
        if ranked_candidate.accepted:
            selected_candidate = ranked_candidate
    diagnostics["best_score"] = best_score
    diagnostics["candidate_margin"] = margin
    return InductionResult(
        episode_id=episode.episode_id,
        candidates=tuple(ranked),
        selected=selected_candidate,
        diagnostics=diagnostics,
    )


__all__ = [
    "EpisodeDemonstration",
    "InductionResult",
    "extract_episode_demonstration",
    "induce_policy_candidates",
]
