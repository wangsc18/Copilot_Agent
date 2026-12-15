"""Detect causal decision boundaries and build variable-length episodes."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .config import DEFAULT_PIPELINE_CONFIG, PipelineConfig
from .context import (
    _channel_names,
    _field,
    _mapping,
    _named_values,
    _sequence,
    _time_us,
)


@dataclass(frozen=True)
class BoundaryEvidence:
    elapsed_us: int
    sources: tuple[str, ...]
    confidence: float
    details: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "elapsed_us": self.elapsed_us,
            "sources": list(self.sources),
            "confidence": self.confidence,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class DecisionEpisode:
    """One causal input point followed by a future demonstration interval."""

    episode_id: str
    session_id: str
    decision_elapsed_us: int
    context_start_us: int
    demonstration_start_us: int
    demonstration_end_us: int
    boundary_sources: tuple[str, ...]
    boundary_confidence: float
    phase: str | None = None
    stage: str | None = None
    candidate_kind: str = "decision"

    @property
    def duration_s(self) -> float:
        return (self.demonstration_end_us - self.demonstration_start_us) / 1_000_000.0

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["boundary_sources"] = list(self.boundary_sources)
        result["duration_s"] = self.duration_s
        return result


@dataclass(frozen=True)
class _EvidencePoint:
    elapsed_us: int
    source: str
    confidence: float
    details: Mapping[str, Any]


def _stable_id(*parts: Any) -> str:
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _session_bounds(session: Any) -> tuple[int, int]:
    streams = (_sequence(session, "controls"), _sequence(session, "states"))
    bounds: list[tuple[int, int]] = []
    for stream in streams:
        times = sorted(time_us for item in stream if (time_us := _time_us(item)) is not None)
        if times:
            bounds.append((times[0], times[-1]))
    if not bounds:
        raise ValueError("session contains no timed control or state samples")
    if len(bounds) == 1:
        return bounds[0]
    start_us = max(bound[0] for bound in bounds)
    end_us = min(bound[1] for bound in bounds)
    if start_us >= end_us:
        raise ValueError("control and state timelines do not overlap")
    return start_us, end_us


def _control_arrays(
    session: Any,
) -> tuple[np.ndarray, tuple[str, ...], np.ndarray, np.ndarray, tuple[str, ...]]:
    names = _channel_names(session, "control")
    rows: list[tuple[int, dict[str, float]]] = []
    for sample in _sequence(session, "controls"):
        elapsed_us = _time_us(sample)
        if elapsed_us is None:
            continue
        rows.append((elapsed_us, _named_values(sample, names)))
    rows.sort(key=lambda pair: pair[0])
    times = np.asarray([pair[0] for pair in rows], dtype=np.int64)
    values = np.full((len(rows), len(names)), np.nan, dtype=np.float64)
    valid = np.zeros(values.shape, dtype=np.bool_)
    for row_index, (_, row) in enumerate(rows):
        for column, name in enumerate(names):
            value = row.get(name)
            if value is not None and math.isfinite(value):
                values[row_index, column] = value
                valid[row_index, column] = True

    explicit_kinds = {
        str(_field(channel, "name", "")): str(_field(channel, "kind", "")).lower()
        for channel in _sequence(session, "control_channels")
    }
    kinds = tuple(explicit_kinds.get(name, "") for name in names)
    return times, names, values, valid, kinds


def _is_configuration_channel(
    name: str,
    kind: str,
    config: PipelineConfig,
) -> bool:
    normalized_kind = kind.strip().lower()
    if normalized_kind:
        return normalized_kind in {
            "binary",
            "categorical",
            "command",
            "command_phase",
            "configuration",
            "discrete",
            "enum",
            "latched",
            "switch",
        }
    lowered = name.lower()
    return any(pattern in lowered for pattern in config.configuration_channel_patterns)


def _robust_scales(values: np.ndarray, valid: np.ndarray, floor: float) -> np.ndarray:
    scales = np.full(values.shape[1], floor, dtype=np.float64)
    for column in range(values.shape[1]):
        selected = values[valid[:, column], column]
        if selected.size < 2:
            continue
        median = float(np.median(selected))
        mad = float(np.median(np.abs(selected - median))) * 1.4826
        q10, q90 = np.quantile(selected, (0.10, 0.90))
        scales[column] = max(float(q90 - q10), mad * 4.0, floor)
    return scales


def _control_boundary_points(session: Any, config: PipelineConfig) -> list[_EvidencePoint]:
    times, names, values, valid, kinds = _control_arrays(session)
    if len(times) < 2 or not names:
        return []
    ignored = np.asarray(
        [
            any(pattern in name.lower() for pattern in config.ignored_control_patterns)
            for name in names
        ],
        dtype=np.bool_,
    )
    configuration = np.asarray(
        [
            _is_configuration_channel(name, kind, config)
            for name, kind in zip(names, kinds)
        ],
        dtype=np.bool_,
    )
    continuous = ~(configuration | ignored)
    scales = _robust_scales(values, valid, config.control_scale_floor)
    history_us = round(config.control_change_history_s * 1_000_000.0)
    previous_norms: list[tuple[int, float]] = []
    points: list[_EvidencePoint] = []

    for index in range(1, len(times)):
        pair_valid = valid[index - 1] & valid[index]
        delta = np.abs(values[index] - values[index - 1])
        changed_configuration = np.flatnonzero(
            pair_valid & configuration & (delta > config.configuration_change_epsilon)
        )
        if changed_configuration.size:
            changed_names = tuple(names[column] for column in changed_configuration)
            points.append(
                _EvidencePoint(
                    elapsed_us=int(times[index]),
                    source="configuration_change",
                    confidence=config.source_confidence("configuration_change"),
                    details={"channels": changed_names},
                )
            )

        active = pair_valid & continuous
        if not np.any(active):
            continue
        normalized = delta[active] / scales[active]
        norm = float(np.sqrt(np.mean(np.square(normalized))))
        cutoff_us = int(times[index]) - history_us
        previous_norms = [pair for pair in previous_norms if pair[0] >= cutoff_us]
        baseline = np.asarray([pair[1] for pair in previous_norms], dtype=np.float64)
        threshold = config.control_change_min_norm
        if baseline.size >= config.control_change_min_samples:
            median = float(np.median(baseline))
            mad = float(np.median(np.abs(baseline - median))) * 1.4826
            threshold = max(
                threshold,
                median + config.control_change_mad_multiplier * mad,
            )
        if norm > threshold + 1e-12:
            active_columns = np.flatnonzero(active & (delta / scales > threshold))
            if active_columns.size == 0:
                active_columns = np.flatnonzero(active)
            channel_deltas = {
                names[column]: float(values[index, column] - values[index - 1, column])
                for column in active_columns
            }
            points.append(
                _EvidencePoint(
                    elapsed_us=int(times[index]),
                    source="continuous_control_change",
                    confidence=config.source_confidence("continuous_control_change"),
                    details={
                        "normalized_vector_delta": norm,
                        "threshold": threshold,
                        "channel_deltas": channel_deltas,
                    },
                )
            )
        previous_norms.append((int(times[index]), norm))
    return points


def _mark_boundary_points(session: Any, config: PipelineConfig) -> list[_EvidencePoint]:
    points: list[_EvidencePoint] = []
    seen: set[tuple[int, str, str]] = set()
    for mark in _sequence(session, "instructor_marks", "events"):
        raw = _mapping(mark)
        kind = str(raw.get("kind", raw.get("event_kind", ""))).lower()
        event_name = str(raw.get("event_name", raw.get("event_id", raw.get("type", ""))))
        start_us = _time_us(mark)
        if start_us is None:
            continue
        if kind in {"event_start", "start", "instructor_event_start"}:
            source = "instructor_event_start"
        elif kind in {"event_end", "end", "instructor_event_end"}:
            source = "instructor_event_end"
        elif kind == "sampling_gap":
            source = "sampling_gap"
        elif any(raw.get(field) is not None for field in config.phase_state_fields):
            source = "phase_change"
        elif any(raw.get(field) is not None for field in config.stage_state_fields):
            source = "stage_change"
        else:
            source = ""
        if source:
            key = (start_us, source, event_name)
            if key not in seen:
                seen.add(key)
                points.append(
                    _EvidencePoint(
                        elapsed_us=start_us,
                        source=source,
                        confidence=config.source_confidence(source),
                        details={"event": event_name} if event_name else {},
                    )
                )

        # Interval-shaped imported events may not have a separate end record.
        end_us = _time_us(mark, prefer_end=True)
        if (
            end_us is not None
            and end_us > start_us
            and kind not in {"event_end", "end", "instructor_event_end"}
        ):
            key = (end_us, "instructor_event_end", event_name)
            if key not in seen:
                seen.add(key)
                points.append(
                    _EvidencePoint(
                        elapsed_us=end_us,
                        source="instructor_event_end",
                        confidence=config.source_confidence("instructor_event_end"),
                        details={"event": event_name} if event_name else {},
                    )
                )
    return points


def _dialogue_boundary_points(session: Any, config: PipelineConfig) -> list[_EvidencePoint]:
    points: list[_EvidencePoint] = []
    for utterance in _sequence(session, "transcript", "dialogue"):
        elapsed_us = _time_us(utterance, prefer_end=True)
        if elapsed_us is None:
            continue
        raw = _mapping(utterance)
        details = {
            key: raw[key]
            for key in ("speaker", "role", "utterance_id")
            if key in raw
        }
        points.append(
            _EvidencePoint(
                elapsed_us=elapsed_us,
                source="dialogue_end",
                confidence=config.source_confidence("dialogue_end"),
                details=details,
            )
        )
    return points


def _label_boundary_points(session: Any, config: PipelineConfig) -> list[_EvidencePoint]:
    points: list[_EvidencePoint] = []
    previous: dict[str, str | None] = {"phase": None, "stage": None}
    items: list[Any] = []
    for name in ("phase_labels", "state_labels", "state_annotations"):
        items.extend(_sequence(session, name))
    items.sort(key=lambda item: _time_us(item) or -1)
    for item in items:
        elapsed_us = _time_us(item)
        if elapsed_us is None:
            continue
        raw = _mapping(item)
        labels = {
            "phase": next(
                (str(raw[field]) for field in config.phase_state_fields if raw.get(field) is not None),
                None,
            ),
            "stage": next(
                (str(raw[field]) for field in config.stage_state_fields if raw.get(field) is not None),
                None,
            ),
        }
        for label_type, label in labels.items():
            if label is None:
                continue
            old = previous[label_type]
            previous[label_type] = label
            if old is None or old == label:
                continue
            source = f"{label_type}_change"
            points.append(
                _EvidencePoint(
                    elapsed_us=elapsed_us,
                    source=source,
                    confidence=config.source_confidence(source),
                    details={"from": old, "to": label},
                )
            )
    return points


def _normalized_interval_mad(
    values: np.ndarray,
    valid: np.ndarray,
    scales: np.ndarray,
) -> float:
    channel_mads: list[float] = []
    for column in range(values.shape[1]):
        selected = values[valid[:, column], column]
        if selected.size < 2:
            continue
        median = float(np.median(selected))
        mad = float(np.median(np.abs(selected - median))) / scales[column]
        channel_mads.append(mad)
    return max(channel_mads, default=float("inf"))


def _steady_boundary_points(session: Any, config: PipelineConfig) -> list[_EvidencePoint]:
    times, names, values, valid, kinds = _control_arrays(session)
    if len(times) < config.steady_min_samples or not names:
        return []
    continuous_columns = np.asarray(
        [not _is_configuration_channel(name, kind, config) for name, kind in zip(names, kinds)],
        dtype=np.bool_,
    )
    if not np.any(continuous_columns):
        return []
    scales = _robust_scales(values, valid, config.control_scale_floor)
    window_us = round(config.steady_window_s * 1_000_000.0)
    spacing_us = round(config.steady_candidate_spacing_s * 1_000_000.0)
    was_steady = False
    last_emitted = -spacing_us
    points: list[_EvidencePoint] = []
    for end in range(len(times)):
        start = int(np.searchsorted(times, int(times[end]) - window_us, side="left"))
        if end - start + 1 < config.steady_min_samples:
            continue
        if int(times[end]) - int(times[start]) < int(window_us * 0.8):
            continue
        score = _normalized_interval_mad(
            values[start : end + 1, continuous_columns],
            valid[start : end + 1, continuous_columns],
            scales[continuous_columns],
        )
        is_steady = score <= config.steady_normalized_mad
        if is_steady and not was_steady and int(times[end]) - last_emitted >= spacing_us:
            points.append(
                _EvidencePoint(
                    elapsed_us=int(times[end]),
                    source="control_steady_state",
                    confidence=config.source_confidence("control_steady_state"),
                    details={"normalized_mad": score, "window_s": config.steady_window_s},
                )
            )
            last_emitted = int(times[end])
        was_steady = is_steady
    return points


def _combine_confidences(points: Sequence[_EvidencePoint]) -> float:
    remaining = 1.0
    for point in points:
        remaining *= 1.0 - min(max(point.confidence, 0.0), 1.0)
    return min(max(1.0 - remaining, 0.0), 1.0)


def _merge_points(points: Sequence[_EvidencePoint], config: PipelineConfig) -> list[BoundaryEvidence]:
    if not points:
        return []
    merge_us = round(config.boundary_merge_window_s * 1_000_000.0)
    debounce_us = round(config.boundary_debounce_s * 1_000_000.0)
    ordered = sorted(points, key=lambda point: (point.elapsed_us, point.source))
    clusters: list[list[_EvidencePoint]] = []
    for point in ordered:
        if clusters and point.elapsed_us - clusters[-1][-1].elapsed_us <= merge_us:
            clusters[-1].append(point)
        else:
            clusters.append([point])

    merged: list[BoundaryEvidence] = []
    for cluster in clusters:
        # All evidence represented by a merged boundary must already be
        # observable in its model input.
        elapsed_us = max(point.elapsed_us for point in cluster)
        sources = tuple(dict.fromkeys(point.source for point in cluster))
        details: dict[str, Any] = {}
        for source in sources:
            evidence = [dict(point.details) for point in cluster if point.source == source]
            details[source] = evidence[0] if len(evidence) == 1 else evidence
        boundary = BoundaryEvidence(
            elapsed_us=elapsed_us,
            sources=sources,
            confidence=_combine_confidences(cluster),
            details=details,
        )
        if merged and boundary.elapsed_us - merged[-1].elapsed_us < debounce_us:
            previous = merged.pop()
            combined_sources = tuple(dict.fromkeys(previous.sources + boundary.sources))
            combined_details = dict(previous.details)
            combined_details.update(boundary.details)
            confidence = 1.0 - (1.0 - previous.confidence) * (1.0 - boundary.confidence)
            merged.append(
                BoundaryEvidence(
                    elapsed_us=max(previous.elapsed_us, boundary.elapsed_us),
                    sources=combined_sources,
                    confidence=confidence,
                    details=combined_details,
                )
            )
        else:
            merged.append(boundary)
    return merged


def detect_decision_boundaries(
    session: Any,
    *,
    config: PipelineConfig = DEFAULT_PIPELINE_CONFIG,
) -> list[BoundaryEvidence]:
    """Fuse independent boundary signals without assigning a policy label."""

    start_us, end_us = _session_bounds(session)
    points = [
        _EvidencePoint(
            elapsed_us=start_us,
            source="session_start",
            confidence=config.source_confidence("session_start"),
            details={},
        )
    ]
    points.extend(_mark_boundary_points(session, config))
    points.extend(_dialogue_boundary_points(session, config))
    points.extend(_label_boundary_points(session, config))
    points.extend(_control_boundary_points(session, config))
    points.extend(_steady_boundary_points(session, config))
    points = [point for point in points if start_us <= point.elapsed_us < end_us]
    return _merge_points(points, config)


def _labels_at(session: Any, elapsed_us: int, config: PipelineConfig) -> tuple[str | None, str | None]:
    phase: str | None = None
    stage: str | None = None
    items: list[Any] = []
    for name in ("phase_labels", "state_labels", "state_annotations", "instructor_marks"):
        items.extend(_sequence(session, name))
    items.sort(key=lambda item: _time_us(item) or -1)
    for item in items:
        item_time = _time_us(item)
        if item_time is None or item_time > elapsed_us:
            continue
        raw = _mapping(item)
        for field_name in config.phase_state_fields:
            if raw.get(field_name) is not None:
                phase = str(raw[field_name])
        for field_name in config.stage_state_fields:
            if raw.get(field_name) is not None:
                stage = str(raw[field_name])
    return phase, stage


def _expanded_boundaries(
    boundaries: Sequence[BoundaryEvidence],
    end_us: int,
    config: PipelineConfig,
) -> list[BoundaryEvidence]:
    maximum_us = round(config.max_episode_duration_s * 1_000_000.0)
    result: list[BoundaryEvidence] = []
    for index, boundary in enumerate(boundaries):
        result.append(boundary)
        next_us = boundaries[index + 1].elapsed_us if index + 1 < len(boundaries) else end_us
        split_us = boundary.elapsed_us + maximum_us
        while split_us < next_us:
            result.append(
                BoundaryEvidence(
                    elapsed_us=split_us,
                    sources=("max_duration_split",),
                    confidence=config.source_confidence("max_duration_split"),
                    details={"maximum_duration_s": config.max_episode_duration_s},
                )
            )
            split_us += maximum_us
    return sorted(result, key=lambda item: item.elapsed_us)


def build_decision_episodes(
    session: Any,
    *,
    config: PipelineConfig = DEFAULT_PIPELINE_CONFIG,
) -> list[DecisionEpisode]:
    """Return causal decision points with future-only supervision spans."""

    start_us, end_us = _session_bounds(session)
    boundaries = detect_decision_boundaries(session, config=config)
    if not boundaries or boundaries[0].elapsed_us > start_us:
        boundaries.insert(
            0,
            BoundaryEvidence(
                elapsed_us=start_us,
                sources=("session_start",),
                confidence=config.source_confidence("session_start"),
                details={},
            ),
        )
    boundaries = _expanded_boundaries(boundaries, end_us, config)
    minimum_us = round(config.min_episode_duration_s * 1_000_000.0)
    context_us = round(config.max_context_horizon_s * 1_000_000.0)
    session_id = str(_field(session, "session_id", "unknown-session"))
    episodes: list[DecisionEpisode] = []
    for index, boundary in enumerate(boundaries):
        demonstration_end_us = (
            boundaries[index + 1].elapsed_us if index + 1 < len(boundaries) else end_us
        )
        if demonstration_end_us - boundary.elapsed_us < minimum_us:
            continue
        phase, stage = _labels_at(session, boundary.elapsed_us, config)
        weak_sources = {"control_steady_state", "max_duration_split"}
        candidate_kind = (
            "continuation" if set(boundary.sources).issubset(weak_sources) else "decision"
        )
        episode_id = "episode-" + _stable_id(
            session_id,
            boundary.elapsed_us,
            demonstration_end_us,
            boundary.sources,
        )
        episodes.append(
            DecisionEpisode(
                episode_id=episode_id,
                session_id=session_id,
                decision_elapsed_us=boundary.elapsed_us,
                context_start_us=max(start_us, boundary.elapsed_us - context_us),
                demonstration_start_us=boundary.elapsed_us,
                demonstration_end_us=demonstration_end_us,
                boundary_sources=boundary.sources,
                boundary_confidence=boundary.confidence,
                phase=phase,
                stage=stage,
                candidate_kind=candidate_kind,
            )
        )
    return episodes


def _interval_is_steady(
    session: Any,
    start_us: int,
    end_us: int,
    config: PipelineConfig,
) -> bool:
    times, names, values, valid, kinds = _control_arrays(session)
    selected = (times >= start_us) & (times <= end_us)
    if int(np.sum(selected)) < config.steady_min_samples:
        return False
    continuous = np.asarray(
        [not _is_configuration_channel(name, kind, config) for name, kind in zip(names, kinds)],
        dtype=np.bool_,
    )
    if not np.any(continuous):
        return False
    interval_values = values[selected][:, continuous]
    interval_valid = valid[selected][:, continuous]
    scales = _robust_scales(values[:, continuous], valid[:, continuous], config.control_scale_floor)
    return (
        _normalized_interval_mad(interval_values, interval_valid, scales)
        <= config.steady_normalized_mad
    )


def build_maintenance_candidates(
    session: Any,
    episodes: Sequence[DecisionEpisode] | None = None,
    *,
    config: PipelineConfig = DEFAULT_PIPELINE_CONFIG,
) -> list[DecisionEpisode]:
    """Propose, but do not label, continuation and no-action examples."""

    source_episodes = list(episodes or build_decision_episodes(session, config=config))
    session_start_us, _ = _session_bounds(session)
    spacing_us = round(config.continuation_candidate_interval_s * 1_000_000.0)
    stable_us = round(config.no_action_min_stable_s * 1_000_000.0)
    context_us = round(config.max_context_horizon_s * 1_000_000.0)
    result: list[DecisionEpisode] = []
    for episode in source_episodes:
        candidate_us = episode.demonstration_start_us + spacing_us
        while candidate_us + config.min_episode_duration_s * 1_000_000 <= episode.demonstration_end_us:
            is_steady = _interval_is_steady(
                session,
                max(episode.demonstration_start_us, candidate_us - stable_us),
                candidate_us,
                config,
            )
            kind = "no_action_candidate" if is_steady else "continuation_candidate"
            source = kind
            end_us = min(candidate_us + spacing_us, episode.demonstration_end_us)
            result.append(
                DecisionEpisode(
                    episode_id="episode-"
                    + _stable_id(episode.session_id, candidate_us, end_us, kind),
                    session_id=episode.session_id,
                    decision_elapsed_us=candidate_us,
                    context_start_us=max(session_start_us, candidate_us - context_us),
                    demonstration_start_us=candidate_us,
                    demonstration_end_us=end_us,
                    boundary_sources=(source,),
                    boundary_confidence=config.source_confidence(source),
                    phase=episode.phase,
                    stage=episode.stage,
                    candidate_kind=kind,
                )
            )
            candidate_us += spacing_us
    return result


def iter_continuation_candidates(
    session: Any,
    episodes: Sequence[DecisionEpisode] | None = None,
    *,
    config: PipelineConfig = DEFAULT_PIPELINE_CONFIG,
) -> Iterator[DecisionEpisode]:
    yield from build_maintenance_candidates(session, episodes, config=config)


segment_session = build_decision_episodes


__all__ = [
    "BoundaryEvidence",
    "DecisionEpisode",
    "build_decision_episodes",
    "build_maintenance_candidates",
    "detect_decision_boundaries",
    "iter_continuation_candidates",
    "segment_session",
]
