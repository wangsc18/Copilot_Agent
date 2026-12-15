from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from .schema import CanonicalSession
from .segmenter import DecisionEpisode

SUPPORTED_ANNOTATION_SCHEMA = "1.2"
COMPETENCY_DIMENSIONS = (
    "communication",
    "leadership_teamwork",
    "situation_awareness",
    "problem_solving",
)


@dataclass(frozen=True)
class AnnotationIssue:
    code: str
    message: str
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InstructorEvent:
    event_id: str
    event_instance_id: str
    start_elapsed_us: int
    end_elapsed_us: int
    event_label: str | None = None
    score: float | None = None
    incomplete: bool = False
    source_event_id: str | None = None

    def overlaps(self, start_us: int, end_us: int) -> bool:
        return self.start_elapsed_us < end_us and self.end_elapsed_us > start_us

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AlignedAnnotation:
    project_id: str
    annotation_id: str
    start_elapsed_us: int
    end_elapsed_us: int
    source_event_id: str | None
    competency_flags: Mapping[str, int | None]
    video_event: str
    objective_evidence: str
    competency_reasoning: str
    ideal_discussion: str
    comment: str
    alignment_source: str
    alignment_confidence: float

    def overlaps(self, start_us: int, end_us: int) -> bool:
        return self.start_elapsed_us < end_us and self.end_elapsed_us > start_us

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["competency_flags"] = dict(self.competency_flags)
        return payload


@dataclass(frozen=True)
class AnnotationBundle:
    participant_metadata: Mapping[str, str]
    annotations: tuple[AlignedAnnotation, ...]
    instructor_events: tuple[InstructorEvent, ...]
    session_dimension_scores: tuple[Mapping[str, Any], ...]
    issues: tuple[AnnotationIssue, ...] = ()
    project_ids: tuple[str, ...] = ()

    def to_dict(self, *, include_private_metadata: bool = False) -> dict[str, Any]:
        payload = {
            "annotations": [item.to_dict() for item in self.annotations],
            "instructor_events": [item.to_dict() for item in self.instructor_events],
            "session_dimension_scores": [dict(item) for item in self.session_dimension_scores],
            "issues": [item.to_dict() for item in self.issues],
            "project_ids": list(self.project_ids),
        }
        if include_private_metadata:
            payload["participant_metadata"] = dict(self.participant_metadata)
        return payload


def _string(value: Any, maximum: int = 20_000) -> str:
    return value.strip()[:maximum] if isinstance(value, str) else ""


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _elapsed_us(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _session_video_bounds(session: CanonicalSession) -> tuple[int, int, str, float] | None:
    video = session.metadata.get("video_manifest")
    if isinstance(video, Mapping):
        start = _elapsed_us(video.get("start_request_elapsed_us"))
        stop = _elapsed_us(video.get("stop_request_elapsed_us"))
        if start is not None and stop is not None and stop > start:
            return start, stop, "video_manifest", 0.95
    starts = [
        _elapsed_us(mark.get("elapsed_us"))
        for mark in session.instructor_marks
        if mark.get("kind") == "session_start"
    ]
    ends = [
        _elapsed_us(mark.get("elapsed_us"))
        for mark in session.instructor_marks
        if mark.get("kind") == "session_end"
    ]
    starts = [value for value in starts if value is not None]
    ends = [value for value in ends if value is not None]
    if len(starts) == 1 and len(ends) == 1 and ends[0] > starts[0]:
        return starts[0], ends[0], "session_marks", 0.75
    return None


def _annotation_media_duration(sidecar: Mapping[str, Any]) -> float | None:
    for container in (sidecar.get("media"), sidecar.get("video")):
        if isinstance(container, Mapping):
            value = _finite_number(container.get("duration_seconds"))
            if value is not None and value > 0:
                return value
    return None


def _map_media_time(
    media_s: float,
    *,
    media_duration_s: float,
    session_start_us: int,
    session_end_us: int,
) -> int:
    clamped = min(max(media_s, 0.0), media_duration_s)
    session_duration_us = session_end_us - session_start_us
    return round(session_start_us + clamped * session_duration_us / media_duration_s)


def _participant_metadata(sidecar: Mapping[str, Any]) -> dict[str, str]:
    raw = sidecar.get("participant_metadata")
    if not isinstance(raw, Mapping):
        return {}
    return {
        key: _string(raw.get(key), 200)
        for key in (
            "participant_id",
            "training_stage",
            "experience_level",
            "instructor_id",
            "crew_role",
        )
        if _string(raw.get(key), 200)
    }


def _instructor_events(session: CanonicalSession) -> tuple[tuple[InstructorEvent, ...], list[AnnotationIssue]]:
    active: dict[str, Mapping[str, Any]] = {}
    events: list[InstructorEvent] = []
    issues: list[AnnotationIssue] = []
    for mark in session.instructor_marks:
        kind = mark.get("kind")
        instance_id = _string(mark.get("event_instance_id"), 200)
        if kind == "event_start":
            if not instance_id:
                issues.append(AnnotationIssue("event_instance_missing", "event_start lacks event_instance_id"))
                continue
            if instance_id in active:
                issues.append(AnnotationIssue("duplicate_event_start", "event instance starts more than once", instance_id))
                continue
            active[instance_id] = mark
        elif kind == "event_end":
            start = active.pop(instance_id, None)
            if start is None:
                issues.append(AnnotationIssue("orphan_event_end", "event_end has no matching start", instance_id or None))
                continue
            start_us = _elapsed_us(start.get("elapsed_us"))
            end_us = _elapsed_us(mark.get("elapsed_us"))
            event_id = _string(start.get("event_id") or mark.get("event_id"), 200)
            if start_us is None or end_us is None or end_us <= start_us or not event_id:
                issues.append(AnnotationIssue("invalid_event_interval", "event interval is invalid", instance_id))
                continue
            score = _finite_number(mark.get("score"))
            if score is not None and not 1.0 <= score <= 5.0:
                issues.append(AnnotationIssue("invalid_event_score", "event score must be within [1,5]", instance_id))
                score = None
            events.append(
                InstructorEvent(
                    event_id=event_id,
                    event_instance_id=instance_id,
                    start_elapsed_us=start_us,
                    end_elapsed_us=end_us,
                    event_label=_string(start.get("event_label") or mark.get("event_label"), 500) or None,
                    score=score,
                    incomplete=bool(mark.get("incomplete", False)),
                    source_event_id=(
                        _string(mark.get("source_event_id"), 200)
                        or "evt-"
                        + hashlib.sha256(
                            f"{session.session_id}\0{event_id}\0{start_us}".encode()
                        ).hexdigest()[:24]
                    ),
                )
            )
    for instance_id in active:
        issues.append(AnnotationIssue("unclosed_event", "event_start has no matching event_end", instance_id))
    return tuple(events), issues


def load_annotation_bundle(session: CanonicalSession) -> AnnotationBundle:
    issues: list[AnnotationIssue] = []
    events, event_issues = _instructor_events(session)
    issues.extend(event_issues)
    bounds = _session_video_bounds(session)
    merged_metadata: dict[str, str] = {}
    annotations: list[AlignedAnnotation] = []
    dimension_scores: list[Mapping[str, Any]] = []
    projects: list[str] = []

    for sidecar in session.annotations:
        source = _string(sidecar.get("_sidecar_path"), 500) or None
        if str(sidecar.get("schema_version")) != SUPPORTED_ANNOTATION_SCHEMA:
            issues.append(AnnotationIssue("unsupported_annotation_schema", "annotation schema must be 1.2", source))
            continue
        if sidecar.get("source_session_id") != session.session_id:
            issues.append(AnnotationIssue("annotation_session_mismatch", "source_session_id does not match capture session", source))
            continue
        if sidecar.get("time_base") != "media":
            issues.append(AnnotationIssue("unsupported_annotation_time_base", "annotation time_base must be media", source))
            continue
        project_id = _string(sidecar.get("project_id") or sidecar.get("session_id"), 200)
        if not project_id:
            issues.append(AnnotationIssue("annotation_project_missing", "annotation project_id is required", source))
            continue
        projects.append(project_id)
        current_metadata = _participant_metadata(sidecar)
        for key, value in current_metadata.items():
            previous = merged_metadata.get(key)
            if previous is not None and previous != value:
                issues.append(AnnotationIssue("participant_metadata_conflict", f"conflicting {key} across annotation projects", source))
            else:
                merged_metadata[key] = value

        raw_scores = sidecar.get("dimension_scores")
        if isinstance(raw_scores, Mapping):
            for dimension, score_record in raw_scores.items():
                if not isinstance(score_record, Mapping):
                    continue
                score = _finite_number(score_record.get("score"))
                if score is not None and 1.0 <= score <= 5.0:
                    dimension_scores.append(
                        {
                            "project_id": project_id,
                            "dimension": str(dimension),
                            "score": score,
                            "comment": _string(score_record.get("comment")),
                        }
                    )

        media_duration = _annotation_media_duration(sidecar)
        if bounds is None or media_duration is None:
            issues.append(AnnotationIssue("annotation_alignment_unavailable", "video/session alignment metadata is incomplete", source))
            continue
        session_start, session_end, alignment_source, confidence = bounds
        raw_annotations = sidecar.get("annotations")
        if not isinstance(raw_annotations, list):
            issues.append(AnnotationIssue("annotations_invalid", "annotations must be an array", source))
            continue
        seen_ids: set[str] = set()
        for raw in raw_annotations:
            if not isinstance(raw, Mapping):
                issues.append(AnnotationIssue("annotation_invalid", "annotation entry must be an object", source))
                continue
            annotation_id = _string(raw.get("id"), 200)
            start_s = _finite_number(raw.get("start_time"))
            end_s = _finite_number(raw.get("end_time"))
            if not annotation_id or annotation_id in seen_ids or start_s is None or end_s is None or end_s <= start_s:
                issues.append(AnnotationIssue("annotation_interval_invalid", "annotation id/time interval is invalid", source))
                continue
            seen_ids.add(annotation_id)
            start_us = _map_media_time(
                start_s,
                media_duration_s=media_duration,
                session_start_us=session_start,
                session_end_us=session_end,
            )
            end_us = _map_media_time(
                end_s,
                media_duration_s=media_duration,
                session_start_us=session_start,
                session_end_us=session_end,
            )
            raw_flags = raw.get("competency_flags")
            flags: dict[str, int | None] = {}
            for dimension in COMPETENCY_DIMENSIONS:
                value = raw_flags.get(dimension) if isinstance(raw_flags, Mapping) else None
                flags[dimension] = value if value in (0, 1, None) else None
                if value not in (0, 1, None):
                    issues.append(AnnotationIssue("competency_flag_invalid", f"invalid flag {dimension}", f"{project_id}:{annotation_id}"))
            annotations.append(
                AlignedAnnotation(
                    project_id=project_id,
                    annotation_id=annotation_id,
                    start_elapsed_us=start_us,
                    end_elapsed_us=end_us,
                    source_event_id=_string(raw.get("source_event_id"), 200) or None,
                    competency_flags=flags,
                    video_event=_string(raw.get("video_event")),
                    objective_evidence=_string(raw.get("objective_evidence")),
                    competency_reasoning=_string(raw.get("competency_reasoning")),
                    ideal_discussion=_string(raw.get("ideal_discussion")),
                    comment=_string(raw.get("comment")),
                    alignment_source=alignment_source,
                    alignment_confidence=confidence,
                )
            )

    events_by_source = {
        event.source_event_id: event
        for event in events
        if event.source_event_id is not None
    }
    for annotation in annotations:
        if annotation.source_event_id is None:
            continue
        event = events_by_source.get(annotation.source_event_id)
        if event is None:
            issues.append(
                AnnotationIssue(
                    "annotation_event_missing",
                    "source_event_id has no matching instructor event",
                    f"{annotation.project_id}:{annotation.annotation_id}",
                )
            )
            continue
        overlap = max(
            0,
            min(annotation.end_elapsed_us, event.end_elapsed_us)
            - max(annotation.start_elapsed_us, event.start_elapsed_us),
        )
        union = max(annotation.end_elapsed_us, event.end_elapsed_us) - min(
            annotation.start_elapsed_us, event.start_elapsed_us
        )
        if union <= 0 or overlap / union < 0.10:
            issues.append(
                AnnotationIssue(
                    "annotation_event_alignment_low",
                    "annotation and linked instructor event have low temporal overlap",
                    f"{annotation.project_id}:{annotation.annotation_id}",
                )
            )

    return AnnotationBundle(
        participant_metadata=merged_metadata,
        annotations=tuple(sorted(annotations, key=lambda item: (item.start_elapsed_us, item.project_id, item.annotation_id))),
        instructor_events=events,
        session_dimension_scores=tuple(dimension_scores),
        issues=tuple(issues),
        project_ids=tuple(dict.fromkeys(projects)),
    )


def supervision_for_episode(bundle: AnnotationBundle, episode: DecisionEpisode) -> dict[str, Any]:
    annotations = [
        item.to_dict()
        for item in bundle.annotations
        if item.overlaps(episode.demonstration_start_us, episode.demonstration_end_us)
    ]
    events = [
        item.to_dict()
        for item in bundle.instructor_events
        if item.overlaps(episode.demonstration_start_us, episode.demonstration_end_us)
    ]
    return {
        "instructor_events": events,
        "competency_annotations": annotations,
        # Session-level scores are retained as weak global evidence only.  They
        # are intentionally not converted into an episode reward.
        "session_dimension_scores": [dict(item) for item in bundle.session_dimension_scores],
    }


__all__ = [
    "AlignedAnnotation",
    "AnnotationBundle",
    "AnnotationIssue",
    "InstructorEvent",
    "load_annotation_bundle",
    "supervision_for_episode",
]
