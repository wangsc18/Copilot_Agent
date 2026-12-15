"""Build model-visible context without leaking future demonstration data."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any

from agent_core.state_summarizer import summarize

from .config import DEFAULT_PIPELINE_CONFIG, PipelineConfig
from .timeline import snapshot_from_values

_SUPERVISION_FIELDS = {
    "annotation",
    "annotations",
    "comment",
    "competency",
    "evaluation",
    "grade",
    "incomplete",
    "instructor_comment",
    "instructor_score",
    "label",
    "outcome",
    "rating",
    "score",
}
_END_TIME_KEYS = {
    "end_elapsed_us",
    "elapsed_end_us",
    "t_end_us",
    "end_us",
    "end_elapsed_ms",
    "t_end_ms",
    "end_ms",
    "end_s",
}
_HOUSEKEEPING_MARK_KINDS = {
    "audio_start_requested",
    "audio_stop_requested",
    "sampling_end",
    "session_end",
    "session_start",
    "video_start_requested",
    "video_stop_requested",
}


@dataclass(frozen=True)
class CausalContext:
    """Serializable information available when a policy decision is made."""

    session_id: str
    decision_elapsed_us: int
    state_summaries: Mapping[str, Mapping[str, Any]]
    task: Mapping[str, Any]
    observable_events: tuple[Mapping[str, Any], ...]
    past_dialogue: tuple[Mapping[str, Any], ...]
    previous_policy: Mapping[str, Any] | None
    phase: str | None
    stage: str | None
    metadata: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "decision_elapsed_us": self.decision_elapsed_us,
            "state_summaries": dict(self.state_summaries),
            "task": dict(self.task),
            "observable_events": [dict(item) for item in self.observable_events],
            "past_dialogue": [dict(item) for item in self.past_dialogue],
            "previous_policy": (
                None if self.previous_policy is None else dict(self.previous_policy)
            ),
            "phase": self.phase,
            "stage": self.stage,
            "metadata": dict(self.metadata),
        }


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if is_dataclass(value):
        return asdict(value)
    return {}


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _time_us(value: Any, *, prefer_end: bool = False) -> int | None:
    end_keys = (
        "end_elapsed_us",
        "elapsed_end_us",
        "t_end_us",
        "end_us",
        "end_elapsed_ms",
        "t_end_ms",
        "end_ms",
        "end_s",
    )
    start_keys = (
        "elapsed_us",
        "start_elapsed_us",
        "elapsed_start_us",
        "t_us",
        "start_us",
        "elapsed_ms",
        "t_ms",
        "start_ms",
        "timestamp_s",
        "start_s",
    )
    keys = end_keys + start_keys if prefer_end else start_keys + end_keys
    for key in keys:
        raw = _field(value, key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            number = float(raw)
        except (TypeError, ValueError):
            continue
        if key.endswith("_us"):
            return round(number)
        if key.endswith("_ms"):
            return round(number * 1_000.0)
        if key.endswith("_s") or key == "timestamp_s":
            return round(number * 1_000_000.0)
    return None


def _sanitize_observable(value: Any, *, decision_us: int) -> dict[str, Any]:
    """Remove supervision and truncate intervals that finish in the future."""

    raw = _mapping(value)
    result: dict[str, Any] = {}
    for key, item in raw.items():
        if str(key).lower() in _SUPERVISION_FIELDS or str(key).startswith("_"):
            continue
        if isinstance(item, (str, int, float, bool)) or item is None:
            result[str(key)] = item
        elif isinstance(item, Mapping):
            result[str(key)] = {
                str(nested_key): nested_value
                for nested_key, nested_value in item.items()
                if str(nested_key).lower() not in _SUPERVISION_FIELDS
                and isinstance(nested_value, (str, int, float, bool, type(None)))
            }
    has_explicit_end = any(raw.get(key) is not None for key in _END_TIME_KEYS)
    end_us = _time_us(raw, prefer_end=True) if has_explicit_end else None
    start_us = _time_us(raw, prefer_end=False)
    if end_us is not None and end_us > decision_us:
        for key in tuple(result):
            if key in {
                "end_elapsed_us",
                "elapsed_end_us",
                "t_end_us",
                "end_us",
                "end_elapsed_ms",
                "t_end_ms",
                "end_ms",
                "end_s",
            }:
                result.pop(key, None)
        result["status"] = "active"
    elif start_us is not None and end_us is not None:
        result.setdefault("status", "completed")
    elif raw.get("kind") == "event_start":
        result.setdefault("status", "active")
    return result


def _observable_event_records(session: Any, decision_us: int) -> list[Mapping[str, Any]]:
    """Pair event marks using only records already available at the decision."""

    active: dict[str, Mapping[str, Any]] = {}
    visible: list[Mapping[str, Any]] = []
    marks = sorted(
        _sequence(session, "instructor_marks", "events"),
        key=lambda value: _time_us(value) or -1,
    )
    for event in marks:
        event_us = _time_us(event)
        if event_us is None or event_us > decision_us:
            continue
        raw = _mapping(event)
        kind = str(raw.get("kind", ""))
        if kind in _HOUSEKEEPING_MARK_KINDS or kind.startswith("sync_marker"):
            continue
        identity = str(raw.get("event_instance_id") or raw.get("event_id") or "")
        if kind == "event_start" and identity:
            active[identity] = raw
            continue
        if kind == "event_end" and identity:
            start = active.pop(identity, None)
            if start is not None:
                combined = dict(start)
                combined["end_elapsed_us"] = event_us
                visible.append(combined)
            else:
                visible.append(raw)
            continue
        visible.append(raw)
    visible.extend(active.values())
    visible.sort(key=lambda value: _time_us(value) or -1)
    return visible


def _sequence(session: Any, *names: str) -> Sequence[Any]:
    for name in names:
        value = _field(session, name)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return value
    return ()


def _named_values(
    sample: Any,
    names: Sequence[str],
) -> dict[str, float]:
    direct = _field(sample, "values")
    if isinstance(direct, Mapping):
        return {
            str(name): float(value)
            for name, value in direct.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
    if direct is None:
        direct = _field(sample, "x", _field(sample, "u"))
    valid = _field(sample, "valid")
    if direct is not None and names:
        result: dict[str, float] = {}
        try:
            for index, name in enumerate(names):
                if valid is not None and not bool(valid[index]):
                    continue
                result[str(name)] = float(direct[index])
            return result
        except (IndexError, KeyError, TypeError, ValueError):
            return {}
    snapshot = _field(sample, "snapshot")
    if snapshot is not None:
        return {
            str(name): float(value)
            for name, value in _mapping(snapshot).items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
    return {}


def _channel_names(session: Any, stream: str) -> tuple[str, ...]:
    direct = _field(session, f"{stream}_names")
    if direct:
        return tuple(str(value) for value in direct)
    channels = _sequence(session, f"{stream}_channels")
    return tuple(str(_field(channel, "name", index)) for index, channel in enumerate(channels))


def _snapshot_history(
    session: Any,
    *,
    decision_us: int,
    horizon_s: float,
) -> list[Any]:
    state_names = _channel_names(session, "state")
    control_names = _channel_names(session, "control")
    controls = sorted(
        (
            (_time_us(sample), _named_values(sample, control_names))
            for sample in _sequence(session, "controls")
        ),
        key=lambda pair: -1 if pair[0] is None else pair[0],
    )
    controls = [(time_us, values) for time_us, values in controls if time_us is not None]
    control_times = [int(time_us) for time_us, _ in controls]
    start_us = decision_us - round(horizon_s * 1_000_000.0)
    snapshots: list[Any] = []
    for state in _sequence(session, "states"):
        elapsed_us = _time_us(state)
        if elapsed_us is None or elapsed_us < start_us or elapsed_us > decision_us:
            continue
        state_values = _named_values(state, state_names)
        control_values: Mapping[str, float] = {}
        control_index = bisect_right(control_times, elapsed_us) - 1
        if control_index >= 0:
            control_values = controls[control_index][1]
        snapshots.append(
            snapshot_from_values(
                elapsed_us=elapsed_us,
                states=state_values,
                controls=control_values,
                strict=False,
            )
        )
    snapshots.sort(key=lambda sample: sample.timestamp_s)
    return snapshots


def _collect_task(session: Any) -> dict[str, Any]:
    allowed = {
        "aircraft",
        "lesson",
        "route",
        "scenario",
        "task",
        "task_text",
        "training_subject",
        "training_subject_id",
    }
    result: dict[str, Any] = {}
    containers = (
        _mapping(_field(session, "manifest")),
        _mapping(_field(session, "setup")),
        _mapping(_field(session, "metadata")),
    )
    for container in containers:
        nested = container.get("context")
        sources = (container, _mapping(nested), _mapping(container.get("setup")))
        for source in sources:
            for key in allowed:
                value = source.get(key)
                if value is not None and isinstance(
                    value, (str, int, float, bool, list, tuple, Mapping)
                ):
                    result[key] = value
    direct_task = _field(session, "task")
    if isinstance(direct_task, Mapping):
        result.update(direct_task)
    elif isinstance(direct_task, str) and direct_task:
        result["task_text"] = direct_task
    return result


def _latest_labels(session: Any, decision_us: int, config: PipelineConfig) -> tuple[str | None, str | None]:
    phase: str | None = None
    stage: str | None = None
    sources = list(_sequence(session, "phase_labels", "state_labels"))
    sources.extend(_sequence(session, "instructor_marks"))
    for item in sorted(sources, key=lambda value: _time_us(value) or -1):
        item_time = _time_us(item)
        if item_time is None or item_time > decision_us:
            continue
        raw = _mapping(item)
        for field_name in config.phase_state_fields:
            value = raw.get(field_name)
            if value is not None:
                phase = str(value)
        for field_name in config.stage_state_fields:
            value = raw.get(field_name)
            if value is not None:
                stage = str(value)
    return phase, stage


def _previous_policy_at(session: Any, decision_us: int) -> Mapping[str, Any] | None:
    latest: tuple[int, Mapping[str, Any]] | None = None
    for item in _sequence(session, "policy_history", "policies"):
        item_time = _time_us(item)
        if item_time is None or item_time > decision_us:
            continue
        value = _mapping(item)
        if latest is None or item_time >= latest[0]:
            latest = (item_time, value)
    return None if latest is None else _sanitize_observable(latest[1], decision_us=decision_us)


def build_causal_context(
    session: Any,
    decision_elapsed_us: int,
    *,
    config: PipelineConfig = DEFAULT_PIPELINE_CONFIG,
    previous_policy: Mapping[str, Any] | None = None,
) -> CausalContext:
    """Build context using only records observable at ``decision_elapsed_us``.

    Dense future states and controls are intentionally not returned.  Downstream
    code obtains those only from a :class:`DecisionEpisode` supervision span.
    """

    if not isinstance(decision_elapsed_us, int) or isinstance(decision_elapsed_us, bool):
        raise TypeError("decision_elapsed_us must be an integer")
    if decision_elapsed_us < 0:
        raise ValueError("decision_elapsed_us must not be negative")

    summaries: dict[str, Mapping[str, Any]] = {}
    for horizon_s in config.summary_horizons_s:
        history = _snapshot_history(
            session,
            decision_us=decision_elapsed_us,
            horizon_s=horizon_s,
        )
        key = f"{horizon_s:g}s"
        summaries[key] = summarize(history, window_s=horizon_s).to_prompt_dict()

    event_start_us = decision_elapsed_us - round(config.observable_event_lookback_s * 1_000_000.0)
    events: list[Mapping[str, Any]] = []
    for event in _observable_event_records(session, decision_elapsed_us):
        start_us = _time_us(event)
        if start_us is None or start_us > decision_elapsed_us:
            continue
        raw_event = _mapping(event)
        end_us = (
            _time_us(event, prefer_end=True)
            if any(raw_event.get(key) is not None for key in _END_TIME_KEYS)
            else None
        )
        if start_us < event_start_us and (end_us is None or end_us < event_start_us):
            continue
        events.append(_sanitize_observable(event, decision_us=decision_elapsed_us))

    dialogue_start_us = decision_elapsed_us - round(config.dialogue_lookback_s * 1_000_000.0)
    dialogue: list[Mapping[str, Any]] = []
    for utterance in _sequence(session, "transcript", "dialogue"):
        available_us = _time_us(utterance, prefer_end=True)
        if available_us is None:
            available_us = _time_us(utterance)
        if (
            available_us is None
            or available_us < dialogue_start_us
            or available_us > decision_elapsed_us
        ):
            continue
        dialogue.append(_sanitize_observable(utterance, decision_us=decision_elapsed_us))

    phase, stage = _latest_labels(session, decision_elapsed_us, config)
    policy = previous_policy
    if policy is None:
        policy = _previous_policy_at(session, decision_elapsed_us)
    sanitized_policy = (
        None
        if policy is None
        else _sanitize_observable(policy, decision_us=decision_elapsed_us)
    )
    session_id = str(_field(session, "session_id", "unknown-session"))
    return CausalContext(
        session_id=session_id,
        decision_elapsed_us=decision_elapsed_us,
        state_summaries=summaries,
        task=_collect_task(session),
        observable_events=tuple(events),
        past_dialogue=tuple(dialogue),
        previous_policy=sanitized_policy,
        phase=phase,
        stage=stage,
        metadata={"pipeline_config_version": config.version},
    )


__all__ = ["CausalContext", "build_causal_context"]
