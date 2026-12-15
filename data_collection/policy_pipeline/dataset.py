from __future__ import annotations

import hashlib
import hmac
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_core.aircraft_profile import (
    DEFAULT_REACTIVE_POLICY_TUNING,
    ReactivePolicyTuning,
)
from agent_core.policy_artifacts import (
    POLICY_COMPILER_VERSION,
    PolicyCompiler,
    PolicyTemplateRegistry,
    parse_policy_artifact,
)
from agent_core.state_summarizer import summarize

from .annotations import (
    AnnotationBundle,
    load_annotation_bundle,
    supervision_for_episode,
)
from .config import DEFAULT_PIPELINE_CONFIG, PipelineConfig
from .context import build_causal_context
from .induction import extract_episode_demonstration, induce_policy_candidates
from .quality import evaluate_session_quality
from .records import CanonicalTrainingRecord, stable_identifier
from .schema import CanonicalSession
from .segmenter import (
    DecisionEpisode,
    build_decision_episodes,
    build_maintenance_candidates,
)
from .timeline import build_policy_grid

DATASET_SCHEMA_VERSION = 1
QWEN_SYSTEM_PROMPT = (
    "Select the next flight-control policy from the supplied causal context. "
    "Return exactly one compact JSON policy artifact matching the output contract. "
    "Do not include analysis, Markdown, or future observations."
)


@dataclass(frozen=True)
class DatasetBuildResult:
    session_id: str
    records: tuple[CanonicalTrainingRecord, ...]
    report: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "records": [record.to_dict() for record in self.records],
            "report": dict(self.report),
        }


def _json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _participant_group(
    session: CanonicalSession,
    annotations: AnnotationBundle,
    dataset_salt: str,
) -> tuple[str, bool, str | None]:
    if not dataset_salt:
        raise ValueError("dataset_salt is required")
    site = session.manifest.get("site")
    site_id = str(site.get("site_id", "unknown-site")) if isinstance(site, Mapping) else "unknown-site"
    participant_id = annotations.participant_metadata.get("participant_id", "").strip()
    missing = not participant_id
    subject = participant_id if participant_id else session.session_id
    digest = hmac.new(
        dataset_salt.encode("utf-8"),
        f"{site_id}\0{subject}".encode(),
        hashlib.sha256,
    ).hexdigest()[:24]
    instructor_id = annotations.participant_metadata.get("instructor_id", "").strip()
    instructor_group = None
    if instructor_id:
        instructor_digest = hmac.new(
            dataset_salt.encode("utf-8"),
            f"{site_id}\0{instructor_id}".encode(),
            hashlib.sha256,
        ).hexdigest()[:24]
        instructor_group = f"instructor-{instructor_digest}"
    return f"participant-{digest}", missing, instructor_group


def _split_for(group_id: str, identity_missing: bool) -> str:
    # A missing participant identity cannot guarantee cross-session isolation,
    # so it is never placed in validation or test automatically.
    if identity_missing:
        return "train"
    bucket = int(hashlib.sha256(group_id.encode("ascii")).hexdigest()[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "validation"
    return "test"


def _quality_dict(report: Any) -> dict[str, Any]:
    return {
        "trainable": report.trainable,
        "metrics": dict(report.metrics),
        "issues": [
            {
                "code": issue.code,
                "severity": issue.severity,
                "message": issue.message,
                "details": dict(issue.details),
            }
            for issue in report.issues
        ],
    }


def _direct_event_score(supervision: Mapping[str, Any]) -> tuple[float | None, bool]:
    scores: list[float] = []
    incomplete = False
    for event in supervision.get("instructor_events", []):
        if not isinstance(event, Mapping):
            continue
        incomplete = incomplete or bool(event.get("incomplete", False))
        score = event.get("score")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            scores.append(float(score))
    return (min(scores) if scores else None), incomplete


def _record_category(
    *,
    session_trainable: bool,
    annotation_blocked: bool,
    selected: Any,
    direct_score: float | None,
    event_incomplete: bool,
    allow_unscored_sft: bool,
    runtime_compatible: bool = True,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if not session_trainable:
        reasons.append("session_quality_failed")
    if annotation_blocked:
        reasons.append("annotation_integrity_failed")
    if selected is None:
        reasons.append("policy_not_identified")
    if not runtime_compatible:
        reasons.append("policy_runtime_incompatible")
    if event_incomplete:
        reasons.append("incomplete_instructor_event")
    if direct_score is not None and direct_score <= 2.0:
        reasons.append("low_instructor_score")
        if (
            session_trainable
            and not annotation_blocked
            and selected is not None
            and not event_incomplete
            and runtime_compatible
        ):
            return "negative", reasons
        return "review", reasons
    if direct_score is not None and direct_score == 3.0:
        reasons.append("neutral_instructor_score")
    if direct_score is None and not allow_unscored_sft:
        reasons.append("direct_instructor_score_missing")
    positive = direct_score is not None and direct_score >= 4.0
    explicitly_unscored = direct_score is None and allow_unscored_sft
    if (
        session_trainable
        and not annotation_blocked
        and selected is not None
        and not event_incomplete
        and runtime_compatible
        and (positive or explicitly_unscored)
    ):
        return "sft", reasons
    return "review", reasons


def _aircraft_icao(session: CanonicalSession) -> str | None:
    aircraft = session.manifest.get("aircraft")
    if not isinstance(aircraft, Mapping):
        return None
    value = aircraft.get("icao")
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().upper()


def _future_outcome(demonstration: Any) -> dict[str, Any]:
    if not demonstration.snapshots:
        return {}
    first = demonstration.snapshots[0]
    last = demonstration.snapshots[-1]
    return {
        "duration_s": demonstration.duration_s,
        "start": {
            "altitude_ft": first.altitude_ft,
            "airspeed_kts": first.airspeed_kts,
            "vertical_speed_fpm": first.vertical_speed_fpm,
            "heading_true_deg": first.heading_true_deg,
            "pitch_deg": first.pitch_deg,
            "roll_deg": first.roll_deg,
        },
        "end": {
            "altitude_ft": last.altitude_ft,
            "airspeed_kts": last.airspeed_kts,
            "vertical_speed_fpm": last.vertical_speed_fpm,
            "heading_true_deg": last.heading_true_deg,
            "pitch_deg": last.pitch_deg,
            "roll_deg": last.roll_deg,
        },
        "trend_summary": summarize(
            demonstration.snapshots,
            window_s=max(0.1, demonstration.duration_s),
        ).to_prompt_dict(),
    }


def _output_contract(registry: PolicyTemplateRegistry) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "allowed_kinds": ["template", "no_action"],
        "template_registry_id": registry.registry_id,
        "template_ids": list(registry.template_ids),
        "inline_policy": "review_only",
    }


def _comparison_key(
    session: CanonicalSession,
    episode: DecisionEpisode,
    supervision: Mapping[str, Any],
    demonstration: Any,
    instructor_group: str | None,
) -> str:
    if instructor_group is None or demonstration is None or not demonstration.snapshots:
        return ""
    profile = session.manifest.get("profile")
    profile_id = profile.get("profile_id") if isinstance(profile, Mapping) else None
    setup = session.setup
    subject = setup.get("training_subject_id") or setup.get("training_subject")
    event_ids = sorted(
        str(event.get("event_id"))
        for event in supervision.get("instructor_events", [])
        if isinstance(event, Mapping) and event.get("event_id")
    )
    start = demonstration.snapshots[0]
    initial_state_bins = {
        "altitude_ft": round(start.altitude_ft / 100.0) * 100.0,
        "airspeed_kts": round(start.airspeed_kts / 5.0) * 5.0,
        "vertical_speed_fpm": round(start.vertical_speed_fpm / 100.0) * 100.0,
        "heading_true_deg": round(start.heading_true_deg / 10.0) * 10.0,
        "pitch_deg": round(start.pitch_deg / 2.0) * 2.0,
        "roll_deg": round(start.roll_deg / 2.0) * 2.0,
    }
    return _json(
        {
            "profile_id": profile_id,
            "aircraft_icao": _aircraft_icao(session),
            "instructor_group": instructor_group,
            "training_subject": subject,
            "event_ids": event_ids,
            "phase": episode.phase,
            "stage": episode.stage,
            "initial_state_bins": initial_state_bins,
        }
    )


def build_session_dataset(
    session: CanonicalSession,
    *,
    dataset_salt: str,
    config: PipelineConfig = DEFAULT_PIPELINE_CONFIG,
    include_maintenance_candidates: bool = True,
    allow_unscored_sft: bool = False,
    registry: PolicyTemplateRegistry | None = None,
    tuning: ReactivePolicyTuning | None = None,
) -> DatasetBuildResult:
    quality = evaluate_session_quality(session)
    quality_payload = _quality_dict(quality)
    annotations = load_annotation_bundle(session)
    blocking_annotation_codes = {
        "annotation_session_mismatch",
        "participant_metadata_conflict",
    }
    annotation_blocked = any(
        issue.code in blocking_annotation_codes for issue in annotations.issues
    )
    participant_group, identity_missing, instructor_group = _participant_group(
        session, annotations, dataset_salt
    )
    split = _split_for(participant_group, identity_missing)
    grid = build_policy_grid(session, tick_hz=10)
    active_registry = registry or PolicyTemplateRegistry.load()
    active_tuning = tuning or DEFAULT_REACTIVE_POLICY_TUNING
    aircraft_icao = _aircraft_icao(session)
    runtime_compatible = active_registry.supports_aircraft(
        active_tuning.tuning_id,
        aircraft_icao,
    )
    episodes = build_decision_episodes(session, config=config)
    if include_maintenance_candidates:
        episodes.extend(build_maintenance_candidates(session, episodes, config=config))
    episodes.sort(key=lambda item: (item.decision_elapsed_us, item.candidate_kind, item.episode_id))

    previous_policy: Mapping[str, Any] | None = None
    records: list[CanonicalTrainingRecord] = []
    counts = {"sft": 0, "negative": 0, "review": 0}
    for episode in episodes:
        context = build_causal_context(
            session,
            episode.decision_elapsed_us,
            config=config,
            previous_policy=previous_policy,
        )
        try:
            demonstration = extract_episode_demonstration(grid, episode)
            induction = induce_policy_candidates(
                session,
                grid,
                episode,
                previous_policy=previous_policy,
                registry=active_registry,
                tuning=active_tuning,
                config=config,
            )
        except ValueError as exc:
            # A malformed/unrepresentable episode remains visible in review
            # output instead of aborting the rest of a long session.
            demonstration = None
            induction = None
            extraction_error = f"{type(exc).__name__}: {exc}"
        else:
            extraction_error = None

        selected = None if induction is None else induction.selected
        candidate_target = (
            selected.artifact
            if selected is not None
            else (
                induction.candidates[0].artifact
                if induction is not None and induction.candidates
                else {"schema_version": 1, "kind": "unresolved"}
            )
        )
        episode_supervision = supervision_for_episode(annotations, episode)
        direct_score, event_incomplete = _direct_event_score(episode_supervision)
        category, category_reasons = _record_category(
            session_trainable=quality.trainable,
            annotation_blocked=annotation_blocked,
            selected=selected,
            direct_score=direct_score,
            event_incomplete=event_incomplete,
            allow_unscored_sft=allow_unscored_sft,
            runtime_compatible=runtime_compatible,
        )
        if extraction_error:
            category = "review"
            category_reasons.append("episode_extraction_failed")
        if "sampling_gap" in episode.boundary_sources:
            category = "review"
            category_reasons.append("sampling_gap_boundary")
        counts[category] += 1

        causal = context.to_dict()
        causal.pop("session_id", None)
        model_input = {
            "schema_version": DATASET_SCHEMA_VERSION,
            "decision_context": causal,
            "output_contract": _output_contract(active_registry),
        }
        reference_controls = (
            []
            if demonstration is None
            else [list(vector) for vector in demonstration.reference_controls]
        )
        reference_digest = hashlib.sha256(_json(reference_controls).encode("utf-8")).hexdigest()
        supervision_payload = {
            **episode_supervision,
            "direct_event_score": direct_score,
            "future_outcome": {} if demonstration is None else _future_outcome(demonstration),
            "reference_controls_10hz": reference_controls,
            "reference_controls_sha256": reference_digest,
            "policy_candidates": (
                [] if induction is None else [candidate.to_dict() for candidate in induction.candidates]
            ),
        }
        profile = session.manifest.get("profile")
        profile_id = profile.get("profile_id") if isinstance(profile, Mapping) else None
        provenance = {
            "source_session_id": session.session_id,
            "episode_start_elapsed_us": episode.demonstration_start_us,
            "episode_end_elapsed_us": episode.demonstration_end_us,
            "participant_group": participant_group,
            "participant_identity_missing": identity_missing,
            "profile_id": profile_id,
            "aircraft_icao": aircraft_icao,
            "runtime_policy_compatible": runtime_compatible,
            "template_registry_id": active_registry.registry_id,
            "reactive_tuning_id": active_tuning.tuning_id,
            "policy_compiler_version": POLICY_COMPILER_VERSION,
            "pipeline_config_version": config.version,
            "annotation_project_ids": list(annotations.project_ids),
        }
        comparison_key = _comparison_key(
            session,
            episode,
            episode_supervision,
            demonstration,
            instructor_group,
        )
        record_quality = {
            "category": category,
            "reasons": list(dict.fromkeys(category_reasons)),
            "session": quality_payload,
            "annotation_issues": [issue.to_dict() for issue in annotations.issues],
            "episode": episode.to_dict(),
            "induction": {} if induction is None else dict(induction.diagnostics),
            "extraction_error": extraction_error,
            "comparison_key": comparison_key,
        }
        record = CanonicalTrainingRecord(
            record_id=stable_identifier(session.session_id, episode.episode_id, prefix="policy-record"),
            session_id=session.session_id,
            episode_id=episode.episode_id,
            split=split,
            input=model_input,
            target=dict(candidate_target),
            supervision=supervision_payload,
            quality=record_quality,
            provenance=provenance,
        )
        records.append(record)
        if (
            selected is not None
            and episode.candidate_kind == "decision"
            and selected.artifact.get("kind") == "template"
        ):
            previous_policy = dict(selected.artifact)

    report = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "session_id": session.session_id,
        "session_trainable": quality.trainable,
        "split": split,
        "participant_identity_missing": identity_missing,
        "instructor_group": instructor_group,
        "aircraft_icao": aircraft_icao,
        "runtime_policy_compatible": runtime_compatible,
        "template_registry_id": active_registry.registry_id,
        "reactive_tuning_id": active_tuning.tuning_id,
        "record_counts": counts,
        "record_count": len(records),
        "annotation_issue_count": len(annotations.issues),
        "session_quality": quality_payload,
    }
    return DatasetBuildResult(session.session_id, tuple(records), report)


def _atomic_write_lines(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> int:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    count = 0
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(_json(row) + "\n")
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return count


def write_canonical_records(
    records: Sequence[CanonicalTrainingRecord], path: str | Path
) -> int:
    return _atomic_write_lines(path, (record.to_dict() for record in records))


def read_canonical_records(path: str | Path) -> tuple[CanonicalTrainingRecord, ...]:
    source = Path(path)
    records: list[CanonicalTrainingRecord] = []
    with source.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise TypeError("record must be an object")
                if raw.get("schema_version") != DATASET_SCHEMA_VERSION:
                    raise ValueError("unsupported canonical record schema_version")
                records.append(CanonicalTrainingRecord(**raw))
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"invalid canonical record at {source}:{line_number}: {exc}"
                ) from exc
    return tuple(records)


def _validate_export_record(
    record: CanonicalTrainingRecord,
    *,
    registry: PolicyTemplateRegistry,
    tuning: ReactivePolicyTuning,
    compiler: PolicyCompiler,
) -> None:
    expected_provenance = {
        "template_registry_id": registry.registry_id,
        "reactive_tuning_id": tuning.tuning_id,
        "policy_compiler_version": POLICY_COMPILER_VERSION,
    }
    for field_name, expected in expected_provenance.items():
        actual = record.provenance.get(field_name)
        if actual != expected:
            raise ValueError(
                f"record {record.record_id}: {field_name} must be {expected!r}, "
                f"got {actual!r}"
            )

    try:
        artifact = parse_policy_artifact(dict(record.target))
        if artifact.kind not in {"template", "no_action"}:
            raise ValueError(
                "supervised export target kind must be template or no_action"
            )
        # Parsing validates the envelope. Compilation additionally binds the
        # current registry/tuning and validates template ID, version, slots,
        # parameter bounds, calibration, and the rendered runtime policy.
        compiler.compile_wire(artifact)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"record {record.record_id}: invalid export policy artifact: {exc}"
        ) from exc


def _export_policy_dependencies(
    registry: PolicyTemplateRegistry | None,
    tuning: ReactivePolicyTuning | None,
) -> tuple[PolicyTemplateRegistry, ReactivePolicyTuning, PolicyCompiler]:
    active_registry = registry or PolicyTemplateRegistry.load()
    active_tuning = tuning or DEFAULT_REACTIVE_POLICY_TUNING
    return (
        active_registry,
        active_tuning,
        PolicyCompiler(registry=active_registry, tuning=active_tuning),
    )


def qwen_sft_rows(
    records: Sequence[CanonicalTrainingRecord],
    *,
    split: str | None = None,
    registry: PolicyTemplateRegistry | None = None,
    tuning: ReactivePolicyTuning | None = None,
) -> Iterable[dict[str, Any]]:
    active_registry, active_tuning, compiler = _export_policy_dependencies(
        registry,
        tuning,
    )
    for record in records:
        if record.quality.get("category") != "sft":
            continue
        if split is not None and record.split != split:
            continue
        _validate_export_record(
            record,
            registry=active_registry,
            tuning=active_tuning,
            compiler=compiler,
        )
        yield {
            "messages": [
                {"role": "system", "content": QWEN_SYSTEM_PROMPT},
                {"role": "user", "content": _json(record.input)},
                {"role": "assistant", "content": _json(record.target)},
            ],
            "metadata": {
                "record_id": record.record_id,
                "split": record.split,
                "template_registry_id": record.provenance.get("template_registry_id"),
                "reactive_tuning_id": record.provenance.get("reactive_tuning_id"),
                "policy_compiler_version": record.provenance.get("policy_compiler_version"),
            },
        }


def qwen_dpo_rows(
    records: Sequence[CanonicalTrainingRecord],
    *,
    split: str = "train",
    registry: PolicyTemplateRegistry | None = None,
    tuning: ReactivePolicyTuning | None = None,
) -> Iterable[dict[str, Any]]:
    active_registry, active_tuning, compiler = _export_policy_dependencies(
        registry,
        tuning,
    )
    positives: dict[str, list[CanonicalTrainingRecord]] = {}
    negatives: dict[str, list[CanonicalTrainingRecord]] = {}
    for record in records:
        if record.split != split:
            continue
        category = record.quality.get("category")
        if category not in {"sft", "negative"}:
            continue
        _validate_export_record(
            record,
            registry=active_registry,
            tuning=active_tuning,
            compiler=compiler,
        )
        key = str(record.quality.get("comparison_key", ""))
        if not key:
            continue
        if category == "sft":
            positives.setdefault(key, []).append(record)
        else:
            negatives.setdefault(key, []).append(record)
    for key in sorted(set(positives) & set(negatives)):
        for chosen, rejected in zip(
            sorted(positives[key], key=lambda item: item.record_id),
            sorted(negatives[key], key=lambda item: item.record_id),
        ):
            chosen_score = chosen.supervision.get("direct_event_score")
            rejected_score = rejected.supervision.get("direct_event_score")
            if not isinstance(chosen_score, (int, float)) or not isinstance(rejected_score, (int, float)):
                continue
            if chosen_score < 4 or rejected_score > 2 or chosen_score - rejected_score < 2:
                continue
            if _json(chosen.target) == _json(rejected.target):
                continue
            yield {
                "prompt": [
                    {"role": "system", "content": QWEN_SYSTEM_PROMPT},
                    {"role": "user", "content": _json(chosen.input)},
                ],
                "chosen": [{"role": "assistant", "content": _json(chosen.target)}],
                "rejected": [{"role": "assistant", "content": _json(rejected.target)}],
                "metadata": {
                    "chosen_record_id": chosen.record_id,
                    "rejected_record_id": rejected.record_id,
                    "comparison_key_sha256": hashlib.sha256(key.encode("utf-8")).hexdigest(),
                    "pairing_assumption": "same_instructor_and_binned_initial_context",
                    "split": split,
                },
            }


def export_qwen_sft(
    records: Sequence[CanonicalTrainingRecord],
    path: str | Path,
    *,
    split: str | None = None,
    registry: PolicyTemplateRegistry | None = None,
    tuning: ReactivePolicyTuning | None = None,
) -> int:
    return _atomic_write_lines(
        path,
        qwen_sft_rows(
            records,
            split=split,
            registry=registry,
            tuning=tuning,
        ),
    )


def export_qwen_dpo(
    records: Sequence[CanonicalTrainingRecord],
    path: str | Path,
    *,
    split: str = "train",
    registry: PolicyTemplateRegistry | None = None,
    tuning: ReactivePolicyTuning | None = None,
) -> int:
    return _atomic_write_lines(
        path,
        qwen_dpo_rows(
            records,
            split=split,
            registry=registry,
            tuning=tuning,
        ),
    )


__all__ = [
    "DATASET_SCHEMA_VERSION",
    "QWEN_SYSTEM_PROMPT",
    "DatasetBuildResult",
    "build_session_dataset",
    "export_qwen_dpo",
    "export_qwen_sft",
    "qwen_dpo_rows",
    "qwen_sft_rows",
    "read_canonical_records",
    "write_canonical_records",
]
