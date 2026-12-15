#!/usr/bin/env python3
"""Aggregate read-only channel evidence across adaptive collector sessions."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from inspect_session import (
    MEANINGFUL_ACTIVITY_ABS_TOLERANCE,
    PAIRWISE_EXACT_ABS_TOLERANCE,
    PAIRWISE_MAX_NORMALIZED_RMSE,
    PAIRWISE_MIN_DYNAMIC_RANGE,
    PAIRWISE_MIN_OVERLAP,
    PAIRWISE_MIN_R_SQUARED,
    ChannelAccumulator,
    PairwiseAccumulator,
    _boolean_mask,
)

SCHEMA_VERSION = 1
DEFAULT_DUPLICATE_SAMPLE_LIMIT = 2048


class ChannelEvidenceError(RuntimeError):
    """Raised when session evidence cannot be aggregated reliably."""


def _read_json(path: Path, *, required: bool = True) -> dict[str, Any]:
    if not path.is_file():
        if required:
            raise ChannelEvidenceError(f"missing required file: {path}")
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ChannelEvidenceError(f"cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ChannelEvidenceError(f"{path} must contain a JSON object")
    return value


def _string_list(value: Any, *, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ChannelEvidenceError(f"manifest {field_name} must be an array of strings")
    return value


def _variant_counts(values: Counter[str]) -> list[dict[str, Any]]:
    return [
        {"value": value, "sessions": count}
        for value, count in sorted(values.items(), key=lambda item: item[0])
    ]


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _ordered_channels(manifest: dict[str, Any], stream: str) -> list[dict[str, Any]]:
    field_name = f"{stream}_channels"
    length_name = f"{stream}_vector_length"
    raw_channels = manifest.get(field_name)
    vector_length = manifest.get(length_name)
    if (
        not isinstance(raw_channels, list)
        or not isinstance(vector_length, int)
        or isinstance(vector_length, bool)
        or vector_length <= 0
        or len(raw_channels) != vector_length
    ):
        raise ChannelEvidenceError(f"manifest {field_name} does not match {length_name}")

    ordered: list[dict[str, Any] | None] = [None] * vector_length
    names: set[str] = set()
    for raw in raw_channels:
        if not isinstance(raw, dict):
            raise ChannelEvidenceError(f"manifest {field_name} contains a non-object")
        index = raw.get("index")
        name = raw.get("name")
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index >= vector_length
            or ordered[index] is not None
        ):
            raise ChannelEvidenceError(f"manifest {field_name} has an invalid index")
        if not isinstance(name, str) or not name or name in names:
            raise ChannelEvidenceError(f"manifest {field_name} has an invalid or duplicate name")
        names.add(name)
        ordered[index] = raw
    if any(channel is None for channel in ordered):
        raise ChannelEvidenceError(f"manifest {field_name} indexes are not contiguous")
    return [channel for channel in ordered if channel is not None]


@dataclass
class StreamScan:
    channels: list[dict[str, Any]]
    accumulators: list[ChannelAccumulator]
    quality: dict[str, int]
    duplicate_candidates: list[dict[str, Any]]


def _scan_stream(
    root: Path,
    manifest: dict[str, Any],
    stream: str,
    *,
    duplicate_sample_limit: int,
) -> StreamScan:
    channels = _ordered_channels(manifest, stream)
    accumulators = [
        ChannelAccumulator(
            index=int(channel["index"]),
            name=str(channel["name"]),
            label=str(channel.get("label") or channel["name"]),
            selected_source=str(channel.get("selected_source") or ""),
            category=stream,
            kind=str(channel.get("kind")) if channel.get("kind") is not None else None,
        )
        for channel in channels
    ]
    vector_key = "u" if stream == "control" else "x"
    path = root / ("controls.jsonl" if stream == "control" else "states.jsonl")
    if not path.is_file():
        raise ChannelEvidenceError(f"missing required file: {path}")

    state_validity = manifest.get("state_validity")
    state_semantics = str(manifest.get("state_semantics") or "")
    require_valid_mask = stream == "state" and (
        (isinstance(state_validity, dict) and state_validity.get("field") == "valid")
        or "validity_mask" in state_semantics
    )
    quality = {
        "record_count": 0,
        "blank_line_count": 0,
        "malformed_record_count": 0,
        "vector_length_mismatch_count": 0,
        "valid_mask_mismatch_count": 0,
    }
    reservoir: list[list[float | None]] = []
    reservoir_seen = 0
    seed = f"{root.resolve()}|{stream}|channel-evidence-v{SCHEMA_VERSION}"
    rng = random.Random(seed)

    try:
        handle = path.open("r", encoding="utf-8-sig")
    except OSError as exc:
        raise ChannelEvidenceError(f"cannot open {path}: {exc}") from exc

    with handle:
        for line in handle:
            if not line.strip():
                quality["blank_line_count"] += 1
                continue
            quality["record_count"] += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                quality["malformed_record_count"] += 1
                for accumulator in accumulators:
                    accumulator.observe(None, False)
                continue
            if not isinstance(record, dict) or not isinstance(record.get(vector_key), list):
                quality["malformed_record_count"] += 1
                for accumulator in accumulators:
                    accumulator.observe(None, False)
                continue

            values = record[vector_key]
            if len(values) != len(channels):
                quality["vector_length_mismatch_count"] += 1
            mask, mask_mismatch = _boolean_mask(
                record.get("valid"),
                len(channels),
                required=require_valid_mask,
            )
            if mask_mismatch:
                quality["valid_mask_mismatch_count"] += 1

            observations: list[float | None] = []
            for index, accumulator in enumerate(accumulators):
                present = index < len(values)
                value = accumulator.observe(
                    values[index] if present else None,
                    present and mask[index],
                )
                observations.append(value)

            reservoir_seen += 1
            if len(reservoir) < duplicate_sample_limit:
                reservoir.append(observations)
            else:
                replacement = rng.randrange(reservoir_seen)
                if replacement < duplicate_sample_limit:
                    reservoir[replacement] = observations

    duplicate_candidates: list[dict[str, Any]] = []
    eligible = [
        index
        for index, accumulator in enumerate(accumulators)
        if accumulator.valid_count >= PAIRWISE_MIN_OVERLAP
        and accumulator.minimum is not None
        and accumulator.maximum is not None
        and accumulator.maximum - accumulator.minimum >= PAIRWISE_MIN_DYNAMIC_RANGE
    ]
    for left_offset, left_index in enumerate(eligible):
        for right_index in eligible[left_offset + 1 :]:
            pair = PairwiseAccumulator(
                x_index=left_index,
                x_name=accumulators[left_index].name,
                y_index=right_index,
                y_name=accumulators[right_index].name,
            )
            for observations in reservoir:
                pair.observe(observations[left_index], observations[right_index])
            candidate = pair.candidate()
            if candidate is not None:
                candidate["stream"] = stream
                candidate["sampled_records"] = len(reservoir)
                duplicate_candidates.append(candidate)

    return StreamScan(
        channels=channels,
        accumulators=accumulators,
        quality=quality,
        duplicate_candidates=duplicate_candidates,
    )


@dataclass
class AggregateChannel:
    stream: str
    name: str
    labels: Counter[str] = field(default_factory=Counter)
    kinds: Counter[str] = field(default_factory=Counter)
    selected_sources: Counter[str] = field(default_factory=Counter)
    indexes: Counter[str] = field(default_factory=Counter)
    required_sessions: int = 0
    declared_sessions: set[str] = field(default_factory=set)
    resolved_sessions: set[str] = field(default_factory=set)
    unresolved_sessions: set[str] = field(default_factory=set)
    valid_count: int = 0
    invalid_count: int = 0
    zero_count: int = 0
    change_count: int = 0
    meaningful_change_count: int = 0
    varied_sessions: int = 0
    constant_sessions: int = 0
    unavailable_sessions: int = 0
    minimum: float | None = None
    maximum: float | None = None

    def add_definition(
        self,
        session_ref: str,
        definition: dict[str, Any],
        *,
        resolved: bool,
    ) -> None:
        self.declared_sessions.add(session_ref)
        if resolved:
            self.resolved_sessions.add(session_ref)
        else:
            self.unresolved_sessions.add(session_ref)
        self.labels[str(definition.get("label") or self.name)] += 1
        if definition.get("kind") is not None:
            self.kinds[str(definition["kind"])] += 1
        source = str(definition.get("selected_source") or "")
        if source:
            self.selected_sources[source] += 1
        self.indexes[str(definition.get("index"))] += 1
        if definition.get("required") is True:
            self.required_sessions += 1

    def add_unresolved(self, session_ref: str) -> None:
        self.unresolved_sessions.add(session_ref)

    def add_stats(self, accumulator: ChannelAccumulator) -> None:
        self.valid_count += accumulator.valid_count
        self.invalid_count += accumulator.invalid_count
        self.zero_count += accumulator.zero_count
        self.change_count += accumulator.change_count
        self.meaningful_change_count += accumulator.meaningful_change_count
        if accumulator.valid_count == 0:
            self.unavailable_sessions += 1
        elif (
            accumulator.minimum is not None
            and accumulator.maximum is not None
            and accumulator.maximum - accumulator.minimum
            > MEANINGFUL_ACTIVITY_ABS_TOLERANCE
        ):
            self.varied_sessions += 1
        else:
            self.constant_sessions += 1
        if accumulator.minimum is not None:
            self.minimum = (
                accumulator.minimum
                if self.minimum is None
                else min(self.minimum, accumulator.minimum)
            )
        if accumulator.maximum is not None:
            self.maximum = (
                accumulator.maximum
                if self.maximum is None
                else max(self.maximum, accumulator.maximum)
            )

    def to_dict(
        self,
        group_sessions: int,
        duplicate_refs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        observed = self.valid_count + self.invalid_count
        declared_or_unresolved = self.declared_sessions | self.unresolved_sessions
        span = (
            self.maximum - self.minimum
            if self.minimum is not None and self.maximum is not None
            else None
        )
        return {
            "name": self.name,
            "stream": self.stream,
            "labels": _variant_counts(self.labels),
            "kinds": _variant_counts(self.kinds),
            "indexes": _variant_counts(self.indexes),
            "required_sessions": self.required_sessions,
            "resolution": {
                "group_sessions": group_sessions,
                "declared_sessions": len(self.declared_sessions),
                "resolved_sessions": len(self.resolved_sessions),
                "unresolved_sessions": len(self.unresolved_sessions),
                "absent_sessions": group_sessions - len(declared_or_unresolved),
                "resolved_rate_of_group": (
                    len(self.resolved_sessions) / group_sessions if group_sessions else None
                ),
                "selected_sources": _variant_counts(self.selected_sources),
            },
            "validity": {
                "observations": observed,
                "valid_count": self.valid_count,
                "invalid_count": self.invalid_count,
                "valid_rate": self.valid_count / observed if observed else None,
            },
            "activity": {
                "classification": (
                    "varied"
                    if self.varied_sessions > 0
                    else "constant"
                    if self.constant_sessions > 0
                    else "unavailable"
                ),
                "varied_sessions": self.varied_sessions,
                "constant_sessions": self.constant_sessions,
                "unavailable_sessions": self.unavailable_sessions,
                "change_count": self.change_count,
                "meaningful_change_count": self.meaningful_change_count,
                "absolute_tolerance": MEANINGFUL_ACTIVITY_ABS_TOLERANCE,
                "zero_rate": self.zero_count / self.valid_count if self.valid_count else None,
            },
            "range": {"min": self.minimum, "max": self.maximum, "span": span},
            "duplicate_candidates": duplicate_refs,
        }


@dataclass
class PairEvidence:
    stream: str
    channel_names: tuple[str, str]
    sessions: list[dict[str, Any]] = field(default_factory=list)

    def add(self, session_id: str, candidate: dict[str, Any]) -> None:
        self.sessions.append(
            {
                "session_id": session_id,
                "relation": candidate["relation"],
                "overlap": candidate["overlap"],
                "sampled_records": candidate["sampled_records"],
                "r_squared": candidate["r_squared"],
                "normalized_rmse": candidate["normalized_rmse"],
                "max_abs_difference": candidate["max_abs_difference"],
            }
        )


@dataclass
class GroupEvidence:
    fingerprint: str
    training_subject_id: str
    sessions: list[dict[str, Any]] = field(default_factory=list)
    session_refs: set[str] = field(default_factory=set)
    aircraft_icao: Counter[str] = field(default_factory=Counter)
    aircraft_descriptions: Counter[str] = field(default_factory=Counter)
    aircraft_paths: Counter[str] = field(default_factory=Counter)
    subject_labels: Counter[str] = field(default_factory=Counter)
    profiles: Counter[str] = field(default_factory=Counter)
    plugins: Counter[str] = field(default_factory=Counter)
    channels: dict[str, dict[str, AggregateChannel]] = field(
        default_factory=lambda: {"control": {}, "state": {}}
    )
    pairs: dict[tuple[str, str, str], PairEvidence] = field(default_factory=dict)

    def channel(self, stream: str, name: str) -> AggregateChannel:
        return self.channels[stream].setdefault(name, AggregateChannel(stream, name))

    def add_pair(self, session_id: str, candidate: dict[str, Any]) -> None:
        names = tuple(sorted((str(candidate["x_name"]), str(candidate["y_name"]))))
        key = (str(candidate["stream"]), names[0], names[1])
        evidence = self.pairs.setdefault(
            key,
            PairEvidence(stream=key[0], channel_names=(key[1], key[2])),
        )
        evidence.add(session_id, candidate)

    def to_dict(self) -> dict[str, Any]:
        group_session_count = len(self.session_refs)
        pair_results: dict[str, list[dict[str, Any]]] = {"control": [], "state": []}
        duplicate_refs: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for key, evidence in sorted(self.pairs.items()):
            left, right = evidence.channel_names
            left_channel = self.channels[evidence.stream][left]
            right_channel = self.channels[evidence.stream][right]
            co_resolved = len(left_channel.resolved_sessions & right_channel.resolved_sessions)
            relations = Counter(item["relation"] for item in evidence.sessions)
            result = {
                "candidate_only": True,
                "channels": [left, right],
                "supporting_sessions": len(evidence.sessions),
                "co_resolved_sessions": co_resolved,
                "support_rate": len(evidence.sessions) / co_resolved if co_resolved else None,
                "relations": _variant_counts(relations),
                "session_evidence": sorted(
                    evidence.sessions, key=lambda item: str(item["session_id"])
                ),
            }
            pair_results[evidence.stream].append(result)
            for name, other in ((left, right), (right, left)):
                duplicate_refs.setdefault((evidence.stream, name), []).append(
                    {
                        "candidate_only": True,
                        "other_channel": other,
                        "supporting_sessions": len(evidence.sessions),
                        "co_resolved_sessions": co_resolved,
                        "support_rate": result["support_rate"],
                        "relations": result["relations"],
                    }
                )

        streams: dict[str, Any] = {}
        for stream in ("control", "state"):
            stream_channels = [
                channel.to_dict(
                    group_session_count,
                    duplicate_refs.get((stream, channel.name), []),
                )
                for _, channel in sorted(self.channels[stream].items())
            ]
            streams[f"{stream}s"] = {
                "channel_count": len(stream_channels),
                "channels": stream_channels,
                "duplicate_candidates": pair_results[stream],
            }

        return {
            "group_key": {
                "aircraft_fingerprint": self.fingerprint,
                "training_subject_id": self.training_subject_id,
            },
            "aircraft": {
                "icao": _variant_counts(self.aircraft_icao),
                "descriptions": _variant_counts(self.aircraft_descriptions),
                "acf_relative_paths": _variant_counts(self.aircraft_paths),
            },
            "training_subject_labels": _variant_counts(self.subject_labels),
            "profiles": _variant_counts(self.profiles),
            "plugin_versions": _variant_counts(self.plugins),
            "session_count": group_session_count,
            "sessions": sorted(self.sessions, key=lambda item: str(item["session_id"])),
            **streams,
        }


def _unresolved_names(manifest: dict[str, Any], stream: str) -> set[str]:
    if stream == "control":
        return set(
            _string_list(
                manifest.get("unresolved_controls"),
                field_name="unresolved_controls",
            )
        )
    required = _string_list(
        manifest.get("unresolved_required_states"),
        field_name="unresolved_required_states",
    )
    optional = _string_list(
        manifest.get("unresolved_optional_states"),
        field_name="unresolved_optional_states",
    )
    return set(required) | set(optional)


def aggregate_sessions(
    session_dirs: list[str | Path],
    *,
    duplicate_sample_limit: int = DEFAULT_DUPLICATE_SAMPLE_LIMIT,
) -> dict[str, Any]:
    """Return evidence grouped by aircraft fingerprint and training subject."""
    if duplicate_sample_limit < PAIRWISE_MIN_OVERLAP:
        raise ValueError(
            f"duplicate_sample_limit must be at least {PAIRWISE_MIN_OVERLAP}"
        )
    if not session_dirs:
        raise ValueError("at least one session directory is required")

    roots: list[Path] = []
    seen_roots: set[Path] = set()
    for raw_root in session_dirs:
        root = Path(raw_root).expanduser().resolve()
        if root in seen_roots:
            raise ChannelEvidenceError(f"duplicate session directory: {root}")
        if not root.is_dir():
            raise ChannelEvidenceError(f"session directory does not exist: {root}")
        seen_roots.add(root)
        roots.append(root)

    groups: dict[tuple[str, str], GroupEvidence] = {}
    for root in roots:
        manifest = _read_json(root / "manifest.json")
        setup = _read_json(root / "session_setup_snapshot.json", required=False)
        summary = _read_json(root / "session_summary.json", required=False)
        aircraft = manifest.get("aircraft")
        if not isinstance(aircraft, dict):
            raise ChannelEvidenceError(f"manifest aircraft must be an object: {root}")
        fingerprint = aircraft.get("fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ChannelEvidenceError(f"manifest aircraft fingerprint is missing: {root}")
        subject_id = setup.get("training_subject_id") or manifest.get("training_subject_id")
        if not isinstance(subject_id, str) or not subject_id:
            subject_id = "unknown"
        key = (fingerprint, subject_id)
        group = groups.setdefault(key, GroupEvidence(fingerprint, subject_id))

        session_ref = str(root)
        session_id = str(manifest.get("session_id") or root.name)
        if session_ref in group.session_refs:
            raise ChannelEvidenceError(f"duplicate session evidence: {root}")
        group.session_refs.add(session_ref)
        group.aircraft_icao[str(aircraft.get("icao") or "unknown")] += 1
        group.aircraft_descriptions[str(aircraft.get("description") or "unknown")] += 1
        group.aircraft_paths[str(aircraft.get("acf_relative_path") or "unknown")] += 1
        subject_label = setup.get("training_subject_label")
        if isinstance(subject_label, str) and subject_label:
            group.subject_labels[subject_label] += 1
        profile = manifest.get("profile")
        if isinstance(profile, dict):
            group.profiles[str(profile.get("profile_id") or "unknown")] += 1
        plugin = manifest.get("plugin")
        if isinstance(plugin, dict):
            group.plugins[str(plugin.get("version") or "unknown")] += 1

        scans: dict[str, StreamScan] = {}
        for stream in ("control", "state"):
            scan = _scan_stream(
                root,
                manifest,
                stream,
                duplicate_sample_limit=duplicate_sample_limit,
            )
            scans[stream] = scan
            unresolved = _unresolved_names(manifest, stream)
            declared_names: set[str] = set()
            for definition, accumulator in zip(scan.channels, scan.accumulators, strict=True):
                name = str(definition["name"])
                declared_names.add(name)
                aggregate = group.channel(stream, name)
                aggregate.add_definition(
                    session_ref,
                    definition,
                    resolved=name not in unresolved,
                )
                aggregate.add_stats(accumulator)
            for name in unresolved - declared_names:
                group.channel(stream, name).add_unresolved(session_ref)
            for candidate in scan.duplicate_candidates:
                group.add_pair(session_id, candidate)

        group.sessions.append(
            {
                "session_id": session_id,
                "path": session_ref,
                "mode": manifest.get("mode"),
                "manifest_complete": manifest.get("complete"),
                "summary_complete": summary.get("complete"),
                "collection_valid": summary.get("collection_valid"),
                "formal_training_candidate": summary.get("formal_training_candidate"),
                "streams": {
                    "controls": scans["control"].quality,
                    "states": scans["state"].quality,
                },
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": "channel_evidence_aggregate",
        "candidate_only": True,
        "auto_approval_performed": False,
        "approval_status": "not_evaluated",
        "session_count": len(roots),
        "group_count": len(groups),
        "grouping": ["aircraft_fingerprint", "training_subject_id"],
        "activity": {
            "absolute_tolerance": MEANINGFUL_ACTIVITY_ABS_TOLERANCE,
            "note": "Counts reset at each session boundary.",
        },
        "duplicate_detection": {
            "candidate_only": True,
            "method": "deterministic_reservoir_sample_pairwise_affine_scan",
            "sample_limit_per_stream_per_session": duplicate_sample_limit,
            "min_overlap": PAIRWISE_MIN_OVERLAP,
            "min_dynamic_range": PAIRWISE_MIN_DYNAMIC_RANGE,
            "exact_abs_tolerance": PAIRWISE_EXACT_ABS_TOLERANCE,
            "min_r_squared": PAIRWISE_MIN_R_SQUARED,
            "max_normalized_rmse": PAIRWISE_MAX_NORMALIZED_RMSE,
            "note": "Candidates require manual semantic review and never approve a Profile.",
        },
        "groups": [groups[key].to_dict() for key in sorted(groups)],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate read-only channel evidence by aircraft fingerprint and training subject."
        )
    )
    parser.add_argument("session_dirs", nargs="+", help="Completed session directories")
    parser.add_argument(
        "--duplicate-sample-limit",
        type=int,
        default=DEFAULT_DUPLICATE_SAMPLE_LIMIT,
        help="Maximum deterministic reservoir samples per stream and session",
    )
    parser.add_argument("--output", type=Path, help="Write JSON to this path instead of stdout")
    parser.add_argument("--compact", action="store_true", help="Emit compact JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        evidence = aggregate_sessions(
            args.session_dirs,
            duplicate_sample_limit=args.duplicate_sample_limit,
        )
        payload = json.dumps(
            evidence,
            ensure_ascii=True,
            indent=None if args.compact else 2,
            separators=(",", ":") if args.compact else None,
        )
        if args.output is None:
            print(payload)
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload + "\n", encoding="utf-8")
    except (ChannelEvidenceError, OSError, ValueError) as exc:
        print(f"channel evidence aggregation failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
