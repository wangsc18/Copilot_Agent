from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from .annotations import load_annotation_bundle
from .context import build_causal_context
from .dataset import (
    build_session_dataset,
    export_qwen_dpo,
    export_qwen_sft,
    read_canonical_records,
    write_canonical_records,
)
from .quality import evaluate_session_quality
from .segmenter import build_decision_episodes, build_maintenance_candidates
from .session_loader import SessionLoadError, load_canonical_session
from .timeline import build_policy_grid


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(_dump(value) + "\n", encoding="utf-8")
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _quality_payload(report: Any) -> dict[str, Any]:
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


def _inspect(args: argparse.Namespace) -> int:
    session = load_canonical_session(args.session)
    quality = evaluate_session_quality(session, verify_checksums=not args.no_checksums)
    grid = build_policy_grid(session, tick_hz=args.tick_hz)
    annotations = load_annotation_bundle(session)
    payload = {
        "session_id": session.session_id,
        "mode": session.manifest.get("mode"),
        "profile": session.manifest.get("profile"),
        "raw": {
            "control_frames": len(session.controls),
            "state_frames": len(session.states),
            "control_channels": list(session.control_names),
            "state_channel_count": len(session.state_names),
        },
        "policy_grid": {
            "tick_hz": grid.tick_hz,
            "ticks": len(grid),
            "start_elapsed_us": int(grid.elapsed_us[0]) if len(grid) else None,
            "end_elapsed_us": int(grid.elapsed_us[-1]) if len(grid) else None,
            "invalid_state_ticks": int((~grid.state_valid.any(axis=1)).sum()),
        },
        "quality": _quality_payload(quality),
        "annotations": {
            "projects": list(annotations.project_ids),
            "aligned_intervals": len(annotations.annotations),
            "instructor_events": len(annotations.instructor_events),
            "issues": [issue.to_dict() for issue in annotations.issues],
            "participant_metadata_present": sorted(annotations.participant_metadata),
        },
    }
    print(_dump(payload))
    return 0 if quality.trainable else 2


def _segment(args: argparse.Namespace) -> int:
    session = load_canonical_session(args.session)
    episodes = build_decision_episodes(session)
    maintenance = build_maintenance_candidates(session, episodes) if args.with_maintenance else []
    payload = {
        "session_id": session.session_id,
        "decision_episodes": [episode.to_dict() for episode in episodes],
        "maintenance_candidates": [episode.to_dict() for episode in maintenance],
    }
    if args.include_context:
        payload["causal_contexts"] = [
            build_causal_context(session, episode.decision_elapsed_us).to_dict()
            for episode in episodes
        ]
    if args.output:
        _write_json(Path(args.output), payload)
    else:
        print(_dump(payload))
    return 0


def _dataset_salt(args: argparse.Namespace) -> str:
    value = os.getenv(args.dataset_salt_env, "")
    if not value:
        raise ValueError(
            f"environment variable {args.dataset_salt_env} is required for de-identified participant splits"
        )
    return value


def _build(args: argparse.Namespace) -> int:
    salt = _dataset_salt(args)
    output = Path(args.output_dir)
    all_records = []
    reports = []
    failures: list[dict[str, str]] = []
    for raw_path in args.sessions:
        try:
            session = load_canonical_session(raw_path)
            result = build_session_dataset(
                session,
                dataset_salt=salt,
                include_maintenance_candidates=not args.no_maintenance,
                allow_unscored_sft=args.allow_unscored_sft,
            )
        except (OSError, TypeError, ValueError) as exc:
            failures.append({"session": Path(raw_path).name, "error": f"{type(exc).__name__}: {exc}"})
            if args.fail_fast:
                raise
            continue
        all_records.extend(result.records)
        reports.append(dict(result.report))

    canonical_count = write_canonical_records(all_records, output / "canonical_records.jsonl")
    review_count = write_canonical_records(
        [record for record in all_records if record.quality.get("category") == "review"],
        output / "review_records.jsonl",
    )
    negative_count = write_canonical_records(
        [record for record in all_records if record.quality.get("category") == "negative"],
        output / "negative_records.jsonl",
    )
    export_counts: dict[str, int] = {}
    for split in ("train", "validation", "test"):
        export_counts[f"sft_{split}"] = export_qwen_sft(
            all_records, output / f"qwen_sft_{split}.jsonl", split=split
        )
    export_counts["dpo_train"] = export_qwen_dpo(
        all_records, output / "qwen_dpo_train.jsonl", split="train"
    )
    build_report = {
        "session_reports": reports,
        "failures": failures,
        "canonical_records": canonical_count,
        "review_records": review_count,
        "negative_records": negative_count,
        "exports": export_counts,
    }
    _write_json(output / "build_report.json", build_report)
    print(_dump(build_report))
    return 1 if failures else 0


def _export_qwen(args: argparse.Namespace) -> int:
    records = read_canonical_records(args.records)
    output = Path(args.output_dir)
    counts = {
        split: export_qwen_sft(records, output / f"qwen_sft_{split}.jsonl", split=split)
        for split in ("train", "validation", "test")
    }
    counts["dpo_train"] = export_qwen_dpo(
        records, output / "qwen_dpo_train.jsonl", split="train"
    )
    print(_dump(counts))
    return 0


def _calibration_report(args: argparse.Namespace) -> int:
    records = read_canonical_records(args.records)
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        for candidate in record.supervision.get("policy_candidates", []):
            if not isinstance(candidate, Mapping) or not isinstance(candidate.get("metrics"), Mapping):
                continue
            profile_id = str(record.provenance.get("profile_id") or "unknown-profile")
            template_id = str(candidate.get("template_id") or "no-template")
            groups[(profile_id, template_id)].append(candidate["metrics"])
    rows = []
    for (profile_id, template_id), metrics in sorted(groups.items()):
        rows.append(
            {
                "profile_id": profile_id,
                "template_id": template_id,
                "candidate_count": len(metrics),
                "mean_fit_score": fmean(float(item["score"]) for item in metrics),
                "mean_normalized_rmse": fmean(float(item["normalized_rmse"]) for item in metrics),
                "mean_direction_agreement": fmean(float(item["direction_agreement"]) for item in metrics),
            }
        )
    payload = {
        "writes_registry": False,
        "purpose": "evidence report for aircraft-specific calibration review",
        "groups": rows,
    }
    if args.output:
        _write_json(Path(args.output), payload)
    else:
        print(_dump(payload))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m data_collection.policy_pipeline",
        description="Build auditable policy supervision from Adaptive Collector sessions.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    inspect_parser = commands.add_parser("inspect", help="load and quality-check one session")
    inspect_parser.add_argument("session")
    inspect_parser.add_argument("--tick-hz", type=int, default=10)
    inspect_parser.add_argument("--no-checksums", action="store_true")
    inspect_parser.set_defaults(handler=_inspect)

    segment_parser = commands.add_parser("segment", help="show inferred causal decision episodes")
    segment_parser.add_argument("session")
    segment_parser.add_argument("--output")
    segment_parser.add_argument("--with-maintenance", action="store_true")
    segment_parser.add_argument("--include-context", action="store_true")
    segment_parser.set_defaults(handler=_segment)

    build = commands.add_parser("build", help="build canonical, review, SFT, and DPO artifacts")
    build.add_argument("sessions", nargs="+")
    build.add_argument("--output-dir", required=True)
    build.add_argument("--dataset-salt-env", default="COPILOT_DATASET_SALT")
    build.add_argument("--allow-unscored-sft", action="store_true")
    build.add_argument("--no-maintenance", action="store_true")
    build.add_argument("--fail-fast", action="store_true")
    build.set_defaults(handler=_build)

    export = commands.add_parser("export-qwen", help="export Qwen SFT/DPO JSONL from canonical records")
    export.add_argument("records")
    export.add_argument("--output-dir", required=True)
    export.set_defaults(handler=_export_qwen)

    calibrate = commands.add_parser("calibrate", help="summarize fit evidence without changing registry")
    calibrate.add_argument("records")
    calibrate.add_argument("--output")
    calibrate.set_defaults(handler=_calibration_report)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (OSError, SessionLoadError, TypeError, ValueError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


__all__ = ["build_parser", "main"]
