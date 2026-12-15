from __future__ import annotations

import hashlib
import string
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from agent_core.control_sequence import CHANNEL_LIMITS, CONTROL_CHANNELS

from .schema import CanonicalSession, QualityIssue, QualityReport, TimedVectorSample

_CORE_POLICY_CONTROLS = set(CONTROL_CHANNELS)
_CHECKSUM_REQUIRED_FILES = {
    "manifest.json",
    "profile_snapshot.json",
    "calibration_snapshot.json",
    "session_setup_snapshot.json",
    "controls.jsonl",
    "states.jsonl",
    "instructor_marks.jsonl",
    "session_summary.json",
}
_MAX_SINGLE_GAP_US = 1_000_000
_MIN_EXCESSIVE_GAP_COUNT = 3
_MAX_GAP_FRACTION = 0.01
_MIN_REQUIRED_STATE_VALID_FRACTION = 0.95
_MIN_POLICY_CONTROL_VALID_FRACTION = 0.99


def _issue(code: str, severity: str, message: str, **details: Any) -> QualityIssue:
    return QualityIssue(code=code, severity=severity, message=message, details=details)


def _gap_statistics(
    samples: tuple[TimedVectorSample, ...], expected_hz: int, max_gap_periods: int
) -> tuple[int, int, float]:
    if len(samples) < 2 or expected_hz <= 0:
        return 0, 0, 0.0
    period_us = 1_000_000.0 / expected_hz
    threshold = period_us * max(1, max_gap_periods)
    gaps = [
        right.elapsed_us - left.elapsed_us
        for left, right in pairwise(samples)
        if right.elapsed_us - left.elapsed_us > threshold
    ]
    return len(gaps), max(gaps, default=0), len(gaps) / max(1, len(samples) - 1)


def _non_monotonic(samples: Iterable[TimedVectorSample]) -> bool:
    previous: int | None = None
    for sample in samples:
        if previous is not None and sample.elapsed_us <= previous:
            return True
        previous = sample.elapsed_us
    return False


def _verify_checksums(root: Path) -> tuple[list[str], list[str], list[str]]:
    path = root / "checksums.sha256"
    if not path.is_file():
        return [], ["checksums.sha256"], sorted(_CHECKSUM_REQUIRED_FILES)
    mismatches: list[str] = []
    malformed: list[str] = []
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError):
        return [], ["checksums.sha256"], sorted(_CHECKSUM_REQUIRED_FILES)
    seen: set[str] = set()
    root_resolved = root.resolve()
    for line in lines:
        if not line.strip():
            continue
        parts = line.strip().split(maxsplit=1)
        if (
            len(parts) != 2
            or len(parts[0]) != 64
            or any(character not in string.hexdigits for character in parts[0])
        ):
            malformed.append(line)
            continue
        expected, raw_name = parts
        name = raw_name.lstrip("* ")
        if not name or name in seen:
            malformed.append(line)
            continue
        seen.add(name)
        candidate = (root / name).resolve()
        try:
            candidate.relative_to(root_resolved)
        except ValueError:
            malformed.append(line)
            continue
        if not candidate.is_file():
            mismatches.append(name)
            continue
        digest = hashlib.sha256()
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest().lower() != expected.lower():
            mismatches.append(name)
    return mismatches, malformed, sorted(_CHECKSUM_REQUIRED_FILES - seen)


def _positive_sampling_rate(raw: Any) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        return None
    return raw


def _mark_time(mark: Any) -> int | None:
    if not isinstance(mark, dict):
        return None
    value = mark.get("elapsed_us")
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def evaluate_session_quality(
    session: CanonicalSession, *, verify_checksums: bool = True
) -> QualityReport:
    issues: list[QualityIssue] = []
    manifest = session.manifest
    summary = session.summary
    mode = manifest.get("mode")
    profile = manifest.get("profile") if isinstance(manifest.get("profile"), dict) else {}

    if manifest.get("complete") is not True or summary.get("complete") is not True:
        issues.append(_issue("incomplete_session", "error", "session is not complete"))
    if mode != "formal":
        code = "survey_not_trainable" if mode == "survey" else "invalid_collection_mode"
        issues.append(_issue(code, "error", "only formal sessions are training candidates", mode=mode))
    if profile.get("status") != "approved":
        issues.append(
            _issue(
                "profile_not_approved",
                "error",
                "the captured aircraft profile is not approved",
                status=profile.get("status"),
            )
        )
    if mode == "formal" and summary.get("formal_training_candidate") is not True:
        issues.append(
            _issue("not_formal_training_candidate", "error", "collector rejected formal training use")
        )
    if summary and summary.get("collection_valid") is not True:
        issues.append(
            _issue(
                "collection_invalid",
                "error",
                "collector marked the session invalid",
                reasons=summary.get("quality_reasons", []),
            )
        )

    if not session.controls or not session.states:
        issues.append(_issue("empty_stream", "error", "control and state streams must be non-empty"))
    if _non_monotonic(session.controls) or _non_monotonic(session.states):
        issues.append(_issue("non_monotonic_time", "error", "elapsed_us must be strictly increasing"))

    sampling = manifest.get("sampling") if isinstance(manifest.get("sampling"), dict) else {}
    control_hz = _positive_sampling_rate(sampling.get("control_hz"))
    state_hz = _positive_sampling_rate(sampling.get("state_hz"))
    max_gap_periods = _positive_sampling_rate(sampling.get("max_gap_periods"))
    if control_hz is None or state_hz is None or max_gap_periods is None:
        issues.append(
            _issue(
                "invalid_sampling_configuration",
                "error",
                "sampling rates and max_gap_periods must be positive integers",
            )
        )
        control_gaps = state_gaps = max_control_gap_us = max_state_gap_us = 0
        control_gap_fraction = state_gap_fraction = 0.0
    else:
        control_gaps, max_control_gap_us, control_gap_fraction = _gap_statistics(
            session.controls, control_hz, max_gap_periods
        )
        state_gaps, max_state_gap_us, state_gap_fraction = _gap_statistics(
            session.states, state_hz, max_gap_periods
        )
        excessive = (
            max(max_control_gap_us, max_state_gap_us) > _MAX_SINGLE_GAP_US
            or (
                max(control_gaps, state_gaps) >= _MIN_EXCESSIVE_GAP_COUNT
                and max(control_gap_fraction, state_gap_fraction) > _MAX_GAP_FRACTION
            )
        )
        if control_gaps or state_gaps:
            issues.append(
                _issue(
                    "sampling_gap" if excessive else "isolated_sampling_gap",
                    "error" if excessive else "warning",
                    "sampling gaps require exclusion before training",
                    control_gaps=control_gaps,
                    state_gaps=state_gaps,
                    control_gap_fraction=control_gap_fraction,
                    state_gap_fraction=state_gap_fraction,
                    max_control_gap_us=max_control_gap_us,
                    max_state_gap_us=max_state_gap_us,
                )
            )

    unresolved_controls = manifest.get("unresolved_controls", [])
    unresolved_states = manifest.get("unresolved_required_states", [])
    if unresolved_controls or unresolved_states:
        issues.append(
            _issue(
                "unresolved_required_channels",
                "error",
                "the manifest contains unresolved required channels",
                controls=unresolved_controls,
                states=unresolved_states,
            )
        )
    missing_policy_controls = sorted(_CORE_POLICY_CONTROLS - set(session.control_names))
    if missing_policy_controls:
        issues.append(
            _issue(
                "missing_policy_controls",
                "error",
                "core policy controls are unavailable",
                channels=missing_policy_controls,
            )
        )
    if session.controls:
        control_validity = np.stack([sample.valid for sample in session.controls])
        control_indexes = {name: index for index, name in enumerate(session.control_names)}
        low_coverage_controls: dict[str, float] = {}
        out_of_range_controls: dict[str, int] = {}
        for channel_index, (name, bounds) in enumerate(zip(CONTROL_CHANNELS, CHANNEL_LIMITS)):
            source_index = control_indexes.get(name)
            if source_index is None:
                continue
            valid_rows = control_validity[:, source_index]
            fraction = float(np.mean(valid_rows))
            if fraction < _MIN_POLICY_CONTROL_VALID_FRACTION:
                low_coverage_controls[name] = fraction
            values = np.asarray(
                [sample.values[source_index] for sample in session.controls], dtype=float
            )[valid_rows]
            minimum, maximum = bounds
            if channel_index < 6:
                minimum /= 100.0
                maximum /= 100.0
            count = int(np.sum((values < minimum - 1e-9) | (values > maximum + 1e-9)))
            if count:
                out_of_range_controls[name] = count
        if low_coverage_controls:
            issues.append(
                _issue(
                    "policy_control_coverage_low",
                    "error",
                    "policy controls do not meet valid-coverage requirements",
                    coverage=low_coverage_controls,
                )
            )
        if out_of_range_controls:
            issues.append(
                _issue(
                    "control_outside_policy_envelope",
                    "error",
                    "normalized controls exceed the executable policy envelope",
                    counts=out_of_range_controls,
                )
            )
    unavailable_required_states = []
    if session.states:
        validity = np.stack([sample.valid for sample in session.states])
        for column, channel in enumerate(session.state_channels):
            if channel.required:
                fraction = float(np.mean(validity[:, column]))
                if fraction < _MIN_REQUIRED_STATE_VALID_FRACTION:
                    unavailable_required_states.append(
                        {"name": channel.name, "valid_fraction": fraction}
                    )
    if unavailable_required_states:
        issues.append(
            _issue(
                "required_states_unavailable",
                "error",
                "required state channels contain no valid samples",
                channels=unavailable_required_states,
            )
        )

    mark_kinds = [str(mark.get("kind", "")) for mark in session.instructor_marks]
    mark_times = [_mark_time(mark) for mark in session.instructor_marks]
    if (
        not mark_kinds
        or mark_kinds[0] != "session_start"
        or mark_kinds[-1] != "session_end"
        or mark_kinds.count("session_start") != 1
        or mark_kinds.count("session_end") != 1
    ):
        issues.append(
            _issue(
                "invalid_session_boundaries",
                "error",
                "marks must contain one leading session_start and one trailing session_end",
            )
        )
    if any(value is None for value in mark_times) or any(
        right < left
        for left, right in zip(
            (value for value in mark_times[:-1] if value is not None),
            (value for value in mark_times[1:] if value is not None),
        )
    ):
        issues.append(
            _issue("invalid_mark_timeline", "error", "mark elapsed_us values must be non-decreasing")
        )

    state_indexes = {name: index for index, name in enumerate(session.state_names)}
    pause_count = replay_count = 0
    for sample in session.states:
        pause_index = state_indexes.get("sim_paused")
        replay_index = state_indexes.get("sim_in_replay")
        if pause_index is not None and sample.valid[pause_index] and sample.values[pause_index] > 0.5:
            pause_count += 1
        if replay_index is not None and sample.valid[replay_index] and sample.values[replay_index] > 0.5:
            replay_count += 1
    if pause_count:
        issues.append(
            _issue("paused_samples", "warning", "paused intervals must be excluded", count=pause_count)
        )
    if replay_count:
        issues.append(
            _issue("replay_samples", "warning", "replay intervals must be excluded", count=replay_count)
        )

    if verify_checksums:
        mismatches, malformed, missing = _verify_checksums(session.session_dir)
        if mismatches or malformed or missing:
            severity = "error" if mode == "formal" else "warning"
            issues.append(
                _issue(
                    "checksum_failure",
                    severity,
                    "session checksum verification failed",
                    mismatches=mismatches,
                    malformed=malformed,
                    missing=missing,
                )
            )

    metrics = {
        "control_frames": len(session.controls),
        "state_frames": len(session.states),
        "control_gaps": control_gaps,
        "state_gaps": state_gaps,
        "control_gap_fraction": control_gap_fraction,
        "state_gap_fraction": state_gap_fraction,
        "paused_samples": pause_count,
        "replay_samples": replay_count,
    }
    return QualityReport(
        trainable=not any(issue.severity == "error" for issue in issues),
        issues=tuple(issues),
        metrics=metrics,
    )
