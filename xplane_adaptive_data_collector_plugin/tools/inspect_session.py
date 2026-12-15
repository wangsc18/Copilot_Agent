#!/usr/bin/env python3
"""Inspect an adaptive collector session without modifying it."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GROUPS = ("all", "dynamic", "controls", "navigation")
NAVIGATION_PREFIXES = ("hsi_", "nav1_", "nav2_", "adf", "gps", "ils_", "fms_")
MEANINGFUL_ACTIVITY_ABS_TOLERANCE = 1e-4
PAIRWISE_MIN_OVERLAP = 20
PAIRWISE_MIN_DYNAMIC_RANGE = 1e-3
PAIRWISE_EXACT_ABS_TOLERANCE = 1e-6
PAIRWISE_MIN_R_SQUARED = 0.999
PAIRWISE_MAX_NORMALIZED_RMSE = 0.01


class SessionInspectionError(RuntimeError):
    """Raised when the session cannot be inspected reliably."""


@dataclass
class ChannelAccumulator:
    index: int
    name: str
    label: str
    selected_source: str
    category: str
    kind: str | None = None
    valid_count: int = 0
    invalid_count: int = 0
    zero_count: int = 0
    change_count: int = 0
    minimum: float | None = None
    maximum: float | None = None
    _previous: float | None = None
    _activity_anchor: float | None = None
    meaningful_change_count: int = 0

    def observe(self, raw_value: Any, valid: bool) -> float | None:
        if not valid or isinstance(raw_value, bool):
            self.invalid_count += 1
            self._previous = None
            self._activity_anchor = None
            return None

        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            self.invalid_count += 1
            self._previous = None
            self._activity_anchor = None
            return None

        if not math.isfinite(value):
            self.invalid_count += 1
            self._previous = None
            self._activity_anchor = None
            return None

        self.valid_count += 1
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)
        if value == 0.0:
            self.zero_count += 1
        if self._previous is not None and value != self._previous:
            self.change_count += 1
        if self._activity_anchor is None:
            self._activity_anchor = value
        elif abs(value - self._activity_anchor) > MEANINGFUL_ACTIVITY_ABS_TOLERANCE:
            self.meaningful_change_count += 1
            self._activity_anchor = value
        self._previous = value
        return value

    def to_dict(self) -> dict[str, Any]:
        total = self.valid_count + self.invalid_count
        span = (
            self.maximum - self.minimum
            if self.minimum is not None and self.maximum is not None
            else None
        )
        availability = (
            "unavailable"
            if self.valid_count == 0
            else "partial"
            if self.invalid_count > 0
            else "available"
        )
        activity = (
            "unavailable"
            if self.valid_count == 0
            else "varied"
            if span is not None and span > MEANINGFUL_ACTIVITY_ABS_TOLERANCE
            else "constant"
        )
        result: dict[str, Any] = {
            "index": self.index,
            "name": self.name,
            "label": self.label,
            "selected_source": self.selected_source,
            "category": self.category,
            "min": self.minimum,
            "max": self.maximum,
            "span": span,
            "change_count": self.change_count,
            "meaningful_change_count": self.meaningful_change_count,
            "activity_abs_tolerance": MEANINGFUL_ACTIVITY_ABS_TOLERANCE,
            "valid_count": self.valid_count,
            "invalid_count": self.invalid_count,
            "valid_rate": self.valid_count / total if total else None,
            "zero_rate": self.zero_count / self.valid_count if self.valid_count else None,
            "availability": availability,
            "activity": activity,
        }
        if self.kind is not None:
            result["kind"] = self.kind
        return result


@dataclass
class PairwiseAccumulator:
    x_index: int
    x_name: str
    y_index: int
    y_name: str
    overlap: int = 0
    sum_x: float = 0.0
    sum_y: float = 0.0
    sum_xx: float = 0.0
    sum_yy: float = 0.0
    sum_xy: float = 0.0
    min_x: float | None = None
    max_x: float | None = None
    min_y: float | None = None
    max_y: float | None = None
    max_abs_difference: float = 0.0

    def observe(self, x: float | None, y: float | None) -> None:
        if x is None or y is None:
            return
        self.overlap += 1
        self.sum_x += x
        self.sum_y += y
        self.sum_xx += x * x
        self.sum_yy += y * y
        self.sum_xy += x * y
        self.min_x = x if self.min_x is None else min(self.min_x, x)
        self.max_x = x if self.max_x is None else max(self.max_x, x)
        self.min_y = y if self.min_y is None else min(self.min_y, y)
        self.max_y = y if self.max_y is None else max(self.max_y, y)
        self.max_abs_difference = max(self.max_abs_difference, abs(x - y))

    def candidate(self) -> dict[str, Any] | None:
        if self.overlap < PAIRWISE_MIN_OVERLAP:
            return None
        assert self.min_x is not None and self.max_x is not None
        assert self.min_y is not None and self.max_y is not None
        span_x = self.max_x - self.min_x
        span_y = self.max_y - self.min_y
        if span_x < PAIRWISE_MIN_DYNAMIC_RANGE or span_y < PAIRWISE_MIN_DYNAMIC_RANGE:
            return None

        n = float(self.overlap)
        centered_xx = self.sum_xx - (self.sum_x * self.sum_x / n)
        centered_yy = self.sum_yy - (self.sum_y * self.sum_y / n)
        centered_xy = self.sum_xy - (self.sum_x * self.sum_y / n)
        if centered_xx <= 0.0 or centered_yy <= 0.0:
            return None

        slope = centered_xy / centered_xx
        intercept = (self.sum_y - slope * self.sum_x) / n
        residual_sum_squares = max(
            0.0,
            centered_yy - (centered_xy * centered_xy / centered_xx),
        )
        normalized_rmse = math.sqrt(residual_sum_squares / n) / span_y
        r_squared = min(
            1.0,
            max(0.0, (centered_xy * centered_xy) / (centered_xx * centered_yy)),
        )

        if self.max_abs_difference <= PAIRWISE_EXACT_ABS_TOLERANCE:
            relation = "exact_duplicate_candidate"
        elif (
            r_squared >= PAIRWISE_MIN_R_SQUARED
            and normalized_rmse <= PAIRWISE_MAX_NORMALIZED_RMSE
        ):
            relation = "affine_coupling_candidate"
        else:
            return None

        return {
            "relation": relation,
            "candidate_only": True,
            "x_index": self.x_index,
            "x_name": self.x_name,
            "y_index": self.y_index,
            "y_name": self.y_name,
            "overlap": self.overlap,
            "slope": slope,
            "intercept": intercept,
            "r_squared": r_squared,
            "normalized_rmse": normalized_rmse,
            "max_abs_difference": self.max_abs_difference,
        }


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise SessionInspectionError(f"missing required file: {path.name}") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SessionInspectionError(f"cannot read {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise SessionInspectionError(f"{path.name} must contain a JSON object")
    return value


def _read_optional_json(path: Path) -> tuple[dict[str, Any], str | None]:
    if not path.is_file():
        return {}, None
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return {}, f"cannot read {path.name}: {exc}"
    if not isinstance(value, dict):
        return {}, f"{path.name} must contain a JSON object"
    return value, None


def _nested_object(value: dict[str, Any], key: str) -> dict[str, Any]:
    nested = value.get(key)
    return nested if isinstance(nested, dict) else {}


def _first_present(*values: Any) -> Any:
    return next((value for value in values if value is not None), None)


def _first_text(*values: Any) -> str | None:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value
    return None


def _modality_status(usable: bool, attempted: bool) -> str:
    if usable:
        return "USABLE"
    return "UNUSABLE" if attempted else "NOT_RECORDED"


def _state_category(channel: dict[str, Any]) -> str:
    name = str(channel.get("name", "")).casefold()
    source = str(channel.get("selected_source", "")).casefold()
    if name.startswith(NAVIGATION_PREFIXES):
        return "navigation"
    if (
        "/controls/" in source
        or name.startswith("actual_")
        or "_control_" in name
        or "_trim_" in name
    ):
        return "controls"
    return "dynamic"


def _build_channels(
    raw_channels: Any,
    vector_length: int,
    *,
    stream: str,
) -> list[ChannelAccumulator]:
    if not isinstance(raw_channels, list) or len(raw_channels) != vector_length:
        raise SessionInspectionError(
            f"manifest {stream}_channels does not match {stream}_vector_length"
        )

    ordered: list[ChannelAccumulator | None] = [None] * vector_length
    for raw_channel in raw_channels:
        if not isinstance(raw_channel, dict):
            raise SessionInspectionError(f"manifest {stream}_channels contains a non-object")
        index = raw_channel.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            raise SessionInspectionError(f"manifest {stream} channel index must be an integer")
        if index < 0 or index >= vector_length or ordered[index] is not None:
            raise SessionInspectionError(f"manifest {stream} channel index {index} is invalid")
        name = str(raw_channel.get("name", "")).strip()
        if not name:
            raise SessionInspectionError(f"manifest {stream} channel {index} has no name")
        category = "controls" if stream == "control" else _state_category(raw_channel)
        ordered[index] = ChannelAccumulator(
            index=index,
            name=name,
            label=str(raw_channel.get("label", name)),
            selected_source=str(raw_channel.get("selected_source", "")),
            category=category,
            kind=str(raw_channel.get("kind")) if raw_channel.get("kind") is not None else None,
        )
    if any(channel is None for channel in ordered):
        raise SessionInspectionError(f"manifest {stream} channel indexes are not contiguous")
    return [channel for channel in ordered if channel is not None]


def _boolean_mask(
    raw_mask: Any,
    vector_length: int,
    *,
    required: bool,
) -> tuple[list[bool], bool]:
    if raw_mask is None:
        return [not required] * vector_length, required
    if not isinstance(raw_mask, list):
        return [False] * vector_length, True
    mismatch = len(raw_mask) != vector_length or any(not isinstance(item, bool) for item in raw_mask)
    mask = [item is True for item in raw_mask[:vector_length]]
    if len(mask) < vector_length:
        mask.extend([False] * (vector_length - len(mask)))
    return mask, mismatch


def _scan_jsonl(
    path: Path,
    vector_key: str,
    channels: list[ChannelAccumulator],
    *,
    require_valid_mask: bool = False,
    collect_pairwise: bool = False,
) -> dict[str, Any]:
    result = {
        "record_count": 0,
        "blank_line_count": 0,
        "malformed_record_count": 0,
        "vector_length_mismatch_count": 0,
        "valid_mask_mismatch_count": 0,
    }
    pairs = (
        [
            PairwiseAccumulator(
                x_index=x_index,
                x_name=channels[x_index].name,
                y_index=y_index,
                y_name=channels[y_index].name,
            )
            for x_index in range(len(channels))
            for y_index in range(x_index + 1, len(channels))
        ]
        if collect_pairwise
        else []
    )
    try:
        handle = path.open("r", encoding="utf-8-sig")
    except (FileNotFoundError, OSError) as exc:
        raise SessionInspectionError(f"cannot open {path.name}: {exc}") from exc

    with handle:
        for line in handle:
            if not line.strip():
                result["blank_line_count"] += 1
                continue
            result["record_count"] += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                result["malformed_record_count"] += 1
                for channel in channels:
                    channel.observe(None, False)
                continue
            if not isinstance(record, dict) or not isinstance(record.get(vector_key), list):
                result["malformed_record_count"] += 1
                for channel in channels:
                    channel.observe(None, False)
                continue

            values = record[vector_key]
            if len(values) != len(channels):
                result["vector_length_mismatch_count"] += 1
            mask, mask_mismatch = _boolean_mask(
                record.get("valid"),
                len(channels),
                required=require_valid_mask,
            )
            if mask_mismatch:
                result["valid_mask_mismatch_count"] += 1
            observations: list[float | None] = []
            for index, channel in enumerate(channels):
                present = index < len(values)
                observations.append(
                    channel.observe(
                        values[index] if present else None,
                        present and mask[index],
                    )
                )
            for pair in pairs:
                pair.observe(observations[pair.x_index], observations[pair.y_index])
    if collect_pairwise:
        result["pairwise_thresholds"] = {
            "candidate_only": True,
            "min_overlap": PAIRWISE_MIN_OVERLAP,
            "min_dynamic_range": PAIRWISE_MIN_DYNAMIC_RANGE,
            "exact_abs_tolerance": PAIRWISE_EXACT_ABS_TOLERANCE,
            "min_r_squared": PAIRWISE_MIN_R_SQUARED,
            "max_normalized_rmse": PAIRWISE_MAX_NORMALIZED_RMSE,
        }
        result["pairwise_candidates"] = [
            candidate
            for pair in pairs
            if (candidate := pair.candidate()) is not None
        ]
    return result


def _positive_int(value: Any, default: int = 0) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else default


def _manifest_string_list(manifest: dict[str, Any], key: str) -> list[str]:
    raw = manifest.get(key, [])
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise SessionInspectionError(f"manifest {key} must be an array of strings")
    return raw


def _filtered_channels(
    channels: Iterable[ChannelAccumulator], group: str
) -> list[dict[str, Any]]:
    if group == "all":
        return [channel.to_dict() for channel in channels]
    return [channel.to_dict() for channel in channels if channel.category == group]


def inspect_session(session_dir: str | Path, group: str = "all") -> dict[str, Any]:
    """Return a read-only, stream-computed quality and channel summary."""
    if group not in GROUPS:
        raise ValueError(f"group must be one of: {', '.join(GROUPS)}")

    root = Path(session_dir).expanduser()
    if not root.is_dir():
        raise SessionInspectionError(f"session directory does not exist: {root}")

    manifest = _read_json(root / "manifest.json")
    summary = _read_json(root / "session_summary.json")
    audio_manifest, audio_manifest_error = _read_optional_json(root / "audio_manifest.json")
    video_manifest, video_manifest_error = _read_optional_json(root / "video_manifest.json")
    video_processing, video_processing_error = _read_optional_json(
        root / "video_processing.json"
    )
    control_length = _positive_int(manifest.get("control_vector_length"))
    state_length = _positive_int(manifest.get("state_vector_length"))
    if control_length == 0 or state_length == 0:
        raise SessionInspectionError("manifest vector lengths must be positive integers")

    controls = _build_channels(
        manifest.get("control_channels"), control_length, stream="control"
    )
    states = _build_channels(manifest.get("state_channels"), state_length, stream="state")
    declares_state_masks = (
        manifest.get("state_semantics") == "profile_ordered_numeric_with_validity_mask"
        or "state_validity" in manifest
    )
    control_scan = _scan_jsonl(
        root / "controls.jsonl",
        "u",
        controls,
        collect_pairwise=True,
    )
    state_scan = _scan_jsonl(
        root / "states.jsonl",
        "x",
        states,
        require_valid_mask=declares_state_masks,
    )

    profile = manifest.get("profile") if isinstance(manifest.get("profile"), dict) else {}
    aircraft = manifest.get("aircraft") if isinstance(manifest.get("aircraft"), dict) else {}
    sampling = manifest.get("sampling") if isinstance(manifest.get("sampling"), dict) else {}
    reasons = summary.get("quality_reasons")
    warnings = summary.get("quality_warnings")
    collection_valid = summary.get("collection_valid") is True
    complete = manifest.get("complete") is True and summary.get("complete") is True
    writer_failed = summary.get("writer_failed") is True
    summary_audio = _nested_object(summary, "audio")
    summary_video = _nested_object(summary, "video")
    telemetry_usable = (
        summary.get("telemetry_usable") is True
        if "telemetry_usable" in summary
        else collection_valid and complete and not writer_failed
    )
    audio_attempted = any(
        value is True
        for value in (
            audio_manifest.get("attempted"),
            summary_audio.get("attempted"),
        )
    )
    video_attempted = any(
        value is True
        for value in (
            video_manifest.get("attempted"),
            video_manifest.get("requested"),
            summary_video.get("attempted"),
            summary_video.get("requested"),
        )
    )
    audio_usable = (
        summary.get("audio_usable") is True
        if "audio_usable" in summary
        else audio_manifest.get("capture_valid") is True
        or summary_audio.get("capture_valid") is True
    )
    video_usable = (
        summary.get("video_usable") is True
        if "video_usable" in summary
        else video_manifest.get("content_valid") is True
        or video_manifest.get("capture_valid") is True
        or summary_video.get("content_valid") is True
        or summary_video.get("capture_valid") is True
    )
    multimodal_usable = (
        summary.get("multimodal_usable") is True
        if "multimodal_usable" in summary
        else telemetry_usable and audio_usable and video_usable
    )
    recorded_status = "PASSED" if collection_valid and complete and not writer_failed else "FAILED"
    scan_status = "PASSED"
    for scan in (control_scan, state_scan):
        if any(
            scan[key] > 0
            for key in (
                "malformed_record_count",
                "vector_length_mismatch_count",
                "valid_mask_mismatch_count",
            )
        ):
            scan_status = "FAILED"
            break
    if group not in ("all", "controls"):
        control_scan["pairwise_candidates"] = []

    return {
        "session_dir": str(root.resolve()),
        "group": group,
        "quality": {
            "recorded_status": recorded_status,
            "inspection_status": scan_status,
            "complete": complete,
            "collection_valid": collection_valid,
            "formal_training_candidate": summary.get("formal_training_candidate") is True,
            "writer_failed": writer_failed,
            "quality_reasons": reasons if isinstance(reasons, list) else [],
            "quality_warnings": warnings if isinstance(warnings, list) else [],
            "duration_s": summary.get("duration_s"),
            "read_failures": summary.get("read_failures"),
            "sampling_gaps": summary.get("sampling_gaps"),
            "non_finite_values": summary.get("non_finite_values"),
        },
        "modalities": {
            "telemetry": {
                "status": _modality_status(telemetry_usable, True),
                "usable": telemetry_usable,
            },
            "audio": {
                "status": _modality_status(audio_usable, audio_attempted),
                "attempted": audio_attempted,
                "usable": audio_usable,
                "schema_version": _first_present(
                    audio_manifest.get("schema_version"),
                    summary_audio.get("schema_version"),
                ),
                "capture_valid": _first_present(
                    audio_manifest.get("capture_valid"),
                    summary_audio.get("capture_valid"),
                ),
                "header_finalized": _first_present(
                    audio_manifest.get("header_finalized"),
                    summary_audio.get("header_finalized"),
                ),
                "coverage_ratio": _first_present(
                    audio_manifest.get("coverage_ratio"),
                    summary_audio.get("coverage_ratio"),
                ),
                "reconnect_attempts": _first_present(
                    audio_manifest.get("reconnect_attempts"),
                    summary_audio.get("reconnect_attempts"),
                ),
                "sustained_audio_activity_detected": _first_present(
                    audio_manifest.get("sustained_audio_activity_detected"),
                    audio_manifest.get("speech_activity_detected"),
                    summary_audio.get("sustained_audio_activity_detected"),
                    summary_audio.get("speech_activity_detected"),
                ),
                "terminal_error": _first_text(
                    audio_manifest.get("terminal_error"),
                    audio_manifest.get("error"),
                    summary_audio.get("terminal_error"),
                    summary_audio.get("error"),
                    audio_manifest_error,
                ),
            },
            "video": {
                "status": _modality_status(video_usable, video_attempted),
                "attempted": video_attempted,
                "usable": video_usable,
                "schema_version": _first_present(
                    video_manifest.get("schema_version"),
                    summary_video.get("schema_version"),
                ),
                "capture_valid": _first_present(
                    video_manifest.get("capture_valid"),
                    summary_video.get("capture_valid"),
                ),
                "content_valid": _first_present(
                    video_manifest.get("content_valid"),
                    summary_video.get("content_valid"),
                ),
                "processing_state": _first_present(
                    video_processing.get("state"),
                    _nested_object(video_manifest, "processing").get("state"),
                    _nested_object(video_manifest, "processing").get("status"),
                    summary_video.get("processing_state"),
                    summary_video.get("processing_status"),
                ),
                "source_filename": _first_present(
                    _nested_object(video_manifest, "source").get("filename"),
                    summary_video.get("source_filename"),
                ),
                "output_filename": _first_text(
                    video_processing.get("output_filename"),
                    _nested_object(video_manifest, "processing").get("output_filename"),
                    video_manifest.get("filename"),
                    summary_video.get("filename"),
                ),
                "terminal_error": _first_text(
                    video_processing.get("terminal_error"),
                    video_processing.get("error"),
                    _nested_object(video_manifest, "processing").get("terminal_error"),
                    video_manifest.get("error"),
                    summary_video.get("error"),
                    video_manifest_error,
                    video_processing_error,
                ),
            },
            "multimodal_usable": multimodal_usable,
        },
        "session": {
            "mode": manifest.get("mode"),
            "profile_id": profile.get("profile_id"),
            "aircraft_icao": aircraft.get("icao"),
            "aircraft_description": aircraft.get("description"),
            "control_hz": sampling.get("control_hz"),
            "state_hz": sampling.get("state_hz"),
        },
        "channel_resolution": {
            "unresolved_controls": _manifest_string_list(
                manifest, "unresolved_controls"
            ),
            "unresolved_required_states": _manifest_string_list(
                manifest, "unresolved_required_states"
            ),
            "unresolved_optional_states": _manifest_string_list(
                manifest, "unresolved_optional_states"
            ),
        },
        "controls": {
            **control_scan,
            "expected_record_count": summary.get("control_frames"),
            "vector_length": control_length,
            "channels": _filtered_channels(controls, group),
        },
        "states": {
            **state_scan,
            "valid_mask_required": declares_state_masks,
            "expected_record_count": summary.get("state_frames"),
            "vector_length": state_length,
            "channels": _filtered_channels(states, group),
        },
    }


def _format_number(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.7g}"
    return str(value)


def _print_stream(name: str, stream: dict[str, Any]) -> None:
    channels = stream["channels"]
    expected = stream.get("expected_record_count")
    print(
        f"{name.capitalize()}: {stream['record_count']} records"
        f" (summary={_format_number(expected)}), vector={stream['vector_length']},"
        f" shown={len(channels)}"
    )
    anomalies = [
        f"malformed={stream['malformed_record_count']}",
        f"vector_mismatch={stream['vector_length_mismatch_count']}",
        f"mask_mismatch={stream['valid_mask_mismatch_count']}",
    ]
    if any(stream[key] for key in (
        "malformed_record_count",
        "vector_length_mismatch_count",
        "valid_mask_mismatch_count",
    )):
        print("  Scan anomalies: " + ", ".join(anomalies))
    if not channels:
        return
    print(
        "  idx name                             min         max        span"
        " meaningful   valid% availability activity"
    )
    for channel in channels:
        valid_rate = channel["valid_rate"]
        valid_text = "-" if valid_rate is None else f"{valid_rate * 100:6.1f}%"
        print(
            f"  {channel['index']:>3} {channel['name'][:32]:<32}"
            f" {_format_number(channel['min']):>11} {_format_number(channel['max']):>11}"
            f" {_format_number(channel['span']):>11}"
            f" {channel['meaningful_change_count']:>10} {valid_text:>8}"
            f" {channel['availability']:>12} {channel['activity']:>10}"
        )
    candidates = stream.get("pairwise_candidates", [])
    if candidates:
        print("  Pairwise control candidates (diagnostic only; not causal proof):")
        for candidate in candidates:
            print(
                f"    {candidate['relation']}: {candidate['x_name']} ->"
                f" {candidate['y_name']} | n={candidate['overlap']} |"
                f" slope={_format_number(candidate['slope'])} |"
                f" intercept={_format_number(candidate['intercept'])} |"
                f" R2={_format_number(candidate['r_squared'])} |"
                f" NRMSE={_format_number(candidate['normalized_rmse'])}"
            )


def print_human_report(report: dict[str, Any]) -> None:
    quality = report["quality"]
    session = report["session"]
    resolution = report["channel_resolution"]
    modalities = report["modalities"]
    reasons = ", ".join(str(item) for item in quality["quality_reasons"]) or "none"
    warnings = ", ".join(str(item) for item in quality["quality_warnings"]) or "none"
    print(f"Session: {report['session_dir']}")
    print(
        f"Mode: {session['mode']} | Profile: {session['profile_id']} |"
        f" Aircraft: {session['aircraft_icao']} ({session['aircraft_description']})"
    )
    print(
        f"Recorded quality: {quality['recorded_status']} | complete={quality['complete']} |"
        f" formal_candidate={quality['formal_training_candidate']} | duration_s="
        f"{_format_number(quality['duration_s'])}"
    )
    print(f"Inspection scan: {quality['inspection_status']}")
    print(
        "Usability: telemetry=" + modalities["telemetry"]["status"]
        + " | audio=" + modalities["audio"]["status"]
        + " | video=" + modalities["video"]["status"]
        + " | multimodal="
        + ("USABLE" if modalities["multimodal_usable"] else "UNUSABLE")
    )
    audio = modalities["audio"]
    print(
        "Audio: coverage=" + _format_number(audio["coverage_ratio"])
        + " | WAV_header_finalized=" + _format_number(audio["header_finalized"])
        + " | reconnect_attempts=" + _format_number(audio["reconnect_attempts"])
        + " | sustained_activity="
        + _format_number(audio["sustained_audio_activity_detected"])
        + " (activity is not speech-content verification)"
    )
    if audio["terminal_error"]:
        print("  Audio error: " + str(audio["terminal_error"]))
    video = modalities["video"]
    print(
        "Video: processing=" + _format_number(video["processing_state"])
        + " | capture_valid=" + _format_number(video["capture_valid"])
        + " | content_valid=" + _format_number(video["content_valid"])
        + " | output=" + _format_number(video["output_filename"])
    )
    if video["terminal_error"]:
        print("  Video error: " + str(video["terminal_error"]))
    print(
        f"Reasons: {reasons} | Warnings: {warnings} | read_failures="
        f"{_format_number(quality['read_failures'])} | sampling_gaps="
        f"{_format_number(quality['sampling_gaps'])} | non_finite="
        f"{_format_number(quality['non_finite_values'])}"
    )
    print(
        f"Sampling: controls={_format_number(session['control_hz'])} Hz |"
        f" states={_format_number(session['state_hz'])} Hz | group={report['group']}"
    )
    print(
        "Unresolved: controls="
        + (", ".join(resolution["unresolved_controls"]) or "none")
    )
    print(
        "  required states="
        + (", ".join(resolution["unresolved_required_states"]) or "none")
    )
    print(
        "  optional states="
        + (", ".join(resolution["unresolved_optional_states"]) or "none")
    )
    print(
        "Activity rule: varied when valid span > "
        f"{MEANINGFUL_ACTIVITY_ABS_TOLERANCE:g}; constant means no meaningful"
        " variation was observed in this session."
    )
    _print_stream("controls", report["controls"])
    _print_stream("states", report["states"])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only inspection of an adaptive collector session."
    )
    parser.add_argument("session_dir", type=Path, help="Path to the completed session directory")
    parser.add_argument("--group", choices=GROUPS, default="all", help="Channel group to show")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = _build_parser().parse_args(argv)
    try:
        report = inspect_session(args.session_dir, args.group)
    except (SessionInspectionError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print_human_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
