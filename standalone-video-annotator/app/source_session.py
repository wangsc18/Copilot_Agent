"""Strict parser for Adaptive Data Collector session metadata.

Only the small metadata artifacts are imported here. Large control/state logs
remain in the source session directory; the returned verification scope makes
that boundary explicit instead of claiming that unprovided files were read.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

SOURCE_SCHEMA_VERSION = 1
MAX_METADATA_TEXT = 8 * 1024 * 1024
MAX_TIMING_TEXT = 32 * 1024 * 1024
MAX_MARKS = 100_000
MAX_TIMING_ANCHORS = 1_000_000

_CHECKSUM_LINE = re.compile(r"^([0-9a-fA-F]{64})  ([^\r\n]+)$")
_SESSION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_KNOWN_MARK_KINDS = {
    "session_start",
    "session_end",
    "event_start",
    "event_end",
    "sampling_gap",
    "sync_marker",
    'video_start_requested',
    'video_start_confirmed',
    'video_start_failed',
    'video_stop_requested',
    'video_stopped_low_disk',
    'video_external_toggle_blocked',
    'sampling_end',
    'sync_marker_requested',
    'sync_marker_draw_attempt',
    'sync_marker_draw_summary',
    'audio_reconnect_started',
    'audio_reconnect_recovered',
    'audio_reconnect_failed',
    'audio_capture_failed',
}
_FIELD_TO_FILENAME = {
    "manifest_text": "manifest.json",
    "session_summary_text": "session_summary.json",
    "session_setup_text": "session_setup_snapshot.json",
    "instructor_marks_text": "instructor_marks.jsonl",
    "audio_manifest_text": "audio_manifest.json",
    "audio_timing_text": "audio_timing.jsonl",
    'video_manifest_text': 'video_manifest.json',
    'video_processing_text': 'video_processing.json',
}
_REQUIRED_FIELDS = {
    "manifest_text",
    "session_summary_text",
    "session_setup_text",
    "instructor_marks_text",
    "checksums_text",
}


CORE_SESSION_FILES = frozenset(
    {
        'manifest.json',
        'profile_snapshot.json',
        'calibration_snapshot.json',
        'session_setup_snapshot.json',
        'controls.jsonl',
        'states.jsonl',
        'instructor_marks.jsonl',
        'session_summary.json',
    }
)
SESSION_HASH_CHUNK_BYTES = 1024 * 1024


class SessionValidationError(ValueError):
    """Validation failure safe to expose through the local API."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def load_source_session_directory(
    directory: Path,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    try:
        root = Path(directory).expanduser().resolve(strict=True)
    except OSError as exc:
        raise SessionValidationError(
            'session_path_not_found',
            'Session 文件夹不存在或无法访问',
        ) from exc
    if not root.is_dir():
        _fail('session_path_not_found', 'Session 路径必须是文件夹')

    payload: dict[str, Any] = {}
    for field, filename in _FIELD_TO_FILENAME.items():
        path = _resolved_session_file(root, filename, required=field in _REQUIRED_FIELDS)
        if path is None:
            continue
        maximum = MAX_TIMING_TEXT if field == 'audio_timing_text' else MAX_METADATA_TEXT
        payload[field] = _read_session_text(path, field, maximum)

    checksums = _resolved_session_file(root, 'checksums.sha256', required=True)
    assert checksums is not None
    payload['checksums_text'] = _read_session_text(
        checksums,
        'checksums_text',
        MAX_METADATA_TEXT,
    )
    declared = _parse_checksums(payload['checksums_text'])
    observed: dict[str, str] = {}
    for filename in declared:
        if filename == 'video_processing.json':
            continue
        path = _resolved_session_file(root, filename, required=True)
        assert path is not None
        observed[filename] = _sha256_session_file(path)
    payload['file_sha256'] = observed
    return parse_source_session(payload)


def _resolved_session_file(root: Path, filename: str, *, required: bool) -> Path | None:
    candidate = root / filename
    if not candidate.exists():
        if required:
            _fail('missing_session_files', f'Session 缺少 {filename}')
        return None
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise SessionValidationError(
            'session_file_unavailable',
            f'Session 文件无法访问：{filename}',
        ) from exc
    if resolved.parent != root or not resolved.is_file():
        _fail('invalid_session_path', f'Session 文件路径无效：{filename}')
    return resolved


def _read_session_text(path: Path, field: str, maximum: int) -> str:
    try:
        if path.stat().st_size > maximum * 4:
            _fail('text_too_large', f'{field} 内容过大')
        return path.read_text(encoding='utf-8')
    except UnicodeDecodeError as exc:
        raise SessionValidationError(
            'invalid_encoding',
            f'{field} 必须使用 UTF-8 编码',
        ) from exc
    except OSError as exc:
        raise SessionValidationError(
            'session_file_unavailable',
            f'Session 文件无法读取：{path.name}',
        ) from exc


def _sha256_session_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open('rb') as source:
            while chunk := source.read(SESSION_HASH_CHUNK_BYTES):
                digest.update(chunk)
    except OSError as exc:
        raise SessionValidationError(
            'session_file_unavailable',
            f'Session 文件无法读取：{path.name}',
        ) from exc
    return digest.hexdigest()


def parse_source_session(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Validate raw session texts and return normalized metadata plus exact bytes."""

    if not isinstance(payload, dict):
        _fail("invalid_source_session", "采集 Session 格式无效")
    allowed = set(_FIELD_TO_FILENAME) | {"checksums_text", "session_id"}
    allowed.add('file_sha256')
    if set(payload) - allowed:
        _fail("unknown_fields", "采集 Session 包含不支持的字段")
    missing = sorted(field for field in _REQUIRED_FIELDS if field not in payload)
    if missing:
        _fail("missing_session_files", "缺少必要的采集 Session 元数据")
    if ("audio_manifest_text" in payload) != ("audio_timing_text" in payload):
        _fail("incomplete_audio_metadata", "audio_manifest 与 audio_timing 必须同时提供")

    files: dict[str, bytes] = {}
    for field, filename in _FIELD_TO_FILENAME.items():
        if field not in payload:
            continue
        maximum = MAX_TIMING_TEXT if field == "audio_timing_text" else MAX_METADATA_TEXT
        text = _text(payload[field], field, maximum)
        files[filename] = text.encode("utf-8")
    checksum_text = _text(payload["checksums_text"], "checksums_text", MAX_METADATA_TEXT)
    files["checksums.sha256"] = checksum_text.encode("utf-8")
    declared = _parse_checksums(checksum_text)
    if not CORE_SESSION_FILES.issubset(declared):
        _fail('incomplete_checksums', 'checksums.sha256 未覆盖完整 Adaptive Session 核心文件')
    for filename, content in files.items():
        if filename == "checksums.sha256":
            continue
        # This post-session status file changes while the background worker
        # runs, so it is deliberately outside the immutable checksum set.
        if filename == 'video_processing.json':
            continue
        expected = declared.get(filename)
        if expected is None:
            _fail("checksum_missing", f"checksums.sha256 未覆盖 {filename}")
        actual = hashlib.sha256(content).hexdigest()
        if actual != expected:
            _fail("checksum_mismatch", f"{filename} 的 SHA-256 校验失败")

    verified_names = {name for name in files if name != 'checksums.sha256'}
    observed = payload.get('file_sha256', {})
    if not isinstance(observed, dict) or len(observed) > 100:
        _fail('invalid_observed_checksums', 'file_sha256 格式无效')
    for filename, digest in observed.items():
        if filename not in declared or not isinstance(digest, str) or not re.fullmatch(
            r'[0-9a-fA-F]{64}', digest
        ):
            _fail('invalid_observed_checksums', 'file_sha256 包含无效文件或摘要')
        if digest.lower() != declared[filename]:
            _fail('checksum_mismatch', f'{filename} 的 SHA-256 校验失败')
        verified_names.add(filename)
    verification_scope = (
        'full_session' if set(declared).issubset(verified_names) else 'imported_metadata'
    )

    manifest = _json_object(files["manifest.json"], "manifest.json")
    summary = _json_object(files["session_summary.json"], "session_summary.json")
    setup = _json_object(files["session_setup_snapshot.json"], "session_setup_snapshot.json")
    _validate_manifest(manifest)
    _validate_summary(summary)
    if manifest.get('video') is not None and 'video_manifest.json' not in files:
        _fail('missing_session_files', '新版本 Session 缺少 video_manifest.json')

    requested_id = payload.get('session_id')
    manifest_id = manifest.get('session_id')
    if requested_id is not None and manifest_id is not None and requested_id != manifest_id:
        _fail('session_id_mismatch', '请求 Session ID 与 manifest 不一致')
    if requested_id is not None and (
        not isinstance(requested_id, str) or not _SESSION_ID.fullmatch(requested_id)
    ):
        _fail('invalid_session_id', 'Session ID 格式无效')
    session_id = requested_id or manifest_id or 'adaptive-{}'.format(manifest.get('created_t_ms'))

    events, markers, start_elapsed, end_elapsed = _parse_marks(
        files["instructor_marks.jsonl"], session_id
    )
    duration_s = _finite_number(summary.get("duration_s"), "session_summary.duration_s")
    if duration_s <= 0:
        _fail("invalid_session_summary", "Session 时长必须大于零")
    duration_us = int(round(duration_s * 1_000_000))
    if end_elapsed > duration_us + 2_000_000:
        _fail("inconsistent_session_clock", "事件时间超出 Session 汇总时长")

    profile = manifest.get("profile")
    audio_spec = manifest.get("audio")
    normalized: dict[str, Any] = {
        "schema_version": SOURCE_SCHEMA_VERSION,
        "session_id": session_id,
        "mode": manifest.get(
            'mode', 'formal' if bool(audio_spec.get('required')) else 'survey'
        ),
        "profile_id": profile["profile_id"],
        "created_t_ms": manifest["created_t_ms"],
        "duration_us": duration_us,
        "session_start_elapsed_us": start_elapsed,
        "session_end_elapsed_us": end_elapsed,
        "collection_valid": summary["collection_valid"],
        "telemetry_usable": summary.get("telemetry_usable", summary["collection_valid"]),
        "audio_usable": summary.get("audio_usable"),
        "video_usable": summary.get("video_usable"),
        "multimodal_usable": summary.get("multimodal_usable"),
        "formal_training_candidate": bool(summary.get("formal_training_candidate", False)),
        "training_subject_id": setup.get("training_subject_id"),
        "training_subject_label": setup.get("training_subject_label"),
        "task_text": setup.get("task_text", ""),
        "checksum_verification": {
            "verified_files": sorted(verified_names),
            "declared_files": sorted(declared),
            "scope": verification_scope,
        },
        "events": events,
        "sync_markers": markers,
        "alignment": None,
        "audio": None,
        'video': None,
    }

    if "audio_manifest.json" in files:
        if 'audio.wav' not in declared:
            _fail('checksum_missing', 'checksums.sha256 未覆盖 audio.wav')
        audio_manifest = _json_object(files["audio_manifest.json"], "audio_manifest.json")
        anchors = _parse_audio(audio_manifest, files["audio_timing.jsonl"])
        warnings: list[str] = []
        if not audio_manifest["capture_valid"]:
            warnings.append("capture_invalid")
        if audio_manifest.get("discontinuities", 0):
            warnings.append("capture_discontinuities")
        if audio_manifest.get("timestamp_errors", 0):
            warnings.append("timestamp_errors")
        if audio_manifest.get("signal_detected") is False:
            warnings.append("no_signal_detected")
        if audio_manifest.get('reconnect_gap_count', 0):
            warnings.append('reconnect_gaps')
        if audio_manifest.get('header_finalized') is False:
            warnings.append('wav_header_not_finalized')
        normalized["audio"] = {
            "capture_valid": audio_manifest["capture_valid"],
            "usable": (
                normalized['audio_usable']
                if normalized['audio_usable'] is not None
                else audio_manifest["capture_valid"]
            ),
            "uploaded": False,
            "sample_format": "pcm_s16le",
            "sample_rate_hz": audio_manifest["sample_rate_hz"],
            "channels": audio_manifest["channels"],
            "frames": audio_manifest["frames"],
            "duration_us": audio_manifest["duration_us"],
            "first_elapsed_us": audio_manifest["first_elapsed_us"],
            "last_elapsed_us": audio_manifest["last_elapsed_us"],
            "header_finalized": audio_manifest.get('header_finalized', True),
            "coverage_ratio": audio_manifest.get('coverage_ratio'),
            "gap_frames": audio_manifest.get('gap_frames', 0),
            "reconnect_attempts": audio_manifest.get('reconnect_attempts', 0),
            "reconnect_successes": audio_manifest.get('reconnect_successes', 0),
            "reconnect_failures": audio_manifest.get('reconnect_failures', 0),
            "reconnect_gap_count": audio_manifest.get('reconnect_gap_count', 0),
            "reconnect_gap_duration_us": audio_manifest.get(
                'reconnect_gap_duration_us', 0
            ),
            "terminal_error": audio_manifest.get('terminal_error'),
            "stream_url": None,
            "timing_url": None,
            "warnings": warnings,
        }
        normalized["_audio_timing_anchors"] = anchors

    processing = None
    if 'video_processing.json' in files:
        processing = _parse_video_processing(
            _json_object(files['video_processing.json'], 'video_processing.json')
        )
    if 'video_manifest.json' in files:
        video_manifest = _json_object(files['video_manifest.json'], 'video_manifest.json')
        normalized['video'] = _parse_video_manifest(
            video_manifest,
            processing=processing,
            video_usable=normalized['video_usable'],
        )

    return normalized, files


def _validate_manifest(value: dict[str, Any]) -> None:
    if value.get("schema_version") != 1 or value.get("complete") is not True:
        _fail("unsupported_session", "manifest.json 不是完整的 Adaptive Session v1")
    plugin = value.get("plugin")
    if not isinstance(plugin, dict) or plugin.get("name") != "Co-Pilot Adaptive Data Collector":
        _fail("unsupported_session", "manifest.json 不是 Adaptive Data Collector 输出")
    if value.get("control_semantics") != "profile_ordered_raw_inputs":
        _fail("unsupported_session", "manifest.json 控制语义不受支持")
    if not _integer(value.get("created_t_ms"), minimum=1):
        _fail("invalid_manifest", "manifest.created_t_ms 无效")
    manifest_id = value.get('session_id')
    if manifest_id is not None and (
        not isinstance(manifest_id, str) or not _SESSION_ID.fullmatch(manifest_id)
    ):
        _fail('invalid_manifest', 'manifest.session_id 无效')
    mode = value.get('mode')
    if mode is not None and mode not in {'survey', 'formal'}:
        _fail('invalid_manifest', 'manifest.mode 无效')
    profile = value.get("profile")
    if not isinstance(profile, dict) or not isinstance(profile.get("profile_id"), str):
        _fail("invalid_manifest", "manifest.profile 无效")
    sampling = value.get("sampling")
    if not isinstance(sampling, dict) or sampling.get("clock") != "session_epoch_ms+qpc_elapsed_us":
        _fail("unsupported_clock", "Session 时钟格式不受支持")
    audio = value.get("audio")
    if not isinstance(audio, dict) or not isinstance(audio.get("required"), bool):
        _fail("invalid_manifest", "manifest.audio 无效")


    video = value.get('video')
    if video is not None and (
        not isinstance(video, dict)
        or video.get('video_schema_version') not in {1, 2, 3}
        or video.get('alignment') != 'visible_sync_marker_manual'
    ):
        _fail('invalid_manifest', 'manifest.video 无效')


def _validate_summary(value: dict[str, Any]) -> None:
    if value.get("schema_version") not in {1, 2} or value.get("complete") is not True:
        _fail("invalid_session_summary", "session_summary.json 未完整结束")
    if not isinstance(value.get("collection_valid"), bool):
        _fail("invalid_session_summary", "session_summary.collection_valid 无效")
    for field in (
        'telemetry_usable', 'audio_usable', 'video_usable', 'multimodal_usable'
    ):
        if field in value and not isinstance(value[field], bool):
            _fail('invalid_session_summary', f'session_summary.{field} is invalid')
    _finite_number(value.get("duration_s"), "session_summary.duration_s")


def _parse_marks(
    content: bytes,
    session_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int]:
    lines = content.decode("utf-8").splitlines()
    if not lines or len(lines) > MAX_MARKS:
        _fail("invalid_marks", "instructor_marks.jsonl 行数无效")
    marks: list[dict[str, Any]] = []
    previous_elapsed = -1
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            _fail("invalid_marks", f"instructor_marks.jsonl 第 {line_number} 行为空")
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SessionValidationError(
                "invalid_marks", f"instructor_marks.jsonl 第 {line_number} 行 JSON 无效"
            ) from exc
        if not isinstance(value, dict) or value.get("kind") not in _KNOWN_MARK_KINDS:
            _fail("invalid_marks", f"instructor_marks.jsonl 第 {line_number} 行类型无效")
        for key in ("t_ms", "elapsed_us", "control_seq"):
            if not _integer(value.get(key), minimum=0):
                _fail("invalid_marks", f"instructor_marks.jsonl 第 {line_number} 行 {key} 无效")
        if value["elapsed_us"] < previous_elapsed:
            _fail("invalid_marks", "instructor_marks.jsonl elapsed_us 未单调递增")
        previous_elapsed = value["elapsed_us"]
        marks.append(value)
    if marks[0]['kind'] != 'session_start':
        _fail('invalid_marks', '事件文件必须由 session_start 开始')
    if sum(mark['kind'] == 'session_start' for mark in marks) != 1 or sum(
        mark['kind'] == 'session_end' for mark in marks
    ) != 1:
        _fail('invalid_marks', '事件文件必须只包含一组 Session 边界')
    end_index = next(index for index, mark in enumerate(marks) if mark['kind'] == 'session_end')
    allowed_legacy_trailing = {
        'video_stop_requested', 'video_external_toggle_blocked',
        'sync_marker_draw_attempt', 'sync_marker_draw_summary',
    }
    if any(mark['kind'] not in allowed_legacy_trailing for mark in marks[end_index + 1:]):
        _fail('invalid_marks', 'session_end 之后包含非终结技术记录')
    marks = marks[: end_index + 1]

    events: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    active: dict[str, Any] | None = None
    marker_ids: set[str] = set()
    for mark in marks[1:-1]:
        kind = mark["kind"]
        if kind == "event_start":
            event_id = mark.get("event_id")
            label = mark.get("event_label")
            if active is not None or not isinstance(event_id, str) or not event_id:
                _fail("invalid_event_sequence", "事件开始/结束顺序无效")
            if not isinstance(label, str) or not label or len(label) > 500:
                _fail("invalid_event_sequence", "事件标签无效")
            active = mark
        elif kind == "event_end":
            if active is None or mark.get("event_id") != active.get("event_id"):
                _fail("invalid_event_sequence", "事件结束与当前事件不匹配")
            if mark["elapsed_us"] < active["elapsed_us"]:
                _fail("invalid_event_sequence", "事件结束时间早于开始时间")
            score = mark.get("score")
            if score is not None and (not _integer(score, minimum=1) or score > 5):
                _fail("invalid_event_sequence", "事件评分必须为 1 到 5")
            incomplete = mark.get("incomplete", False)
            if not isinstance(incomplete, bool):
                _fail("invalid_event_sequence", "事件 incomplete 字段无效")
            source_id = hashlib.sha256(
                f"{session_id}\0{active['event_id']}\0{active['elapsed_us']}".encode()
            ).hexdigest()[:24]
            events.append(
                {
                    "source_event_id": f"evt-{source_id}",
                    "event_id": active["event_id"],
                    "event_label": active["event_label"],
                    "start_elapsed_us": active["elapsed_us"],
                    "end_elapsed_us": mark["elapsed_us"],
                    "start_control_seq": active["control_seq"],
                    "end_control_seq": mark["control_seq"],
                    "score": score,
                    "incomplete": incomplete,
                }
            )
            active = None
        elif kind in {'sync_marker', 'sync_marker_requested'}:
            raw_id = mark.get("marker_id", f"sync-{len(markers) + 1}")
            if (
                not isinstance(raw_id, str)
                or not _SESSION_ID.fullmatch(raw_id)
                or raw_id in marker_ids
            ):
                _fail("invalid_sync_marker", "同步标记 ID 无效或重复")
            label = mark.get("label", raw_id)
            if not isinstance(label, str) or not label.strip() or len(label) > 500:
                _fail("invalid_sync_marker", "同步标记标签无效")
            marker_elapsed = (
                mark.get('trigger_elapsed_us')
                if kind == 'sync_marker_requested'
                else mark['elapsed_us']
            )
            if not _integer(marker_elapsed, minimum=0):
                _fail('invalid_sync_marker', '同步标记时间无效')
            marker_ids.add(raw_id)
            markers.append(
                {
                    "marker_id": raw_id,
                    "label": label.strip(),
                    "elapsed_us": marker_elapsed,
                    "t_ms": mark["t_ms"],
                    "control_seq": mark["control_seq"],
                }
            )
    if active is not None:
        _fail("invalid_event_sequence", "存在未结束的教员事件")
    return events, markers, marks[0]["elapsed_us"], marks[-1]["elapsed_us"]


def _parse_video_manifest(
    value: dict[str, Any],
    *,
    processing: dict[str, Any] | None = None,
    video_usable: bool | None = None,
) -> dict[str, Any]:
    schema_version = value.get('schema_version')
    if schema_version not in {1, 2, 3}:
        _fail('invalid_video_manifest', 'video_manifest.json schema 无效')
    backend = value.get('backend', 'xplane_avi' if schema_version == 1 else None)
    if schema_version >= 2 and backend not in {'ffmpeg', 'xplane_avi'}:
        _fail('invalid_video_manifest', 'video_manifest.backend 无效')
    requested = value.get('requested')
    capture_valid = value.get('capture_valid')
    if not isinstance(requested, bool) or not isinstance(capture_valid, bool):
        _fail('invalid_video_manifest', 'video_manifest 请求/结果字段无效')
    status = value.get('status')
    stored = value.get('stored_filename', '')
    container = value.get('container', '')
    size = value.get('file_size_bytes')
    if not isinstance(status, str) or not status or len(status) > 100:
        _fail('invalid_video_manifest', 'video_manifest.status 无效')
    if not isinstance(stored, str) or stored != stored.replace('\\', '/').split('/')[-1]:
        _fail('invalid_video_manifest', 'video_manifest.stored_filename 无效')
    if container not in {'', 'avi', 'mov', 'mp4'}:
        _fail('invalid_video_manifest', 'video_manifest.container 无效')
    if not _integer(size, minimum=0):
        _fail('invalid_video_manifest', 'video_manifest.file_size_bytes 无效')
    start_request_elapsed_us = _optional_video_elapsed_us(
        value.get('start_request_elapsed_us'),
        'start_request_elapsed_us',
    )
    stop_request_elapsed_us = _optional_video_elapsed_us(
        value.get('stop_request_elapsed_us'),
        'stop_request_elapsed_us',
    )
    if (
        start_request_elapsed_us is not None
        and stop_request_elapsed_us is not None
        and stop_request_elapsed_us < start_request_elapsed_us
    ):
        _fail(
            'invalid_video_manifest',
            'video_manifest.stop_request_elapsed_us precedes start_request_elapsed_us',
        )
    if capture_valid and processing is None:
        if status != 'attached' or not stored or size <= 0 or not container:
            _fail('invalid_video_manifest', 'video_manifest 有效录像字段互相矛盾')
        if not stored.lower().endswith('.' + container):
            _fail('invalid_video_manifest', '录像文件名与容器不一致')
    integrity = value.get('integrity')
    if not isinstance(integrity, dict) or not isinstance(integrity.get('method'), str):
        _fail('invalid_video_manifest', 'video_manifest.integrity 无效')
    processing_status = processing['status'] if processing else (
        'ready' if capture_valid else 'unavailable'
    )
    if processing_status == 'completed':
        output_name = processing.get('output_filename')
        if output_name:
            stored = output_name
            container = Path(output_name).suffix.lower().removeprefix('.')
    effective_usable = processing_status == 'completed' or (
        video_usable if video_usable is not None else capture_valid
    )
    playable = bool(
        effective_usable
        and processing_status in {'ready', 'completed'}
        and stored
        and container in {'mov', 'mp4'}
    )
    return {
        'schema_version': schema_version,
        'backend': backend,
        'requested': requested,
        'capture_valid': capture_valid,
        'usable': bool(effective_usable),
        'playable': playable,
        'processing_status': processing_status,
        'processing': processing,
        'status': status,
        'stored_filename': stored or None,
        'container': container or None,
        'file_size_bytes': size,
        'start_request_elapsed_us': start_request_elapsed_us,
        'stop_request_elapsed_us': stop_request_elapsed_us,
        'integrity': {
            'method': integrity['method'],
            'sha256': None,
            'reason': integrity.get('reason', 'large_media_not_hashed_in_simulator'),
        },
    }


def _parse_video_processing(value: dict[str, Any]) -> dict[str, Any]:
    if value.get('schema_version') != 1:
        _fail('invalid_video_processing', 'video_processing.json schema is invalid')
    state = value.get('state')
    pending_states = {'transcoding', 'validating', 'ready_to_commit', 'output_committed'}
    if state not in pending_states | {'completed', 'failed'}:
        _fail('invalid_video_processing', 'video_processing.state is invalid')

    def safe_filename(field: str) -> str | None:
        raw = value.get(field)
        if raw is None or raw == '':
            return None
        if not isinstance(raw, str) or raw != raw.replace('\\', '/').split('/')[-1]:
            _fail('invalid_video_processing', f'video_processing.{field} is invalid')
        return raw

    error = value.get('error')
    if error is not None and not isinstance(error, (str, dict)):
        _fail('invalid_video_processing', 'video_processing.error is invalid')
    return {
        'schema_version': 1,
        'state': state,
        'status': 'failed' if state == 'failed' else (
            'completed' if state == 'completed' else 'pending'
        ),
        'source_filename': safe_filename('source_filename'),
        'partial_filename': safe_filename('partial_filename'),
        'output_filename': safe_filename('output_filename'),
        'source_size_bytes': value.get('source_size_bytes'),
        'duration_us': value.get('duration_us'),
        'black_duration_us': value.get('black_duration_us'),
        'source_deleted': bool(value.get('source_deleted', False)),
        'error': error,
    }


def _optional_video_elapsed_us(value: Any, field: str) -> int | None:
    # Older collectors omitted these fields or emitted 0/-1 sentinels.
    if value is None:
        return None
    if _integer(value, minimum=1):
        return value
    if not isinstance(value, bool) and isinstance(value, int) and value in {0, -1}:
        return None
    _fail('invalid_video_manifest', f'video_manifest.{field} is invalid')


def _parse_audio(manifest: dict[str, Any], content: bytes) -> list[dict[str, int]]:
    if manifest.get("schema_version") not in {1, 2} or not isinstance(
        manifest.get("capture_valid"), bool
    ):
        _fail("invalid_audio_manifest", "audio_manifest.json 格式无效")
    required_ints = (
        "sample_rate_hz",
        "channels",
        "frames",
        "duration_us",
        "first_elapsed_us",
        "last_elapsed_us",
    )
    if manifest.get('schema_version') == 2:
        for field in (
            'captured_frames', 'gap_frames', 'requested_duration_us',
            'actual_duration_us', 'reconnect_attempts', 'reconnect_successes',
            'reconnect_failures', 'reconnect_gap_count',
            'reconnect_gap_duration_us',
        ):
            if not _integer(manifest.get(field), minimum=0):
                _fail('invalid_audio_manifest', f'audio_manifest.{field} is invalid')
        if not isinstance(manifest.get('header_finalized'), bool):
            _fail('invalid_audio_manifest', 'audio_manifest.header_finalized is invalid')
        coverage = _finite_number(
            manifest.get('coverage_ratio'), 'audio_manifest.coverage_ratio'
        )
        if coverage < 0 or coverage > 1:
            _fail('invalid_audio_manifest', 'audio_manifest.coverage_ratio is invalid')
    for field in required_ints:
        if not _integer(manifest.get(field), minimum=0):
            _fail("invalid_audio_manifest", f"audio_manifest.{field} 无效")
    if manifest["sample_rate_hz"] != 16_000 or manifest["channels"] != 1:
        _fail("unsupported_audio_format", "仅支持 16 kHz 单声道 PCM 音频")
    if manifest.get("sample_format") != "pcm_s16le" or manifest["frames"] <= 0:
        _fail("unsupported_audio_format", "仅支持 pcm_s16le 音频")
    if manifest["last_elapsed_us"] < manifest["first_elapsed_us"]:
        _fail("invalid_audio_manifest", "音频时间边界无效")

    lines = content.decode("utf-8").splitlines()
    if not lines or len(lines) > MAX_TIMING_ANCHORS:
        _fail("invalid_audio_timing", "audio_timing.jsonl 行数无效")
    anchors: list[dict[str, int]] = []
    last_sample = -1
    last_elapsed = -1
    for line_number, line in enumerate(lines, 1):
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SessionValidationError(
                "invalid_audio_timing", f"audio_timing.jsonl 第 {line_number} 行 JSON 无效"
            ) from exc
        if not isinstance(raw, dict):
            _fail("invalid_audio_timing", "audio_timing 锚点格式无效")
        sample_index = raw.get("sample_index")
        elapsed_us = raw.get("elapsed_us")
        if not _integer(sample_index, minimum=0) or not _integer(elapsed_us, minimum=0):
            _fail("invalid_audio_timing", "audio_timing 锚点字段无效")
        if sample_index <= last_sample or elapsed_us <= last_elapsed:
            _fail("invalid_audio_timing", "audio_timing 锚点必须严格递增")
        if sample_index > manifest["frames"]:
            _fail("invalid_audio_timing", "audio_timing 样本位置超出 WAV 帧数")
        anchors.append({"sample_index": sample_index, "elapsed_us": elapsed_us})
        last_sample, last_elapsed = sample_index, elapsed_us
    if anchors[0]["sample_index"] != 0:
        _fail("invalid_audio_timing", "audio_timing 第一个 sample_index 必须为 0")
    if anchors[0]["elapsed_us"] != manifest["first_elapsed_us"]:
        _fail("invalid_audio_timing", "audio_timing 起始时间与 audio_manifest 不一致")
    terminal = {"sample_index": manifest["frames"], "elapsed_us": manifest["last_elapsed_us"]}
    if anchors[-1]["sample_index"] < manifest["frames"]:
        if terminal["elapsed_us"] <= anchors[-1]["elapsed_us"]:
            _fail("invalid_audio_timing", "audio_timing 末端时间无效")
        anchors.append(terminal)
    elif anchors[-1] != terminal:
        _fail("invalid_audio_timing", "audio_timing 末端与 audio_manifest 不一致")
    return anchors


def _parse_checksums(text: str) -> dict[str, str]:
    lines = text.splitlines()
    if not lines:
        _fail("invalid_checksums", "checksums.sha256 为空")
    result: dict[str, str] = {}
    for line_number, line in enumerate(lines, 1):
        match = _CHECKSUM_LINE.fullmatch(line)
        if not match:
            _fail("invalid_checksums", f"checksums.sha256 第 {line_number} 行格式无效")
        digest, filename = match.groups()
        if (
            filename.startswith(("/", "\\"))
            or "/" in filename
            or "\\" in filename
            or filename in {".", ".."}
            or "\x00" in filename
        ):
            _fail("invalid_checksums", "checksums.sha256 包含不安全路径")
        if filename in result:
            _fail("invalid_checksums", "checksums.sha256 包含重复文件")
        result[filename] = digest.lower()
    return result


def _json_object(content: bytes, filename: str) -> dict[str, Any]:
    try:
        value = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SessionValidationError("invalid_session_json", f"{filename} JSON 无效") from exc
    if not isinstance(value, dict):
        _fail("invalid_session_json", f"{filename} 顶层必须是对象")
    return value


def _text(value: Any, field: str, maximum: int) -> str:
    if not isinstance(value, str) or not value or len(value.encode("utf-8")) > maximum:
        _fail("invalid_session_text", f"{field} 不是有效文本或内容过大")
    return value


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail("invalid_number", f"{field} 必须是数字")
    result = float(value)
    if not math.isfinite(result):
        _fail("invalid_number", f"{field} 必须是有限数字")
    return result


def _integer(value: Any, *, minimum: int) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= minimum


def _fail(code: str, message: str) -> None:
    raise SessionValidationError(code, message)
