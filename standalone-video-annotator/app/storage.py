"""Filesystem persistence and validation for annotation projects.

The storage layer intentionally uses only Python's standard library. Each
project is a directory containing one uploaded video and one atomic JSON
record. Keeping the data beside the application makes backup and migration a
normal folder copy operation.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import threading
import uuid
import wave
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

from .source_session import (
    MAX_METADATA_TEXT,
    SessionValidationError,
    _parse_video_processing,
    load_source_session_directory,
    parse_source_session,
)

SCHEMA_VERSION = "1.2"
SUPPORTED_SCHEMA_VERSIONS = {'1.0', '1.1', SCHEMA_VERSION}
CHUNK_SIZE = 1024 * 1024
MAX_TEXT_LENGTH = 20_000
MAX_OVERALL_COMMENT_LENGTH = 50_000
MAX_ANNOTATION_COMMENT_LENGTH = 100_000
MAX_TITLE_LENGTH = 120
MAX_DURATION_SECONDS = 7 * 24 * 60 * 60
MAX_ANNOTATIONS_PER_PROJECT = 10_000
MAX_ALIGNMENT_ANCHORS = 2
MAX_AUDIO_HEADER_BYTES = 64 * 1024
LINKED_SIDECAR_DIRECTORY = '.copilot-annotations'
LINKED_EXPORT_JSON = 'annotations.json'
LINKED_EXPORT_CSV = 'annotations.csv'

PARTICIPANT_METADATA_FIELDS = (
    'participant_id',
    'training_stage',
    'experience_level',
    'instructor_id',
    'crew_role',
)
PARTICIPANT_METADATA_LIMITS = {
    'participant_id': 120,
    'training_stage': 200,
    'experience_level': 200,
    'instructor_id': 120,
    'crew_role': 100,
}
PARTICIPANT_METADATA_LABELS = {
    'participant_id': '学员匿名编号',
    'training_stage': '训练阶段',
    'experience_level': '经验水平',
    'instructor_id': '教员匿名编号',
    'crew_role': '机组角色',
}

COMPETENCY_DIMENSIONS = (
    "communication",
    "leadership_teamwork",
    "situation_awareness",
    "problem_solving",
)

ALLOWED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".m4v",
    ".webm",
    ".ogg",
    ".ogv",
    ".mov",
}
ALLOWED_IMPORT_EXTENSIONS = {'.avi'}

LOGGER = logging.getLogger(__name__)


def utc_now() -> str:
    """Return a stable RFC 3339 UTC timestamp."""

    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


class StorageError(Exception):
    """A safe error that may be returned to an API client."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class ProjectStore:
    """Thread-safe, JSON-backed project repository."""

    def __init__(self, data_dir: Path, max_upload_bytes: int) -> None:
        self.data_dir = data_dir.expanduser().resolve()
        self.projects_dir = self.data_dir / "projects"
        self.lock_path = self.data_dir / ".storage.lock"
        self.max_upload_bytes = max_upload_bytes
        self._lock = threading.RLock()
        self._upload_lock = threading.Lock()
        self.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._set_private_permissions(self.data_dir, 0o700)
        self.projects_dir.mkdir(parents=False, exist_ok=True, mode=0o700)
        self._set_private_permissions(self.projects_dir, 0o700)
        with self.lock_path.open("a+b") as lock_file:
            if lock_file.tell() == 0:
                lock_file.write(b"\0")
                lock_file.flush()
        self._set_private_permissions(self.lock_path, 0o600)

    # ------------------------------------------------------------------
    # Project lifecycle
    # ------------------------------------------------------------------

    def list_projects(self) -> list[dict[str, Any]]:
        projects: list[dict[str, Any]] = []
        with self._storage_lock():
            for path in self.projects_dir.iterdir():
                if not path.is_dir() or not self._is_uuid(path.name):
                    continue
                try:
                    record = self._read_record(path.name)
                except (StorageError, OSError, json.JSONDecodeError) as exc:
                    # A corrupt project must not make the entire library unusable.
                    LOGGER.warning("Skipping unreadable project %s: %s", path.name, exc)
                    continue
                project = record["project"]
                evaluation = record["evaluation"]
                projects.append(
                    {
                        "id": project["id"],
                        "title": project["title"],
                        "created_at": project["created_at"],
                        "updated_at": project["updated_at"],
                        "video": project["video"],
                        "annotation_count": len(evaluation.get("annotations", [])),
                        "has_scoring": bool(evaluation.get("dimension_scores")),
                    }
                )
        projects.sort(key=lambda item: item["updated_at"], reverse=True)
        return projects

    def get_project(self, project_id: str) -> dict[str, Any]:
        with self._storage_lock():
            record = self._read_record(project_id)
            self._refresh_linked_video_processing(record)
            return self._public_record(record)

    def create_project(
        self,
        stream: BinaryIO,
        content_length: int,
        original_name: str,
        title: str,
        content_type: str,
    ) -> dict[str, Any]:
        # Serialising uploads makes the free-space check meaningful and avoids
        # multiple large requests reserving the same remaining disk space.
        with self._upload_lock:
            return self._create_project(
                stream,
                content_length,
                original_name,
                title,
                content_type,
            )

    def _create_project(
        self,
        stream: BinaryIO,
        content_length: int,
        original_name: str,
        title: str,
        content_type: str,
    ) -> dict[str, Any]:
        original_name, extension = self._validate_video_name(original_name)
        if content_length <= 0:
            raise StorageError(400, "empty_upload", "视频文件不能为空")
        if content_length > self.max_upload_bytes:
            raise StorageError(
                413,
                "upload_too_large",
                f"视频超过上传上限（{self.max_upload_bytes / 1024**3:.1f} GB）",
            )
        available = shutil.disk_usage(self.projects_dir).free
        if available < content_length + 16 * 1024 * 1024:
            raise StorageError(507, "insufficient_storage", "磁盘剩余空间不足，无法保存视频")

        clean_title = self._clean_text(
            title.strip() or Path(original_name).stem,
            "项目名称",
            MAX_TITLE_LENGTH,
        )
        project_id = str(uuid.uuid4())
        project_dir = self._project_dir(project_id)
        project_dir.mkdir(parents=False, exist_ok=False, mode=0o700)
        self._set_private_permissions(project_dir, 0o700)
        temporary_path = project_dir / ".video.uploading"
        video_name = f"video{extension}"
        video_path = project_dir / video_name

        remaining = content_length
        digest = hashlib.sha256()
        try:
            with temporary_path.open("wb") as target:
                self._set_private_permissions(temporary_path, 0o600)
                while remaining:
                    chunk = stream.read(min(CHUNK_SIZE, remaining))
                    if not chunk:
                        raise StorageError(400, "incomplete_upload", "视频上传未完成")
                    target.write(chunk)
                    digest.update(chunk)
                    remaining -= len(chunk)
                target.flush()
                os.fsync(target.fileno())
            temporary_path.replace(video_path)
            self._set_private_permissions(video_path, 0o600)
            self._fsync_directory(project_dir)
            self._validate_container_signature(video_path, extension)

            now = utc_now()
            record: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "project": {
                    "id": project_id,
                    "title": clean_title,
                    "source_type": "uploaded_video",
                    "time_base": "media",
                    "created_at": now,
                    "updated_at": now,
                    "participant_metadata": self._empty_participant_metadata(),
                    "video": {
                        "media_id": str(uuid.uuid4()),
                        "filename": video_name,
                        "original_name": original_name,
                        "content_type": self._normalise_content_type(content_type, extension),
                        "size_bytes": content_length,
                        "sha256": digest.hexdigest(),
                        "duration_seconds": None,
                    },
                },
                # Field names below intentionally match the original platform.
                "evaluation": {
                    "session_id": project_id,
                    "instructor_name": "",
                    "created_at": now,
                    "updated_at": now,
                    "annotations": [],
                    "dimension_scores": {},
                    "overall_comment": "",
                },
            }
            record['source_session'] = None
            record['project']['video']['status'] = 'ready'
            with self._storage_lock():
                self._write_record(project_id, record)
            return self._public_record(record)
        except Exception:
            # This directory was created by this method and cannot contain user
            # data from another project, so cleanup is safe and bounded.
            shutil.rmtree(project_dir, ignore_errors=True)
            raise

    def create_linked_session_project(
        self,
        session_root: str,
        title: str,
        *,
        allow_video_transcode: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(session_root, str) or not session_root.strip():
            raise StorageError(422, 'session_path_required', 'Session 文件夹路径不能为空')
        try:
            root = Path(session_root).expanduser().resolve(strict=True)
        except OSError as exc:
            raise StorageError(
                404,
                'session_path_not_found',
                'Session 文件夹不存在或无法访问',
            ) from exc
        if not root.is_dir():
            raise StorageError(422, 'session_path_not_found', 'Session 路径必须是文件夹')

        try:
            source_session, _ = load_source_session_directory(root)
        except SessionValidationError as exc:
            raise StorageError(422, exc.code, exc.message) from exc
        anchors = source_session.pop('_audio_timing_anchors', None)
        video_spec = source_session.get('video')
        processing = video_spec.get('processing') if isinstance(video_spec, dict) else None
        processing_status = (
            video_spec.get('processing_status')
            if isinstance(video_spec, dict)
            else None
        )
        deferred_video = processing_status in {'pending', 'failed'}
        processed_video = processing_status == 'completed'
        if not isinstance(video_spec, dict) or (
            not video_spec.get('capture_valid')
            and not deferred_video
            and not processed_video
        ):
            raise StorageError(422, 'session_video_required', 'Session 没有可用的已关联录像')
        video_name = video_spec.get('stored_filename')
        if not video_name and isinstance(processing, dict):
            video_name = processing.get('source_filename')
        if not isinstance(video_name, str) or not video_name:
            raise StorageError(422, 'session_video_required', 'Session 录像文件名无效')
        video_path = self._resolve_linked_file(root, video_name, 'Session 录像')
        extension = video_path.suffix.lower()
        if extension not in ALLOWED_VIDEO_EXTENSIONS | ALLOWED_IMPORT_EXTENSIONS:
            raise StorageError(415, 'unsupported_video', 'Session 录像格式不受支持')
        is_import = extension in ALLOWED_IMPORT_EXTENSIONS
        if is_import and not allow_video_transcode and not deferred_video:
            raise StorageError(
                503,
                'transcoder_unavailable',
                'Session 使用 AVI 录像，但当前 FFmpeg 转码工具不可用',
            )
        actual_video_size = video_path.stat().st_size
        declared_video_size = video_spec.get('file_size_bytes')
        if deferred_video and isinstance(processing, dict):
            declared_video_size = processing.get('source_size_bytes', declared_video_size)
        if isinstance(declared_video_size, int) and declared_video_size > 0 and (
            actual_video_size != declared_video_size
        ):
            raise StorageError(
                422,
                'video_size_mismatch',
                'Session 录像大小与 video_manifest 不一致',
            )
        if extension == '.avi':
            self._validate_avi_signature(video_path)
        else:
            self._validate_container_signature(video_path, extension)

        audio_name: str | None = None
        audio = source_session.get('audio')
        if isinstance(audio, dict):
            audio_name = 'audio.wav'
            audio_path = self._resolve_linked_file(root, audio_name, 'Session 音频')
            self._validate_wav(audio_path, audio)
            expected_audio_sha = self._declared_checksum(root / 'checksums.sha256', audio_name)
            if expected_audio_sha is None:
                raise StorageError(422, 'checksum_missing', 'checksums.sha256 未覆盖 audio.wav')
            actual_audio_sha = self._sha256_path(audio_path)
            if actual_audio_sha != expected_audio_sha:
                raise StorageError(422, 'checksum_mismatch', 'audio.wav 的 SHA-256 校验失败')
            audio.update(
                {
                    'uploaded': True,
                    'size_bytes': audio_path.stat().st_size,
                    'sha256': actual_audio_sha,
                }
            )

        clean_title = self._clean_text(
            title.strip() if isinstance(title, str) and title.strip() else root.name,
            '项目名称',
            MAX_TITLE_LENGTH,
        )
        project_id = str(uuid.uuid4())
        project_dir = self._project_dir(project_id)
        sidecar_dir: Path | None = None
        try:
            sidecar_dir = self._create_linked_sidecar(root, project_id)
            now = utc_now()
            output_name = video_path.with_suffix('.mp4').name if is_import else video_name
            if processing_status == 'pending':
                project_video_status = 'source_processing'
            elif processing_status == 'failed' and not allow_video_transcode:
                project_video_status = 'source_failed'
            else:
                project_video_status = 'queued' if is_import else 'ready'
            video = {
                'media_id': None if is_import else str(uuid.uuid4()),
                'filename': '' if is_import else video_name,
                'original_name': output_name,
                'content_type': (
                    'video/mp4'
                    if is_import
                    else self._normalise_content_type('', extension)
                ),
                'size_bytes': 0 if is_import else actual_video_size,
                'sha256': '',
                'duration_seconds': None,
                'status': project_video_status,
            }
            project: dict[str, Any] = {
                'id': project_id,
                'title': clean_title,
                'source_type': 'adaptive_session_linked',
                'storage_mode': 'linked_session',
                'source_session_id': source_session['session_id'],
                'time_base': 'media',
                'created_at': now,
                'updated_at': now,
                'participant_metadata': self._empty_participant_metadata(),
                'video': video,
            }
            if is_import:
                project['source_media'] = {
                    'filename': video_name,
                    'original_name': video_name,
                    'content_type': 'video/x-msvideo',
                    'size_bytes': actual_video_size,
                    'sha256': '',
                }
            record = {
                'schema_version': SCHEMA_VERSION,
                'project': project,
                'evaluation': {
                    'session_id': project_id,
                    'instructor_name': '',
                    'created_at': now,
                    'updated_at': now,
                    'annotations': [],
                    'dimension_scores': {},
                    'overall_comment': '',
                },
                'source_session': source_session,
                '_linked_session': {
                    'schema_version': 1,
                    'root': str(root),
                    'video_source': video_name,
                    'audio_source': audio_name,
                    'audio_timing_anchors': anchors or [],
                    'sidecar_relative': (
                        Path(LINKED_SIDECAR_DIRECTORY) / project_id
                    ).as_posix(),
                    'derived_video': None,
                },
            }
            with self._storage_lock():
                self._write_record(project_id, record)
            return self._public_record(record)
        except Exception:
            shutil.rmtree(project_dir, ignore_errors=True)
            if sidecar_dir is not None:
                shutil.rmtree(sidecar_dir, ignore_errors=True)
            raise

    def create_import_project(
        self,
        stream: BinaryIO,
        content_length: int,
        original_name: str,
        title: str,
        content_type: str,
    ) -> dict[str, Any]:
        del content_type
        with self._upload_lock:
            original_name, extension = self._validate_import_name(original_name)
            if content_length <= 0:
                raise StorageError(400, 'empty_upload', 'AVI 文件不能为空')
            if content_length > self.max_upload_bytes:
                raise StorageError(413, 'upload_too_large', 'AVI 文件超过上传上限')
            available = shutil.disk_usage(self.projects_dir).free
            if available < content_length * 2 + 32 * 1024 * 1024:
                raise StorageError(507, 'insufficient_storage', '磁盘空间不足以保存和转码 AVI')
            clean_title = self._clean_text(
                title.strip() or Path(original_name).stem, '项目名称', MAX_TITLE_LENGTH
            )
            project_id = str(uuid.uuid4())
            project_dir = self._project_dir(project_id)
            project_dir.mkdir(parents=False, exist_ok=False, mode=0o700)
            self._set_private_permissions(project_dir, 0o700)
            source_path = project_dir / f'source{extension}'
            temporary = project_dir / '.source.uploading'
            try:
                digest = self._stream_to_path(stream, content_length, temporary)
                self._validate_avi_signature(temporary)
                os.replace(temporary, source_path)
                self._set_private_permissions(source_path, 0o600)
                now = utc_now()
                record = {
                    'schema_version': SCHEMA_VERSION,
                    'project': {
                        'id': project_id,
                        'title': clean_title,
                        'source_type': 'xplane_avi_import',
                        'time_base': 'media',
                        'created_at': now,
                        'updated_at': now,
                        'participant_metadata': self._empty_participant_metadata(),
                        'video': {
                            'media_id': None,
                            'filename': '',
                            'original_name': str(Path(original_name).with_suffix('.mp4')),
                            'content_type': 'video/mp4',
                            'size_bytes': 0,
                            'sha256': '',
                            'duration_seconds': None,
                            'status': 'queued',
                        },
                        'source_media': {
                            'filename': source_path.name,
                            'original_name': original_name,
                            'content_type': 'video/x-msvideo',
                            'size_bytes': content_length,
                            'sha256': digest,
                        },
                    },
                    'evaluation': {
                        'session_id': project_id,
                        'instructor_name': '',
                        'created_at': now,
                        'updated_at': now,
                        'annotations': [],
                        'dimension_scores': {},
                        'overall_comment': '',
                    },
                    'source_session': None,
                }
                with self._storage_lock():
                    self._write_record(project_id, record)
                return self._public_record(record)
            except Exception:
                shutil.rmtree(project_dir, ignore_errors=True)
                raise

    def set_import_job(self, project_id: str, job_id: str, status: str) -> None:
        if status not in {'queued', 'running', 'succeeded', 'failed', 'cancelled'}:
            raise ValueError('invalid import status')
        with self._storage_lock():
            record = self._read_record(project_id)
            record['project']['import_job_id'] = job_id
            record['project']['video']['status'] = status
            self._touch(record)
            self._write_record(project_id, record)

    def import_paths(self, project_id: str) -> tuple[Path, Path, Path]:
        with self._storage_lock():
            record = self._read_record(project_id)
            source = record['project'].get('source_media')
            filename = source.get('filename') if isinstance(source, dict) else None
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise StorageError(500, 'invalid_source_media', 'AVI 源文件记录无效')
            if record['project'].get('storage_mode') == 'linked_session':
                linked, root = self._linked_session_storage(record)
                source_path = self._resolve_linked_file(root, filename, 'AVI 源文件')
                sidecar = self._linked_sidecar_path(record, linked, root)
                return (
                    source_path,
                    sidecar / '.video.transcoding.mp4',
                    sidecar / '.transcode.log',
                )
            project_dir = self._project_dir(project_id)
            source_path = project_dir / filename
            if not source_path.is_file():
                raise StorageError(404, 'source_media_not_found', 'AVI 源文件不存在')
            return (
                source_path,
                project_dir / '.video.transcoding.mp4',
                project_dir / '.transcode.log',
            )

    def complete_import(
        self, project_id: str, output: Path, probe: dict[str, Any], job_id: str
    ) -> dict[str, Any]:
        with self._storage_lock():
            record = self._read_record(project_id)
            if record['project'].get('import_job_id') != job_id:
                raise StorageError(409, 'stale_import_job', '转码任务已不是项目当前任务')
            linked_mode = record['project'].get('storage_mode') == 'linked_session'
            if linked_mode:
                linked, root = self._linked_session_storage(record)
                output_directory = self._linked_sidecar_path(record, linked, root)
            else:
                linked = None
                output_directory = self._project_dir(project_id).resolve()
            output = output.resolve()
            expected_output = (output_directory / '.video.transcoding.mp4').resolve()
            if output != expected_output or not output.is_file():
                raise StorageError(500, 'invalid_transcode_output', '转码输出路径无效')
            self._validate_container_signature(output, '.mp4')
            size = output.stat().st_size
            digest = self._sha256_path(output)
            destination = output_directory / 'video.mp4'
            os.replace(output, destination)
            self._set_private_permissions(destination, 0o600)
            if linked_mode:
                assert isinstance(linked, dict)
                linked['derived_video'] = (
                    Path(linked['sidecar_relative']) / 'video.mp4'
                ).as_posix()
            video = record['project']['video']
            video.update(
                {
                    'media_id': str(uuid.uuid4()),
                    'filename': 'video.mp4',
                    'content_type': 'video/mp4',
                    'size_bytes': size,
                    'sha256': digest,
                    'duration_seconds': probe['duration_seconds'],
                    'status': 'succeeded',
                    'codec_name': probe['codec_name'],
                    'width': probe['width'],
                    'height': probe['height'],
                }
            )
            self._touch(record)
            self._write_record(project_id, record)
            return self._public_record(record)

    def update_project(self, project_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        allowed = {"title", "duration_seconds", "participant_metadata"}
        unknown = set(changes) - allowed
        if unknown:
            raise StorageError(400, "unknown_fields", "包含不支持的项目字段")

        with self._storage_lock():
            record = self._read_record(project_id)
            project = record["project"]
            if "title" in changes:
                project["title"] = self._clean_text(changes["title"], "项目名称", MAX_TITLE_LENGTH)
            if "duration_seconds" in changes:
                duration = self._number(changes["duration_seconds"], "视频时长", minimum=0.01)
                if duration > MAX_DURATION_SECONDS:
                    raise StorageError(422, "invalid_duration", "视频时长超出合理范围")
                project["video"]["duration_seconds"] = round(duration, 3)
            if "participant_metadata" in changes:
                project["participant_metadata"] = self._validated_participant_metadata(
                    changes["participant_metadata"],
                    current=project["participant_metadata"],
                )
            project["updated_at"] = utc_now()
            self._write_record(project_id, record)
            return self._public_record(record)

    def _refresh_linked_video_processing(self, record: dict[str, Any]) -> None:
        project = record.get('project')
        if not isinstance(project, dict) or project.get('storage_mode') != 'linked_session':
            return
        if project.get('video', {}).get('status') != 'source_processing':
            return
        linked, root = self._linked_session_storage(record)
        status_path = root / 'video_processing.json'
        try:
            if not status_path.is_file() or status_path.stat().st_size > MAX_METADATA_TEXT:
                return
            raw = json.loads(status_path.read_text(encoding='utf-8'))
            if not isinstance(raw, dict):
                return
            processing = _parse_video_processing(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, SessionValidationError):
            return

        source = record.get('source_session')
        source_video = source.get('video') if isinstance(source, dict) else None
        if not isinstance(source_video, dict):
            return
        if source_video.get('processing') == processing:
            return
        source_video['processing'] = processing
        source_video['processing_status'] = processing['status']
        if processing['status'] == 'completed':
            output_name = processing.get('output_filename')
            if not isinstance(output_name, str):
                return
            output_path = self._resolve_linked_file(root, output_name, 'Processed session video')
            extension = output_path.suffix.lower()
            if extension not in ALLOWED_VIDEO_EXTENSIONS:
                return
            self._validate_container_signature(output_path, extension)
            linked['video_source'] = output_name
            source_video.update({
                'capture_valid': True,
                'usable': True,
                'playable': True,
                'stored_filename': output_name,
                'container': extension.removeprefix('.'),
                'file_size_bytes': output_path.stat().st_size,
            })
            project['video'].update({
                'media_id': str(uuid.uuid4()),
                'filename': output_name,
                'original_name': output_name,
                'content_type': self._normalise_content_type('', extension),
                'size_bytes': output_path.stat().st_size,
                'duration_seconds': (
                    float(processing['duration_us']) / 1_000_000
                    if isinstance(processing.get('duration_us'), int)
                    else None
                ),
                'status': 'ready',
            })
        elif processing['status'] == 'failed':
            project['video']['status'] = 'source_failed'
        self._touch(record)
        self._write_record(project['id'], record)

    def video_path(self, project_id: str) -> tuple[Path, str, str]:
        with self._storage_lock():
            record = self._read_record(project_id)
            if record['project'].get('storage_mode') == 'linked_session':
                video = record['project']['video']
                if video.get('status') in {'source_processing', 'source_failed'}:
                    raise StorageError(
                        404,
                        'video_not_ready',
                        'Session 视频仍在处理，或需要从保留的原始录像恢复',
                    )
                linked, root = self._linked_session_storage(record)
                relative = linked.get('derived_video') or linked.get('video_source')
                if not isinstance(relative, str) or not relative:
                    raise StorageError(404, 'video_not_ready', '项目视频尚未准备完成')
                path = self._resolve_linked_file(
                    root,
                    relative,
                    '项目视频',
                    allow_nested=bool(linked.get('derived_video')),
                )
                return path, video['content_type'], video['original_name']
            video = record["project"]["video"]
            filename = video.get("filename", "")
            if not filename or Path(filename).name != filename:
                raise StorageError(500, "invalid_record", "项目视频记录无效")
            path = (self._project_dir(project_id) / filename).resolve()
            project_dir = self._project_dir(project_id).resolve()
            if path.parent != project_dir or not path.is_file():
                raise StorageError(404, "video_not_found", "视频文件不存在")
            return path, video["content_type"], video["original_name"]

    # ------------------------------------------------------------------
    # Adaptive source-session linkage
    # ------------------------------------------------------------------

    def get_source_session(self, project_id: str) -> dict[str, Any]:
        with self._storage_lock():
            record = self._read_record(project_id)
            return self._source_session_response(record)

    def put_source_session(self, project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            source_session, files = parse_source_session(payload)
        except SessionValidationError as exc:
            raise StorageError(422, exc.code, exc.message) from exc
        anchors = source_session.pop('_audio_timing_anchors', None)
        with self._storage_lock():
            record = self._read_record(project_id)
            if record['project'].get('storage_mode') == 'linked_session':
                raise StorageError(
                    409,
                    'linked_session_managed_in_place',
                    'Linked Session 项目不能通过上传接口替换来源数据',
                )
            project_dir = self._project_dir(project_id)
            destination = project_dir / 'source_session'
            temporary = project_dir / f'.source-session.{uuid.uuid4().hex}.tmp'
            backup = project_dir / f'.source-session.{uuid.uuid4().hex}.bak'
            temporary.mkdir(mode=0o700)
            self._set_private_permissions(temporary, 0o700)
            try:
                for filename, content in files.items():
                    self._write_binary_atomic(temporary / filename, content)
                if anchors is not None:
                    self._write_json_file(temporary / 'audio_timing.normalized.json', anchors)
                if destination.exists():
                    destination.replace(backup)
                temporary.replace(destination)
                try:
                    record['source_session'] = source_session
                    self._touch(record)
                    self._write_record(project_id, record)
                except Exception:
                    shutil.rmtree(destination, ignore_errors=True)
                    if backup.exists():
                        backup.replace(destination)
                    raise
                shutil.rmtree(backup, ignore_errors=True)
            finally:
                shutil.rmtree(temporary, ignore_errors=True)
                shutil.rmtree(backup, ignore_errors=True)
            return self._source_session_response(record)

    def delete_source_session(self, project_id: str) -> None:
        with self._storage_lock():
            record = self._read_record(project_id)
            if record['project'].get('storage_mode') == 'linked_session':
                raise StorageError(
                    409,
                    'linked_session_managed_in_place',
                    '原地关联项目不能移除来源 Session',
                )
            if record.get('source_session') is None:
                raise StorageError(404, 'source_session_not_found', '项目尚未关联采集 Session')
            record['source_session'] = None
            for annotation in record['evaluation']['annotations']:
                annotation.pop('source_event_id', None)
            self._touch(record)
            self._write_record(project_id, record)
            directory = self._project_dir(project_id) / 'source_session'
            if directory.is_dir() and directory.parent == self._project_dir(project_id):
                shutil.rmtree(directory)

    def update_alignment(self, project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict) or set(payload) - {'anchors', 'confirm'}:
            raise StorageError(400, 'invalid_alignment', '对齐请求包含不支持的字段')
        raw_anchors = payload.get('anchors')
        confirm = payload.get('confirm', False)
        if not isinstance(raw_anchors, list) or not 1 <= len(raw_anchors) <= MAX_ALIGNMENT_ANCHORS:
            raise StorageError(422, 'invalid_alignment', '对齐需要一个或两个锚点')
        if not isinstance(confirm, bool):
            raise StorageError(422, 'invalid_alignment', 'confirm 必须是布尔值')

        with self._storage_lock():
            record = self._read_record(project_id)
            source = record.get('source_session')
            if not isinstance(source, dict):
                raise StorageError(404, 'source_session_not_found', '项目尚未关联采集 Session')
            marker_by_id = {item['marker_id']: item for item in source.get('sync_markers', [])}
            anchors: list[dict[str, Any]] = []
            for raw in raw_anchors:
                if not isinstance(raw, dict) or set(raw) - {
                    'marker_id', 'source_kind', 'session_elapsed_us', 'media_seconds'
                }:
                    raise StorageError(422, 'invalid_alignment_anchor', '对齐锚点格式无效')
                source_kind = raw.get('source_kind')
                if source_kind not in {'manual', 'sync_marker', 'audio'}:
                    raise StorageError(422, 'invalid_alignment_anchor', '对齐锚点来源无效')
                elapsed = raw.get('session_elapsed_us')
                if isinstance(elapsed, bool) or not isinstance(elapsed, int) or elapsed < 0:
                    raise StorageError(422, 'invalid_alignment_anchor', 'Session 时间无效')
                if elapsed > int(source['duration_us']) + 2_000_000:
                    raise StorageError(422, 'invalid_alignment_anchor', 'Session 时间超出记录范围')
                media = self._number(raw.get('media_seconds'), '视频时间', minimum=0)
                video_duration = record['project']['video'].get('duration_seconds')
                if video_duration is not None and media > float(video_duration) + 0.5:
                    raise StorageError(422, 'invalid_alignment_anchor', '视频时间超出视频时长')
                marker_id = raw.get('marker_id')
                if marker_id is not None and not isinstance(marker_id, str):
                    raise StorageError(422, 'invalid_alignment_anchor', '同步标记 ID 无效')
                if source_kind == 'sync_marker':
                    marker = marker_by_id.get(marker_id)
                    if marker is None or marker['elapsed_us'] != elapsed:
                        raise StorageError(422, 'invalid_alignment_anchor', '同步标记与时间不匹配')
                anchors.append(
                    {
                        'marker_id': marker_id,
                        'source_kind': source_kind,
                        'session_elapsed_us': elapsed,
                        'media_seconds': round(media, 6),
                    }
                )
            anchors.sort(key=lambda item: item['session_elapsed_us'])
            if len(anchors) == 2:
                elapsed_delta = (
                    anchors[1]['session_elapsed_us'] - anchors[0]['session_elapsed_us']
                ) / 1_000_000
                media_delta = anchors[1]['media_seconds'] - anchors[0]['media_seconds']
                if elapsed_delta <= 0 or media_delta <= 0:
                    raise StorageError(422, 'invalid_alignment', '两个锚点必须按时间递增')
                scale = media_delta / elapsed_delta
                if not 0.5 <= scale <= 2.0:
                    raise StorageError(422, 'implausible_alignment', '对齐比例超出合理范围')
            else:
                scale = 1.0
            offset = anchors[0]['media_seconds'] - scale * (
                anchors[0]['session_elapsed_us'] / 1_000_000
            )
            alignment = {
                'status': 'confirmed' if confirm else 'draft',
                'anchors': anchors,
                'scale': round(scale, 12),
                'offset_seconds': round(offset, 9),
                'updated_at': utc_now(),
            }
            source['alignment'] = alignment
            self._touch(record)
            self._write_record(project_id, record)
            return deepcopy(alignment)

    def delete_alignment(self, project_id: str) -> None:
        with self._storage_lock():
            record = self._read_record(project_id)
            source = record.get('source_session')
            if not isinstance(source, dict):
                raise StorageError(404, 'source_session_not_found', '项目尚未关联采集 Session')
            source['alignment'] = None
            self._touch(record)
            self._write_record(project_id, record)

    # ------------------------------------------------------------------
    # Session audio
    # ------------------------------------------------------------------

    def put_source_audio(
        self, project_id: str, stream: BinaryIO, content_length: int
    ) -> dict[str, Any]:
        with self._upload_lock, self._storage_lock():
            record = self._read_record(project_id)
            if record['project'].get('storage_mode') == 'linked_session':
                raise StorageError(
                    409,
                    'linked_session_managed_in_place',
                    'Linked Session 音频直接使用原文件，不能重复上传',
                )
            source = record.get('source_session')
            audio = source.get('audio') if isinstance(source, dict) else None
            if not isinstance(audio, dict):
                raise StorageError(409, 'audio_metadata_required', '请先导入 Session 音频元数据')
            expected_payload = int(audio['frames']) * int(audio['channels']) * 2
            if content_length <= 0 or content_length > expected_payload + MAX_AUDIO_HEADER_BYTES:
                raise StorageError(413, 'invalid_audio_size', 'WAV 文件大小与音频元数据不符')
            directory = self._project_dir(project_id) / 'source_session'
            if not directory.is_dir():
                raise StorageError(500, 'source_session_files_missing', 'Session 元数据文件缺失')
            temporary = directory / '.audio.uploading'
            destination = directory / 'audio.wav'
            digest = self._stream_to_path(stream, content_length, temporary)
            try:
                self._validate_wav(temporary, audio)
                expected_sha = self._declared_checksum(directory / 'checksums.sha256', 'audio.wav')
                if expected_sha is None:
                    raise StorageError(422, 'checksum_missing', 'checksums.sha256 未覆盖 audio.wav')
                if digest != expected_sha:
                    raise StorageError(422, 'checksum_mismatch', 'audio.wav 的 SHA-256 校验失败')
                os.replace(temporary, destination)
                self._set_private_permissions(destination, 0o600)
                audio.update({'uploaded': True, 'size_bytes': content_length, 'sha256': digest})
                self._touch(record)
                self._write_record(project_id, record)
            finally:
                temporary.unlink(missing_ok=True)
            return self._source_session_response(record)['audio']

    def source_audio_path(self, project_id: str) -> tuple[Path, str, str]:
        with self._storage_lock():
            record = self._read_record(project_id)
            source = record.get('source_session')
            audio = source.get('audio') if isinstance(source, dict) else None
            if record['project'].get('storage_mode') == 'linked_session':
                linked, root = self._linked_session_storage(record)
                relative = linked.get('audio_source')
                if not isinstance(audio, dict) or not audio.get('uploaded'):
                    raise StorageError(404, 'source_audio_not_found', 'Session 音频不可用')
                path = self._resolve_linked_file(root, relative, 'Session 音频')
                return path, 'audio/wav', 'audio.wav'
            path = self._project_dir(project_id) / 'source_session' / 'audio.wav'
            if not isinstance(audio, dict) or not audio.get('uploaded') or not path.is_file():
                raise StorageError(404, 'source_audio_not_found', 'Session 音频尚未上传')
            return path, 'audio/wav', 'audio.wav'

    def delete_source_audio(self, project_id: str) -> None:
        with self._storage_lock():
            record = self._read_record(project_id)
            source = record.get('source_session')
            audio = source.get('audio') if isinstance(source, dict) else None
            if not isinstance(audio, dict):
                raise StorageError(404, 'source_audio_not_found', 'Session 没有音频元数据')
            if record['project'].get('storage_mode') == 'linked_session':
                raise StorageError(
                    409,
                    'linked_session_managed_in_place',
                    '原地关联项目不能移除来源音频',
                )
            path = self._project_dir(project_id) / 'source_session' / 'audio.wav'
            path.unlink(missing_ok=True)
            audio.pop('size_bytes', None)
            audio.pop('sha256', None)
            audio['uploaded'] = False
            self._touch(record)
            self._write_record(project_id, record)

    def source_audio_timing(self, project_id: str) -> dict[str, Any]:
        with self._storage_lock():
            record = self._read_record(project_id)
            source = record.get('source_session')
            audio = source.get('audio') if isinstance(source, dict) else None
            if not isinstance(audio, dict):
                raise StorageError(404, 'audio_timing_not_found', 'Session 没有音频时序元数据')
            if record['project'].get('storage_mode') == 'linked_session':
                linked, _ = self._linked_session_storage(record)
                anchors = linked.get('audio_timing_anchors')
                if not isinstance(anchors, list):
                    raise StorageError(500, 'invalid_audio_timing', '音频时序数据损坏')
                return {
                    'sample_rate_hz': audio['sample_rate_hz'],
                    'frames': audio['frames'],
                    'anchors': deepcopy(anchors),
                }
            path = self._project_dir(project_id) / 'source_session' / 'audio_timing.normalized.json'
            try:
                anchors = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError) as exc:
                raise StorageError(500, 'invalid_audio_timing', '音频时序数据损坏') from exc
            if not isinstance(anchors, list):
                raise StorageError(500, 'invalid_audio_timing', '音频时序数据结构无效')
            return {
                'sample_rate_hz': audio['sample_rate_hz'],
                'frames': audio['frames'],
                'anchors': anchors,
            }

    # ------------------------------------------------------------------
    # Annotation lifecycle
    # ------------------------------------------------------------------

    def add_annotation(self, project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self._storage_lock():
            record = self._read_record(project_id)
            if len(record["evaluation"]["annotations"]) >= MAX_ANNOTATIONS_PER_PROJECT:
                raise StorageError(409, "annotation_limit", "该项目的标注数量已达到上限")
            annotation = self._validated_annotation(record, payload, partial=False)
            annotation["id"] = str(uuid.uuid4())
            annotation["created_at"] = utc_now()
            evaluation = record["evaluation"]
            evaluation["annotations"].append(annotation)
            self._touch(record)
            self._write_record(project_id, record)
            return annotation

    def update_annotation(
        self,
        project_id: str,
        annotation_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        self._canonical_uuid(annotation_id, "标注 ID")
        with self._storage_lock():
            record = self._read_record(project_id)
            annotations = record["evaluation"]["annotations"]
            existing = next(
                (item for item in annotations if item.get("id") == annotation_id),
                None,
            )
            if existing is None:
                raise StorageError(404, "annotation_not_found", "标注不存在")
            merged = dict(existing)
            merged.update(payload)
            validated = self._validated_annotation(record, merged, partial=False)
            validated["id"] = existing["id"]
            validated["created_at"] = existing["created_at"]
            existing.clear()
            existing.update(validated)
            self._touch(record)
            self._write_record(project_id, record)
            return existing

    def delete_annotation(self, project_id: str, annotation_id: str) -> None:
        self._canonical_uuid(annotation_id, "标注 ID")
        with self._storage_lock():
            record = self._read_record(project_id)
            annotations = record["evaluation"]["annotations"]
            remaining = [item for item in annotations if item.get("id") != annotation_id]
            if len(remaining) == len(annotations):
                raise StorageError(404, "annotation_not_found", "标注不存在")
            record["evaluation"]["annotations"] = remaining
            self._touch(record)
            self._write_record(project_id, record)

    # ------------------------------------------------------------------
    # Overall scoring
    # ------------------------------------------------------------------

    def update_evaluation(self, project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        allowed = {"instructor_name", "dimension_scores", "overall_comment"}
        if set(payload) - allowed:
            raise StorageError(400, "unknown_fields", "包含不支持的评估字段")

        instructor_name = self._clean_text(
            payload.get("instructor_name", ""), "标注员", 100, allow_empty=True
        )
        overall_comment = self._clean_text(
            payload.get("overall_comment", ""),
            "总体评价",
            MAX_OVERALL_COMMENT_LENGTH,
            allow_empty=True,
        )
        raw_scores = payload.get("dimension_scores", {})
        if not isinstance(raw_scores, dict):
            raise StorageError(422, "invalid_scores", "胜任力评分格式无效")

        scores: dict[str, dict[str, Any]] = {}
        for dimension, raw_score in raw_scores.items():
            if dimension not in COMPETENCY_DIMENSIONS:
                raise StorageError(422, "invalid_dimension", "存在未知胜任力维度")
            if not isinstance(raw_score, dict):
                raise StorageError(422, "invalid_score", "胜任力评分格式无效")
            score = raw_score.get("score")
            if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
                raise StorageError(422, "invalid_score", "胜任力评分必须为 1 到 5")
            scores[dimension] = {
                "score": score,
                "comment": self._clean_text(
                    raw_score.get("comment", ""),
                    "评分说明",
                    MAX_TEXT_LENGTH,
                    allow_empty=True,
                ),
            }

        with self._storage_lock():
            record = self._read_record(project_id)
            evaluation = record["evaluation"]
            evaluation["instructor_name"] = instructor_name
            evaluation["dimension_scores"] = scores
            evaluation["overall_comment"] = overall_comment
            self._touch(record)
            self._write_record(project_id, record)
            return evaluation

    # ------------------------------------------------------------------
    # Validation and filesystem safety
    # ------------------------------------------------------------------

    def _validated_annotation(
        self,
        record: dict[str, Any],
        payload: dict[str, Any],
        *,
        partial: bool,
    ) -> dict[str, Any]:
        del partial  # Reserved for future partial-validation support.
        if not isinstance(payload, dict):
            raise StorageError(422, "invalid_annotation", "标注格式无效")
        allowed = {
            "id",
            "created_at",
            "start_time",
            "end_time",
            "competency_flags",
            "comment",
            "video_event",
            "objective_evidence",
            "competency_reasoning",
            "ideal_discussion",
        }
        allowed.add('source_event_id')
        if set(payload) - allowed:
            raise StorageError(400, "unknown_fields", "标注包含不支持的字段")

        start = self._number(payload.get("start_time"), "起始时间", minimum=0)
        end = self._number(payload.get("end_time"), "结束时间", minimum=0.001)
        if end <= start:
            raise StorageError(422, "invalid_time_range", "结束时间必须晚于起始时间")
        duration = record["project"]["video"].get("duration_seconds")
        if duration is not None and end > float(duration) + 0.5:
            raise StorageError(422, "time_out_of_range", "标注结束时间超出视频时长")

        raw_flags = payload.get("competency_flags", {})
        if not isinstance(raw_flags, dict):
            raise StorageError(422, "invalid_flags", "胜任力证据标记格式无效")
        if set(raw_flags) - set(COMPETENCY_DIMENSIONS):
            raise StorageError(422, "invalid_dimension", "存在未知胜任力维度")
        flags: dict[str, int | None] = {}
        for dimension in COMPETENCY_DIMENSIONS:
            value = raw_flags.get(dimension)
            if isinstance(value, bool) or value not in (0, 1, None):
                raise StorageError(422, "invalid_flag", "胜任力证据标记只能为 0、1 或 null")
            flags[dimension] = value

        text_fields = {
            "comment": MAX_ANNOTATION_COMMENT_LENGTH,
            "video_event": MAX_TEXT_LENGTH,
            "objective_evidence": MAX_TEXT_LENGTH,
            "competency_reasoning": MAX_TEXT_LENGTH,
            "ideal_discussion": MAX_TEXT_LENGTH,
        }
        result: dict[str, Any] = {
            "start_time": round(start, 3),
            "end_time": round(end, 3),
            "competency_flags": flags,
        }
        source_event_id = payload.get('source_event_id')
        if source_event_id is not None:
            if not isinstance(source_event_id, str) or not source_event_id:
                raise StorageError(422, 'invalid_source_event', '来源事件引用无效')
            source = record.get('source_session')
            valid_ids = {
                item.get('source_event_id') for item in source.get('events', [])
            } if isinstance(source, dict) else set()
            if source_event_id not in valid_ids:
                raise StorageError(422, 'source_event_not_found', '引用的来源事件不存在')
            result['source_event_id'] = source_event_id
        for field, maximum in text_fields.items():
            result[field] = self._clean_text(
                payload.get(field, ""), field, maximum, allow_empty=True
            )
        return result

    def _create_linked_sidecar(self, root: Path, project_id: str) -> Path:
        parent_candidate = root / LINKED_SIDECAR_DIRECTORY
        try:
            parent_candidate.mkdir(mode=0o700, exist_ok=True)
            parent = parent_candidate.resolve(strict=True)
        except OSError as exc:
            raise StorageError(
                507,
                'sidecar_unavailable',
                '无法在 Session 文件夹中创建标注目录',
            ) from exc
        if parent != parent_candidate or parent.parent != root or not parent.is_dir():
            raise StorageError(422, 'invalid_sidecar_path', 'Session 标注目录路径无效')
        sidecar = parent / project_id
        try:
            sidecar.mkdir(mode=0o700, exist_ok=False)
            resolved = sidecar.resolve(strict=True)
        except FileExistsError as exc:
            raise StorageError(409, 'sidecar_exists', 'Session 中已存在同 ID 标注目录') from exc
        except OSError as exc:
            raise StorageError(507, 'sidecar_unavailable', '无法创建 Session 标注目录') from exc
        if resolved != sidecar or resolved.parent != parent or not resolved.is_dir():
            shutil.rmtree(sidecar, ignore_errors=True)
            raise StorageError(422, 'invalid_sidecar_path', 'Session 标注目录路径无效')
        self._set_private_permissions(resolved, 0o700)
        return resolved

    def _linked_session_storage(
        self, record: dict[str, Any]
    ) -> tuple[dict[str, Any], Path]:
        linked = record.get('_linked_session')
        project = record.get('project')
        if (
            not isinstance(linked, dict)
            or linked.get('schema_version') != 1
            or not isinstance(project, dict)
            or project.get('storage_mode') != 'linked_session'
        ):
            raise StorageError(500, 'invalid_linked_session', 'Linked Session 项目记录无效')
        root_text = linked.get('root')
        if not isinstance(root_text, str) or not root_text:
            raise StorageError(500, 'invalid_linked_session', 'Linked Session 路径记录无效')
        try:
            root = Path(root_text).resolve(strict=True)
        except OSError as exc:
            raise StorageError(
                404,
                'linked_session_missing',
                '原 Session 文件夹已移动或不可访问',
            ) from exc
        if not root.is_dir():
            raise StorageError(404, 'linked_session_missing', '原 Session 文件夹已移动或不可访问')
        expected_sidecar = (
            Path(LINKED_SIDECAR_DIRECTORY) / str(project.get('id', ''))
        ).as_posix()
        if linked.get('sidecar_relative') != expected_sidecar:
            raise StorageError(500, 'invalid_linked_session', 'Linked Session 标注路径记录无效')
        return linked, root

    def _linked_sidecar_path(
        self,
        record: dict[str, Any],
        linked: dict[str, Any] | None = None,
        root: Path | None = None,
    ) -> Path:
        if linked is None or root is None:
            linked, root = self._linked_session_storage(record)
        relative = linked.get('sidecar_relative')
        if not isinstance(relative, str):
            raise StorageError(500, 'invalid_linked_session', 'Linked Session 标注路径记录无效')
        candidate = root / Path(relative)
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            raise StorageError(404, 'sidecar_missing', 'Session 标注目录不存在或无法访问') from exc
        if resolved != candidate or resolved.parent.parent != root or not resolved.is_dir():
            raise StorageError(500, 'invalid_sidecar_path', 'Session 标注目录路径无效')
        return resolved

    @staticmethod
    def _resolve_linked_file(
        root: Path,
        relative: Any,
        label: str,
        *,
        allow_nested: bool = False,
    ) -> Path:
        if not isinstance(relative, str) or not relative:
            raise StorageError(500, 'invalid_linked_path', f'{label}路径记录无效')
        relative_path = Path(relative)
        if relative_path.is_absolute() or '..' in relative_path.parts:
            raise StorageError(500, 'invalid_linked_path', f'{label}路径超出 Session 文件夹')
        candidate = root / relative_path
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            raise StorageError(404, 'linked_file_missing', f'{label}不存在或无法访问') from exc
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise StorageError(
                500,
                'invalid_linked_path',
                f'{label}路径超出 Session 文件夹',
            ) from exc
        if resolved != candidate or not resolved.is_file():
            raise StorageError(500, 'invalid_linked_path', f'{label}路径无效')
        if not allow_nested and resolved.parent != root:
            raise StorageError(500, 'invalid_linked_path', f'{label}必须位于 Session 根目录')
        return resolved

    def _write_linked_exports(self, record: dict[str, Any]) -> None:
        linked, root = self._linked_session_storage(record)
        sidecar = self._linked_sidecar_path(record, linked, root)
        project = record['project']
        evaluation = record['evaluation']
        payload = deepcopy(evaluation)
        payload.update(
            {
                'schema_version': SCHEMA_VERSION,
                'project_id': project['id'],
                'project_title': project['title'],
                'source_session_id': project.get('source_session_id'),
                'source_type': project.get('source_type', 'adaptive_session_linked'),
                'storage_mode': 'linked_session',
                'time_base': project.get('time_base', 'media'),
                'participant_metadata': deepcopy(project['participant_metadata']),
                'media': {
                    key: value
                    for key, value in project['video'].items()
                    if key != 'filename'
                },
            }
        )
        json_content = (
            json.dumps(payload, ensure_ascii=False, indent=2) + '\n'
        ).encode('utf-8')

        fieldnames = [
            *PARTICIPANT_METADATA_FIELDS,
            'source_event_id',
            'id',
            'start_time',
            'end_time',
            *COMPETENCY_DIMENSIONS,
            'video_event',
            'objective_evidence',
            'competency_reasoning',
            'ideal_discussion',
            'comment',
            'created_at',
        ]
        output = io.StringIO(newline='')
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        participant_metadata = project['participant_metadata']
        for annotation in evaluation.get('annotations', []):
            flags = annotation.get('competency_flags', {})
            row = {
                key: self._csv_safe_value(annotation.get(key, ''))
                for key in fieldnames
            }
            for field in PARTICIPANT_METADATA_FIELDS:
                row[field] = self._csv_safe_value(participant_metadata[field])
            for dimension in COMPETENCY_DIMENSIONS:
                value = flags.get(dimension)
                row[dimension] = '' if value is None else value
            writer.writerow(row)
        csv_content = ('\ufeff' + output.getvalue()).encode('utf-8')
        try:
            self._write_binary_atomic(sidecar / LINKED_EXPORT_JSON, json_content)
            self._write_binary_atomic(sidecar / LINKED_EXPORT_CSV, csv_content)
            self._fsync_directory(sidecar)
        except OSError as exc:
            raise StorageError(
                507,
                'sidecar_write_failed',
                '无法向 Session 标注目录写入结果',
            ) from exc

    @staticmethod
    def _csv_safe_value(value: Any) -> Any:
        if isinstance(value, str) and value.startswith(('=', '+', '-', '@', '\t', '\r')):
            return chr(39) + value
        return value

    def _read_record(self, project_id: str) -> dict[str, Any]:
        path = self._project_dir(project_id) / "project.json"
        if not path.is_file():
            raise StorageError(404, "project_not_found", "标注项目不存在")
        try:
            with path.open("r", encoding="utf-8") as source:
                data = json.load(source)
        except (OSError, json.JSONDecodeError) as exc:
            raise StorageError(500, "invalid_record", "项目数据损坏或无法读取") from exc
        if not isinstance(data, dict) or "project" not in data or "evaluation" not in data:
            raise StorageError(500, "invalid_record", "项目数据结构无效")
        if data.get('schema_version') not in SUPPORTED_SCHEMA_VERSIONS:
            raise StorageError(500, 'unsupported_record_schema', '项目数据版本不受支持')
        data.setdefault('source_session', None)
        project = data["project"]
        if isinstance(project, dict):
            try:
                project['participant_metadata'] = self._validated_participant_metadata(
                    project.get('participant_metadata', {}),
                )
            except StorageError as exc:
                raise StorageError(
                    500,
                    'invalid_record',
                    '项目被试元数据结构无效',
                ) from exc
        if isinstance(project, dict) and isinstance(project.get('video'), dict):
            project['video'].setdefault('status', 'ready')
        evaluation = data["evaluation"]
        video = project.get("video") if isinstance(project, dict) else None
        if (
            not isinstance(project, dict)
            or project.get("id") != project_id
            or not isinstance(project.get("title"), str)
            or not isinstance(project.get("created_at"), str)
            or not isinstance(project.get("updated_at"), str)
            or not isinstance(video, dict)
            or not isinstance(video.get("filename"), str)
            or not isinstance(video.get("original_name"), str)
            or not isinstance(video.get("content_type"), str)
            or not isinstance(video.get("size_bytes"), int)
            or not isinstance(evaluation, dict)
            or not isinstance(evaluation.get("annotations"), list)
            or not all(isinstance(item, dict) for item in evaluation["annotations"])
            or not isinstance(evaluation.get("dimension_scores"), dict)
        ):
            raise StorageError(500, "invalid_record", "项目数据结构无效")
        if data['source_session'] is not None and not isinstance(data['source_session'], dict):
            raise StorageError(500, 'invalid_record', '来源 Session 数据结构无效')
        if project.get('storage_mode') == 'linked_session' and not isinstance(
            data.get('_linked_session'), dict
        ):
            raise StorageError(500, 'invalid_record', 'Linked Session 私有记录无效')
        return data

    def _write_record(self, project_id: str, record: dict[str, Any]) -> None:
        record['schema_version'] = SCHEMA_VERSION
        if record.get('project', {}).get('storage_mode') == 'linked_session':
            self._write_linked_exports(record)
        directory = self._project_dir(project_id)
        directory.mkdir(parents=False, exist_ok=True, mode=0o700)
        self._set_private_permissions(directory, 0o700)
        destination = directory / "project.json"
        temporary = directory / f".project.{uuid.uuid4().hex}.tmp"
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as target:
                self._set_private_permissions(temporary, 0o600)
                json.dump(record, target, ensure_ascii=False, indent=2)
                target.write("\n")
                target.flush()
                os.fsync(target.fileno())
            os.replace(temporary, destination)
            self._set_private_permissions(destination, 0o600)
            self._fsync_directory(directory)
        finally:
            temporary.unlink(missing_ok=True)

    def _public_record(self, record: dict[str, Any]) -> dict[str, Any]:
        public = deepcopy(record)
        public.pop('_linked_session', None)
        public['schema_version'] = SCHEMA_VERSION
        if isinstance(record.get('source_session'), dict):
            public['source_session'] = self._source_session_response(record)
        else:
            public['source_session'] = None
        return public

    def _source_session_response(self, record: dict[str, Any]) -> dict[str, Any]:
        raw = record.get('source_session')
        if not isinstance(raw, dict):
            raise StorageError(404, 'source_session_not_found', '项目尚未关联采集 Session')
        source = deepcopy(raw)
        project_id = record['project']['id']
        audio = source.get('audio')
        if isinstance(audio, dict):
            audio['stream_url'] = (
                f'/api/projects/{project_id}/source-session/audio'
                if audio.get('uploaded') else None
            )
            audio['timing_url'] = f'/api/projects/{project_id}/source-session/audio/timing'
        alignment = source.get('alignment')
        if isinstance(alignment, dict):
            scale = float(alignment['scale'])
            offset = float(alignment['offset_seconds'])
            for event in source.get('events', []):
                event['media_start_seconds'] = round(
                    scale * event['start_elapsed_us'] / 1_000_000 + offset, 6
                )
                event['media_end_seconds'] = round(
                    scale * event['end_elapsed_us'] / 1_000_000 + offset, 6
                )
            for marker in source.get('sync_markers', []):
                marker['media_seconds'] = round(
                    scale * marker['elapsed_us'] / 1_000_000 + offset, 6
                )
        return source

    def _stream_to_path(self, stream: BinaryIO, length: int, destination: Path) -> str:
        remaining = length
        digest = hashlib.sha256()
        try:
            with destination.open('wb') as target:
                self._set_private_permissions(destination, 0o600)
                while remaining:
                    chunk = stream.read(min(CHUNK_SIZE, remaining))
                    if not chunk:
                        raise StorageError(400, 'incomplete_upload', '文件上传未完成')
                    target.write(chunk)
                    digest.update(chunk)
                    remaining -= len(chunk)
                target.flush()
                os.fsync(target.fileno())
            return digest.hexdigest()
        except Exception:
            destination.unlink(missing_ok=True)
            raise

    def _write_binary_atomic(self, destination: Path, content: bytes) -> None:
        temporary = destination.with_name(f'.{destination.name}.{uuid.uuid4().hex}.tmp')
        try:
            with temporary.open('wb') as target:
                self._set_private_permissions(temporary, 0o600)
                target.write(content)
                target.flush()
                os.fsync(target.fileno())
            os.replace(temporary, destination)
            self._set_private_permissions(destination, 0o600)
        finally:
            temporary.unlink(missing_ok=True)

    def _write_json_file(self, destination: Path, value: Any) -> None:
        content = (
            json.dumps(value, ensure_ascii=False, separators=(',', ':')) + '\n'
        ).encode('utf-8')
        self._write_binary_atomic(destination, content)

    @staticmethod
    def _sha256_path(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open('rb') as source:
            while chunk := source.read(CHUNK_SIZE):
                digest.update(chunk)
        return digest.hexdigest()

    def _project_dir(self, project_id: str) -> Path:
        canonical = self._canonical_uuid(project_id, "项目 ID")
        candidate = self.projects_dir / canonical
        resolved = candidate.resolve(strict=False)
        if resolved.parent != self.projects_dir.resolve():
            raise StorageError(400, "invalid_project_id", "项目路径无效")
        return candidate

    @staticmethod
    def _canonical_uuid(value: str, field: str) -> str:
        try:
            canonical = str(uuid.UUID(str(value)))
        except (ValueError, AttributeError, TypeError) as exc:
            raise StorageError(400, "invalid_id", f"{field}格式无效") from exc
        if str(value).lower() != canonical:
            raise StorageError(400, "invalid_id", f"{field}格式无效")
        return canonical

    @staticmethod
    def _is_uuid(value: str) -> bool:
        try:
            return str(uuid.UUID(value)) == value.lower()
        except ValueError:
            return False

    @staticmethod
    def _empty_participant_metadata() -> dict[str, str]:
        return {field: '' for field in PARTICIPANT_METADATA_FIELDS}

    @classmethod
    def _validated_participant_metadata(
        cls,
        value: Any,
        *,
        current: dict[str, Any] | None = None,
    ) -> dict[str, str]:
        if not isinstance(value, dict):
            raise StorageError(422, 'invalid_participant_metadata', '被试元数据必须是对象')
        unknown = set(value) - set(PARTICIPANT_METADATA_FIELDS)
        if unknown:
            raise StorageError(400, 'unknown_fields', '被试元数据包含不支持的字段')

        result = cls._empty_participant_metadata()
        if current is not None:
            for field in PARTICIPANT_METADATA_FIELDS:
                existing = current.get(field, '')
                if isinstance(existing, str):
                    result[field] = existing
        for field, raw in value.items():
            result[field] = cls._clean_text(
                raw,
                PARTICIPANT_METADATA_LABELS[field],
                PARTICIPANT_METADATA_LIMITS[field],
                allow_empty=True,
            )
        return result

    @staticmethod
    def _clean_text(
        value: Any,
        field: str,
        maximum: int,
        *,
        allow_empty: bool = False,
    ) -> str:
        if not isinstance(value, str):
            raise StorageError(422, "invalid_text", f"{field}必须是文本")
        cleaned = value.strip()
        if not allow_empty and not cleaned:
            raise StorageError(422, "required_field", f"{field}不能为空")
        if len(cleaned) > maximum:
            raise StorageError(422, "text_too_long", f"{field}内容过长")
        return cleaned

    @staticmethod
    def _number(value: Any, field: str, minimum: float) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise StorageError(422, "invalid_number", f"{field}必须是数字")
        result = float(value)
        if not math.isfinite(result) or result < minimum:
            raise StorageError(422, "invalid_number", f"{field}超出有效范围")
        return result

    @staticmethod
    def _validate_video_name(original_name: str) -> tuple[str, str]:
        if not isinstance(original_name, str):
            raise StorageError(400, "missing_filename", "缺少视频文件名")
        # Treat both POSIX and Windows separators as untrusted path components.
        filename = original_name.replace("\\", "/").split("/")[-1].strip()
        filename = re.sub(r"[\x00-\x1f\x7f]", "", filename)
        if not filename or len(filename) > 240:
            raise StorageError(422, "invalid_filename", "视频文件名无效")
        extension = Path(filename).suffix.lower()
        if extension not in ALLOWED_VIDEO_EXTENSIONS:
            supported = "、".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
            raise StorageError(
                415,
                "unsupported_video",
                f"不支持该扩展名；仅支持 {supported} 视频",
            )
        return filename, extension

    @staticmethod
    def _validate_import_name(original_name: str) -> tuple[str, str]:
        if not isinstance(original_name, str):
            raise StorageError(400, 'missing_filename', '缺少 AVI 文件名')
        filename = original_name.replace('\\', '/').split('/')[-1].strip()
        filename = re.sub(r'[\x00-\x1f\x7f]', '', filename)
        if not filename or len(filename) > 240:
            raise StorageError(422, 'invalid_filename', 'AVI 文件名无效')
        extension = Path(filename).suffix.lower()
        if extension not in ALLOWED_IMPORT_EXTENSIONS:
            raise StorageError(415, 'unsupported_import', 'X-Plane 录像导入仅支持 AVI')
        return filename, extension

    @staticmethod
    def _validate_avi_signature(path: Path) -> None:
        with path.open('rb') as source:
            header = source.read(12)
        if len(header) < 12 or not header.startswith(b'RIFF') or header[8:12] != b'AVI ':
            raise StorageError(415, 'invalid_avi_container', '文件内容不是有效 AVI 容器')

    @staticmethod
    def _declared_checksum(path: Path, wanted: str) -> str | None:
        try:
            lines = path.read_text(encoding='utf-8').splitlines()
        except OSError as exc:
            raise StorageError(500, 'checksums_missing', 'Session 校验文件缺失') from exc
        for line in lines:
            parts = line.split('  ', 1)
            if (
                len(parts) == 2
                and parts[1] == wanted
                and re.fullmatch(r'[0-9a-fA-F]{64}', parts[0])
            ):
                return parts[0].lower()
        return None

    @staticmethod
    def _validate_wav(path: Path, audio: dict[str, Any]) -> None:
        try:
            with wave.open(str(path), 'rb') as source:
                channels = source.getnchannels()
                sample_width = source.getsampwidth()
                sample_rate = source.getframerate()
                frames = source.getnframes()
                compression = source.getcomptype()
        except (wave.Error, OSError, EOFError) as exc:
            raise StorageError(415, 'invalid_wav', '音频文件不是有效 WAV') from exc
        if (
            channels != audio['channels']
            or sample_width != 2
            or sample_rate != audio['sample_rate_hz']
            or frames != audio['frames']
            or compression != 'NONE'
        ):
            raise StorageError(422, 'wav_metadata_mismatch', 'WAV 格式与 audio_manifest 不一致')

    @staticmethod
    def _normalise_content_type(content_type: str, extension: str) -> str:
        del content_type  # Never persist a client-controlled response header value.
        known = {
            ".mp4": "video/mp4",
            ".m4v": "video/mp4",
            ".webm": "video/webm",
            ".ogg": "video/ogg",
            ".ogv": "video/ogg",
            ".mov": "video/quicktime",
        }
        return known[extension]

    @staticmethod
    def _validate_container_signature(path: Path, extension: str) -> None:
        """Reject obvious extension spoofing without requiring FFmpeg.

        This verifies the media container, not the internal codec. Codec support
        is browser/OS dependent and is surfaced by the player in the UI.
        """

        with path.open("rb") as source:
            header = source.read(64)
        valid = False
        if extension in {".mp4", ".m4v", ".mov"}:
            valid = b"ftyp" in header[4:32]
        elif extension == ".webm":
            valid = header.startswith(b"\x1a\x45\xdf\xa3")
        elif extension in {".ogg", ".ogv"}:
            valid = header.startswith(b"OggS")
        if not valid:
            raise StorageError(415, "invalid_video_container", "文件内容与视频扩展名不匹配")

    @staticmethod
    def _touch(record: dict[str, Any]) -> None:
        now = utc_now()
        record["project"]["updated_at"] = now
        record["evaluation"]["updated_at"] = now

    @contextmanager
    def _storage_lock(self):
        """Lock read-modify-write transactions across threads and processes."""

        with self._lock, self.lock_path.open("r+b") as lock_file:
            lock_file.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                lock_file.seek(0)
                if os.name == "nt":
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _set_private_permissions(path: Path, mode: int) -> None:
        if os.name == "nt":
            return
        try:
            path.chmod(mode)
        except OSError:
            # Some mounted filesystems do not expose POSIX mode bits.
            LOGGER.warning("Could not set private permissions on %s", path)

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        if os.name == "nt" or not hasattr(os, "O_DIRECTORY"):
            return
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except OSError:
            LOGGER.warning("Could not synchronise directory metadata for %s", path)
