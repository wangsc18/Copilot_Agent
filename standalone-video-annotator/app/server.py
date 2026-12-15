"""Local HTTP server for the standalone video annotation platform."""

from __future__ import annotations

import argparse
import csv
import io
import ipaddress
import json
import os
import re
import secrets
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

from .storage import (
    COMPETENCY_DIMENSIONS,
    PARTICIPANT_METADATA_FIELDS,
    ProjectStore,
    StorageError,
)
from .transcode import ImportJobManager

APP_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_DATA_DIR = APP_ROOT / "data"
APPLICATION_ID = 'copilot-video-annotator'
APPLICATION_VERSION = '1.1.3'
DEFAULT_HOST = os.environ.get("ANNOTATOR_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("ANNOTATOR_PORT", "8765"))
DEFAULT_MAX_UPLOAD_GB = float(os.environ.get("ANNOTATOR_MAX_UPLOAD_GB", "20"))
MAX_JSON_BODY = 2 * 1024 * 1024
MAX_SOURCE_SESSION_JSON = 64 * 1024 * 1024
MAX_REJECT_BODY_DRAIN = 64 * 1024
COPY_CHUNK_SIZE = 1024 * 1024

PROJECT_ROUTE = re.compile(r"^/api/projects/([0-9a-f-]{36})$")
VIDEO_ROUTE = re.compile(r"^/api/projects/([0-9a-f-]{36})/video$")
ANNOTATIONS_ROUTE = re.compile(r"^/api/projects/([0-9a-f-]{36})/annotations$")
ANNOTATION_ROUTE = re.compile(r"^/api/projects/([0-9a-f-]{36})/annotations/([0-9a-f-]{36})$")
EVALUATION_ROUTE = re.compile(r"^/api/projects/([0-9a-f-]{36})/evaluation$")
EXPORT_JSON_ROUTE = re.compile(r"^/api/projects/([0-9a-f-]{36})/export\.json$")
EXPORT_CSV_ROUTE = re.compile(r"^/api/projects/([0-9a-f-]{36})/export\.csv$")

SOURCE_SESSION_ROUTE = re.compile(r'^/api/projects/([0-9a-f-]{36})/source-session$')
ALIGNMENT_ROUTE = re.compile(r'^/api/projects/([0-9a-f-]{36})/source-session/alignment$')
SOURCE_AUDIO_ROUTE = re.compile(r'^/api/projects/([0-9a-f-]{36})/source-session/audio$')
SOURCE_AUDIO_TIMING_ROUTE = re.compile(
    r'^/api/projects/([0-9a-f-]{36})/source-session/audio/timing$'
)
IMPORT_JOB_ROUTE = re.compile(r'^/api/import-jobs/([0-9a-f-]{36})$')
LOCAL_SESSION_SELECTIONS_ROUTE = '/api/local-session-selections'
LINKED_SESSION_PROJECTS_ROUTE = '/api/linked-session-projects'
LOCAL_SESSION_SELECTION_TTL_SECONDS = 600

STATIC_CONTENT_TYPES = {
    "index.html": "text/html; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "styles.css": "text/css; charset=utf-8",
    "favicon.svg": "image/svg+xml; charset=utf-8",
}
CLIENT_DISCONNECT_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


def choose_local_directory() -> str | None:
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:
        raise StorageError(
            503,
            'folder_picker_unavailable',
            '当前 Python 环境没有可用的系统文件夹选择器',
        ) from exc

    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        root.update()
        options: dict[str, Any] = {
            'parent': root,
            'title': '选择 Adaptive Data Collector Session 文件夹',
            'mustexist': True,
        }
        selected = filedialog.askdirectory(**options)
        return str(Path(selected).resolve()) if selected else None
    except (OSError, tk.TclError) as exc:
        raise StorageError(
            503,
            'folder_picker_unavailable',
            '无法打开系统文件夹选择器',
        ) from exc
    finally:
        if root is not None:
            root.destroy()


class LocalSessionSelections:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[str, tuple[Path, float]] = {}

    def create(self) -> dict[str, Any]:
        selected = choose_local_directory()
        if selected is None:
            return {'cancelled': True}
        try:
            root = Path(selected).resolve(strict=True)
        except OSError as exc:
            raise StorageError(422, 'session_path_not_found', 'Session 文件夹无法访问') from exc
        if not root.is_dir():
            raise StorageError(422, 'session_path_not_found', '选择的路径不是文件夹')
        selection_id = secrets.token_urlsafe(32)
        expires_at = time.monotonic() + LOCAL_SESSION_SELECTION_TTL_SECONDS
        with self._lock:
            self._prune()
            self._items[selection_id] = (root, expires_at)
        return {
            'cancelled': False,
            'selection_id': selection_id,
            'folder_name': root.name,
            'expires_in_seconds': LOCAL_SESSION_SELECTION_TTL_SECONDS,
        }

    def consume(self, selection_id: Any) -> Path:
        if not isinstance(selection_id, str) or not 32 <= len(selection_id) <= 128:
            raise StorageError(422, 'invalid_selection', '本地 Session 选择令牌无效')
        with self._lock:
            self._prune()
            item = self._items.pop(selection_id, None)
        if item is None:
            raise StorageError(410, 'selection_expired', '本地 Session 选择已过期，请重新选择')
        return item[0]

    def _prune(self) -> None:
        now = time.monotonic()
        expired = [key for key, (_, deadline) in self._items.items() if deadline <= now]
        for key in expired:
            self._items.pop(key, None)


class AnnotationHTTPServer(ThreadingHTTPServer):
    """HTTP server carrying application dependencies for each handler."""

    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 32

    def __init__(
        self,
        address: tuple[str, int],
        store: ProjectStore,
        static_dir: Path,
        allowed_hosts: set[str],
        import_jobs: ImportJobManager,
    ) -> None:
        super().__init__(address, AnnotationRequestHandler)
        self.store = store
        self.static_dir = static_dir.resolve()
        self.allowed_hosts = {host.lower() for host in allowed_hosts}
        self.import_jobs = import_jobs
        self.local_session_selections = LocalSessionSelections()
        self._dependencies_closed = False
        self._connection_slots = threading.BoundedSemaphore(32)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._connection_slots.acquire(blocking=False):
            request.close()
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._connection_slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._connection_slots.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        if isinstance(sys.exc_info()[1], CLIENT_DISCONNECT_ERRORS):
            return
        super().handle_error(request, client_address)

    def server_close(self) -> None:
        if not self._dependencies_closed:
            self._dependencies_closed = True
            self.import_jobs.shutdown()
        super().server_close()


class AnnotationRequestHandler(BaseHTTPRequestHandler):
    """Small same-origin API and static file handler."""

    server: AnnotationHTTPServer
    server_version = 'StandaloneAnnotator/1.1.3'
    sys_version = ""

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(60)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._dispatch("GET")

    def do_HEAD(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._dispatch("HEAD")

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._dispatch("POST")

    def do_PATCH(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._dispatch("PATCH")

    def do_PUT(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._dispatch("PUT")

    def do_DELETE(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        self._dispatch("DELETE")

    def _dispatch(self, method: str) -> None:
        try:
            self._validate_request_source(method)
            parsed = urlsplit(self.path)
            path = parsed.path

            if method in {"GET", "HEAD"} and path == "/api/health":
                self._send_json(
                    200,
                    {
                        'status': 'ok',
                        'application': APPLICATION_ID,
                        'version': APPLICATION_VERSION,
                    },
                    head_only=method == "HEAD",
                )
                return

            if path == '/api/import-capabilities' and method in {'GET', 'HEAD'}:
                self._send_json(
                    200,
                    self.server.import_jobs.capabilities(),
                    head_only=method == 'HEAD',
                )
                return

            if path == '/api/import-jobs' and method == 'POST':
                self._handle_import_upload(parsed.query)
                return

            if path == LOCAL_SESSION_SELECTIONS_ROUTE and method == 'POST':
                self._require_local_path_action()
                payload = self._read_json()
                if payload:
                    raise StorageError(400, 'unknown_fields', '目录选择请求包含不支持的字段')
                self._send_json(200, self.server.local_session_selections.create())
                return

            if path == LINKED_SESSION_PROJECTS_ROUTE and method == 'POST':
                self._require_local_path_action()
                payload = self._read_json()
                if set(payload) - {'selection_id', 'title'}:
                    raise StorageError(400, 'unknown_fields', '本地 Session 请求包含不支持的字段')
                session_root = self.server.local_session_selections.consume(
                    payload.get('selection_id')
                )
                project, job = self.server.import_jobs.submit_linked_session(
                    session_root,
                    payload.get('title', ''),
                )
                self._send_json(201 if job is None else 202, {'project': project, 'job': job})
                return

            if match := IMPORT_JOB_ROUTE.fullmatch(path):
                if method == 'GET':
                    self._send_json(200, {'job': self.server.import_jobs.get(match.group(1))})
                    return
                if method == 'DELETE':
                    self._send_json(200, {'job': self.server.import_jobs.cancel(match.group(1))})
                    return

            if path == "/api/projects":
                if method == "GET":
                    self._send_json(200, self.server.store.list_projects())
                    return
                if method == "POST":
                    self._handle_upload(parsed.query)
                    return

            if match := PROJECT_ROUTE.fullmatch(path):
                project_id = match.group(1)
                if method == "GET":
                    self._send_json(200, self.server.store.get_project(project_id))
                    return
                if method == "PATCH":
                    record = self.server.store.update_project(project_id, self._read_json())
                    self._send_json(200, record)
                    return

            if match := VIDEO_ROUTE.fullmatch(path):
                if method in {"GET", "HEAD"}:
                    self._send_video(match.group(1), head_only=method == "HEAD")
                    return

            if match := SOURCE_AUDIO_TIMING_ROUTE.fullmatch(path):
                if method in {'GET', 'HEAD'}:
                    self._send_json(
                        200,
                        self.server.store.source_audio_timing(match.group(1)),
                        head_only=method == 'HEAD',
                    )
                    return

            if match := SOURCE_AUDIO_ROUTE.fullmatch(path):
                project_id = match.group(1)
                if method in {'GET', 'HEAD'}:
                    self._send_source_audio(project_id, head_only=method == 'HEAD')
                    return
                if method == 'PUT':
                    self._handle_source_audio_upload(project_id)
                    return
                if method == 'DELETE':
                    self.server.store.delete_source_audio(project_id)
                    self._send_empty(204)
                    return

            if match := ALIGNMENT_ROUTE.fullmatch(path):
                project_id = match.group(1)
                if method == 'PATCH':
                    alignment = self.server.store.update_alignment(project_id, self._read_json())
                    self._send_json(200, {'alignment': alignment})
                    return
                if method == 'DELETE':
                    self.server.store.delete_alignment(project_id)
                    self._send_empty(204)
                    return

            if match := SOURCE_SESSION_ROUTE.fullmatch(path):
                project_id = match.group(1)
                if method in {'GET', 'HEAD'}:
                    source = self.server.store.get_source_session(project_id)
                    self._send_json(200, {'source_session': source}, head_only=method == 'HEAD')
                    return
                if method == 'PUT':
                    source = self.server.store.put_source_session(
                        project_id, self._read_json(MAX_SOURCE_SESSION_JSON)
                    )
                    self._send_json(200, {'source_session': source})
                    return
                if method == 'DELETE':
                    self.server.store.delete_source_session(project_id)
                    self._send_empty(204)
                    return

            if match := ANNOTATIONS_ROUTE.fullmatch(path):
                if method == "POST":
                    annotation = self.server.store.add_annotation(match.group(1), self._read_json())
                    self._send_json(201, annotation)
                    return

            if match := ANNOTATION_ROUTE.fullmatch(path):
                project_id, annotation_id = match.groups()
                if method == "PATCH":
                    annotation = self.server.store.update_annotation(
                        project_id, annotation_id, self._read_json()
                    )
                    self._send_json(200, annotation)
                    return
                if method == "DELETE":
                    self.server.store.delete_annotation(project_id, annotation_id)
                    self._send_empty(204)
                    return

            if match := EVALUATION_ROUTE.fullmatch(path):
                if method == "PUT":
                    evaluation = self.server.store.update_evaluation(
                        match.group(1), self._read_json()
                    )
                    self._send_json(200, evaluation)
                    return

            if match := EXPORT_JSON_ROUTE.fullmatch(path):
                if method in {"GET", "HEAD"}:
                    self._export_json(match.group(1), head_only=method == "HEAD")
                    return

            if match := EXPORT_CSV_ROUTE.fullmatch(path):
                if method in {"GET", "HEAD"}:
                    self._export_csv(match.group(1), head_only=method == "HEAD")
                    return

            if method in {"GET", "HEAD"}:
                self._serve_static(path, head_only=method == "HEAD")
                return

            self._send_error(405, "method_not_allowed", "请求方法不受支持")
        except StorageError as exc:
            self._send_error(exc.status, exc.code, exc.message)
        except CLIENT_DISCONNECT_ERRORS:
            return
        except json.JSONDecodeError:
            self._send_error(400, "invalid_json", "JSON 请求内容无效")
        except UnicodeDecodeError:
            self._send_error(400, "invalid_encoding", "JSON 请求必须使用 UTF-8 编码")
        except TimeoutError:
            self._send_error(408, "request_timeout", "请求读取超时")
        except Exception as exc:  # pragma: no cover - last-resort safety net
            print(f"Unexpected request error: {exc!r}", file=sys.stderr)
            try:
                self._send_error(500, "internal_error", "服务器处理请求时发生错误")
            except CLIENT_DISCONNECT_ERRORS:
                return

    def _handle_upload(self, query: str) -> None:
        values = parse_qs(query, keep_blank_values=True)
        original_name = values.get("filename", [""])[0]
        title = values.get("title", [""])[0]
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise StorageError(411, "length_required", "上传请求缺少文件大小")
        try:
            content_length = int(raw_length)
        except ValueError as exc:
            raise StorageError(400, "invalid_length", "上传文件大小无效") from exc
        content_type = self.headers.get("Content-Type", "application/octet-stream")
        record = self.server.store.create_project(
            self.rfile,
            content_length,
            original_name,
            title,
            content_type,
        )
        self._send_json(201, record)

    def _handle_import_upload(self, query: str) -> None:
        values = parse_qs(query, keep_blank_values=True)
        filename = values.get('filename', [''])[0]
        title = values.get('title', [''])[0]
        length = self._content_length()
        project, job = self.server.import_jobs.submit(
            self.rfile,
            length,
            filename,
            title,
            self.headers.get('Content-Type', 'application/octet-stream'),
        )
        self._send_json(202, {'project': project, 'job': job})

    def _handle_source_audio_upload(self, project_id: str) -> None:
        content_type = self.headers.get('Content-Type', '').split(';', 1)[0].strip().lower()
        if content_type not in {'audio/wav', 'audio/wave', 'audio/x-wav'}:
            raise StorageError(415, 'wav_required', '音频上传必须是 audio/wav')
        audio = self.server.store.put_source_audio(
            project_id, self.rfile, self._content_length()
        )
        self._send_json(200, {'audio': audio})

    def _content_length(self) -> int:
        raw = self.headers.get('Content-Length')
        if raw is None:
            raise StorageError(411, 'length_required', '请求缺少内容长度')
        try:
            length = int(raw)
        except ValueError as exc:
            raise StorageError(400, 'invalid_length', '请求内容长度无效') from exc
        if length <= 0:
            raise StorageError(400, 'invalid_length', '请求内容长度无效')
        return length

    def _read_json(self, maximum: int = MAX_JSON_BODY) -> dict[str, Any]:
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip()
        if content_type != "application/json":
            raise StorageError(415, "json_required", "请求必须使用 application/json")
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise StorageError(411, "length_required", "请求缺少内容长度")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise StorageError(400, "invalid_length", "请求内容长度无效") from exc
        if length <= 0 or length > maximum:
            raise StorageError(413, "json_too_large", "JSON 请求内容过大")
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise StorageError(422, "object_required", "JSON 顶层必须是对象")
        return payload

    def _send_video(self, project_id: str, *, head_only: bool) -> None:
        path, content_type, _ = self.server.store.video_path(project_id)
        size = path.stat().st_size
        start = 0
        end = size - 1
        status = HTTPStatus.OK
        range_header = self.headers.get("Range")
        if range_header:
            try:
                start, end = self._parse_range(range_header, size)
            except StorageError as exc:
                if exc.status != 416:
                    raise
                self.send_response(416)
                self._security_headers()
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            status = HTTPStatus.PARTIAL_CONTENT

        length = end - start + 1
        self.send_response(status)
        self._security_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "private, max-age=3600")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head_only:
            return

        with path.open("rb") as source:
            source.seek(start)
            remaining = length
            while remaining:
                chunk = source.read(min(COPY_CHUNK_SIZE, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _send_source_audio(self, project_id: str, *, head_only: bool) -> None:
        path, content_type, _ = self.server.store.source_audio_path(project_id)
        size = path.stat().st_size
        start = 0
        end = size - 1
        status = HTTPStatus.OK
        range_header = self.headers.get('Range')
        if range_header:
            try:
                start, end = self._parse_range(range_header, size)
            except StorageError as exc:
                if exc.status != 416:
                    raise
                self.send_response(416)
                self._security_headers()
                self.send_header('Content-Range', f'bytes */{size}')
                self.send_header('Content-Length', '0')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                return
            status = HTTPStatus.PARTIAL_CONTENT
        length = end - start + 1
        self.send_response(status)
        self._security_headers()
        self.send_header('Content-Type', content_type)
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(length))
        self.send_header('Cache-Control', 'private, max-age=3600')
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        if head_only:
            return
        with path.open('rb') as source:
            source.seek(start)
            remaining = length
            while remaining:
                chunk = source.read(min(COPY_CHUNK_SIZE, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    @staticmethod
    def _parse_range(header: str, size: int) -> tuple[int, int]:
        if not header.startswith("bytes=") or "," in header:
            raise StorageError(416, "invalid_range", "视频范围请求无效")
        raw = header[6:].strip()
        if "-" not in raw:
            raise StorageError(416, "invalid_range", "视频范围请求无效")
        first, last = raw.split("-", 1)
        try:
            if first:
                start = int(first)
                end = int(last) if last else size - 1
            else:
                suffix = int(last)
                if suffix <= 0:
                    raise ValueError
                start = max(0, size - suffix)
                end = size - 1
        except ValueError as exc:
            raise StorageError(416, "invalid_range", "视频范围请求无效") from exc
        if start < 0 or start >= size or end < start:
            raise StorageError(416, "range_not_satisfiable", "视频范围超出文件大小")
        return start, min(end, size - 1)

    def _export_json(self, project_id: str, *, head_only: bool) -> None:
        record = self.server.store.get_project(project_id)
        # Keep annotations at the root so this remains compatible with the
        # original platform's evaluation-only JSON export.
        payload = dict(record["evaluation"])
        payload.update(
            {
                "schema_version": record["schema_version"],
                "source_type": record["project"].get("source_type", "uploaded_video"),
                "time_base": record["project"].get("time_base", "media"),
                "participant_metadata": record["project"]["participant_metadata"],
                "media": {
                    key: value
                    for key, value in record["project"]["video"].items()
                    if key != "filename"
                },
            }
        )
        content = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        title = self._download_stem(record["project"]["title"])
        self._send_bytes(
            200,
            content,
            "application/json; charset=utf-8",
            filename=f"{title}-annotations.json",
            head_only=head_only,
        )

    def _export_csv(self, project_id: str, *, head_only: bool) -> None:
        record = self.server.store.get_project(project_id)
        output = io.StringIO(newline="")
        fieldnames = [
            *PARTICIPANT_METADATA_FIELDS,
            'source_event_id',
            "id",
            "start_time",
            "end_time",
            *COMPETENCY_DIMENSIONS,
            "video_event",
            "objective_evidence",
            "competency_reasoning",
            "ideal_discussion",
            "comment",
            "created_at",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        participant_metadata = record["project"]["participant_metadata"]
        for annotation in record["evaluation"].get("annotations", []):
            flags = annotation.get("competency_flags", {})
            row = {key: self._csv_safe(annotation.get(key, "")) for key in fieldnames}
            for field in PARTICIPANT_METADATA_FIELDS:
                row[field] = self._csv_safe(participant_metadata[field])
            for dimension in COMPETENCY_DIMENSIONS:
                value = flags.get(dimension)
                row[dimension] = "" if value is None else value
            writer.writerow(row)
        content = ("\ufeff" + output.getvalue()).encode("utf-8")
        title = self._download_stem(record["project"]["title"])
        self._send_bytes(
            200,
            content,
            "text/csv; charset=utf-8",
            filename=f"{title}-annotations.csv",
            head_only=head_only,
        )

    def _serve_static(self, path: str, *, head_only: bool) -> None:
        routes = {
            "/": "index.html",
            "/index.html": "index.html",
            "/app.js": "app.js",
            "/styles.css": "styles.css",
            "/favicon.svg": "favicon.svg",
        }
        filename = routes.get(path)
        if filename is None:
            self._send_error(404, "not_found", "页面不存在")
            return
        file_path = (self.server.static_dir / filename).resolve()
        if file_path.parent != self.server.static_dir or not file_path.is_file():
            self._send_error(404, "not_found", "页面不存在")
            return
        self._send_bytes(
            200,
            file_path.read_bytes(),
            STATIC_CONTENT_TYPES[filename],
            cache="public, max-age=86400" if filename == "favicon.svg" else "no-cache",
            head_only=head_only,
        )

    def _send_json(self, status: int, payload: Any, *, head_only: bool = False) -> None:
        content = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send_bytes(
            status,
            content,
            "application/json; charset=utf-8",
            cache="no-store",
            head_only=head_only,
        )

    def _send_error(self, status: int, code: str, message: str) -> None:
        self._send_json(
            status,
            {"error": {"code": code, "message": message}},
            head_only=self.command == "HEAD",
        )

    def _send_empty(self, status: int) -> None:
        self.send_response(status)
        self._security_headers()
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _send_bytes(
        self,
        status: int,
        content: bytes,
        content_type: str,
        *,
        filename: str | None = None,
        cache: str = "no-store",
        head_only: bool = False,
    ) -> None:
        self.send_response(status)
        self._security_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", cache)
        if filename:
            ascii_name = filename.encode("ascii", "ignore").decode() or "export"
            encoded = quote(filename)
            self.send_header(
                "Content-Disposition",
                f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{encoded}",
            )
        self.end_headers()
        if not head_only:
            self.wfile.write(content)

    def _security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; media-src 'self' blob:; connect-src 'self'; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        )

    def _validate_request_source(self, method: str) -> None:
        host_header = self.headers.get("Host", "")
        hostname = self._hostname_from_header(host_header)
        if not hostname:
            self._discard_small_rejected_body()
            raise StorageError(400, "invalid_host", "请求 Host 无效")
        try:
            ipaddress.ip_address(hostname)
            host_allowed = True
        except ValueError:
            host_allowed = hostname.lower() in self.server.allowed_hosts
        if not host_allowed:
            self._discard_small_rejected_body()
            raise StorageError(421, "invalid_host", "请求 Host 不在允许列表中")

        if method not in {"POST", "PUT", "PATCH", "DELETE"}:
            return
        fetch_site = self.headers.get("Sec-Fetch-Site", "").lower()
        if fetch_site == "cross-site":
            self._discard_small_rejected_body()
            raise StorageError(403, "cross_site_request", "拒绝跨站写入请求")
        origin = self.headers.get("Origin")
        if not origin:
            return  # Allows local scripts and command-line clients.
        parsed_origin = urlsplit(origin)
        if parsed_origin.scheme not in {"http", "https"} or not parsed_origin.netloc:
            self._discard_small_rejected_body()
            raise StorageError(403, "invalid_origin", "请求 Origin 无效")
        if parsed_origin.netloc.lower() != host_header.lower():
            self._discard_small_rejected_body()
            raise StorageError(403, "origin_mismatch", "拒绝跨来源写入请求")

    def _require_loopback_client(self) -> None:
        try:
            address = ipaddress.ip_address(self.client_address[0])
        except ValueError as exc:
            self._discard_small_rejected_body()
            raise StorageError(403, 'loopback_required', '本地路径功能仅允许本机访问') from exc
        if not address.is_loopback:
            self._discard_small_rejected_body()
            raise StorageError(403, 'loopback_required', '本地路径功能仅允许本机访问')

    def _require_local_path_action(self) -> None:
        self._require_loopback_client()
        if not self.headers.get('Origin'):
            self._discard_small_rejected_body()
            raise StorageError(403, 'origin_required', '本地路径功能仅允许同源网页调用')
        if self.headers.get('X-CoPilot-Local-Action') != '1':
            self._discard_small_rejected_body()
            raise StorageError(403, 'local_action_required', '本地路径请求缺少确认标记')

    def _discard_small_rejected_body(self) -> None:
        """Avoid Windows TCP resets hiding a rejection response with an unread body."""

        raw_length = self.headers.get("Content-Length")
        try:
            length = int(raw_length) if raw_length is not None else 0
        except ValueError:
            self.close_connection = True
            return
        if length <= 0:
            return
        self.close_connection = True
        if length <= MAX_REJECT_BODY_DRAIN:
            self.rfile.read(length)

    @staticmethod
    def _hostname_from_header(host_header: str) -> str:
        value = host_header.strip()
        if value.startswith("["):
            closing = value.find("]")
            return value[1:closing] if closing > 1 else ""
        if value.count(":") == 1:
            return value.rsplit(":", 1)[0]
        return value if ":" not in value else ""

    @staticmethod
    def _download_stem(value: str) -> str:
        cleaned = re.sub(r"[^\w\u4e00-\u9fff.-]+", "-", value, flags=re.UNICODE)
        return cleaned.strip(".-")[:80] or "video-project"

    @staticmethod
    def _csv_safe(value: Any) -> Any:
        """Prevent spreadsheet formula execution when a CSV is opened."""

        if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
            return "'" + value
        return value

    def log_message(self, fmt: str, *args: object) -> None:
        message = fmt % args
        # Query strings contain user-provided video names and titles; do not log them.
        message = re.sub(r'("[A-Z]+\s+[^?\s]+)\?[^\s]*(\s+HTTP/)', r"\1\2", message)
        message = re.sub(r"[\x00-\x1f\x7f]", "?", message)
        print(f"[{self.log_date_time_string()}] {self.client_address[0]} {message}")


def create_server(
    host: str,
    port: int,
    data_dir: Path,
    max_upload_gb: float,
    static_dir: Path = STATIC_DIR,
    *,
    ffmpeg_command: list[str] | tuple[str, ...] | None = None,
    ffprobe_command: list[str] | tuple[str, ...] | None = None,
    tool_source: str | None = None,
) -> AnnotationHTTPServer:
    if max_upload_gb <= 0:
        raise ValueError("max_upload_gb must be positive")
    store = ProjectStore(data_dir, int(max_upload_gb * 1024**3))
    allowed_hosts = {"localhost", "127.0.0.1", "::1"}
    if host not in {"0.0.0.0", "::"}:
        allowed_hosts.add(host)
    import_jobs = ImportJobManager(
        store,
        data_dir,
        APP_ROOT,
        ffmpeg_command=ffmpeg_command,
        ffprobe_command=ffprobe_command,
        tool_source=tool_source,
    )
    try:
        return AnnotationHTTPServer(
            (host, port), store, static_dir, allowed_hosts, import_jobs
        )
    except Exception:
        import_jobs.shutdown()
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone video annotation server")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Listening host")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Listening port")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory holding uploaded videos and annotations",
    )
    parser.add_argument(
        "--max-upload-gb",
        type=float,
        default=DEFAULT_MAX_UPLOAD_GB,
        help="Maximum size for a single uploaded video",
    )
    parser.add_argument("--open", action="store_true", help="Open the browser on startup")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    server = create_server(args.host, args.port, args.data_dir, args.max_upload_gb)
    display_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    url = f"http://{display_host}:{server.server_address[1]}"
    print(f"Standalone Video Annotator {APPLICATION_VERSION}")
    print(f"Open: {url}")
    print(f"Data: {args.data_dir.expanduser().resolve()}")
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print("Warning: the service is reachable from the network and has no login.")
    if args.open:
        threading.Timer(0.4, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
