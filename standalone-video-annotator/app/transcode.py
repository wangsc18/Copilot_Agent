"""Persistent, single-worker AVI import and browser-video transcoding."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from .storage import ProjectStore, StorageError, utc_now

MAX_TOOL_OUTPUT_BYTES = 1024 * 1024


@dataclass(frozen=True)
class TranscodeToolchain:
    ffmpeg: tuple[str, ...] | None
    ffprobe: tuple[str, ...] | None
    source: str | None
    reason: str | None

    @property
    def available(self) -> bool:
        return self.ffmpeg is not None and self.ffprobe is not None


def resolve_toolchain(app_root: Path) -> TranscodeToolchain:
    """Resolve configured or bundled tools without downloading or executing them."""

    env_ffmpeg = os.environ.get("ANNOTATOR_FFMPEG_PATH", "").strip()
    env_ffprobe = os.environ.get("ANNOTATOR_FFPROBE_PATH", "").strip()
    if env_ffmpeg or env_ffprobe:
        if not env_ffmpeg or not env_ffprobe:
            return TranscodeToolchain(None, None, None, "both_tool_paths_required")
        ffmpeg = Path(env_ffmpeg).expanduser().resolve()
        ffprobe = Path(env_ffprobe).expanduser().resolve()
        if not ffmpeg.is_file() or not ffprobe.is_file():
            return TranscodeToolchain(None, None, None, "configured_tool_not_found")
        return TranscodeToolchain((str(ffmpeg),), (str(ffprobe),), "environment", None)

    vendor_root = app_root / "vendor" / "ffmpeg" / "windows-x64"
    candidate_pairs = (
        (vendor_root / "ffmpeg.exe", vendor_root / "ffprobe.exe"),
        (vendor_root / "bin" / "ffmpeg.exe", vendor_root / "bin" / "ffprobe.exe"),
    )
    for ffmpeg, ffprobe in candidate_pairs:
        if ffmpeg.is_file() and ffprobe.is_file():
            licenses = list((app_root / "vendor" / "ffmpeg").glob("LICENSE*"))
            if not any(path.is_file() for path in licenses):
                return TranscodeToolchain(None, None, None, "bundled_license_missing")
            return TranscodeToolchain((str(ffmpeg),), (str(ffprobe),), "bundled", None)
    return TranscodeToolchain(None, None, None, "ffmpeg_not_installed")


class ImportJobManager:
    """Own exactly one worker and persist every job transition."""

    def __init__(
        self,
        store: ProjectStore,
        data_dir: Path,
        app_root: Path,
        *,
        ffmpeg_command: list[str] | tuple[str, ...] | None = None,
        ffprobe_command: list[str] | tuple[str, ...] | None = None,
        tool_source: str | None = None,
    ) -> None:
        self.store = store
        self.jobs_dir = data_dir.expanduser().resolve() / "import_jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        if (ffmpeg_command is None) != (ffprobe_command is None):
            raise ValueError("ffmpeg_command and ffprobe_command must be provided together")
        if ffmpeg_command is None and tool_source is not None:
            raise ValueError("tool_source requires explicit tool commands")
        if ffmpeg_command is not None:
            self.toolchain = TranscodeToolchain(
                tuple(ffmpeg_command),
                tuple(ffprobe_command or ()),
                tool_source or "injected",
                None,
            )
        else:
            self.toolchain = resolve_toolchain(app_root)
        self._lock = threading.RLock()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._cancel: dict[str, threading.Event] = {}
        self._active_process: subprocess.Popen[bytes] | None = None
        self._active_job_id: str | None = None
        self._closed = False
        self._recover_jobs()
        self._worker = threading.Thread(target=self._work, name="avi-import-worker", daemon=True)
        self._worker.start()

    def capabilities(self) -> dict[str, Any]:
        return {
            "available": self.toolchain.available,
            "reason": self.toolchain.reason,
            "tool_source": self.toolchain.source,
            "input_extensions": [".avi"],
            "output": {"container": "mp4", "video_codec": "h264", "audio": "discarded"},
        }

    def submit(
        self,
        stream: BinaryIO,
        content_length: int,
        filename: str,
        title: str,
        content_type: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self.toolchain.available:
            raise StorageError(
                503,
                "transcoder_unavailable",
                f"AVI 转码工具不可用：{self.toolchain.reason}",
            )
        with self._lock:
            if self._closed:
                raise StorageError(503, "transcoder_stopped", "转码服务已停止")
        project = self.store.create_import_project(
            stream, content_length, filename, title, content_type
        )
        project_id = project["project"]["id"]
        source = project["project"]["source_media"]
        now = utc_now()
        job = {
            "id": str(uuid.uuid4()),
            "project_id": project_id,
            "status": "queued",
            "progress": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
            "provenance": {
                "source_original_name": source["original_name"],
                "source_size_bytes": source["size_bytes"],
                "source_sha256": source["sha256"],
                "tool_source": self.toolchain.source,
                "output_container": "mp4",
                "output_video_codec": "h264",
            },
        }
        self._write_job(job)
        self.store.set_import_job(project_id, job["id"], "queued")
        self._cancel[job["id"]] = threading.Event()
        self._queue.put(job["id"])
        return self.store.get_project(project_id), dict(job)

    def submit_linked_session(
        self,
        session_root: Path,
        title: Any,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        if not isinstance(title, str):
            raise StorageError(422, 'invalid_text', '项目名称必须是文本')
        with self._lock:
            if self._closed:
                raise StorageError(503, 'transcoder_stopped', '转码服务已停止')

        project = self.store.create_linked_session_project(
            str(session_root),
            title,
            allow_video_transcode=self.toolchain.available,
        )
        project_id = project['project']['id']
        if project['project']['video']['status'] in {
            'ready', 'source_processing', 'source_failed'
        }:
            return project, None

        source = project['project']['source_media']
        now = utc_now()
        job = {
            'id': str(uuid.uuid4()),
            'project_id': project_id,
            'status': 'queued',
            'progress': None,
            'error': None,
            'created_at': now,
            'updated_at': now,
            'provenance': {
                'source_original_name': source['original_name'],
                'source_size_bytes': source['size_bytes'],
                'source_sha256': source.get('sha256', ''),
                'tool_source': self.toolchain.source,
                'output_container': 'mp4',
                'output_video_codec': 'h264',
                'storage_mode': 'linked_session',
            },
        }
        self._write_job(job)
        self.store.set_import_job(project_id, job['id'], 'queued')
        self._cancel[job['id']] = threading.Event()
        self._queue.put(job['id'])
        return self.store.get_project(project_id), dict(job)

    def get(self, job_id: str) -> dict[str, Any]:
        canonical = self._job_id(job_id)
        with self._lock:
            return self._read_job(canonical)

    def cancel(self, job_id: str) -> dict[str, Any]:
        canonical = self._job_id(job_id)
        with self._lock:
            job = self._read_job(canonical)
            if job["status"] in {"succeeded", "failed", "cancelled"}:
                return job
            event = self._cancel.setdefault(canonical, threading.Event())
            event.set()
            if job["status"] == "queued":
                job = self._transition(job, "cancelled", error={"code": "cancelled"})
                self.store.set_import_job(job["project_id"], canonical, "cancelled")
            elif self._active_job_id == canonical and self._active_process is not None:
                self._active_process.terminate()
            return job

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._active_job_id:
                self._cancel.setdefault(self._active_job_id, threading.Event()).set()
                if self._active_process is not None:
                    self._active_process.terminate()
        self._queue.put(None)
        self._worker.join(timeout=5)
        with self._lock:
            if self._active_process is not None and self._active_process.poll() is None:
                self._active_process.kill()

    def _recover_jobs(self) -> None:
        for path in sorted(self.jobs_dir.glob("*.json")):
            try:
                job = self._read_job(path.stem)
            except StorageError:
                continue
            if job["status"] in {"queued", "running"}:
                self._transition(
                    job,
                    "failed",
                    error={"code": "server_restarted", "message": "服务重启中断了转码"},
                )
                try:
                    self.store.set_import_job(job["project_id"], job["id"], "failed")
                except StorageError:
                    pass

    def _work(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                return
            try:
                self._run_job(job_id)
            except Exception as exc:  # pragma: no cover - last-resort worker guard
                try:
                    job = self._read_job(job_id)
                    if job["status"] not in {"succeeded", "failed", "cancelled"}:
                        self._transition(
                            job,
                            "failed",
                            error={"code": "internal_error", "message": str(exc)[:500]},
                        )
                        self.store.set_import_job(job["project_id"], job_id, "failed")
                except Exception:
                    pass

    def _run_job(self, job_id: str) -> None:
        cancel = self._cancel.setdefault(job_id, threading.Event())
        job = self._read_job(job_id)
        if job["status"] == "cancelled":
            return
        job = self._transition(job, "running")
        self.store.set_import_job(job["project_id"], job_id, "running")
        source, output, log_path = self.store.import_paths(job["project_id"])
        output.unlink(missing_ok=True)
        command = [
            *(self.toolchain.ffmpeg or ()),
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ]
        creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        with log_path.open("wb") as log_file:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=log_file,
                cwd=source.parent,
                shell=False,
                creationflags=creation_flags,
            )
            with self._lock:
                self._active_process = process
                self._active_job_id = job_id
            while process.poll() is None:
                if cancel.wait(0.2):
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    break
            return_code = process.wait()
        with self._lock:
            self._active_process = None
            self._active_job_id = None
        if cancel.is_set():
            output.unlink(missing_ok=True)
            job = self._transition(job, "cancelled", error={"code": "cancelled"})
            self.store.set_import_job(job["project_id"], job_id, "cancelled")
            return
        if return_code != 0 or not output.is_file():
            output.unlink(missing_ok=True)
            job = self._transition(
                job,
                "failed",
                error={
                    "code": "ffmpeg_failed",
                    "message": "AVI 转码失败；详细日志已保存在项目标注目录",
                },
            )
            self.store.set_import_job(job["project_id"], job_id, "failed")
            return

        probe = self._probe(output)
        completed = self.store.complete_import(job["project_id"], output, probe, job_id)
        provenance = dict(job["provenance"])
        provenance.update(
            {
                "output_sha256": completed["project"]["video"]["sha256"],
                "output_size_bytes": completed["project"]["video"]["size_bytes"],
                "ffprobe": probe,
            }
        )
        self._transition(job, "succeeded", provenance=provenance)

    def _probe(self, output: Path) -> dict[str, Any]:
        command = [
            *(self.toolchain.ffprobe or ()),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,duration:format=duration",
            "-of",
            "json",
            str(output),
        ]
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
            check=False,
            shell=False,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if result.returncode != 0 or len(result.stdout) > MAX_TOOL_OUTPUT_BYTES:
            raise StorageError(422, "ffprobe_failed", "无法验证转码输出")
        try:
            value = json.loads(result.stdout.decode("utf-8"))
            stream = value["streams"][0]
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise StorageError(422, "ffprobe_invalid", "转码输出探测结果无效") from exc
        if stream.get("codec_name") != "h264":
            raise StorageError(422, "unexpected_codec", "转码输出不是 H.264")
        width = stream.get("width")
        height = stream.get("height")
        if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
            raise StorageError(422, "invalid_video_dimensions", "转码输出尺寸无效")
        raw_duration = stream.get("duration") or value.get("format", {}).get("duration")
        try:
            duration = float(raw_duration)
        except (TypeError, ValueError) as exc:
            raise StorageError(422, "invalid_video_duration", "转码输出时长无效") from exc
        if not (0 < duration <= 7 * 24 * 60 * 60):
            raise StorageError(422, "invalid_video_duration", "转码输出时长无效")
        return {
            "codec_name": "h264",
            "width": width,
            "height": height,
            "duration_seconds": round(duration, 3),
        }

    def _transition(self, job: dict[str, Any], status: str, **changes: Any) -> dict[str, Any]:
        updated = dict(job)
        updated.update(changes)
        updated["status"] = status
        updated["updated_at"] = utc_now()
        self._write_job(updated)
        return updated

    def _read_job(self, job_id: str) -> dict[str, Any]:
        path = self.jobs_dir / f"{self._job_id(job_id)}.json"
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise StorageError(404, "import_job_not_found", "转码任务不存在") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise StorageError(500, "invalid_import_job", "转码任务记录损坏") from exc
        if not isinstance(value, dict) or value.get("id") != job_id:
            raise StorageError(500, "invalid_import_job", "转码任务记录无效")
        return value

    def _write_job(self, job: dict[str, Any]) -> None:
        with self._lock:
            destination = self.jobs_dir / f"{job['id']}.json"
            temporary = self.jobs_dir / f".{job['id']}.{uuid.uuid4().hex}.tmp"
            try:
                with temporary.open("w", encoding="utf-8", newline="\n") as target:
                    json.dump(job, target, ensure_ascii=False, indent=2)
                    target.write("\n")
                    target.flush()
                    os.fsync(target.fileno())
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)

    @staticmethod
    def _job_id(value: str) -> str:
        try:
            canonical = str(uuid.UUID(str(value)))
        except (ValueError, TypeError, AttributeError) as exc:
            raise StorageError(400, "invalid_import_job_id", "转码任务 ID 无效") from exc
        if str(value).lower() != canonical:
            raise StorageError(400, "invalid_import_job_id", "转码任务 ID 无效")
        return canonical
