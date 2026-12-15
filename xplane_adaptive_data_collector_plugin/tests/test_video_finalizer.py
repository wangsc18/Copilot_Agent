"""Focused Windows smoke test: the recorder exits while its AVI is still locked."""

import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


PROJECT = Path(__file__).resolve().parents[1]
WORKER = PROJECT / "build_output/CoPilotVideoFinalizer/Release/CoPilotVideoFinalizer.exe"
FFMPEG = PROJECT.parent / "standalone-video-annotator/vendor/ffmpeg/windows-x64/ffmpeg.exe"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def launch_and_exit(session, source):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                                  ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                  ctypes.c_void_p]
    kernel.CreateFileW.restype = ctypes.c_void_p
    handle = kernel.CreateFileW(str(source), 0x80000000, 0, None, 3, 0, None)
    assert handle != ctypes.c_void_p(-1).value, ctypes.get_last_error()
    child = subprocess.Popen([str(WORKER), str(session)], creationflags=subprocess.CREATE_NO_WINDOW)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if read_json(session / "video_finalize.json")["status"] == "waiting_for_source":
            assert child.poll() is None
            assert source.exists()
            # Abrupt parent exit releases the file handle, but must not kill the worker.
            os._exit(0)
        time.sleep(0.05)
    child.terminate()
    child.wait()
    os._exit(1)


class VideoFinalizerSmokeTest(unittest.TestCase):
    def test_parent_exit_finishes_video_and_preserves_alignment(self):
        with tempfile.TemporaryDirectory(prefix="video-finalizer-", dir=PROJECT / "build") as folder:
            root = Path(folder)
            collector = root / "CoPilotAdaptiveDataCollector"
            session = collector / "sessions/test-session"
            session.mkdir(parents=True)
            (collector / "tools").mkdir()
            os.link(FFMPEG, collector / "tools/ffmpeg.exe")
            source = root / "recording.avi"
            subprocess.run([str(FFMPEG), "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                            "-i", "testsrc2=size=160x120:rate=10", "-t", "3", "-c:v", "mjpeg",
                            str(source)], check=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
            write_json(session / "manifest.json", {"complete": True, "mode": "survey"})
            write_json(session / "video_manifest.json", {
                "source_capture_valid": False, "capture_valid": False, "status": "transcode_pending",
                "source": {}, "processing": {"status": "not_started"},
                "start_request_elapsed_us": 1_800_000_000, "stop_request_elapsed_us": 1_803_000_000,
            })
            write_json(session / "session_summary.json", {
                "video": {}, "quality_reasons": [], "quality_warnings": ["video_capture_invalid"],
                "telemetry_usable": True, "audio_usable": False, "duration_s": 1803,
            })
            marks = b'{"kind":"session_end","elapsed_us":1803000000}\n'
            (session / "instructor_marks.jsonl").write_bytes(marks)
            files = ["manifest.json", "video_manifest.json", "session_summary.json", "instructor_marks.jsonl"]
            (session / "checksums.sha256").write_text("".join(
                f"{hashlib.sha256((session / name).read_bytes()).hexdigest()}  {name}\n" for name in files
            ), encoding="utf-8")
            write_json(session / "video_finalize.json", {
                "schema_version": 1, "status": "pending", "source_path": str(source),
                "ffmpeg_relative_path": "tools/ffmpeg.exe",
            })
            subprocess.run([sys.executable, __file__, "--launch-parent", str(session), str(source)],
                           check=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW)
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                job = read_json(session / "video_finalize.json")
                if job["status"] in {"completed", "failed"}:
                    break
                time.sleep(0.1)
            self.assertEqual(job["status"], "completed", job)
            self.assertFalse(source.exists())
            self.assertFalse((session / "screen_recording.avi").exists())
            self.assertGreater((session / "screen_recording.mp4").stat().st_size, 0)
            capture = read_json(session / "video_manifest.json")
            self.assertEqual(capture["status"], "attached")
            self.assertEqual(capture["start_request_elapsed_us"], 1_800_000_000)
            self.assertEqual(capture["stop_request_elapsed_us"], 1_803_000_000)
            summary = read_json(session / "session_summary.json")
            self.assertTrue(summary["video_usable"])
            self.assertTrue(summary["collection_valid"])
            self.assertEqual(summary["quality_warnings"], [])
            self.assertEqual(summary["duration_s"], 1803)
            self.assertEqual((session / "instructor_marks.jsonl").read_bytes(), marks)
            for line in (session / "checksums.sha256").read_text().splitlines():
                digest, name = line.split("  ", 1)
                self.assertEqual(digest.lower(), hashlib.sha256((session / name).read_bytes()).hexdigest())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--launch-parent":
        launch_and_exit(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        unittest.main()
