from __future__ import annotations

import io
import json
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

from app.storage import ProjectStore, StorageError
from app.transcode import ImportJobManager, TranscodeToolchain
from tests.test_source_session import linked_session_directory

FAKE_AVI = b"RIFF" + (256).to_bytes(4, "little") + b"AVI " + b"source-payload" * 20
FAKE_MP4_LITERAL = repr(
    b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"converted" * 20
)


class ImportJobManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = ProjectStore(self.root / "data", max_upload_bytes=1024 * 1024)
        self.ffmpeg = self.root / "fake_ffmpeg.py"
        self.ffprobe = self.root / "fake_ffprobe.py"
        self.ffmpeg.write_text(
            textwrap.dedent(
                f"""
                import sys
                from pathlib import Path
                Path(sys.argv[-1]).write_bytes({FAKE_MP4_LITERAL})
                """
            ),
            encoding="utf-8",
        )
        self.ffprobe.write_text(
            "import json; print(json.dumps({"
            "'streams':[{'codec_name':'h264','width':1280,'height':720,'duration':'10.5'}],"
            "'format':{'duration':'10.5'}}))\n",
            encoding="utf-8",
        )
        self.manager = ImportJobManager(
            self.store,
            self.root / "data",
            self.root,
            ffmpeg_command=[sys.executable, str(self.ffmpeg)],
            ffprobe_command=[sys.executable, str(self.ffprobe)],
        )
        self.addCleanup(self.manager.shutdown)

    def _wait(self, job_id: str, terminal: set[str], timeout: float = 8) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.manager.get(job_id)
            if job["status"] in terminal:
                return job
            time.sleep(0.05)
        self.fail(f"job {job_id} did not reach {terminal}")

    def test_linked_session_transcodes_without_copying_source(self) -> None:
        session_root, source_content = linked_session_directory(
            self.root / '20260901-001036-115',
            extension='.avi',
        )

        project, queued = self.manager.submit_linked_session(session_root, '')

        self.assertIsNotNone(queued)
        assert queued is not None
        self.assertEqual(project['project']['title'], session_root.name)
        completed = self._wait(queued['id'], {'succeeded', 'failed'})
        self.assertEqual(completed['status'], 'succeeded', completed.get('error'))

        project_id = project['project']['id']
        source_path, _, _ = self.store.import_paths(project_id)
        self.assertEqual(source_path, session_root / 'screen_recording.avi')
        self.assertEqual(source_path.read_bytes(), source_content)
        self.assertFalse(
            (self.root / 'data' / 'projects' / project_id / 'source.avi').exists()
        )

        video_path, content_type, _ = self.store.video_path(project_id)
        sidecar = session_root / '.copilot-annotations' / project_id
        self.assertEqual(video_path, sidecar / 'video.mp4')
        self.assertEqual(content_type, 'video/mp4')
        self.assertTrue((sidecar / 'annotations.json').is_file())
        self.assertTrue((sidecar / 'annotations.csv').is_file())

    def test_linked_mp4_does_not_require_transcoder(self) -> None:
        self.manager.toolchain = TranscodeToolchain(
            None,
            None,
            None,
            'test_toolchain_unavailable',
        )
        session_root, _ = linked_session_directory(
            self.root / '20260901-direct-mp4',
            extension='.mp4',
        )

        project, queued = self.manager.submit_linked_session(session_root, '')

        self.assertIsNone(queued)
        self.assertEqual(project['project']['video']['status'], 'ready')
        self.assertEqual(project['project']['title'], session_root.name)

    def test_explicit_tool_source_is_preserved_for_portable_provenance(self) -> None:
        manager = ImportJobManager(
            self.store,
            self.root / "portable-data",
            self.root,
            ffmpeg_command=[sys.executable, str(self.ffmpeg)],
            ffprobe_command=[sys.executable, str(self.ffprobe)],
            tool_source="bundled",
        )
        self.addCleanup(manager.shutdown)

        self.assertEqual(manager.capabilities()["tool_source"], "bundled")

    def test_tool_source_without_commands_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "explicit tool commands"):
            ImportJobManager(
                self.store,
                self.root / "invalid-data",
                self.root,
                tool_source="bundled",
            )

    def test_linked_avi_without_transcoder_leaves_no_sidecar(self) -> None:
        self.manager.toolchain = TranscodeToolchain(
            None,
            None,
            None,
            'test_toolchain_unavailable',
        )
        session_root, _ = linked_session_directory(
            self.root / '20260901-no-transcoder',
            extension='.avi',
        )

        with self.assertRaises(StorageError) as raised:
            self.manager.submit_linked_session(session_root, '')

        self.assertEqual(raised.exception.code, 'transcoder_unavailable')
        self.assertFalse((session_root / '.copilot-annotations').exists())

    def test_failed_linked_transcode_hides_paths_and_removes_partial_output(self) -> None:
        self.manager.shutdown()
        failing_ffmpeg = self.root / 'fake_ffmpeg_failure.py'
        failing_ffmpeg.write_text(
            textwrap.dedent(
                '''
                import sys
                from pathlib import Path
                Path(sys.argv[-1]).write_bytes(b'partial-output')
                print(f'failed output: {sys.argv[-1]}', file=sys.stderr)
                raise SystemExit(7)
                '''
            ),
            encoding='utf-8',
        )
        self.manager = ImportJobManager(
            self.store,
            self.root / 'data',
            self.root,
            ffmpeg_command=[sys.executable, str(failing_ffmpeg)],
            ffprobe_command=[sys.executable, str(self.ffprobe)],
        )
        self.addCleanup(self.manager.shutdown)
        session_root, _ = linked_session_directory(
            self.root / '20260901-private-path',
            extension='.avi',
        )

        project, queued = self.manager.submit_linked_session(session_root, '')
        assert queued is not None
        completed = self._wait(queued['id'], {'succeeded', 'failed'})

        self.assertEqual(completed['status'], 'failed')
        self.assertEqual(completed['error']['code'], 'ffmpeg_failed')
        self.assertNotIn(str(session_root), json.dumps(completed, ensure_ascii=False))
        sidecar = (
            session_root
            / '.copilot-annotations'
            / project['project']['id']
        )
        self.assertFalse((sidecar / '.video.transcoding.mp4').exists())
        self.assertTrue((sidecar / '.transcode.log').is_file())

    def test_single_worker_transcodes_and_persists_provenance(self) -> None:
        project, queued = self.manager.submit(
            io.BytesIO(FAKE_AVI),
            len(FAKE_AVI),
            "X-Plane Replay.avi",
            "Replay",
            "video/x-msvideo",
        )
        self.assertEqual(queued["status"], "queued")
        completed = self._wait(queued["id"], {"succeeded", "failed"})
        self.assertEqual(completed["status"], "succeeded", completed.get("error"))
        self.assertEqual(completed["provenance"]["ffprobe"]["codec_name"], "h264")
        loaded = self.store.get_project(project["project"]["id"])
        self.assertEqual(loaded["project"]["video"]["status"], "succeeded")
        self.assertEqual(loaded["project"]["video"]["duration_seconds"], 10.5)
        video_path, content_type, _ = self.store.video_path(project["project"]["id"])
        self.assertTrue(video_path.is_file())
        self.assertEqual(content_type, "video/mp4")
        persisted = json.loads(
            (self.root / "data" / "import_jobs" / f"{queued['id']}.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(persisted["status"], "succeeded")

    def test_cancel_terminates_active_process_and_keeps_source(self) -> None:
        self.manager.shutdown()
        sleeper = self.root / "fake_ffmpeg_sleep.py"
        sleeper.write_text("import time; time.sleep(30)\n", encoding="utf-8")
        self.manager = ImportJobManager(
            self.store,
            self.root / "data",
            self.root,
            ffmpeg_command=[sys.executable, str(sleeper)],
            ffprobe_command=[sys.executable, str(self.ffprobe)],
        )
        self.addCleanup(self.manager.shutdown)
        project, job = self.manager.submit(
            io.BytesIO(FAKE_AVI), len(FAKE_AVI), "cancel.avi", "Cancel", "video/x-msvideo"
        )
        running = self._wait(job["id"], {"running", "failed"})
        self.assertEqual(running["status"], "running")
        self.manager.cancel(job["id"])
        cancelled = self._wait(job["id"], {"cancelled", "failed"})
        self.assertEqual(cancelled["status"], "cancelled")
        source, _, _ = self.store.import_paths(project["project"]["id"])
        self.assertTrue(source.is_file())


if __name__ == "__main__":
    unittest.main()
