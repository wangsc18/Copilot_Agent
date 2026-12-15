from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app import portable_launcher


class PortableLauncherTests(unittest.TestCase):
    def test_source_roots_do_not_depend_on_working_directory(self) -> None:
        expected = Path(portable_launcher.__file__).resolve().parent.parent

        self.assertEqual(portable_launcher.install_root(), expected)
        self.assertEqual(portable_launcher.resource_root(), expected)

    def test_resource_root_uses_pyinstaller_bundle_root(self) -> None:
        with tempfile.TemporaryDirectory(prefix="资源 路径-") as temporary:
            with mock.patch.object(portable_launcher.sys, "_MEIPASS", temporary, create=True):
                self.assertEqual(
                    portable_launcher.resource_root(),
                    Path(temporary).resolve(),
                )

    def test_local_instance_url_validation_rejects_remote_and_ambiguous_urls(self) -> None:
        valid = portable_launcher._validated_local_base_url("http://127.0.0.1:8765/")

        self.assertEqual(valid, "http://127.0.0.1:8765")
        for value in (
            "https://127.0.0.1:8765",
            "http://localhost:8765",
            "http://127.0.0.1:8765/api/health",
            "http://127.0.0.1:8765?next=https://example.com",
            "http://user@127.0.0.1:8765",
            "http://example.com:8765",
            "http://127.0.0.1:99999",
            None,
        ):
            with self.subTest(value=value):
                self.assertIsNone(portable_launcher._validated_local_base_url(value))

    def test_instance_lock_is_exclusive_and_reusable(self) -> None:
        with tempfile.TemporaryDirectory(prefix="单实例 测试-") as temporary:
            lock_path = Path(temporary) / "instance.lock"
            first = portable_launcher.InstanceLock(lock_path)
            second = portable_launcher.InstanceLock(lock_path)

            self.assertTrue(first.acquire())
            self.assertFalse(second.acquire())
            first.close()
            self.assertTrue(second.acquire())
            second.close()

    def test_bundled_tools_exist_and_execute(self) -> None:
        ffmpeg, ffprobe = portable_launcher._bundled_toolchain()

        portable_launcher._verify_tool_version(ffmpeg, "ffmpeg")
        portable_launcher._verify_tool_version(ffprobe, "ffprobe")

    def test_edge_start_falls_through_to_next_candidate(self) -> None:
        fake_process = object()
        with tempfile.TemporaryDirectory() as temporary:
            candidates = [Path("missing-edge.exe"), Path("working-edge.exe")]
            with (
                mock.patch.object(
                    portable_launcher,
                    "_edge_candidates",
                    return_value=candidates,
                ),
                mock.patch.object(
                    portable_launcher.subprocess,
                    "Popen",
                    side_effect=[OSError("missing"), fake_process],
                ) as popen,
            ):
                result = portable_launcher._launch_edge(
                    "http://127.0.0.1:8765",
                    Path(temporary),
                )

        self.assertIs(result, fake_process)
        self.assertEqual(popen.call_count, 2)
        arguments = popen.call_args.args[0]
        self.assertIn("--app=http://127.0.0.1:8765", arguments)
        self.assertIn("--disable-background-mode", arguments)

    def test_existing_instance_open_failure_is_not_silent(self) -> None:
        with (
            mock.patch.object(portable_launcher, "_launch_edge", return_value=None),
            mock.patch.object(
                portable_launcher.webbrowser,
                "open_new_tab",
                return_value=False,
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "无法自动打开"):
                portable_launcher._open_existing(
                    "http://127.0.0.1:8765",
                    Path("."),
                )

    def test_self_test_failure_still_writes_result_and_restores_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result_path = Path(temporary) / "result.json"
            original_stdout = portable_launcher.sys.stdout
            original_stderr = portable_launcher.sys.stderr
            fake_root = mock.Mock()
            with (
                mock.patch("tkinter.Tk", return_value=fake_root),
                mock.patch.object(
                    portable_launcher,
                    "_bundled_toolchain",
                    side_effect=RuntimeError("test failure"),
                ),
            ):
                exit_code = portable_launcher._run_self_test(result_path)

            result = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(exit_code, 1)
            self.assertFalse(result["ok"])
            self.assertIn("test failure", result["error"])
            self.assertIs(portable_launcher.sys.stdout, original_stdout)
            self.assertIs(portable_launcher.sys.stderr, original_stderr)
            fake_root.destroy.assert_called_once_with()

    def test_complete_source_self_test_exercises_ui_server_and_transcoder(self) -> None:
        with tempfile.TemporaryDirectory(prefix="完整 自检-") as temporary:
            result_path = Path(temporary) / "result.json"

            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "app.portable_launcher",
                    "--self-test-result",
                    str(result_path),
                ],
                cwd=portable_launcher.install_root(),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=60,
                check=False,
                shell=False,
            )

            result = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(completed.returncode, 0, result)
            self.assertTrue(result["ok"])
            self.assertTrue(result["folder_picker"])
            self.assertTrue(result["static_page"])
            self.assertTrue(result["ffmpeg_available"])


if __name__ == "__main__":
    unittest.main()
