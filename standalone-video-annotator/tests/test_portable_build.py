from __future__ import annotations

import json
import os
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts import build_windows_portable


class PortableBuildTests(unittest.TestCase):
    def test_pyinstaller_arguments_freeze_the_exact_web_app_and_tools(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arguments = build_windows_portable.pyinstaller_arguments(
                root,
                root / "dist",
                root / "work",
                root / "spec",
                root / "version.txt",
            )

        self.assertIn("--onedir", arguments)
        self.assertIn("--windowed", arguments)
        self.assertIn("--noupx", arguments)
        self.assertIn("tkinter.filedialog", arguments)
        self.assertIn(f"{root / 'app' / 'static'}{os.pathsep}app/static", arguments)
        self.assertIn(
            f"{root / 'vendor' / 'ffmpeg'}{os.pathsep}vendor/ffmpeg",
            arguments,
        )
        add_data = [
            arguments[index + 1]
            for index, value in enumerate(arguments)
            if value == "--add-data"
        ]
        self.assertFalse(any(value.endswith(f"{os.pathsep}data") for value in add_data))

    def test_version_is_read_from_project_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "pyproject.toml").write_text(
                '[project]\nversion = "2.3.4"\n',
                encoding="utf-8",
            )

            self.assertEqual(build_windows_portable.project_version(root), "2.3.4")

    def test_manifest_hashes_every_release_file_without_hashing_itself(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "nested").mkdir()
            (root / "a.txt").write_text("alpha", encoding="utf-8")
            (root / "nested" / "b.txt").write_text("beta", encoding="utf-8")

            manifest = build_windows_portable.write_package_manifest(root)
            lines = manifest.read_text(encoding="utf-8").splitlines()

        self.assertEqual(len(lines), 2)
        self.assertTrue(any(line.endswith("*a.txt") for line in lines))
        self.assertTrue(any(line.endswith("*nested/b.txt") for line in lines))
        self.assertFalse(any("PACKAGE_MANIFEST.sha256" in line for line in lines))

    def test_zip_has_one_root_and_writes_an_external_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            package = workspace / "CoPilotVideoAnnotator"
            package.mkdir()
            (package / "CoPilotVideoAnnotator.exe").write_bytes(b"test-exe")
            output = workspace / "release.zip"

            created = build_windows_portable.build_zip(package, output)

            with zipfile.ZipFile(created) as archive:
                self.assertEqual(
                    archive.namelist(),
                    ["CoPilotVideoAnnotator/CoPilotVideoAnnotator.exe"],
                )
            checksum = output.with_suffix(".zip.sha256").read_text(encoding="ascii")
            self.assertTrue(checksum.endswith(" *release.zip\n"))

    def test_pe_validation_requires_amd64_gui_subsystem(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "launcher.exe"
            content = bytearray(512)
            content[0:2] = b"MZ"
            struct.pack_into("<I", content, 0x3C, 0x80)
            content[0x80:0x84] = b"PE\0\0"
            struct.pack_into("<H", content, 0x84, 0x8664)
            struct.pack_into("<H", content, 0x80 + 24 + 68, 2)
            executable.write_bytes(content)

            build_windows_portable.verify_windows_executable(executable)
            struct.pack_into("<H", content, 0x80 + 24 + 68, 3)
            executable.write_bytes(content)
            with self.assertRaisesRegex(RuntimeError, "GUI executable"):
                build_windows_portable.verify_windows_executable(executable)

    def test_runtime_metadata_never_contains_existing_projects(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            package = Path(temporary) / "package"
            package.mkdir()

            build_windows_portable.write_runtime_files(package, "1.1.0")

            projects = list((package / "data" / "projects").iterdir())
            info = json.loads((package / "BUILD_INFO.json").read_text(encoding="utf-8"))
            self.assertEqual([path.name for path in projects], [".gitkeep"])
            self.assertFalse(info["data_included"])
            self.assertTrue((package / "licenses" / "FFmpeg-LICENSE.txt").is_file())

    def test_archive_extraction_rejects_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            archive_path = workspace / "unsafe.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("../outside.txt", "unsafe")

            with self.assertRaisesRegex(RuntimeError, "Unsafe ZIP member"):
                build_windows_portable.extract_release_archive(
                    archive_path,
                    workspace / "extracted",
                )

            self.assertFalse((workspace / "outside.txt").exists())

    def test_package_manifest_detects_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            package = Path(temporary)
            payload = package / "payload.txt"
            payload.write_text("original", encoding="utf-8")
            build_windows_portable.write_package_manifest(package)
            build_windows_portable.verify_package_manifest(package)

            payload.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "hash mismatch"):
                build_windows_portable.verify_package_manifest(package)


if __name__ == "__main__":
    unittest.main()
