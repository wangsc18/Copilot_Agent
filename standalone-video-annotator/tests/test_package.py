from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.package import build_archive


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "portable-app"
        (self.root / "app").mkdir(parents=True)
        (self.root / "scripts").mkdir()
        (self.root / "tests").mkdir()
        (self.root / "data" / "projects").mkdir(parents=True)
        (self.root / "app" / "server.py").write_text("print('safe')\n", encoding="utf-8")
        (self.root / "README.md").write_text("read me\n", encoding="utf-8")
        (self.root / ".env").write_text("SECRET=do-not-package\n", encoding="utf-8")
        (self.root / "data" / "private.txt").write_text("private\n", encoding="utf-8")
        (self.root / "data" / "projects" / ".gitkeep").touch()

    def test_app_only_archive_is_allowlisted_and_cannot_include_itself(self) -> None:
        output = self.root / "portable.zip"
        build_archive(
            output,
            include_data=False,
            data_dir=self.root / "data",
            project_root=self.root,
        )

        with zipfile.ZipFile(output) as archive:
            names = set(archive.namelist())
        self.assertIn("portable-app/app/server.py", names)
        self.assertIn("portable-app/README.md", names)
        self.assertNotIn("portable-app/.env", names)
        self.assertNotIn("portable-app/data/private.txt", names)
        self.assertFalse(any(name.endswith("portable.zip") for name in names))

    def test_refuses_to_overwrite_existing_output(self) -> None:
        output = Path(self.temporary.name) / "existing.zip"
        output.write_bytes(b"keep-me")
        with self.assertRaises(FileExistsError):
            build_archive(
                output,
                include_data=False,
                data_dir=self.root / "data",
                project_root=self.root,
            )
        self.assertEqual(output.read_bytes(), b"keep-me")

    def test_with_data_can_package_an_external_data_directory(self) -> None:
        external = Path(self.temporary.name) / "external-data" / "projects" / "project-id"
        external.mkdir(parents=True)
        (external / "project.json").write_text('{"ok": true}\n', encoding="utf-8")
        (external / "video.mp4").write_bytes(b"video")
        output = Path(self.temporary.name) / "with-data.zip"

        build_archive(
            output,
            include_data=True,
            data_dir=external.parent.parent,
            project_root=self.root,
        )
        with zipfile.ZipFile(output) as archive:
            names = set(archive.namelist())
        self.assertIn("portable-app/data/projects/project-id/project.json", names)
        self.assertIn("portable-app/data/projects/project-id/video.mp4", names)


    def test_vendor_tools_require_pair_and_license_and_remain_allowlisted(self) -> None:
        vendor = self.root / 'vendor' / 'ffmpeg'
        tools = vendor / 'windows-x64'
        tools.mkdir(parents=True)
        (tools / 'ffmpeg.exe').write_bytes(b'ffmpeg')
        output = Path(self.temporary.name) / 'invalid-vendor.zip'
        with self.assertRaisesRegex(ValueError, 'both'):
            build_archive(
                output, include_data=False, data_dir=self.root / 'data', project_root=self.root
            )

        (tools / 'ffprobe.exe').write_bytes(b'ffprobe')
        with self.assertRaisesRegex(ValueError, 'LICENSE'):
            build_archive(
                output, include_data=False, data_dir=self.root / 'data', project_root=self.root
            )

        (vendor / 'LICENSE.txt').write_text('GPLv3\n', encoding='utf-8')
        (vendor / 'unexpected.dll').write_bytes(b'not allowlisted')
        build_archive(
            output, include_data=False, data_dir=self.root / 'data', project_root=self.root
        )
        with zipfile.ZipFile(output) as archive:
            names = set(archive.namelist())
        self.assertIn('portable-app/vendor/ffmpeg/windows-x64/ffmpeg.exe', names)
        self.assertIn('portable-app/vendor/ffmpeg/windows-x64/ffprobe.exe', names)
        self.assertIn('portable-app/vendor/ffmpeg/LICENSE.txt', names)
        self.assertNotIn('portable-app/vendor/ffmpeg/unexpected.dll', names)


if __name__ == "__main__":
    unittest.main()
