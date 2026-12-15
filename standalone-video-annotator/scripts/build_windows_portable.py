"""Build and smoke-test the install-free Windows distribution."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import tomllib
import uuid
import zipfile
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APPLICATION_NAME = "CoPilotVideoAnnotator"
PACKAGE_DIRECTORY_NAME = "CoPilotVideoAnnotator"
TARGET_PLATFORM = "Windows-x64"
PYINSTALLER_VERSION = "6.22.2"
STATIC_FILES = ("index.html", "app.js", "styles.css", "favicon.svg")
WINDOWS_AMD64_MACHINE = 0x8664
WINDOWS_GUI_SUBSYSTEM = 2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the install-free Windows video annotator"
    )
    parser.add_argument("--output", type=Path, help="Output ZIP path")
    parser.add_argument(
        "--verify-archive",
        type=Path,
        help="Extract and smoke-test an existing portable ZIP",
    )
    parser.add_argument(
        "--keep-build",
        action="store_true",
        help="Keep the temporary PyInstaller work directory for diagnosis",
    )
    return parser.parse_args(argv)


def project_version(project_root: Path = PROJECT_ROOT) -> str:
    with (project_root / "pyproject.toml").open("rb") as stream:
        value = tomllib.load(stream)
    version = value.get("project", {}).get("version")
    if not isinstance(version, str) or not version:
        raise ValueError("pyproject.toml has no project.version")
    return version


def _version_tuple(version: str) -> tuple[int, int, int, int]:
    pieces = version.split(".")
    if not 1 <= len(pieces) <= 4 or any(not piece.isdigit() for piece in pieces):
        raise ValueError(f"Windows package version must be numeric: {version}")
    values = [int(piece) for piece in pieces]
    if any(not 0 <= value <= 65535 for value in values):
        raise ValueError(f"Windows package version item is out of range: {version}")
    return tuple((values + [0, 0, 0, 0])[:4])  # type: ignore[return-value]


def validate_build_host(project_root: Path = PROJECT_ROOT) -> None:
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise RuntimeError("The portable package must be built on Windows x64")
    if struct.calcsize("P") != 8:
        raise RuntimeError("A 64-bit Python interpreter is required")
    required = [
        project_root / "app" / "portable_launcher.py",
        project_root / "app" / "windows-portable.manifest",
        project_root / "vendor" / "ffmpeg" / "LICENSE",
        project_root / "vendor" / "ffmpeg" / "README.txt",
        project_root / "vendor" / "ffmpeg" / "windows-x64" / "ffmpeg.exe",
        project_root / "vendor" / "ffmpeg" / "windows-x64" / "ffprobe.exe",
        *(project_root / "app" / "static" / name for name in STATIC_FILES),
    ]
    missing = [str(path.relative_to(project_root)) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required portable resources are missing: " + ", ".join(missing))


def write_version_file(path: Path, version: str) -> None:
    version_tuple = _version_tuple(version)
    path.write_text(
        "VSVersionInfo(\n"
        "  ffi=FixedFileInfo(\n"
        f"    filevers={version_tuple}, prodvers={version_tuple},\n"
        "    mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0,\n"
        "    date=(0, 0)),\n"
        "  kids=[StringFileInfo([StringTable('040904B0', [\n"
        "    StringStruct('CompanyName', 'Co-Pilot Research'),\n"
        "    StringStruct('FileDescription', 'Co-Pilot Video Annotator'),\n"
        f"    StringStruct('FileVersion', '{version}'),\n"
        "    StringStruct('InternalName', 'CoPilotVideoAnnotator'),\n"
        "    StringStruct('OriginalFilename', 'CoPilotVideoAnnotator.exe'),\n"
        "    StringStruct('ProductName', 'Co-Pilot Video Annotator'),\n"
        f"    StringStruct('ProductVersion', '{version}')\n"
        "  ])]), VarFileInfo([VarStruct('Translation', [1033, 1200])])]\n"
        ")\n",
        encoding="utf-8",
        newline="\n",
    )


def pyinstaller_arguments(
    project_root: Path,
    dist_directory: Path,
    work_directory: Path,
    spec_directory: Path,
    version_file: Path,
) -> list[str]:
    separator = os.pathsep
    return [
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--noupx",
        "--name",
        APPLICATION_NAME,
        "--contents-directory",
        "_internal",
        "--distpath",
        str(dist_directory),
        "--workpath",
        str(work_directory),
        "--specpath",
        str(spec_directory),
        "--paths",
        str(project_root),
        "--manifest",
        str(project_root / "app" / "windows-portable.manifest"),
        "--version-file",
        str(version_file),
        "--hidden-import",
        "app.server",
        "--hidden-import",
        "app.storage",
        "--hidden-import",
        "app.source_session",
        "--hidden-import",
        "app.transcode",
        "--hidden-import",
        "tkinter",
        "--hidden-import",
        "tkinter.filedialog",
        "--add-data",
        f"{project_root / 'app' / 'static'}{separator}app/static",
        "--add-data",
        f"{project_root / 'vendor' / 'ffmpeg'}{separator}vendor/ffmpeg",
        str(project_root / "app" / "portable_launcher.py"),
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_reparse_point(path: Path) -> bool:
    attributes = getattr(path.stat(follow_symlinks=False), "st_file_attributes", 0)
    reparse_attribute = getattr(os.stat_result, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & reparse_attribute)


def regular_package_files(root: Path) -> list[Path]:
    root = root.resolve()
    files: list[Path] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix().casefold()):
        if path.is_symlink() or _is_reparse_point(path):
            raise ValueError(f"Portable package contains a link or reparse point: {path}")
        if path.is_file():
            path.resolve().relative_to(root)
            files.append(path)
    return files


def verify_resource_hashes(project_root: Path, package_root: Path) -> None:
    pairs = [
        *(
            (
                project_root / "app" / "static" / name,
                package_root / "_internal" / "app" / "static" / name,
            )
            for name in STATIC_FILES
        ),
        (
            project_root / "vendor" / "ffmpeg" / "windows-x64" / "ffmpeg.exe",
            package_root
            / "_internal"
            / "vendor"
            / "ffmpeg"
            / "windows-x64"
            / "ffmpeg.exe",
        ),
        (
            project_root / "vendor" / "ffmpeg" / "windows-x64" / "ffprobe.exe",
            package_root
            / "_internal"
            / "vendor"
            / "ffmpeg"
            / "windows-x64"
            / "ffprobe.exe",
        ),
    ]
    for source, bundled in pairs:
        if not bundled.is_file():
            raise FileNotFoundError(f"Bundled resource is missing: {bundled}")
        if sha256_file(source) != sha256_file(bundled):
            raise RuntimeError(f"Bundled resource changed during packaging: {source.name}")


def verify_windows_executable(path: Path) -> None:
    with path.open("rb") as stream:
        if stream.read(2) != b"MZ":
            raise RuntimeError("Frozen launcher is not a Windows PE executable")
        stream.seek(0x3C)
        pe_offset_data = stream.read(4)
        if len(pe_offset_data) != 4:
            raise RuntimeError("Frozen launcher has a truncated DOS header")
        pe_offset = struct.unpack("<I", pe_offset_data)[0]
        stream.seek(pe_offset)
        if stream.read(4) != b"PE\0\0":
            raise RuntimeError("Frozen launcher has an invalid PE signature")
        machine = struct.unpack("<H", stream.read(2))[0]
        stream.seek(pe_offset + 24 + 68)
        subsystem = struct.unpack("<H", stream.read(2))[0]
    if machine != WINDOWS_AMD64_MACHINE:
        raise RuntimeError(f"Frozen launcher has unexpected machine type: 0x{machine:04x}")
    if subsystem != WINDOWS_GUI_SUBSYSTEM:
        raise RuntimeError(f"Frozen launcher is not a GUI executable: {subsystem}")


def write_runtime_files(package_root: Path, version: str) -> None:
    projects = package_root / "data" / "projects"
    projects.mkdir(parents=True, exist_ok=True)
    (projects / ".gitkeep").touch()
    licenses = package_root / "licenses"
    licenses.mkdir(parents=True, exist_ok=True)
    shutil.copy2(
        PROJECT_ROOT / "vendor" / "ffmpeg" / "LICENSE",
        licenses / "FFmpeg-LICENSE.txt",
    )
    shutil.copy2(
        PROJECT_ROOT / "vendor" / "ffmpeg" / "README.txt",
        licenses / "FFmpeg-SOURCE.txt",
    )
    instructions = (
        "Co-Pilot 视频标注工具（Windows 免安装版）\n"
        f"版本：{version}\n\n"
        "1. 请先完整解压整个 ZIP，不要在压缩包预览窗口中直接运行。\n"
        "2. 双击 CoPilotVideoAnnotator.exe；不需要安装 Python、FFmpeg 或其他环境。\n"
        "3. 程序会使用原有网页界面。关闭 Edge 标注窗口即可停止本地服务。\n"
        "4. 若系统没有 Edge，页面会在默认浏览器打开；完成后点击保留的提示框停止程序。\n"
        "5. 请勿“以管理员身份运行”，否则普通权限的文件拖放可能被 Windows 阻止。\n\n"
        "数据位置：\n"
        "- 普通上传项目保存在本程序目录的 data 文件夹。\n"
        "- 原地关联 Session 的标注保存在原 Session 的 .copilot-annotations 文件夹。\n"
        "- 运行日志保存在本程序目录的 _runtime/logs/annotator.log。\n\n"
        "升级或迁移时请保留 data 文件夹以及原 Session；不要只移动 EXE。\n"
        "Windows SmartScreen 首次可能提示未知发布者，这是因为当前测试版尚未进行代码签名。\n"
    )
    (package_root / "使用说明.txt").write_text(
        instructions,
        encoding="utf-8-sig",
        newline="\r\n",
    )
    build_info = {
        "application": "copilot-video-annotator",
        "version": version,
        "target": TARGET_PLATFORM,
        "built_at": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "pyinstaller": PYINSTALLER_VERSION,
        "data_included": False,
    }
    (package_root / "BUILD_INFO.json").write_text(
        json.dumps(build_info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_package_manifest(package_root: Path) -> Path:
    manifest = package_root / "PACKAGE_MANIFEST.sha256"
    manifest.unlink(missing_ok=True)
    lines = [
        f"{sha256_file(path)} *{path.relative_to(package_root).as_posix()}"
        for path in regular_package_files(package_root)
    ]
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return manifest


def verify_package_manifest(package_root: Path) -> None:
    manifest = package_root / "PACKAGE_MANIFEST.sha256"
    if not manifest.is_file():
        raise FileNotFoundError("Portable package has no PACKAGE_MANIFEST.sha256")
    expected: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, separator, raw_name = line.partition(" *")
        relative = PurePosixPath(raw_name)
        if (
            not separator
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            or relative.is_absolute()
            or ".." in relative.parts
            or not raw_name
        ):
            raise RuntimeError(f"Invalid package manifest line: {line}")
        key = raw_name.casefold()
        if key in expected:
            raise RuntimeError(f"Duplicate package manifest path: {raw_name}")
        expected[key] = digest
    actual_files = [
        path
        for path in regular_package_files(package_root)
        if path != manifest
    ]
    actual_names = {
        path.relative_to(package_root).as_posix().casefold(): path
        for path in actual_files
    }
    if set(actual_names) != set(expected):
        raise RuntimeError("Package manifest file set does not match the release")
    for key, path in actual_names.items():
        if sha256_file(path) != expected[key]:
            raise RuntimeError(f"Package manifest hash mismatch: {path.name}")


def extract_release_archive(archive_path: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=False)
    seen: set[str] = set()
    with zipfile.ZipFile(archive_path, "r") as archive:
        for info in archive.infolist():
            name = info.filename
            relative = PurePosixPath(name)
            unix_mode = (info.external_attr >> 16) & 0o170000
            if (
                not name
                or "\\" in name
                or relative.is_absolute()
                or ".." in relative.parts
                or any(":" in part for part in relative.parts)
                or unix_mode == 0o120000
            ):
                raise RuntimeError(f"Unsafe ZIP member: {name}")
            key = name.casefold()
            if key in seen:
                raise RuntimeError(f"Case-insensitive duplicate ZIP member: {name}")
            seen.add(key)
        top_levels = {
            PurePosixPath(info.filename).parts[0]
            for info in archive.infolist()
            if PurePosixPath(info.filename).parts
        }
        if top_levels != {PACKAGE_DIRECTORY_NAME}:
            raise RuntimeError("Portable ZIP must contain exactly one application root")
        if archive.testzip() is not None:
            raise RuntimeError("Portable ZIP integrity check failed")
        archive.extractall(destination)
    return destination / PACKAGE_DIRECTORY_NAME


def smoke_test_frozen(package_root: Path, result_directory: Path) -> dict[str, Any]:
    executable = package_root / f"{APPLICATION_NAME}.exe"
    result_path = result_directory / "portable-self-test.json"
    environment = os.environ.copy()
    for name in (
        "ANNOTATOR_HOST",
        "ANNOTATOR_PORT",
        "ANNOTATOR_MAX_UPLOAD_GB",
        "ANNOTATOR_FFMPEG_PATH",
        "ANNOTATOR_FFPROBE_PATH",
        "PYTHONHOME",
        "PYTHONPATH",
        "VIRTUAL_ENV",
    ):
        environment.pop(name, None)
    system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    environment["PATH"] = str(system_root / "System32")
    completed = subprocess.run(
        [str(executable), "--self-test-result", str(result_path)],
        cwd=system_root if system_root.is_dir() else result_directory,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=90,
        check=False,
        shell=False,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if not result_path.is_file():
        raise RuntimeError(
            f"Frozen self-test did not write a result (exit code {completed.returncode})"
        )
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("Frozen self-test wrote an invalid result") from exc
    required = {
        "ok": True,
        "static_page": True,
        "ffmpeg_available": True,
        "folder_picker": True,
    }
    result_mismatch = any(
        result.get(key) != value for key, value in required.items()
    )
    if completed.returncode != 0 or result_mismatch:
        log_path = result_path.with_suffix(".log")
        detail = (
            log_path.read_text(encoding="utf-8", errors="replace")
            if log_path.is_file()
            else ""
        )
        raise RuntimeError(f"Frozen self-test failed: {result}\n{detail[-4000:]}")
    return result


def verify_archive(
    archive_path: Path,
    *,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    archive_path = archive_path.expanduser().resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"Portable ZIP does not exist: {archive_path}")
    checksum_path = archive_path.with_suffix(archive_path.suffix + ".sha256")
    if checksum_path.is_file():
        checksum_line = checksum_path.read_text(encoding="ascii").strip()
        expected_line = f"{sha256_file(archive_path)} *{archive_path.name}"
        if checksum_line != expected_line:
            raise RuntimeError("Portable ZIP checksum file does not match the archive")
    build_root = project_root / "build"
    build_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="航校 解压 验收-",
        dir=build_root,
    ) as temporary:
        destination = Path(temporary) / "含 空格 的目录"
        package_root = extract_release_archive(archive_path, destination)
        executable = package_root / f"{APPLICATION_NAME}.exe"
        verify_windows_executable(executable)
        verify_resource_hashes(project_root, package_root)
        verify_package_manifest(package_root)
        forbidden_names = {
            "project.json",
            "annotations.json",
            "annotations.csv",
            ".env",
        }
        for path in regular_package_files(package_root):
            relative = path.relative_to(package_root)
            if path.name in forbidden_names or "import_jobs" in relative.parts:
                raise RuntimeError(f"Runtime data leaked into portable ZIP: {relative}")
        info = json.loads(
            (package_root / "BUILD_INFO.json").read_text(encoding="utf-8")
        )
        if info.get("application") != "copilot-video-annotator":
            raise RuntimeError("Portable BUILD_INFO.json identifies the wrong application")
        result_directory = Path(temporary) / "smoke results"
        result_directory.mkdir()
        return smoke_test_frozen(package_root, result_directory)


def build_zip(package_root: Path, output: Path) -> Path:
    output = output.expanduser().resolve()
    if output.suffix.lower() != ".zip":
        raise ValueError("Portable output must end in .zip")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing release: {output}")
    checksum_path = output.with_suffix(output.suffix + ".sha256")
    if checksum_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing checksum: {checksum_path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.part")
    archive_root = package_root.parent
    try:
        with zipfile.ZipFile(
            temporary,
            "w",
            compression=zipfile.ZIP_DEFLATED,
            allowZip64=True,
            compresslevel=6,
        ) as archive:
            for path in regular_package_files(package_root):
                archive_name = path.relative_to(archive_root).as_posix()
                if archive_name.startswith("/") or ".." in Path(archive_name).parts:
                    raise ValueError(f"Unsafe archive path: {archive_name}")
                archive.write(path, archive_name)
        with zipfile.ZipFile(temporary, "r") as archive:
            broken = archive.testzip()
            if broken is not None:
                raise RuntimeError(f"ZIP integrity check failed at {broken}")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    checksum_path.write_text(
        f"{sha256_file(output)} *{output.name}\n",
        encoding="ascii",
        newline="\n",
    )
    return output


def _remove_build_tree(path: Path) -> None:
    resolved = path.resolve()
    build_root = (PROJECT_ROOT / "build").resolve()
    resolved.relative_to(build_root)
    shutil.rmtree(resolved, ignore_errors=False)


def _pyinstaller_version() -> str:
    try:
        from PyInstaller import __version__
    except ImportError as exc:
        raise RuntimeError(
            "PyInstaller is missing; run build_portable.bat on the build computer"
        ) from exc
    if __version__ != PYINSTALLER_VERSION:
        raise RuntimeError(
            f"PyInstaller {PYINSTALLER_VERSION} is required, found {__version__}"
        )
    return __version__


def _run_pyinstaller(arguments: Iterable[str]) -> None:
    command = [sys.executable, "-m", "PyInstaller", *arguments]
    subprocess.run(command, cwd=PROJECT_ROOT, check=True, shell=False)


def build(output: Path | None = None, *, keep_build: bool = False) -> Path:
    validate_build_host()
    _pyinstaller_version()
    version = project_version()
    release_name = f"{APPLICATION_NAME}-{TARGET_PLATFORM}-v{version}.zip"
    output = output or PROJECT_ROOT / "dist" / release_name
    build_root = PROJECT_ROOT / "build"
    build_root.mkdir(parents=True, exist_ok=True)
    stage_root = Path(
        tempfile.mkdtemp(prefix="航校 标注 构建-", dir=build_root)
    ).resolve()
    try:
        dist_directory = stage_root / "dist"
        work_directory = stage_root / "work"
        spec_directory = stage_root / "spec"
        result_directory = stage_root / "smoke results"
        for directory in (dist_directory, work_directory, spec_directory, result_directory):
            directory.mkdir(parents=True, exist_ok=True)
        version_file = stage_root / "windows-version-info.txt"
        write_version_file(version_file, version)
        arguments = pyinstaller_arguments(
            PROJECT_ROOT,
            dist_directory,
            work_directory,
            spec_directory,
            version_file,
        )
        _run_pyinstaller(arguments)
        package_root = dist_directory / APPLICATION_NAME
        executable = package_root / f"{APPLICATION_NAME}.exe"
        if not executable.is_file():
            raise FileNotFoundError(f"PyInstaller output is missing: {executable}")
        verify_windows_executable(executable)
        verify_resource_hashes(PROJECT_ROOT, package_root)
        smoke_test_frozen(package_root, result_directory)
        write_runtime_files(package_root, version)
        write_package_manifest(package_root)
        created = build_zip(package_root, output)
        verify_archive(created)
        print(f"Portable ZIP: {created}")
        print(f"SHA-256: {created.with_suffix(created.suffix + '.sha256')}")
        return created
    finally:
        if keep_build:
            print(f"Build work retained: {stage_root}")
        else:
            _remove_build_tree(stage_root)


def main(argv: list[str] | None = None) -> int:
    arguments = parse_args(argv)
    if arguments.verify_archive is not None:
        result = verify_archive(arguments.verify_archive)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    build(arguments.output, keep_build=arguments.keep_build)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
