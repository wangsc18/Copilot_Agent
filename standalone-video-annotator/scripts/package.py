"""Build a portable ZIP without following links or overwriting files."""

from __future__ import annotations

import argparse
import os
import time
import uuid
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAFE_FILES = {
    ".dockerignore",
    ".env.example",
    ".gitignore",
    "Dockerfile",
    "Makefile",
    "README.md",
    "build_portable.bat",
    "compose.yaml",
    "pyproject.toml",
    "requirements-build.txt",
    "setup.bat",
    "setup.sh",
    "start.bat",
    "start.sh",
}
SAFE_TREES = {"app", "scripts", "tests"}
SAFE_VENDOR_FILES = {
    'vendor/ffmpeg/LICENSE',
    'vendor/ffmpeg/LICENSE.txt',
    'vendor/ffmpeg/README.txt',
    'vendor/ffmpeg/SOURCE.txt',
    'vendor/ffmpeg/SHA256SUMS.txt',
    'vendor/ffmpeg/windows-x64/ffmpeg.exe',
    'vendor/ffmpeg/windows-x64/ffprobe.exe',
    'vendor/ffmpeg/windows-x64/bin/ffmpeg.exe',
    'vendor/ffmpeg/windows-x64/bin/ffprobe.exe',
}
EXCLUDED_PARTS = {
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
}
EXCLUDED_NAMES = {
    ".DS_Store",
    ".env",
    ".storage.lock",
    ".video.uploading",
    "Thumbs.db",
}
STORED_VIDEO_SUFFIXES = {
    ".mp4", ".m4v", ".mov", ".webm", ".ogg", ".ogv", '.avi', '.wav'
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Package the standalone annotator")
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument(
        "--with-data",
        action="store_true",
        help="Explicitly include uploaded videos and annotations",
    )
    data_group.add_argument(
        "--without-data",
        action="store_true",
        help="Build the default application-only package",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Runtime data directory to include with --with-data",
    )
    parser.add_argument("--output", type=Path, help="New output ZIP path")
    return parser.parse_args()


def _is_safe_regular_file(path: Path, root: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    relative = path.relative_to(root)
    if any(part in EXCLUDED_PARTS for part in relative.parts):
        return False
    if path.name in EXCLUDED_NAMES or path.suffix in {".pyc", ".pyo"}:
        return False
    return True


def _tree_sources(
    source_root: Path,
    trust_root: Path,
    destination_prefix: Path,
) -> list[tuple[Path, Path]]:
    if not source_root.is_dir() or source_root.is_symlink():
        return []
    sources: list[tuple[Path, Path]] = []
    for path in sorted(source_root.rglob("*")):
        if _is_safe_regular_file(path, trust_root):
            sources.append((path, destination_prefix / path.relative_to(source_root)))
    return sources


def collect_sources(
    project_root: Path,
    *,
    include_data: bool,
    data_dir: Path,
) -> list[tuple[Path, Path]]:
    project_root = project_root.resolve()
    archive_prefix = Path(project_root.name)
    sources: list[tuple[Path, Path]] = []

    for filename in sorted(SAFE_FILES):
        path = project_root / filename
        if _is_safe_regular_file(path, project_root):
            sources.append((path, archive_prefix / filename))
    for tree in sorted(SAFE_TREES):
        sources.extend(_tree_sources(project_root / tree, project_root, archive_prefix / tree))

    vendor_sources: list[tuple[Path, Path]] = []
    for relative_name in sorted(SAFE_VENDOR_FILES):
        path = project_root / relative_name
        if _is_safe_regular_file(path, project_root):
            vendor_sources.append((path, archive_prefix / relative_name))
    vendor_names = {
        str(destination.relative_to(archive_prefix)).replace('\\', '/')
        for _, destination in vendor_sources
    }
    has_ffmpeg = any(name.endswith('/ffmpeg.exe') for name in vendor_names)
    has_ffprobe = any(name.endswith('/ffprobe.exe') for name in vendor_names)
    if has_ffmpeg != has_ffprobe:
        raise ValueError('Bundled FFmpeg requires both ffmpeg.exe and ffprobe.exe')
    has_license = any(
        name.startswith('vendor/ffmpeg/LICENSE') for name in vendor_names
    )
    if has_ffmpeg and not has_license:
        raise ValueError('Bundled FFmpeg requires a vendor/ffmpeg/LICENSE* file')
    sources.extend(vendor_sources)

    if include_data:
        data_root = data_dir.expanduser().resolve()
        projects_root = data_root / "projects"
        if not projects_root.is_dir():
            raise ValueError(f"Data directory has no projects folder: {projects_root}")
        # The data root may intentionally live outside the source tree, so it
        # becomes its own trust boundary for symlink and traversal checks.
        sources.extend(
            _tree_sources(
                projects_root,
                projects_root,
                archive_prefix / "data" / "projects",
            )
        )
    else:
        keep = project_root / "data" / "projects" / ".gitkeep"
        if _is_safe_regular_file(keep, project_root):
            sources.append((keep, archive_prefix / "data" / "projects" / ".gitkeep"))

    return sources


def build_archive(
    output: Path,
    *,
    include_data: bool,
    data_dir: Path,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    project_root = project_root.resolve()
    output = output.expanduser().resolve()
    if output.suffix.lower() != ".zip":
        raise ValueError("Output path must end in .zip")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {output}")

    # Build an immutable source list before opening any output file. This also
    # prevents an output inside the project tree from recursively including itself.
    sources = collect_sources(
        project_root,
        include_data=include_data,
        data_dir=data_dir,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{uuid.uuid4().hex}.part")
    try:
        with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
            for source, archive_name in sources:
                compression = (
                    zipfile.ZIP_STORED
                    if source.suffix.lower() in STORED_VIDEO_SUFFIXES
                    else zipfile.ZIP_DEFLATED
                )
                archive.write(source, archive_name, compress_type=compression)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def main() -> int:
    args = parse_args()
    include_data = bool(args.with_data)
    suffix = "with-data" if include_data else "app-only"
    default_name = f"standalone-video-annotator-{suffix}-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    output = args.output or PROJECT_ROOT / "dist" / default_name
    created = build_archive(
        output,
        include_data=include_data,
        data_dir=args.data_dir,
    )
    print(created)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
