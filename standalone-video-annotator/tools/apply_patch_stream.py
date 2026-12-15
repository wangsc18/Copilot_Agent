from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    lines: list[str] = []
    for raw_line in sys.stdin:
        line = raw_line.rstrip("\r\n")
        lines.append(line)
        if line == "*** End Patch":
            break
    if not lines or lines[0] != "*** Begin Patch" or lines[-1] != "*** End Patch":
        print("Invalid patch stream", file=sys.stderr)
        return 2

    app_data = os.environ.get("APPDATA")
    if not app_data:
        print("APPDATA is unavailable", file=sys.stderr)
        return 2
    executable = (
        Path(app_data)
        / "npm/node_modules/@openai/codex/node_modules/@openai/codex-win32-x64"
        / "vendor/x86_64-pc-windows-msvc/bin/codex.exe"
    )
    if not executable.is_file():
        print("Codex patch executable is unavailable", file=sys.stderr)
        return 2

    patch = "\n".join(lines) + "\n"
    completed = subprocess.run(
        [str(executable), "--codex-run-as-apply-patch", patch],
        check=False,
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
