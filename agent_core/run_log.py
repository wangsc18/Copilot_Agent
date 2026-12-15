from __future__ import annotations

import os
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path


class _ConsoleTee:
    def __init__(self, owner, name, original):
        self.owner = owner
        self.name = name
        self.original = original

    def write(self, text):
        self.owner.write(self.name, text)
        if self.original is not None:
            self.original.write(text)
        return len(text)

    def flush(self):
        if self.original is not None:
            self.original.flush()
        self.owner.flush()

    def isatty(self):
        return bool(self.original is not None and self.original.isatty())

    @property
    def encoding(self):
        return getattr(self.original, "encoding", None) or "utf-8"


class AgentRunLog:
    """Tee Python stdout/stderr from all threads to one UTF-8 file per launch."""

    def __init__(self, directory: Path):
        self.path = directory / ("agent-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".log")
        self._lock = threading.RLock()
        self._pending = {}
        self._stream = None
        self._secrets = sorted({value for name, value in os.environ.items()
                                if len(value) >= 6 and name.upper().endswith(("KEY", "TOKEN", "SECRET", "PASSWORD"))},
                               key=len, reverse=True)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("x", encoding="utf-8", buffering=1)
        self._stdout, self._stderr = sys.stdout, sys.stderr
        sys.stdout = _ConsoleTee(self, "stdout", self._stdout)
        sys.stderr = _ConsoleTee(self, "stderr", self._stderr)
        print(f"[run_log] {self.path.resolve()}", flush=True)
        return self

    def _line(self, channel, thread_name, text):
        for secret in self._secrets:
            text = text.replace(secret, "[REDACTED]")
        stamp = datetime.now().isoformat(timespec="milliseconds")
        self._stream.write(f"{stamp} [{thread_name}] [{channel}] {text}\n")

    def write(self, channel, text):
        if not text:
            return
        with self._lock:
            if self._stream is None:
                return
            thread = threading.current_thread()
            key = (channel, thread.ident)
            previous = self._pending.pop(key, (thread.name, ""))[1]
            parts = (previous + text).split("\n")
            for line in parts[:-1]:
                self._line(channel, thread.name, line.rstrip("\r"))
            if parts[-1]:
                self._pending[key] = (thread.name, parts[-1])

    def flush(self):
        with self._lock:
            if self._stream is not None:
                self._stream.flush()

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            traceback.print_exception(exc_type, exc, tb)
        with self._lock:
            for (channel, _), (thread_name, text) in self._pending.items():
                self._line(channel, thread_name, text)
            self._pending.clear()
            self._line("stdout", threading.current_thread().name, "[run_end]")
            sys.stdout, sys.stderr = self._stdout, self._stderr
            self._stream.close()
            self._stream = None
