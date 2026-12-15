"""Windows portable launcher for the browser-based annotation application."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from pathlib import Path
from typing import Any, BinaryIO
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

PRODUCT_NAME = 'Co-Pilot Video Annotator'
APPLICATION_ID = 'copilot-video-annotator'
DEFAULT_MAX_UPLOAD_GB = 20.0
DEFAULT_PORT = 8765
PORT_SCAN_COUNT = 20
HEALTH_TIMEOUT_SECONDS = 8.0
INSTANCE_WAIT_SECONDS = 8.0
LOG_ROTATE_BYTES = 5 * 1024 * 1024
SELF_TEST_ARGUMENT = '--self-test-result'


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        return None


_HTTP_OPENER = build_opener(_NoRedirectHandler)


def install_root() -> Path:
    if getattr(sys, 'frozen', False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def resource_root() -> Path:
    frozen_root = getattr(sys, '_MEIPASS', None)
    return Path(frozen_root).resolve() if frozen_root else install_root()


def _message_box(message: str, *, error: bool = False) -> None:
    if os.name == 'nt':
        icon = 0x10 if error else 0x40
        ctypes.windll.user32.MessageBoxW(None, message, PRODUCT_NAME, icon | 0x10000)
        return
    print(message, file=sys.stderr if error else sys.stdout)


def _configure_output(root: Path) -> tuple[Path, Any]:
    log_directory = root / '_runtime' / 'logs'
    log_directory.mkdir(parents=True, exist_ok=True)
    log_path = log_directory / 'annotator.log'
    previous_path = log_directory / 'annotator.previous.log'
    if log_path.is_file() and log_path.stat().st_size >= LOG_ROTATE_BYTES:
        previous_path.unlink(missing_ok=True)
        os.replace(log_path, previous_path)
    stream = log_path.open('a', encoding='utf-8', buffering=1)
    sys.stdout = stream
    sys.stderr = stream
    return log_path, stream


class InstanceLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.stream: BinaryIO | None = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.open('a+b')
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(bytes((0,)))
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            stream.close()
            return False
        self.stream = stream
        return True

    def close(self) -> None:
        stream = self.stream
        self.stream = None
        if stream is None:
            return
        try:
            stream.seek(0)
            if os.name == 'nt':
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        finally:
            stream.close()


def _request_json(url: str, timeout: float = 0.5) -> dict[str, Any] | None:
    expected_origin = _local_http_origin(url)
    if expected_origin is None:
        return None
    try:
        request = Request(url, headers={'User-Agent': APPLICATION_ID})
        with _HTTP_OPENER.open(request, timeout=timeout) as response:
            if response.status != 200:
                return None
            if _local_http_origin(response.geturl()) != expected_origin:
                return None
            payload = json.loads(response.read(64 * 1024).decode('utf-8'))
    except (OSError, URLError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _local_http_origin(url: str) -> tuple[str, str, int] | None:
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except (TypeError, ValueError):
        return None
    if (
        parsed.scheme != 'http'
        or parsed.hostname != '127.0.0.1'
        or parsed.username is not None
        or parsed.password is not None
        or port is None
        or not 1 <= port <= 65535
    ):
        return None
    return parsed.scheme, parsed.hostname, port


def _validated_local_base_url(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = urlsplit(value)
        origin = _local_http_origin(value)
    except ValueError:
        return None
    if (
        origin is None
        or parsed.path not in {'', '/'}
        or parsed.query
        or parsed.fragment
    ):
        return None
    return f'http://127.0.0.1:{origin[2]}'


def _is_annotator_healthy(url: str) -> bool:
    health = _request_json(f'{url}/api/health')
    return bool(
        health
        and health.get('status') == 'ok'
        and health.get('application') == APPLICATION_ID
    )


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
        newline='\n',
    )
    os.replace(temporary, path)


def _read_existing_url(runtime_directory: Path) -> str | None:
    info_path = runtime_directory / 'instance.json'
    deadline = time.monotonic() + INSTANCE_WAIT_SECONDS
    while time.monotonic() < deadline:
        try:
            value = json.loads(info_path.read_text(encoding='utf-8'))
            raw_url = value.get('url') if isinstance(value, dict) else None
        except (OSError, json.JSONDecodeError):
            raw_url = None
        url = _validated_local_base_url(raw_url)
        if url is not None and _is_annotator_healthy(url):
            return url
        time.sleep(0.15)
    return None


def _address_in_use(error: OSError) -> bool:
    return error.errno in {errno.EADDRINUSE, 48, 98, 10048} or getattr(
        error, 'winerror', None
    ) == 10048


def _create_portable_server(data_directory: Path):
    ffmpeg_command, ffprobe_command = _bundled_toolchain()
    _verify_tool_version(ffmpeg_command, 'ffmpeg')
    _verify_tool_version(ffprobe_command, 'ffprobe')
    from app import server as server_module

    if server_module.APPLICATION_ID != APPLICATION_ID:
        raise RuntimeError('便携启动器与服务版本不兼容')
    last_error: OSError | None = None
    for port in range(DEFAULT_PORT, DEFAULT_PORT + PORT_SCAN_COUNT):
        try:
            server = server_module.create_server(
                '127.0.0.1',
                port,
                data_directory,
                DEFAULT_MAX_UPLOAD_GB,
                static_dir=resource_root() / 'app' / 'static',
                ffmpeg_command=ffmpeg_command,
                ffprobe_command=ffprobe_command,
                tool_source='bundled',
            )
            return server, f'http://127.0.0.1:{server.server_address[1]}'
        except OSError as exc:
            if not _address_in_use(exc):
                raise
            last_error = exc
    raise RuntimeError('没有可用的本地端口') from last_error


def _bundled_toolchain() -> tuple[tuple[str, ...], tuple[str, ...]]:
    vendor_root = resource_root() / 'vendor' / 'ffmpeg'
    binary_root = vendor_root / 'windows-x64'
    ffmpeg = binary_root / 'ffmpeg.exe'
    ffprobe = binary_root / 'ffprobe.exe'
    licenses = list(vendor_root.glob('LICENSE*'))
    if not ffmpeg.is_file() or not ffprobe.is_file() or not any(
        path.is_file() for path in licenses
    ):
        raise RuntimeError('便携包缺少 FFmpeg、FFprobe 或对应许可证')
    return (str(ffmpeg),), (str(ffprobe),)


def _tool_creation_flags() -> int:
    return subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0


def _verify_tool_version(command: tuple[str, ...], label: str) -> None:
    result = subprocess.run(
        [*command, '-version'],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=15,
        check=False,
        shell=False,
        creationflags=_tool_creation_flags(),
    )
    if result.returncode != 0 or not result.stdout.startswith(label.encode('ascii')):
        raise RuntimeError(f'便携包中的 {label} 无法执行')


def _exercise_toolchain(
    ffmpeg_command: tuple[str, ...],
    ffprobe_command: tuple[str, ...],
    working_directory: Path,
) -> None:
    output = working_directory / 'portable-smoke.mp4'
    encoded = subprocess.run(
        [
            *ffmpeg_command,
            '-nostdin',
            '-hide_banner',
            '-loglevel',
            'error',
            '-y',
            '-f',
            'lavfi',
            '-i',
            'color=c=black:s=32x32:r=5:d=0.4',
            '-an',
            '-c:v',
            'libx264',
            '-pix_fmt',
            'yuv420p',
            str(output),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=30,
        check=False,
        shell=False,
        creationflags=_tool_creation_flags(),
    )
    if encoded.returncode != 0 or not output.is_file():
        raise RuntimeError('便携包中的 FFmpeg 无法完成 H.264 转码')
    probed = subprocess.run(
        [
            *ffprobe_command,
            '-v',
            'error',
            '-select_streams',
            'v:0',
            '-show_entries',
            'stream=codec_name,width,height',
            '-of',
            'json',
            str(output),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=15,
        check=False,
        shell=False,
        creationflags=_tool_creation_flags(),
    )
    try:
        stream = json.loads(probed.stdout.decode('utf-8'))['streams'][0]
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError('便携包中的 FFprobe 返回了无效结果') from exc
    if probed.returncode != 0 or stream.get('codec_name') != 'h264':
        raise RuntimeError('便携包中的 FFprobe 无法验证 H.264 输出')


def _wait_for_health(url: str) -> None:
    deadline = time.monotonic() + HEALTH_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if _is_annotator_healthy(url):
            return
        time.sleep(0.1)
    raise RuntimeError('本地标注服务启动超时')


def _edge_candidates() -> list[Path]:
    candidates: list[Path] = []
    discovered = shutil.which('msedge.exe') or shutil.which('msedge')
    if discovered:
        candidates.append(Path(discovered))
    for variable in ('PROGRAMFILES(X86)', 'PROGRAMFILES', 'LOCALAPPDATA'):
        base = os.environ.get(variable)
        if base:
            candidates.append(Path(base) / 'Microsoft/Edge/Application/msedge.exe')
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = os.path.normcase(str(candidate))
        if key not in seen and candidate.is_file():
            seen.add(key)
            unique.append(candidate)
    return unique


def _launch_edge(url: str, runtime_directory: Path) -> subprocess.Popen[bytes] | None:
    candidates = _edge_candidates()
    if not candidates:
        return None
    profile = runtime_directory / 'edge-profile'
    profile.mkdir(parents=True, exist_ok=True)
    for candidate in candidates:
        try:
            return subprocess.Popen(
                [
                    str(candidate),
                    f'--app={url}',
                    f'--user-data-dir={profile}',
                    '--no-first-run',
                    '--no-default-browser-check',
                    '--disable-background-mode',
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=False,
            )
        except OSError:
            continue
    return None


def _open_existing(url: str, runtime_directory: Path) -> None:
    if _launch_edge(url, runtime_directory) is None and not webbrowser.open_new_tab(url):
        raise RuntimeError(f'无法自动打开标注页面，请在浏览器访问：{url}')


def _safe_stop_server(server, thread: threading.Thread | None, started: bool) -> None:
    if server is None:
        return
    if started:
        try:
            server.shutdown()
        except Exception:
            traceback.print_exc()
    try:
        server.server_close()
    except Exception:
        traceback.print_exc()
    if thread is not None and started:
        thread.join(timeout=5)
        if thread.is_alive():
            print('Warning: annotation server thread did not stop in time')


def _run_self_test(result_path: Path) -> int:
    result: dict[str, Any] = {
        'application': APPLICATION_ID,
        'ok': False,
    }
    server = None
    thread = None
    thread_started = False
    tk_root = None
    previous_stdout = sys.stdout
    previous_stderr = sys.stderr
    output = result_path.with_suffix('.log').open(
        'w',
        encoding='utf-8',
        buffering=1,
    )
    sys.stdout = output
    sys.stderr = output
    try:
        import tkinter
        from tkinter import filedialog

        result['tk_version'] = tkinter.TkVersion
        result['folder_picker'] = bool(filedialog.askdirectory)
        tk_root = tkinter.Tk()
        tk_root.withdraw()
        tk_root.update_idletasks()
        ffmpeg_command, ffprobe_command = _bundled_toolchain()
        _verify_tool_version(ffmpeg_command, 'ffmpeg')
        _verify_tool_version(ffprobe_command, 'ffprobe')
        with tempfile.TemporaryDirectory(prefix='copilot-annotator-smoke-') as temporary:
            _exercise_toolchain(ffmpeg_command, ffprobe_command, Path(temporary))
            from app.server import create_server

            server = create_server(
                '127.0.0.1',
                0,
                Path(temporary) / 'data',
                0.01,
                static_dir=resource_root() / 'app' / 'static',
                ffmpeg_command=ffmpeg_command,
                ffprobe_command=ffprobe_command,
                tool_source='bundled',
            )
            url = f'http://127.0.0.1:{server.server_address[1]}'
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            thread_started = True
            _wait_for_health(url)
            with urlopen(f'{url}/', timeout=2) as response:
                page = response.read(2 * 1024 * 1024)
            capabilities = _request_json(f'{url}/api/import-capabilities', timeout=2)
            if b'id="videoPlayer"' not in page:
                raise RuntimeError('静态标注页面未被正确打包')
            if not capabilities or not capabilities.get('available'):
                raise RuntimeError('FFmpeg/FFprobe 未被正确打包')
            if capabilities.get('tool_source') != 'bundled':
                raise RuntimeError('FFmpeg/FFprobe 来源标记错误')
            result.update(
                {
                    'ok': True,
                    'static_page': True,
                    'ffmpeg_available': True,
                }
            )
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        _safe_stop_server(server, thread, thread_started)
        if tk_root is not None:
            try:
                tk_root.destroy()
            except Exception:
                traceback.print_exc()
        try:
            _write_json_atomic(result_path, result)
        finally:
            sys.stdout = previous_stdout
            sys.stderr = previous_stderr
        output.close()
    return 0 if result['ok'] else 1


def _run_portable() -> int:
    root = install_root()
    runtime_directory = root / '_runtime'
    data_directory = root / 'data'
    previous_stdout = sys.stdout
    previous_stderr = sys.stderr
    _log_path, log_stream = _configure_output(root)
    print(f'\n[{time.strftime("%Y-%m-%d %H:%M:%S")}] Starting {PRODUCT_NAME}')
    lock = InstanceLock(runtime_directory / 'instance.lock')
    if not lock.acquire():
        try:
            existing_url = _read_existing_url(runtime_directory)
            if existing_url:
                _open_existing(existing_url, runtime_directory)
                return 0
            raise RuntimeError('程序正在启动或已有实例无响应，请稍后重试')
        finally:
            sys.stdout = previous_stdout
            sys.stderr = previous_stderr
            log_stream.close()

    server = None
    server_thread = None
    server_started = False
    instance_path = runtime_directory / 'instance.json'
    try:
        server, url = _create_portable_server(data_directory)
        server_thread = threading.Thread(
            target=server.serve_forever,
            name='portable-annotation-server',
            daemon=True,
        )
        server_thread.start()
        server_started = True
        _wait_for_health(url)
        _write_json_atomic(instance_path, {'pid': os.getpid(), 'url': url})
        print(f'Open: {url}')
        print(f'Data: {data_directory.resolve()}')
        edge = _launch_edge(url, runtime_directory)
        if edge is not None:
            while edge.poll() is None:
                if server_thread is not None and not server_thread.is_alive():
                    raise RuntimeError('本地标注服务意外停止')
                time.sleep(0.25)
        else:
            if not webbrowser.open_new_tab(url):
                raise RuntimeError(f'无法自动打开标注页面，请在浏览器访问：{url}')
            _message_box(
                '标注页面已在默认浏览器中打开。\n\n'
                '请保持此提示框开启；完成标注后点击“确定”停止程序。'
            )
        return 0
    except Exception:
        traceback.print_exc()
        raise
    finally:
        try:
            instance_path.unlink(missing_ok=True)
        except OSError:
            traceback.print_exc()
        _safe_stop_server(server, server_thread, server_started)
        try:
            lock.close()
        except OSError:
            traceback.print_exc()
        print('Stopped')
        sys.stdout = previous_stdout
        sys.stderr = previous_stderr
        log_stream.close()


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) == 2 and arguments[0] == SELF_TEST_ARGUMENT:
        return _run_self_test(Path(arguments[1]).expanduser().resolve())
    if arguments:
        _message_box('程序收到了不支持的启动参数。', error=True)
        return 2
    try:
        return _run_portable()
    except Exception as exc:
        root = install_root()
        log_path = root / '_runtime' / 'logs' / 'annotator.log'
        _message_box(
            f'标注程序无法启动：{exc}\n\n'
            f'请确认压缩包已完整解压到可写目录。\n日志：{log_path}',
            error=True,
        )
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
