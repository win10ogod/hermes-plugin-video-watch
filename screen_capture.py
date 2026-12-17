"""Session-local backend probing and live snapshots."""

import base64
import importlib.util
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from .grid_overlay import RGB, decode
    from .local_io import checked, executable
else:
    from grid_overlay import RGB, decode
    from local_io import checked, executable

BACKENDS = ("kiseki", "cua", "mss", "pillow", "native")
CUA = "/Applications/CuaDriver.app/Contents/MacOS/cua-driver"
_MCP_TIMEOUT = 10
COPY_SCREEN = """$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$b=[System.Windows.Forms.Screen]::PrimaryScreen.Bounds
$i=New-Object System.Drawing.Bitmap($b.Width,$b.Height)
$g=[System.Drawing.Graphics]::FromImage($i)
try {
  $g.CopyFromScreen($b.Location,[System.Drawing.Point]::Empty,$b.Size)
  $i.Save((Join-Path (Get-Location) 'desktop.png'),[System.Drawing.Imaging.ImageFormat]::Png)
} finally { $g.Dispose(); $i.Dispose() }
"""


def cua_binary():
    if sys.platform == "darwin" and os.path.isfile(CUA):
        return CUA
    return executable("cua-driver")


def native_commands(path):
    if sys.platform == "darwin":
        yield ["/usr/sbin/screencapture", "-x", "-m", path]
    elif sys.platform == "win32":
        binary = executable("powershell.exe") or executable("pwsh")
        if binary:
            yield [binary, "-NoProfile", "-NonInteractive", "-Command", COPY_SCREEN]
    elif sys.platform.startswith("linux"):
        display = os.environ.get("DISPLAY")
        for name, args in (
            ("grim", [path]),
            ("scrot", [path]),
            ("import", ["-window", "root", path]),
            ("ffmpeg", ["-v", "error", "-f", "x11grab", "-i", display, "-frames:v", "1", path]),
        ):
            binary = executable(name)
            if binary and (name != "ffmpeg" or display):
                yield [binary, *args]


def detected():
    return dict(
        kiseki=bool(executable("kiseki")),
        cua=bool(cua_binary()),
        mss=importlib.util.find_spec("mss") is not None,
        pillow=importlib.util.find_spec("PIL") is not None,
        native=any(native_commands("desktop.png")),
    )


@dataclass
class Capture:
    frame: RGB
    metadata: dict
    capture_ms: float


def _read_state(raw, path):
    try:
        state = raw if isinstance(raw, dict) else json.loads(raw or b"{}")
    except ValueError:
        state = {}
    for name in ("result", "structuredContent", "structured_content"):
        if isinstance(state, dict) and isinstance(state.get(name), dict):
            state = state[name]
    if not isinstance(state, dict):
        state = {}
    if not path.is_file():
        data = state.get("screenshot_png_b64") or state.get("screenshot_base64")
        if not data:
            raise RuntimeError("Desktop state did not return a screenshot")
        path.write_bytes(base64.b64decode(data.split(",")[-1], validate=True))
    return state


class _CuaMCP:
    """One stdio connection with a single outstanding request per capture session."""

    def __init__(self, binary):
        self.replies = queue.Queue()
        self.request_id = 0
        proc = subprocess.Popen(
            [binary, "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.stdin = proc.stdin
        # Neither the reader nor the finalizer may keep the client alive.
        reader = threading.Thread(target=self._read, args=(proc.stdout, self.replies), daemon=True)
        self.close = weakref.finalize(self, self._stop, proc, reader)
        try:
            reader.start()
            self.request(
                "initialize",
                dict(
                    protocolVersion="2024-11-05",
                    capabilities={},
                    clientInfo=dict(name="hermes-plugin-video-watch", version="1.0.0"),
                ),
            )
            self._send(method="notifications/initialized")
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _read(stdout, replies):
        try:
            with stdout:
                for line in stdout:
                    message = json.loads(line)
                    if not isinstance(message, dict):
                        break
                    if "id" in message and "method" not in message:
                        replies.put(message)
        except (OSError, ValueError):
            pass
        finally:
            replies.put(None)

    @staticmethod
    def _stop(proc, reader):
        # Give the server a chance to shut down on EOF before forcing it to exit.
        with suppress(OSError):
            proc.stdin.close()
        try:
            proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if reader.ident is not None:
            reader.join(timeout=1)
        else:
            proc.stdout.close()

    def _send(self, **message):
        self.stdin.write((json.dumps(dict(jsonrpc="2.0", **message)) + "\n").encode("utf-8"))
        self.stdin.flush()

    def request(self, method, params):
        self.request_id += 1
        deadline = time.monotonic() + _MCP_TIMEOUT
        self._send(id=self.request_id, method=method, params=params)
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                reply = self.replies.get(timeout=remaining)
            except queue.Empty:
                break
            if reply is None:
                raise RuntimeError("CuaDriver MCP stream ended")
            if reply["id"] != self.request_id:
                continue
            result = reply.get("result")
            if "error" in reply or not isinstance(result, dict) or result.get("isError"):
                detail = str(reply.get("error", result)).lower()
                if "connection refused" in detail or ("daemon" in detail and "not running" in detail):
                    raise ConnectionRefusedError("CuaDriver daemon unavailable")
                raise RuntimeError(f"CuaDriver MCP {method} failed")
            return result
        raise TimeoutError("CuaDriver MCP request timed out")


class CaptureSession:
    def __init__(self, backend="auto"):
        if backend not in ("auto", *BACKENDS):
            raise ValueError("Invalid capture backend")
        self.backend = backend
        self.active = None
        self.failed = {}
        self.skip_direct = False
        self.woke = False
        self.native_index = None
        self.closed = False
        self._mcp = None
        self._mcp_disabled = os.environ.get("VIDEO_WATCH_DISABLE_MCP") == "1"

    def _stop_mcp(self):
        if self._mcp is not None:
            self._mcp.close()
            self._mcp = None
        self._mcp_disabled = True

    def close(self):
        self.closed = True
        self._stop_mcp()
        self.active = None
        self.failed.clear()

    def _wake_driver(self):
        if self.woke or sys.platform != "darwin":
            return False
        self.woke = True
        checked(["open", "-g", "-a", "CuaDriver"], timeout=5)
        return True

    def _mcp_state(self, driver, arguments, path):
        if self._mcp is None:
            self._mcp = _CuaMCP(driver)
        params = dict(name="get_desktop_state", arguments=arguments)
        try:
            result = self._mcp.request("tools/call", params)
        except ConnectionRefusedError:
            # The macOS proxy can remain connected while its daemon is down.
            if not self._wake_driver():
                raise
            path.unlink(missing_ok=True)
            result = self._mcp.request("tools/call", params)
        return _read_state(result, path)

    def _driver(self, backend, path):
        if backend == "kiseki":
            binary = executable("kiseki")
            if not binary:
                raise RuntimeError("kiseki not found")
            if not self.skip_direct:
                try:
                    raw = checked([binary, "screenshot", "desktop", "-o", path], timeout=10)
                    return _read_state(raw, path)
                except (RuntimeError, OSError) as exc:
                    message = str(exc).lower()
                    if not any(
                        token in message
                        for token in (
                            "permission",
                            "support",
                            "denied",
                            "unknown",
                            "not authorized",
                            "unavailable",
                            "not permitted",
                            "did not return",
                        )
                    ):
                        raise
                    self.skip_direct = True
                    path.unlink(missing_ok=True)
            args = [binary, "background", "cua", "call"]
            driver = cua_binary() if not self._mcp_disabled else None
        else:
            driver = cua_binary()
            if not driver:
                raise RuntimeError("cua-driver not found")
            args = [driver, "call"]
        arguments = {"screenshot_out_file": str(path)}
        if driver and not self._mcp_disabled:
            try:
                return self._mcp_state(driver, arguments, path)
            except (RuntimeError, OSError, ValueError, subprocess.SubprocessError):
                self._stop_mcp()
                path.unlink(missing_ok=True)
        cmd = [*args, "get_desktop_state", json.dumps(arguments)]
        try:
            raw = checked(cmd, timeout=10)
        except (RuntimeError, OSError):
            if not driver or not self._wake_driver():
                raise
            raw = checked(cmd, timeout=10)
        return _read_state(raw, path)

    def _native(self, path):
        errors = []
        commands = list(native_commands(path))
        choices = sorted(enumerate(commands), key=lambda pair: pair[0] != self.native_index)
        for i, cmd in choices:
            try:
                path.unlink(missing_ok=True)
                checked(cmd, cwd=path.parent, timeout=10)
                if path.is_file():
                    self.native_index = i
                    return
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                errors.append(str(exc))
        raise RuntimeError("; ".join(errors) or "No working native capture utility")

    def _grab(self, backend):
        info = {}
        if backend == "mss":
            import mss

            with mss.mss() as capture:
                shot = capture.grab(capture.monitors[1])
                t = time.monotonic() * 1000
                frame = RGB(shot.rgb, shot.width, shot.height)
        elif backend == "pillow":
            from PIL import ImageGrab

            image = ImageGrab.grab()
            t = time.monotonic() * 1000
            frame = decode(image)
        else:
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "desktop.png"
                if backend == "native":
                    self._native(path)
                else:
                    info = self._driver(backend, path)
                t = time.monotonic() * 1000
                frame = decode(path)
        meta = dict(
            screen_width=info.get("screen_width") or frame.width,
            screen_height=info.get("screen_height") or frame.height,
            scale_factor=info.get("scale_factor") or 1.0,
            capture_backend=backend,
        )
        return Capture(frame, meta, t)

    def grab(self):
        if self.closed:
            raise RuntimeError("Capture session closed")
        choices = BACKENDS if self.backend == "auto" else (self.backend,)
        for name in sorted(choices, key=lambda n: n != self.active):
            if name in self.failed:
                continue
            try:
                result = self._grab(name)
            except Exception as exc:
                self.failed[name] = str(exc)
            else:
                self.active = name
                return result
        message = "; ".join(f"{k}: {v}" for k, v in self.failed.items())
        self.failed.clear()
        raise RuntimeError(f"Screen capture failed. {message}")
