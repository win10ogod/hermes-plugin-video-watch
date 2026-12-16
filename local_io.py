"""Process boundaries and Hermes multimodal results."""

import base64
import json
import os
import shutil
import signal
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path


def executable(name):
    found = shutil.which(name)
    if found or os.name != "posix":
        return found
    for directory in ("~/.local/bin", "/opt/homebrew/bin", "/usr/local/bin"):
        candidate = os.path.join(os.path.expanduser(directory), name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def run_process_group(cmd, cwd=None, timeout=30):
    windows = os.name == "nt"
    flags = (
        {
            "creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 512)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        }
        if windows
        else {"start_new_session": True}
    )
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **flags,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        try:
            if windows:
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    timeout=5,
                    capture_output=True,
                    check=True,
                    **flags,
                )
            else:
                os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, subprocess.SubprocessError):
            proc.kill()
        proc.wait()
        proc.stdout.close()
        proc.stderr.close()
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def checked(cmd, cwd=None, timeout=30):
    result = run_process_group([str(v) for v in cmd], cwd, timeout)
    if result.returncode:
        raise RuntimeError(
            f"{Path(cmd[0]).name}: {result.stderr.decode('utf-8', 'replace')[-800:]}"
        )
    return result.stdout


@lru_cache(maxsize=1)
def _scratch():
    return tempfile.TemporaryDirectory(prefix="video-watch-")


def data_dir():
    try:
        from plugins.plugin_storage import plugin_data_dir
    except ImportError:
        return Path(_scratch().name)
    return Path(plugin_data_dir("video-watch"))


def multi_image_result(images, **meta):
    summary = json.dumps(meta, ensure_ascii=False, allow_nan=False)
    parts = [dict(type="text", text=summary)]
    for jpeg in images:
        uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        parts.append(dict(type="image_url", image_url=dict(url=uri)))
    return dict(_multimodal=True, content=parts, meta=meta, text_summary=summary)


def tool_handler(run):
    def invoke(args, **context):
        try:
            response = run(args, **context)
            if response.get("_multimodal"):
                return response
        except Exception as exc:
            response = {"success": False, "error": str(exc)}
        return json.dumps(response, ensure_ascii=False)

    return invoke
