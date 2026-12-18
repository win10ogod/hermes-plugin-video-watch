import copy
import gc
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import frame_window
import grid_overlay as grid
import video_watch as video
from screen_capture import Capture, CaptureSession

HAS_RENDER = bool(grid.Image or shutil.which("ffmpeg"))


class Window(unittest.TestCase):
    def test_formats(self):
        image = {"type": "image_url", "image_url": {"url": "data:"}}
        for key, tag, body in [
            ("messages", {"role": "tool"}, "content"),
            ("input", {"type": "function_call_output"}, "output"),
        ]:
            user = {"role": "user", "content": [image]}
            item = {**tag, body: [dict(type="text", text="keep"), image, image]}
            payload = {key: [item, user, {**tag, body: [{"type": "input_image"}]}]}
            snapshot = copy.deepcopy(payload)
            result = frame_window.prune(payload, 2)
            self.assertEqual(payload, snapshot)
            self.assertIs(user, result[key][1])
            self.assertEqual(len(result[key][0][body]), 2)
            self.assertIs(payload, frame_window.prune(payload, 0))
            self.assertIs(payload, frame_window.prune(payload, 12))

    def test_envelope(self):
        item = {"role": "tool", "content": {"_multimodal": True, "content": [{"type": "image"}]}}
        result = frame_window.prune({"messages": [item, item]}, 1)
        self.assertEqual(result["messages"][0]["content"]["content"][0]["type"], "text")

    def test_registration_cleanup(self):
        path = Path(__file__).resolve().parents[1] / "__init__.py"
        spec = importlib.util.spec_from_file_location("watch_plugin", path)
        package = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = package
        spec.loader.exec_module(package)
        ctx = MagicMock()
        ctx.get_config.side_effect = lambda k, v: v
        package.register(ctx)
        self.assertEqual(ctx.register_hook.call_count, 3)
        self.assertEqual(ctx.register_tool.call_args.kwargs["toolset"], "video_watch")
        ctx.register_cli_command.assert_called_once()
        s = package.get_session_sampler("A")
        self.assertTrue(package.notify_action_done("A", 1, 0))
        self.assertFalse(package.notify_action_done("A", 2, 0))
        ctx.register_hook.call_args.args[1](session_id="A")
        self.assertTrue(s.closed)
        self.assertIsNot(package.get_session_sampler("A"), s)
        package.close_session("A")


class Driver(unittest.TestCase):
    # Exercise real pipes, EOF and process reaping without capturing a desktop.
    SERVER = """
import json, sys, time
from pathlib import Path

log, mode = sys.argv[1:]
for line in sys.stdin:
    with open(log, "a", encoding="utf-8") as out:
        out.write(line)
    msg = json.loads(line)
    if "id" not in msg:
        continue
    reply = dict(jsonrpc="2.0", id=msg["id"])
    if msg["method"] == "initialize":
        if mode == "unsupported":
            reply["error"] = dict(code=-32601, message="Unknown method")
        else:
            reply["result"] = dict(protocolVersion="2024-11-05", capabilities={})
    elif mode == "asleep" and msg["id"] == 2:
        reply["error"] = dict(code=-32000, message="Daemon is not running")
    else:
        if mode == "stall" and msg["id"] == 3:
            time.sleep(3)
        print(json.dumps(dict(jsonrpc="2.0", method="notifications/message")))
        path = Path(msg["params"]["arguments"]["screenshot_out_file"])
        path.write_bytes(bytes([msg["id"]]) * 3)
        reply["result"] = dict(structuredContent=dict(screen_width=800, scale_factor=2),
                               isError=mode == "error")
    print(json.dumps(reply))
"""

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.log = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "requests.jsonl"
        self.mode = "ok"
        popen = subprocess.Popen

        def launch(cmd, **opts):
            self.assertEqual(cmd, ["cua-driver", "mcp"])
            args = [sys.executable, "-u", "-c", self.SERVER, self.log, self.mode]
            self.proc = popen(args, **opts)
            return self.proc

        use = stack.enter_context
        use(patch.dict(os.environ, VIDEO_WATCH_DISABLE_MCP="0"))
        use(patch("screen_capture.cua_binary", return_value="cua-driver"))
        use(patch("screen_capture.executable", return_value="kiseki"))
        use(patch("screen_capture.decode", lambda path: grid.RGB(path.read_bytes(), 1, 1)))
        self.launch = use(patch("screen_capture.subprocess.Popen", side_effect=launch))
        self.cli = use(
            patch("screen_capture.checked", return_value=b'{"screenshot_png_b64":"AAAA"}')
        )

    def test_persistent_mcp(self):
        session = CaptureSession("cua")
        self.addCleanup(session.close)
        self.launch.assert_not_called()
        first, second = session.grab(), session.grab()
        self.assertNotEqual(first.frame, second.frame)
        self.assertEqual(first.metadata["screen_width"], 800)
        self.assertEqual(second.metadata["scale_factor"], 2)
        self.cli.assert_not_called()
        self.launch.assert_called_once()
        self.assertIsNone(self.proc.poll())
        session.close()
        self.assertEqual(self.proc.returncode, 0)
        self.assertTrue(self.proc.stdin.closed and self.proc.stdout.closed)
        init, ready, *calls = map(json.loads, self.log.read_text(encoding="utf-8").splitlines())
        self.assertEqual(init["method"], "initialize")
        self.assertEqual(init["params"]["protocolVersion"], "2024-11-05")
        self.assertEqual(ready, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertEqual(len(calls), 2)
        self.assertEqual(len({init["id"], calls[0]["id"], calls[1]["id"]}), 3)
        for call in calls:
            self.assertEqual(call["method"], "tools/call")
            self.assertEqual(call["params"]["name"], "get_desktop_state")
            self.assertEqual(set(call["params"]["arguments"]), {"screenshot_out_file"})

    def test_mcp_handshake_fallback(self):
        self.mode = "unsupported"
        session = CaptureSession("cua")
        self.addCleanup(session.close)
        for _ in range(2):
            session.grab()
            self.assertIsNotNone(self.proc.returncode)
            cmd = self.cli.call_args.args[0]
            self.assertEqual(cmd[:3], ["cua-driver", "call", "get_desktop_state"])
            self.assertEqual(set(json.loads(cmd[3])), {"screenshot_out_file"})
        self.launch.assert_called_once()
        self.assertEqual(self.cli.call_count, 2)

    def test_mcp_mac_wake_reuses_connection(self):
        self.mode = "asleep"
        session = CaptureSession("cua")
        self.addCleanup(session.close)
        with patch.object(sys, "platform", "darwin"):
            self.assertEqual(session.grab().metadata["scale_factor"], 2)
            self.assertEqual(session.grab().metadata["scale_factor"], 2)
        self.cli.assert_called_once_with(["open", "-g", "-a", "CuaDriver"], timeout=5)
        self.launch.assert_called_once()

    def test_kiseki_direct_skips_mcp(self):
        session = CaptureSession("kiseki")
        self.addCleanup(session.close)
        session.grab()
        self.launch.assert_not_called()
        self.assertEqual(self.cli.call_args.args[0][1], "screenshot")

    def test_mcp_kiseki_and_implicit_cleanup(self):
        # A successful command with no screenshot also selects the CUA fallback.
        self.cli.return_value = b"{}"
        session = CaptureSession("kiseki")
        session.grab()
        session.grab()
        self.cli.assert_called_once()
        self.assertEqual(self.cli.call_args.args[0][1], "screenshot")
        self.launch.assert_called_once()
        del session
        gc.collect()
        self.assertEqual(self.proc.returncode, 0)

    def test_mcp_tool_error_discards_partial_file(self):
        self.mode = "error"
        self.cli.side_effect = [RuntimeError("permission denied"), self.cli.return_value]
        session = CaptureSession("kiseki")
        self.addCleanup(session.close)
        self.assertEqual(session.grab().frame.data, bytes(3))
        self.assertIsNotNone(self.proc.returncode)
        self.assertEqual(
            self.cli.call_args.args[0][:-1],
            ["kiseki", "background", "cua", "call", "get_desktop_state"],
        )

    def test_mcp_timeout(self):
        self.mode = "stall"
        session = CaptureSession("cua")
        self.addCleanup(session.close)
        session.grab()
        with patch("screen_capture._MCP_TIMEOUT", 0.1):
            self.assertEqual(session.grab().frame.data, bytes(3))
        self.cli.assert_called_once()
        self.assertIsNotNone(self.proc.returncode)

    def test_mcp_disabled(self):
        with patch.dict(os.environ, VIDEO_WATCH_DISABLE_MCP="1"):
            session = CaptureSession("cua")
            self.addCleanup(session.close)
            session.grab()
        self.launch.assert_not_called()
        self.cli.assert_called_once()


class Watch(unittest.TestCase):
    def tearDown(self):
        video.close_session("one")

    def test_schema_guidance(self):
        description = video.SCHEMA["description"]
        hints = ('source="screen"', "adaptive=true", "screenshots", "captions", "transcribe=true")
        for hint in hints:
            self.assertIn(hint, description)
        properties = video.SCHEMA["parameters"]["properties"]
        for key in (
            "source", "url", "path", "frames", "duration_sec", "adaptive", "profile",
            "grid", "stop_on_change", "stop_on_idle", "transcribe",
        ):
            self.assertTrue(properties[key]["description"].strip(), key)
        self.assertIn('source="url"', properties["url"]["description"])
        self.assertIn('source="file"', properties["path"]["description"])

    def run_screen(self, **opts):
        tick = [0.0]
        frames = opts.pop("pictures", [100])

        def grab(session):
            index = len(self.calls)
            color = frames[min(len(frames) - 1, index)]
            picture = grid.RGB(bytes([color]) * (192 * 108 * 3), 192, 108)
            self.calls.append(picture)
            return Capture(
                picture,
                dict(capture_backend="pillow", screen_width=192, screen_height=108, scale_factor=1),
                tick[0] * 1000,
            )

        def wait(session, target, sampler):
            tick[0] = target + 0.0001

        self.calls = []
        args = dict(duration_sec=1, frames=6)
        args.update(opts)
        with (
            patch("video_watch.time.monotonic", side_effect=lambda: tick[0]),
            patch("video_watch._wait", wait),
            patch.object(video.CaptureSession, "grab", grab),
            patch("video_watch.render", return_value=b"jpeg") as self.render,
        ):
            return video.watch_video(args, session_id="one")["meta"]

    def test_static_adaptive(self):
        meta = self.run_screen()
        self.assertEqual(meta["submitted_frames"], 1)
        self.assertEqual(meta["source_frames_checked"], 6)
        self.assertEqual(self.render.call_count, 1)
        self.assertEqual(meta["gate_ms_stats"]["count"], 6)

    def test_grid_crop(self):
        meta = self.run_screen(grid=True, crop=dict(x=12, y=3, width=110, height=100))
        self.assertEqual(meta["submitted_frames"], 2)
        self.assertIn("GRID", meta["frame_reasons"][-1])
        frame, _, stamp, grid_on, origin = self.render.call_args.args
        self.assertEqual((frame.width, frame.height), (110, 100))
        self.assertTrue(grid_on)
        self.assertIsNone(stamp)
        self.assertEqual(origin, (12, 3))

    def test_raw_and_stops(self):
        meta = self.run_screen(adaptive=False, grid=True)
        self.assertEqual(meta["submitted_frames"], 6)
        meta = self.run_screen(stop_on_idle=True, grid=True)
        self.assertEqual(meta["source_frames_checked"], 3)
        video.close_session("one")
        meta = self.run_screen(stop_on_change=True, pictures=[100, 0, 0, 0], grid=True)
        self.assertLess(meta["source_frames_checked"], 6)
        self.assertIn("GRID", meta["frame_reasons"][-1])

    def test_feedback_and_cap(self):
        video.notify_action_done("one", "cmd", 0)
        meta = self.run_screen(frames=2, grid=True)
        self.assertEqual(meta["submitted_frames"], 2)
        self.assertIn("ACTION_FEEDBACK", meta["frame_reasons"][1])
        self.assertEqual(meta["action_ids"][1], ["cmd"])

    def test_bounds(self):
        for args in [
            dict(duration_sec=61),
            dict(frames=13),
            dict(max_dim=500),
            dict(url="file:///tmp"),
            dict(duration_sec=-1),
        ]:
            with self.assertRaises(ValueError):
                video.watch_video(args)

    @unittest.skipUnless(HAS_RENDER, "image backend required")
    def test_render(self):
        rgb = grid.RGB(bytes([100]) * 192 * 108 * 3, 192, 108)
        data = grid.render(rgb, 512, 0.1, True)
        self.assertTrue(data.startswith(b"\xff\xd8"))
        self.assertEqual(grid.extract_luma(rgb), bytes([100]) * 192 * 108)
        self.assertEqual(grid.decode(data).height, 108)

    @unittest.skipUnless(grid.Image, "Pillow required")
    def test_cached_grid(self):
        grid._grid_overlay.cache_clear()
        self.addCleanup(grid._grid_overlay.cache_clear)
        frame = grid.RGB(bytes([100]) * 800 * 450 * 3, 800, 450)
        images = []
        for stamp in (None, 0, 1.2, None):
            jpeg = grid.render(frame, 400, stamp, True, (40, 20))
            with grid.Image.open(BytesIO(jpeg)) as image:
                image.load()
                self.assertEqual(image.format, "JPEG")
                self.assertEqual(image.size, (400, 225))
            images.append(jpeg)
        self.assertEqual(images[0], images[-1])
        self.assertNotEqual(images[0], images[1])
        self.assertNotEqual(images[1], images[2])
        info = grid._grid_overlay.cache_info()
        self.assertEqual((info.hits, info.misses, info.maxsize), (3, 1, 8))
        self.assertNotEqual(images[0], grid.render(frame, 400, None, True, (0, 0)))

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_no_pillow(self):
        with patch("grid_overlay.Image", None):
            rgb = grid.RGB(bytes([100]) * 192 * 108 * 3, 192, 108)
            output = grid.render(rgb, 512, 0, True)
            self.assertEqual(len(grid.extract_luma(output)), 192 * 108)


class Media(unittest.TestCase):
    def test_safety(self):
        blocked = MagicMock(side_effect=ValueError("read blocked"))
        with patch.dict(
            sys.modules, {"agent.file_safety": SimpleNamespace(raise_if_read_blocked=blocked)}
        ):
            with self.assertRaisesRegex(ValueError, "blocked"):
                video.watch_video({"path": "test.mp4"})
            blocked.assert_called_once()

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_real_file_and_stt(self):
        with tempfile.TemporaryDirectory() as d:
            movie = Path(d) / "short.mkv"
            sub = Path(d) / "captions.srt"
            sub.write_text("1\n00:00:00,000 --> 00:00:00,800\nEmbedded caption\n")
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=160x90:rate=10",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine",
                    "-i",
                    str(sub),
                    "-metadata:s:s:0",
                    "language=eng",
                    "-c:s",
                    "srt",
                    "-t",
                    "1",
                    "-c:v",
                    "ffv1",
                    "-c:a",
                    "pcm_s16le",
                    str(movie),
                ],
                check=True,
            )
            paths = []

            def stt(path):
                paths.append(path)
                self.assertEqual(Path(path).read_bytes()[:4], b"RIFF")
                return dict(success=True, transcript="hello")

            with patch.dict(
                sys.modules,
                {"speech.transcription.transcriber": SimpleNamespace(transcribe_audio=stt)},
            ):
                result = video.watch_video(
                    dict(path=str(movie), frames=2, start_sec=0.1, transcribe=True)
                )
            self.assertEqual(result["meta"]["transcript"], "hello")
            if shutil.which("ffprobe"):
                self.assertEqual(result["meta"]["captions"]["en"], "Embedded caption")
            self.assertEqual(len(result["content"]), 3)
            self.assertFalse(Path(paths[0]).exists())

    def test_url_captions_and_stt_failure(self):
        def call(cmd, cwd=None, *args, **kwargs):
            if "--dump-single-json" in cmd:
                return json.dumps(
                    dict(title="News", chapters=[{}], subtitles={"zh-Hant": [], "en": []})
                ).encode()
            if "--write-subs" in cmd:
                for lang in ("en", "zh-Hant"):
                    (cwd / f"caption.{lang}.vtt").write_text(
                        "WEBVTT\n\n00:00:10.000 --> 00:00:11.500\nText"
                    )
            if "--download-sections" in cmd:
                self.assertIn("*10.0-12.0", cmd)
                (cwd / "preview.mp4").touch()
            return b"data"

        with (
            patch("media.executable", return_value="yt-dlp"),
            patch("media.checked", side_effect=call),
            patch("media.probe", return_value={}),
            patch("media.decode"),
            patch("media.ffmpeg", return_value="ffmpeg"),
            patch("media.render", return_value=b"jpeg"),
            patch("media.transcribe", side_effect=RuntimeError("offline")),
        ):
            result = video.watch_video(
                dict(
                    url="https://example.org/video",
                    frames=2,
                    duration_sec=2,
                    start_sec=10,
                    transcribe=True,
                )
            )["meta"]
        self.assertEqual(result["captions"], {"en": "Text", "zh-Hant": "Text"})
        self.assertIn("offline", result["warnings"][0])
        self.assertEqual(result["frame_timestamps"], [10, 11])
