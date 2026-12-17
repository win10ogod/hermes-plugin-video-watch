import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import kernels
import local_io
import screen_capture as capture
from grid_overlay import RGB


class Process(unittest.TestCase):
    def test_executable(self):
        for system in ("posix", "nt"):
            with (
                patch.object(os, "name", system),
                patch("shutil.which", return_value="program.exe"),
            ):
                self.assertEqual(local_io.executable("program"), "program.exe")
            with (
                patch.object(os, "name", system),
                patch("shutil.which", return_value=None),
                patch("os.path.isfile", return_value=True),
                patch("os.access", return_value=True),
            ):
                found = local_io.executable("sample")
                self.assertEqual(bool(found), system == "posix")

    def test_timeout(self):
        for system in ("nt", "posix"):
            with (
                patch.object(os, "name", system),
                patch.object(subprocess, "Popen") as factory,
                patch.object(subprocess, "run") as run,
                patch.object(os, "killpg", create=True) as kill,
            ):
                proc = factory.return_value
                proc.pid = 321
                proc.communicate.side_effect = subprocess.TimeoutExpired("p", 0.1)
                with self.assertRaises(subprocess.TimeoutExpired):
                    local_io.run_process_group(["p"], None, 0.1)
                options = factory.call_args.kwargs
                if system == "nt":
                    kill.assert_not_called()
                    self.assertEqual(options["creationflags"], 0x08000200)
                    self.assertEqual(run.call_args.args[0], ["taskkill", "/T", "/F", "/PID", "321"])
                else:
                    self.assertTrue(options["start_new_session"])
                    kill.assert_called_once()
                    run.assert_not_called()

    def test_live_process(self):
        self.assertEqual(local_io.checked([sys.executable, "-c", "print(19)"]).strip(), b"19")

    def test_compilers(self):
        for system, cc, suffix, flag in [
            ("darwin", "clang", ".dylib", "-dynamiclib"),
            ("linux", "cc", ".so", "-fPIC"),
            ("win32", "cl.exe", ".dll", "/LD"),
            ("win32", "gcc", ".dll", "-shared"),
        ]:

            def build(args, *rest):
                self.assertEqual(args[0], cc)
                self.assertIn(flag, args)
                dest = args[args.index("-o") + 1] if "-o" in args else args[-1][4:]
                Path(dest).touch()

            with (
                tempfile.TemporaryDirectory() as tmp,
                patch.object(sys, "platform", system),
                patch("kernels.executable", side_effect=lambda name: name if name == cc else None),
                patch("kernels.checked", side_effect=build) as run,
            ):
                target = kernels.build_native(tmp)
                self.assertEqual(target.suffix, suffix)
                self.assertEqual(target, kernels.build_native(tmp))
                run.assert_called_once()


class Screens(unittest.TestCase):
    def test_native(self):
        for system in ("darwin", "linux", "win32"):
            with (
                patch.object(sys, "platform", system),
                patch("screen_capture.executable", side_effect=lambda x: x),
                patch.dict(os.environ, DISPLAY=":5"),
            ):
                cmds = list(capture.native_commands("desktop.png"))
                if system == "darwin":
                    self.assertEqual(cmds[0][0], "/usr/sbin/screencapture")
                elif system == "win32":
                    self.assertIn("CopyFromScreen", cmds[0][-1])
                else:
                    self.assertEqual(
                        [cmd[0] for cmd in cmds], ["grim", "scrot", "import", "ffmpeg"]
                    )
                    self.assertIn("x11grab", cmds[-1])

    def test_kiseki_caches_permission(self):
        def call(args, **opts):
            if args[1] == "screenshot":
                raise RuntimeError("permission denied")
            self.assertEqual(args[1:5], ["background", "cua", "call", "get_desktop_state"])
            return b'{"structuredContent":{"screenshot_png_b64":"AAAA","scale_factor":2}}'

        with (
            patch("screen_capture.executable", return_value="kiseki"),
            patch("screen_capture.cua_binary", return_value=None),
            patch("screen_capture.checked", side_effect=call) as mock,
            patch("screen_capture.decode", return_value=RGB(bytes(6), 2, 1)),
        ):
            session = capture.CaptureSession("kiseki")
            self.assertEqual(session.grab().metadata["scale_factor"], 2)
            self.assertEqual(session.grab().metadata["screen_width"], 2)
            self.assertEqual(mock.call_count, 3)

    def test_cua_wake_only_mac(self):
        for system in ("win32", "linux", "darwin"):
            with (
                patch.object(sys, "platform", system),
                patch.dict(os.environ, VIDEO_WATCH_DISABLE_MCP="1"),
                patch("screen_capture.cua_binary", return_value="cua-driver"),
                patch(
                    "screen_capture.checked",
                    side_effect=[RuntimeError(), b"", b'{"screenshot_png_b64":"AAAA"}'],
                ) as mock,
                patch("screen_capture.decode", return_value=RGB(bytes(6), 2, 1)),
            ):
                session = capture.CaptureSession("cua")
                if system == "darwin":
                    session.grab()
                    self.assertEqual(mock.call_args_list[1].args[0][:3], ["open", "-g", "-a"])
                else:
                    with self.assertRaises(RuntimeError):
                        session.grab()
                    mock.assert_called_once()

    def test_mss(self):
        module = MagicMock()
        shot = module.mss.return_value.__enter__.return_value.grab.return_value
        shot.rgb = bytes(6)
        shot.width, shot.height = 2, 1
        with patch.dict(sys.modules, mss=module):
            result = capture.CaptureSession("mss").grab()
            self.assertEqual(result.metadata["capture_backend"], "mss")

    def test_pillow(self):
        try:
            from PIL import Image, ImageGrab
        except ImportError:
            self.skipTest("Pillow optional")
        with patch.object(ImageGrab, "grab", return_value=Image.new("RGB", (10, 12))):
            result = capture.CaptureSession("pillow").grab()
            self.assertEqual(result.metadata["screen_height"], 12)
