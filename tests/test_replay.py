import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import adaptive_replay as replay
import doctor


class Accounting(unittest.TestCase):
    def test_measurements(self):
        data = dict(
            frames=[replay.FrameRecord(i, i * 10, i * 10) for i in range(6)],
            events=[
                replay.EventAnnotation(i, "popup", "center", t, t, deadline, 60)
                for i, t, deadline in [(1, 10, 20), (2, 20, 25), (3, 40, 55), (4, 90, 100)]
            ],
            actions=[replay.ActionRecord("tap", 0)],
            samples=[
                replay.SampleRecord(0, ["FIRST"], submit_ms=1, gate_ms=1),
                replay.SampleRecord(
                    1, ["VISUAL", "ACTION_FEEDBACK"], submit_ms=19, reply_ms=61, gate_ms=5
                ),
                replay.SampleRecord(2, ["POPUP_ON"], submit_ms=30, gate_ms=3),
                replay.SampleRecord(2, ["POPUP_ON"], submit_ms=35),
                replay.SampleRecord(4, ["VISUAL"], drop_reason="overwritten", model_busy=True),
            ],
            review=[
                replay.ReviewRecord(0, [], False),
                replay.ReviewRecord(1, [1], True),
                replay.ReviewRecord(2, [2], False),
            ],
        )
        r = replay.evaluate(data)
        self.assertEqual((r["N"], r["M"], r["duplicates"]), (6, 3, 1))
        self.assertEqual((r["compression"], r["reduction"]), (2, 0.5))
        self.assertEqual((r["F"], r["V"], r["false_positive"]), (1, 1, 1))
        self.assertEqual((r["H"], r["K"], r["recall"]), (1, 4, 0.25))
        self.assertEqual(r["late_replies"], [1])
        self.assertEqual(r["missing_actions"], ["tap"])
        self.assertEqual(
            [m["reason"] for m in r["misses"]], ["late", "not_submitted", "not_captured"]
        )
        self.assertTrue(r["misses"][1]["frames"][0]["model_busy"])
        self.assertEqual(r["gate_ms"]["over_5ms"], 1)
        self.assertEqual(r["gate_ms"]["p50"], 3)

    def test_empty(self):
        r = replay.evaluate({})
        for k in ("reduction", "compression", "recall", "false_positive"):
            self.assertIsNone(r[k])
        self.assertIsNone(r["gate_ms"]["max"])

    def test_cli(self):
        parser = argparse.ArgumentParser()
        doctor.setup_cli(parser)
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(output):
            for fmt, body in [
                ("json", {"frames": [{"frame_id": 1, "capture_ms": 0}]}),
                ("jsonl", {"type": "frame", "frame_id": 1, "capture_ms": 0}),
            ]:
                path = Path(tmp) / ("example." + fmt)
                path.write_text(json.dumps(body))
                self.assertEqual(doctor.run_cli(parser.parse_args(["replay", str(path)])), 0)
            with (
                patch.object(doctor, "CaptureSession") as session,
                patch.object(doctor, "stt_status", return_value="local"),
            ):
                session.return_value.grab.return_value.metadata = {"capture_backend": "native"}
                doctor.run_cli(parser.parse_args(["doctor"]))
            doctor.run_cli(parser.parse_args(["benchmark"]))
        for token in ("capture_backend", "page8", "H/K", "stt", "p99", "timing"):
            self.assertIn(token, output.getvalue())
