import random
import unittest
from unittest.mock import patch

import adaptive_sampler as engine
import kernels
import regions
from adaptive_sampler import AdaptiveSampler, Views, compare
from reference import FLAT, benchmark, check_page8, checker, pattern, shift


class PageEight(unittest.TestCase):
    def test_native_abc(self):
        self.assertEqual(check_page8(True)["backend"], "c99")

    def test_python_abc(self):
        self.assertEqual(check_page8(False)["backend"], "python")

    def test_native_budget(self):
        metrics = benchmark()
        print("Native benchmark", metrics)
        self.assertEqual(metrics["backend"], "c99")
        self.assertEqual(metrics["gate_ms"]["count"], 200)
        self.assertLess(metrics["gate_ms"]["p99"], 5)
        self.assertEqual(metrics["gate_ms"]["over_5ms"], 0)

    def test_masked_parity(self):
        lib = kernels.native()
        self.assertIsNotNone(lib)
        rng = random.Random(20)
        p = pattern()
        for y in [shift(p, mark=True), rng.randbytes(len(p)), shift(p, 1)]:
            for mask in (kernels.VALID, bytes(rng.choices([0, 1], k=len(p)))):
                args = p, y, mask, kernels.VALID
                self.assertEqual(engine.estimate_motion(*args), engine.estimate_motion(*args, lib))
                self.assertEqual(kernels.jitter(*args, None), kernels.jitter(*args, lib))
                for delta in [(0, 0), (8, 0), (-2, 1)]:
                    a, b = [compare(*args, delta, n) for n in (lib, None)]
                    for x, z in zip(
                        a.d + [a.g, a.q, a.R, a.scene, a.center],
                        b.d + [b.g, b.q, b.R, b.scene, b.center],
                    ):
                        self.assertAlmostEqual(x, z, delta=1e-9)
        self.assertEqual(kernels.jitter(p, shift(p, 1), kernels.VALID, kernels.VALID, lib), (1, 0))
        rgb = rng.randbytes(384 * 216 * 3)
        a, b = [
            regions.ViewBuilder(regions.FPS, [(0, 0.1, 0.08, 0.5)], n).from_rgb(rgb, 384, 216)
            for n in (None, lib)
        ]
        self.assertEqual(a, b)

    def test_no_compiler(self):
        with patch("kernels.build_native", side_effect=RuntimeError):
            self.assertEqual(AdaptiveSampler().backend, "python")


class Regions(unittest.TestCase):
    def test_calibration(self):
        roi = regions.calibrate(regions.SCENE, [0.1] * 198 + [0.5, 1])
        self.assertAlmostEqual(roi.theta, 0.385)
        self.assertEqual(regions.SCENE.theta, 0.24)

    def test_valid_intersection(self):
        for n in [23, 24]:
            mask = bytearray(kernels.VALID)
            for j in range(n, 48):
                mask[j // 8 * 192 + j % 8] = 0
            diff = compare(FLAT, checker(2), kernels.VALID, bytes(mask))
            self.assertEqual(diff.d[0] < 0, n < 24)
            self.assertEqual(diff.scene == 0, n < 24)

    def test_valid_averages(self):
        rgb = bytes([255, 255, 255, 0, 0, 0])
        for lib in [None, kernels.native()]:
            self.assertEqual(
                kernels.reduce_rgb(rgb, bytes([0, 1]), 2, (0, 0, 2, 1), (1, 1), 1, lib),
                (b"\x00", b"\x01"),
            )
        self.assertEqual(
            regions.valid_map(2, 1, [dict(width=2, height=1, bitmap=[1, 0])]), b"\x00\x01"
        )
        self.assertEqual(len(engine._neighbors(regions.CENTER.rect)), 7 * 5)

    def test_hp_rgb_unknown_and_partial(self):
        rgb = (bytes([0, 200, 0]) * 100 + bytes(28 * 3)) * 12
        p = regions.Patch(rgb, bytes([1]) * 1536, 128, 12)
        self.assertEqual(regions.hp_fraction(p), 100 / 128)
        self.assertEqual(regions.similarity(p, rgb), 1)
        p = regions.Patch(rgb, bytes([1] * 127 + [0]) * 12, 128, 12)
        self.assertIsNone(regions.hp_fraction(p))
        s = AdaptiveSampler("fps", masks=[regions.FPS["hp"].rect])
        v = s.builder.from_rgb(FLAT * 3, 192, 108)
        self.assertIsNone(v.hp)
        self.assertEqual(len(v.patches["skills.1"].rgb), 40 * 40 * 3)
        self.assertFalse(v.patches["skills.1"].valid[20 * 40 + 20])
        self.assertEqual(v.valid[191], 0)

    def test_ignores_and_disabled_channels(self):
        s = AdaptiveSampler(rois={"center": {"w": 0}}, masks=[(0, 0, 16 / 192, 6 / 108)])
        s.on_accept(s.on_frame(FLAT, 0), 0)
        s.on_frame(checker(2), 20)
        self.assertIsNone(s.observation.scores["center"])
        self.assertEqual(s.observation.scores["scene"], 0)
        self.assertEqual(s.P.luma, checker(2))


class Triggers(unittest.TestCase):
    def start(self, frame=FLAT, **kw):
        s = AdaptiveSampler(**kw)
        s.on_accept(s.on_frame(frame, 0), 0)
        return s

    def test_hp_hysteresis(self):
        s = self.start(Views(FLAT, hp=0.4), profile="fps")
        for i, h in enumerate([None, 0.2, 0.22, 0.19, 0.23, 0.2], 1):
            item = s.on_frame(Views(FLAT, hp=h), i * 10)
            if i in [2, 6]:
                self.assertIn("HP_LOW", item.reasons)
                s.on_accept(item, i * 10)
            else:
                self.assertIsNone(item)

    def test_popup_and_skill(self):
        def frame(a):
            return Views(FLAT, similarities={"popup": a, "skills.0": a})

        s = self.start(frame(0.4), profile="fps")
        item = s.on_frame(frame(0.92), 10)
        self.assertEqual(item.reasons, {"POPUP_ON", "SKILLS.0_ON"})
        self.assertFalse(item.views.valid[192 * 50 + 95])
        s.on_accept(item, 10)
        self.assertIsNone(s.on_frame(frame(0.85), 20))
        self.assertIn("POPUP_OFF", s.on_frame(frame(0.78), 30).reasons)

    def test_flash_and_black(self):
        s = self.start()
        s.on_frame(bytes([130]) * 20736, 10)
        self.assertTrue(s.observation.flash)
        s.on_frame(bytes([165]) * 20736, 20)
        self.assertFalse(s.observation.flash)
        for t, x, reason in [
            (30, 0, None),
            (40, 0, "BLACK_ENTER"),
            (50, 0, None),
            (60, 100, None),
            (70, 100, "BLACK_EXIT"),
        ]:
            item = s.on_frame(bytes([x]) * 20736, t)
            if reason:
                self.assertIn(reason, item.reasons)
                s.on_accept(item, t)
            else:
                self.assertIsNone(item)

    def test_recheck_and_source_gap(self):
        s = self.start()
        for t in (30, 60, 90):
            self.assertIsNone(s.on_frame(checker(2), t))
        self.assertIsNone(s.on_frame(FLAT, 120))
        s.on_frame(checker(2), 140)
        self.assertIsNone(s.on_frame(checker(2), 200))
        self.assertTrue(s.observation.source_gap)
        self.assertIn("VISUAL", s.on_frame(checker(2), 220).reasons)

    def test_weak_center_old_background(self):
        p = pattern()
        changed = bytearray(p)
        for row in range(48, 54):
            for col in range(88, 104):
                changed[row * 192 + col] = 90 + p[row * 192 + col] // 3
        s = self.start(p, gap_threshold_ms=200)
        self.assertIsNone(s.on_frame(bytes(changed), 100))
        self.assertIsNotNone(s.background)
        item = s.on_frame(bytes(changed), 120)
        self.assertEqual(s.observation.adjacent.R, 0)
        self.assertTrue(s.candidates["center"].confirmed)
        self.assertIn("VISUAL", item.reasons)

    def test_motion_refresh_and_settle(self):
        p = pattern()
        s = self.start(p)
        for t in range(10, 251, 10):
            p = b"".join(p[i + 184 : i + 192] + p[i : i + 184] for i in range(0, len(p), 192))
            item = s.on_frame(p, t)
            self.assertEqual(s.state, "HIGH_MOTION")
        self.assertIn("HIGH_MOTION_REFRESH", item.reasons)
        s.on_accept(item, 250)
        for t in range(260, 371, 10):
            p = b"".join(p[i + 184 : i + 192] + p[i : i + 184] for i in range(0, len(p), 192))
            s.on_frame(p, t)
        s.on_frame(p, 380)
        item = s.on_frame(p, 390)
        self.assertEqual(s.state, "STABLE")
        self.assertIn("SCENE_SETTLED", item.reasons)

    def test_debounce_band(self):
        s = self.start()
        self.assertFalse(s._candidate("hp", 1))
        self.assertTrue(s._candidate("hp", 1))
        self.assertFalse(s._candidate("hp", 0.65))
        self.assertTrue(s.candidates["hp"].confirmed)
        self.assertTrue(s._candidate("hp", 1))
        s._candidate("hp", 0.59)
        self.assertNotIn("hp", s.candidates)


class Schedule(unittest.TestCase):
    def test_retry_historical_and_rebuild(self):
        s = AdaptiveSampler()
        first = s.on_frame(FLAT, 0)
        self.assertIsNone(s.B)
        s.on_reject(first, 10)
        self.assertIs(s.try_dispatch(15), first)
        s.on_accept(first, 160)
        self.assertTrue(first.historical)
        self.assertIsNone(s.last_fresh)
        s.on_accept(s.on_frame(FLAT, 170), 170)
        self.assertIn("REBUILD", s.on_frame(Views(FLAT, layout=(384, 216)), 180).reasons)

    def test_timer_reservation(self):
        s = AdaptiveSampler()
        s.on_accept(s.on_frame(FLAT, 0), 0)
        self.assertTrue(s.reserve_action("drag"))
        self.assertFalse(s.reserve_action("click"))
        self.assertTrue(s.on_action_done("drag", 10))
        self.assertFalse(s.on_timer(89))
        self.assertTrue(s.on_timer(90))
        self.assertFalse(s.on_timer(91))
        item = s.on_frame(FLAT, 92)
        self.assertEqual(item.action_ids, ("drag",))
        self.assertFalse(s.on_action_done("click", 93))
        s.on_reject(item, 95)
        s.on_accept(s.on_model_available(96), 97)
        self.assertTrue(s.reserve_action("another"))
        self.assertTrue(s.on_timer(2597))

    def test_bounded_evidence(self):
        s = AdaptiveSampler("fps")

        def popup(a, t):
            return s.on_frame(Views(FLAT, similarities={"popup": a}), t)

        first = popup(0, 0)
        s.on_action_done(15, 0)
        for t in (10, 20, 30, 40, 80):
            self.assertIsNone(popup(float(t in (10, 30)), t))
        self.assertEqual([i.capture_ms for i in s.critical], [10, 20])
        self.assertEqual(len([r for r in s.log if r["event"] == "overflow"]), 2)
        s.on_accept(first, 90)
        for time in (10, 20, 80):
            item = s.try_dispatch(95)
            self.assertEqual(item.capture_ms, time)
            s.on_accept(item, 95)


class EdgeCases(unittest.TestCase):
    def test_explicit_id_cannot_be_retimestamped(self):
        sampler = AdaptiveSampler()
        sampler.on_frame(FLAT, 0, frame_id="source", dispatch=False)
        first = sampler.on_frame(FLAT, 0, frame_id="source", force="GRID")
        self.assertEqual(first.reasons, {"FIRST", "GRID"})
        sampler.on_accept(first, 0)
        sampler.on_action_done("a", 0)
        self.assertIsNone(sampler.on_frame(FLAT, 90, frame_id="source"))
        self.assertEqual(sampler.on_frame(FLAT, 91, frame_id="new").action_ids, ("a",))

    def test_full_mask_still_allows_action(self):
        sampler = AdaptiveSampler(masks=[(0, 0, 1, 1)])
        sampler.on_accept(sampler.on_frame(FLAT, 0), 0)
        sampler.on_action_done("a", 10)
        item = sampler.on_frame(pattern(), 90)
        self.assertEqual(item.reasons, {"ACTION_FEEDBACK"})
        self.assertIsNone(item.observation.raw.q)

    def test_overflow_replacement_and_tie(self):
        s = AdaptiveSampler()

        def sample(t, deadline):
            return engine.Item(
                t, t, Views(FLAT), {"HP_LOW"}, deadline, s.generation, engine.Observation()
            )

        for deadline in (50, 30, 20):
            s._put_critical(sample(deadline, deadline))
        self.assertEqual(s.log[-1]["operation"], "replace")
        s.feedback = sample(25, 20)
        s.feedback.action_ids = ("x",)
        self.assertEqual(s.try_dispatch(50).frame_id, 25)

    def test_hud_kernel_parity(self):
        rng = random.Random(77)
        lib = kernels.native()
        builder = regions.ViewBuilder(regions.FPS, [], lib)
        a, b = [builder.from_rgb(rng.randbytes(192 * 108 * 3), 192, 108) for _ in range(2)]
        for key, p in a.patches.items():
            q = b.patches[key]
            self.assertAlmostEqual(
                regions.local_structure(p, q), regions.local_structure(p, q, lib), delta=1e-9
            )
        patch = a.patches["hp"]
        self.assertEqual(regions.hp_fraction(patch), regions.hp_fraction(patch, lib=lib))
        self.assertIsNone(builder.from_rgb(bytes(192 * 108 * 3), 192, 108).hp)

    def test_stale_visual_rechecked(self):
        s = AdaptiveSampler()
        s.on_accept(s.on_frame(FLAT, 0), 0)
        for t in (40, 80, 120):
            s.on_frame(checker(2), t, dispatch=False)
        self.assertIsNotNone(s.visual)
        s.on_frame(FLAT, 130, dispatch=False)
        self.assertIsNone(s.on_model_available(130))

    def test_strong_cooldown(self):
        p = pattern()
        a = shift(p)
        b = shift(p, mark=True)
        s = AdaptiveSampler()
        s.on_accept(s.on_frame(a, 0), 0)
        s.on_accept(s.on_frame(b, 10), 10)
        self.assertIsNone(s.on_frame(a, 20))
        self.assertIsNone(s.on_frame(a, 30))
        self.assertIsNone(s.on_frame(a, 40))
        self.assertIn("LOCAL_BURST", s.on_frame(b, 50).reasons)
