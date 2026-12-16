"""Adaptive Frame Sampling 1.0. All times are monotonic milliseconds."""

import time
from collections import deque
from dataclasses import dataclass, field, replace
from functools import lru_cache
from statistics import median
from threading import RLock

if __package__:
    from . import kernels as k
    from . import regions as rg
else:
    import kernels as k
    import regions as rg

build_native = k.build_native
Views = rg.Views
PRESETS = rg.PRESETS
ROI = rg.ROI
W, H = k.W, k.H
DARK = bytes(int(i <= 8) for i in range(256))


@dataclass(frozen=True)
class Motion:
    dx: int = 0
    dy: int = 0
    votes: int = 0
    inliers: int = 0
    trusted: bool = False

    @property
    def shift(self):
        return (self.dx, self.dy) if self.trusted else (0, 0)


def _validate(p, y, pm, ym):
    if any(not isinstance(x, bytes) or len(x) != W * H for x in (p, y, pm, ym)):
        raise ValueError("Expected 192 x 108 bytes per plane")


def estimate_motion(p, y, pm=k.VALID, ym=k.VALID, lib=None):
    _validate(p, y, pm, ym)
    pairs = k.votes(p, y, pm, ym, lib)
    if not pairs:
        return Motion()
    dx, dy = (round(median(axis)) for axis in zip(*pairs))
    agreeing = sum(abs(x - dx) <= 1 and abs(z - dy) <= 1 for x, z in pairs)
    return Motion(dx, dy, len(pairs), agreeing, len(pairs) >= 6 and agreeing >= 0.6 * len(pairs))


@lru_cache(maxsize=64)
def _neighbors(rect):
    l, t, r, b = rg.pixels(rect, 24, 18)
    return tuple(y * 24 + x for y in range(t, b - 1) for x in range(l, r - 1))


def corroborate(d, rect, near=None):
    best = -1
    pos = None
    for i in _neighbors(rect):
        if near and (abs(i % 24 - near[0]) > 1 or abs(i // 24 - near[1]) > 1):
            continue
        a, b, c, e = d[i], d[i + 1], d[i + 24], d[i + 25]
        if a <= best and b <= best and c <= best and e <= best:
            continue
        second = sorted((a, b, c, e))[2]
        if second > best:
            best, pos = second, (i % 24, i // 24)
    return (None, None) if best < 0 else (best, pos)


@dataclass
class Comparison:
    d: list = field(repr=False)
    g: float
    same_sign: float
    q: float | None
    median_d: float
    scene: float | None
    center: float | None
    R: float | None
    scene_pos: tuple | None
    center_pos: tuple | None


def compare(p, y, pm=k.VALID, ym=k.VALID, shift=(0, 0), lib=None, regions=None, near=None):
    _validate(p, y, pm, ym)
    regions = rg.DEFAULT if regions is None else regions
    if abs(shift[0]) >= W or abs(shift[1]) >= H:
        shift = (W, H)
    d, g, same = k.blocks(p, y, pm, ym, *shift, lib)
    valid = [x for x in d if x >= 0]
    mid = median(valid) if valid else 0
    q = sum(x > 0.15 for x in valid) / len(valid) if valid else None
    scene, center = regions.get("scene"), regions.get("center")
    s, sp = corroborate(d, scene.rect) if scene and scene.w else (None, None)
    c, cp = corroborate(d, center.rect, near) if center and center.w else (None, None)
    residual = max(0, c - mid) if c is not None else None
    return Comparison(
        d,
        g,
        same,
        q,
        mid,
        scene.score(s) if scene else None,
        center.score(residual) if center else None,
        residual,
        sp,
        cp,
    )


@dataclass
class Observation:
    motion: Motion = Motion()
    adjacent: Comparison | None = None
    raw: Comparison | None = None
    baseline: Comparison | None = None
    scores: dict = field(default_factory=dict)
    speed: float = 0
    source_gap: bool = False
    gate_ms: float = 0
    state: str = "STABLE"
    flash: bool = False

    @property
    def score(self):
        return max((value for value in self.scores.values() if value is not None), default=0)


@dataclass
class Item:
    frame_id: object
    capture_ms: float
    views: Views
    reasons: set
    deadline: float
    generation: int
    observation: Observation
    action_ids: tuple = ()
    payload: object = None
    historical: bool = False
    submit_ms: float | None = None
    present_ms: float | None = None


@dataclass
class Candidate:
    position: tuple | None
    confirmed: bool
    reason: str


@dataclass
class Background:
    view: Views
    position: tuple
    shift: tuple


def _add(a, b):
    return a[0] + b[0], a[1] + b[1]


def _near(a, b):
    return a == b or (a and b and max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= 1)


class AdaptiveSampler:
    def __init__(
        self,
        profile="default",
        *,
        rois=None,
        masks=None,
        use_native_accelerator=True,
        gap_threshold_ms=50.0,
        freshness_ms=150.0,
        logger=None,
        **hud,
    ):
        self.lock = RLock()
        self.lib = k.native() if use_native_accelerator else None
        self.backend = "c99" if self.lib else "python"
        self.gap_threshold_ms = gap_threshold_ms
        self.freshness_ms = freshness_ms
        self.logger = logger
        self.log = deque(maxlen=1024)
        self.sequence = 0
        self.current_id = None
        # External replay IDs need not be sequential. Keep only identifiers, never their buffers.
        self.source_ids = set()
        self.current_offered = False
        self.generation = 0
        self.closed = False
        self.action = None
        self.feedback = self.inflight = self.visual = None
        self.critical = []
        self.heartbeat = False
        self.snapshot_requested = False
        self.last_fresh = None
        self.last_capture = None
        self.observation = Observation()
        self.configure(profile, rois, masks, **hud)

    def configure(self, profile="default", rois=None, masks=None, **hud):
        with self.lock:
            self.profile = profile
            self.regions = rg.layout(profile, rois)
            self.builder = rg.ViewBuilder(self.regions, masks, self.lib, **hud)
            self._reset()

    def _reset(self):
        self.generation += 1
        self.P = self.B = None
        self.baseline_time = None
        self.baseline_pending = False
        self.layout_id = None
        self.hp_prev = None
        self.hp_armed = True
        self.states = {}
        self.black = self.burst = self.flashing = False
        self.state = "STABLE"
        self._break_streaks()
        self.visual = None

    def _break_streaks(self):
        self.candidates = {}
        self.background = None
        self.quiet = self.black_count = self.cool_count = 0

    def _record(self, event, **fields):
        row = dict(event=event, **fields)
        self.log.append(row)
        if self.logger:
            self.logger(row)

    def close(self):
        with self.lock:
            self.closed = True
            self._reset()
            self.feedback = self.inflight = self.action = None
            self.critical.clear()
            self.source_ids.clear()
            self.heartbeat = self.snapshot_requested = False

    def reserve_action(self, action_id):
        with self.lock:
            if self.closed or self.action is not None:
                return False
            self.action = (action_id, float("inf"))
            return True

    def on_action_done(self, action_id, t_done):
        with self.lock:
            if self.closed or self.action not in (None, (action_id, float("inf"))):
                return False
            self.action = (action_id, t_done + 80)
            self._record("action_due", action_id=action_id, done_ms=t_done, due_ms=t_done + 80)
            return True

    def _action_due(self, t):
        return (
            self.action is not None
            and t >= self.action[1]
            and self.feedback is None
            and not (self.inflight and self.inflight.action_ids)
        )

    def _elapsed(self, t):
        return t - self.last_fresh if self.last_fresh is not None else 0

    def on_timer(self, t, request_live_snapshot_once=None):
        with self.lock:
            if self.closed or self.snapshot_requested:
                return False
            if self._elapsed(t) >= 2500:
                self.heartbeat = True
            heartbeat_needed = self.heartbeat and not any(
                i and "HEARTBEAT" in i.reasons and not self._historical(i, t)
                for i in (self.visual, self.feedback, self.inflight, *self.critical)
            )
            if not (self._action_due(t) or heartbeat_needed):
                return False
            self.snapshot_requested = True
        if request_live_snapshot_once:
            try:
                request_live_snapshot_once()
            except Exception:
                self.record_gap(t)
                raise
        return True

    def record_gap(self, t):
        with self.lock:
            self._record("source_gap", capture_ms=t)
            self._break_streaks()
            self.snapshot_requested = False
            self.visual = None

    def _candidate(self, key, score, position=None, reason="VISUAL", confirmed=False):
        old = self.candidates.get(key)
        if score is None or score < 0.6 or (score < 1 and not (old and old.confirmed)):
            self.candidates.pop(key, None)
            return False
        if score < 1:
            return False
        adjacent = old and _near(old.position, position)
        self.candidates[key] = Candidate(
            position,
            bool(confirmed or adjacent),
            old.reason if adjacent and old.confirmed else reason,
        )
        return self.candidates[key].confirmed

    def _hud(self, v, obs, edges):
        base = self.B
        hp = self.regions.get("hp")
        if hp and hp.w:
            score = None
            h = v.hp
            if h is not None:
                if self.hp_armed and self.hp_prev is not None and self.hp_prev > 0.20 >= h:
                    edges.add("HP_LOW")
                    self.hp_armed = False
                if h >= 0.23:
                    self.hp_armed = True
                self.hp_prev = h
                if base and base.hp is not None:
                    score = hp.score(abs(h - base.hp))
            if score is None and base and "hp" in v.patches and "hp" in base.patches:
                score = hp.score(rg.local_structure(base.patches["hp"], v.patches["hp"], self.lib))
            obs.scores["hp"] = score
            self._candidate("hp", score)
        keys = (
            v.patches.keys() | v.similarities.keys() | self.states.keys() | self.candidates.keys()
        ) - {"hp", "scene", "center"}
        for key in keys:
            roi = self.regions.get(key.split(".")[0])
            if not roi or not roi.w:
                continue
            sim = v.similarities.get(key)
            score = None
            if sim is not None:
                old = self.states.get(key)
                state = True if sim >= 0.92 else False if sim <= 0.78 else old
                if old is not None and state != old:
                    edges.add(key.upper() + ("_ON" if state else "_OFF"))
                self.states[key] = state
                if base and base.similarities.get(key) is not None:
                    score = roi.score(abs(sim - base.similarities[key]))
            elif base and key in base.patches and key in v.patches:
                score = roi.score(rg.local_structure(base.patches[key], v.patches[key], self.lib))
            obs.scores[key] = score
            self._candidate(key, score)

    def _observe(self, v, t, obs, edges):
        self._hud(v, obs, edges)
        if v.dark is None:
            total = v.valid.count(1)
            v.dark = (
                rg.intersection(v.luma.translate(DARK), v.valid).count(1) / total if total else None
            )
        change = v.dark is not None and (v.dark < 0.8 if self.black else v.dark > 0.9)
        self.black_count = self.black_count + 1 if change else 0
        if self.black_count >= 2:
            self.black = not self.black
            self.black_count = 0
            edges.add("BLACK_ENTER" if self.black else "BLACK_EXIT")
        v.valid = rg.intersection(v.valid, self.builder.scene_mask)
        if self.states.get("popup"):
            v.valid = rg.intersection(v.valid, self.builder.popup_mask)
        if self.P is None:
            return set()
        p = self.P
        args = p.luma, v.luma, p.valid, v.valid
        motion = obs.motion = estimate_motion(*args, self.lib)
        dx, dy = motion.shift
        dt = t - self.last_capture
        obs.speed = max(abs(dx) / W, abs(dy) / H) * 1000 / dt if dt > 0 else 0

        def diff(ref, shift=(0, 0), near=None):
            return compare(
                ref.luma, v.luma, ref.valid, v.valid, shift, self.lib, self.regions, near
            )

        raw = obs.raw = diff(p)
        adj = obs.adjacent = diff(p, motion.shift) if dx or dy else raw
        q = raw.q
        moving = obs.speed >= 0.6 or (not motion.trusted and q is not None and q >= 0.35)
        quiet = q is not None and q < 0.10 and (obs.speed <= 0.20 or not motion.trusted)
        settled = False
        if moving:
            self.state = "HIGH_MOTION"
        self.quiet = self.quiet + 1 if quiet else 0
        if self.state == "HIGH_MOTION" and self.quiet >= 2:
            self.state = "STABLE"
            settled = True
        obs.state = self.state
        flash = abs(raw.g) >= 25 and raw.same_sign >= 0.8
        obs.flash = flash and not self.flashing
        self.flashing = flash
        baseline = None
        if self.B:
            b = self.B
            shift = k.jitter(b.luma, v.luma, b.valid, v.valid, self.lib)
            baseline = obs.baseline = raw if b is p and shift == (0, 0) else diff(b, shift)
        scene = baseline.scene if baseline else None
        obs.scores["scene"] = scene
        if self.state == "STABLE":
            self._candidate(
                "scene",
                scene,
                baseline.scene_pos if baseline else None,
                "SCENE_SETTLED" if settled else "VISUAL",
                settled,
            )
        else:
            self.candidates.pop("scene", None)
        score = adj.center
        if self.burst:
            self.cool_count = self.cool_count + 1 if score is not None and score < 0.6 else 0
            if self.cool_count >= 2:
                self.burst = False
        if (
            not self.burst
            and motion.trusted
            and (adj.R or 0) >= 0.65
            and (score or 0) >= 1
            and adj.q is not None
            and adj.q < 0.12
        ):
            self.burst = True
            self.cool_count = 0
            edges.add("LOCAL_BURST")

        # Keep the pre-appearance view pinned through cooldown and dispatch rechecks.
        bg = self.background
        position = adj.center_pos
        if bg:
            bg.shift = _add(bg.shift, motion.shift)
            expected = _add(bg.position, (round(bg.shift[0] / 8), round(bg.shift[1] / 6)))
            aligned = diff(bg.view, bg.shift, expected)
            if (aligned.center or 0) >= 0.6:
                score, position = aligned.center, aligned.center_pos
                if "center" in self.candidates:
                    self.candidates["center"].position = expected
            else:
                self.background = None
                self.candidates.pop("center", None)
        if (
            not self.background
            and self.state == "STABLE"
            and baseline
            and (baseline.center or 0) > (score or 0)
        ):
            score, position = baseline.center, baseline.center_pos
            reference, offset = self.B, shift
        else:
            reference, offset = p, motion.shift
        obs.scores["center"] = score
        self._candidate("center", score, position)
        if "center" not in self.candidates:
            self.background = None
        elif not self.background:
            self.background = Background(
                reference, _add(position, (-round(offset[0] / 8), -round(offset[1] / 6))), offset
            )
        normal = set()
        if self._elapsed(t) >= 120:
            for key, candidate in self.candidates.items():
                if candidate.confirmed and (obs.scores.get(key) or 0) >= 1:
                    if key != "scene" or not obs.flash:
                        normal.add(candidate.reason)
        if (
            self.state == "HIGH_MOTION"
            and not quiet
            and (moving or (q or 0) >= 0.10 or obs.speed > 0.20)
            and self._elapsed(t) >= 250
        ):
            normal.add("HIGH_MOTION_REFRESH")
        return normal

    def _put_critical(self, item):
        self.critical.append(item)
        self.critical.sort(key=lambda i: i.deadline)
        if len(self.critical) > 2:
            lost = self.critical.pop()
            self._record(
                "overflow",
                operation="drop" if lost is item else "replace",
                frame_id=lost.frame_id,
                reasons=sorted(lost.reasons),
            )
            if lost.generation == self.generation and lost.reasons & {"FIRST", "REBUILD"}:
                self.baseline_pending = False

    def _offer(self, item, locked, normal):
        # A visual candidate is valid only as long as the latest observation confirms it.
        if self.visual:
            self._record("overwrite", frame_id=self.visual.frame_id)
            self.visual = None
        if item.action_ids:
            self.feedback = item
        elif locked:
            self._put_critical(item)
        elif normal or self.heartbeat:
            self.visual = item

    def _historical(self, item, t):
        return (
            item.generation != self.generation
            or t - item.capture_ms > self.freshness_ms
            or (self.baseline_time is not None and item.capture_ms < self.baseline_time)
        )

    def try_dispatch(self, t):
        with self.lock:
            if self.inflight or self.closed:
                return None
            if self.feedback and (
                not self.critical or self.feedback.deadline <= self.critical[0].deadline
            ):
                item, self.feedback = self.feedback, None
            elif self.critical:
                item = self.critical.pop(0)
            elif self.visual:
                item, self.visual = self.visual, None
                if self._historical(item, t):
                    self._record("expired_visual", frame_id=item.frame_id)
                    return None
            else:
                return None
            item.historical = self._historical(item, t)
            if self.heartbeat and not item.historical and self._elapsed(item.capture_ms) >= 2500:
                item.reasons.add("HEARTBEAT")
            self.inflight = item
            return item

    def on_model_available(self, t):
        return self.try_dispatch(t)

    def on_reject(self, item, t):
        with self.lock:
            if item is not self.inflight:
                raise ValueError("Unknown in-flight frame")
            self.inflight = None
            self._record("rejected", frame_id=item.frame_id, time=t)
            if item.action_ids:
                self.feedback = item
            elif item.reasons - {
                "VISUAL",
                "SCENE_SETTLED",
                "HIGH_MOTION_REFRESH",
                "HEARTBEAT",
                "GRID",
                "SNAPSHOT",
            }:
                self._put_critical(item)
            elif not self.visual and not self._historical(item, t):
                self.visual = item

    def on_accept(self, item, t_accept):
        with self.lock:
            if item is not self.inflight:
                raise ValueError("Unknown in-flight frame")
            self.inflight = None
            item.submit_ms = t_accept
            item.historical = self._historical(item, t_accept)
            if item.action_ids:
                self.action = None
            if item.generation == self.generation and item.reasons & {"FIRST", "REBUILD"}:
                self.baseline_pending = False
            if not item.historical:
                self.B, self.last_fresh = item.views, t_accept
                self.baseline_time = item.capture_ms
                self.candidates.clear()
                self.background = None
                self.visual = None
                self.heartbeat = False
            self._record(
                "submit",
                frame_id=item.frame_id,
                capture_ms=item.capture_ms,
                submit_ms=t_accept,
                present_ms=item.present_ms,
                deadline=item.deadline,
                historical=item.historical,
                reasons=sorted(item.reasons),
                action_ids=item.action_ids,
            )

    def on_frame(
        self,
        frame,
        t_capture,
        *,
        frame_id=None,
        payload=None,
        present_ms=None,
        layout_id=None,
        force=None,
        dispatch=True,
    ):
        """Offer a luma plane, Views, or (packed RGB, width, height). Accept returned items explicitly."""
        start = time.perf_counter_ns()
        with self.lock:
            if self.closed:
                raise RuntimeError("Sampler closed")
            t = t_capture
            if frame_id is not None and frame_id in self.source_ids:
                # The capture time of a retried source frame is immutable.
                for queued in (self.inflight, self.visual, self.feedback, *self.critical):
                    if queued and queued.frame_id == frame_id and force:
                        queued.reasons.add(force)
                return self.try_dispatch(t) if dispatch else None
            self.sequence += 1
            self.snapshot_requested = False
            if frame is None or (self.last_capture is not None and t < self.last_capture):
                self.record_gap(t)
                return None
            if isinstance(frame, Views):
                v = replace(frame)
            elif isinstance(frame, tuple):
                v = self.builder.from_rgb(*frame, layout_id)
            else:
                v = Views(bytes(frame), layout=(W, H, layout_id))
            _validate(v.luma, v.luma, v.valid, v.valid)
            if not isinstance(frame, tuple):
                v.valid = rg.intersection(v.valid, self.builder.masks_for(W, H))
            if frame_id is not None:
                self.source_ids.add(frame_id)
            self.current_id = self.sequence if frame_id is None else frame_id
            self.current_offered = False
            if not any(v.valid):
                v.hp = None
                v.similarities = {}
                v.patches = {}
                v.dark = None
            if self.P is not None and self.layout_id != v.layout:
                self._reset()
            self.layout_id = v.layout
            obs = self.observation = Observation()
            if self.last_capture is not None and t - self.last_capture > self.gap_threshold_ms:
                self.record_gap(t)
                obs.source_gap = True
            edges = set()
            if self.B is None and not self.baseline_pending:
                edges.add("FIRST" if self.generation == 1 else "REBUILD")
                self.baseline_pending = True
            normal = self._observe(v, t, obs, edges)
            reasons = edges | normal
            if force:
                reasons.add(force)
            due = t
            actions = ()
            if self._action_due(t):
                actions = (self.action[0],)
                due = self.action[1]
                reasons.add("ACTION_FEEDBACK")
            if self._elapsed(t) >= 2500:
                self.heartbeat = True
                reasons.add("HEARTBEAT")
            self.P, self.last_capture = v, t
            if reasons:
                item = Item(
                    self.current_id,
                    t,
                    v,
                    reasons,
                    due,
                    self.generation,
                    obs,
                    actions,
                    payload,
                    present_ms=present_ms,
                )
                self.current_offered = True
                self._offer(item, bool(edges), normal or force)
            elif self.visual:
                self._record("cancel", frame_id=self.visual.frame_id)
                self.visual = None
            result = self.try_dispatch(t) if dispatch else None
            obs.gate_ms = (time.perf_counter_ns() - start) / 1e6
            if obs.gate_ms >= 5:
                self._record("gate_overrun", gate_ms=obs.gate_ms, capture_ms=t)
            return result

    def pin_current(self, reason, payload=None):
        with self.lock:
            if self.P is None or self.inflight or self.current_offered:
                return None
            self.current_offered = True
            item = Item(
                self.current_id,
                self.last_capture,
                self.P,
                {reason},
                self.last_capture,
                self.generation,
                self.observation,
                payload=payload,
            )
            self._offer(item, False, True)
            return self.try_dispatch(self.last_capture)
