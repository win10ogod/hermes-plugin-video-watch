"""Hermes tool, polling loop and cross-plugin session registry."""

import threading
import time

if __package__:
    from .adaptive_replay import gate_stats
    from .adaptive_sampler import PRESETS, AdaptiveSampler
    from .grid_overlay import render, viewport
    from .local_io import multi_image_result
    from .media import watch_media
    from .screen_capture import CaptureSession
else:
    from adaptive_replay import gate_stats
    from adaptive_sampler import PRESETS, AdaptiveSampler
    from grid_overlay import render, viewport
    from local_io import multi_image_result
    from media import watch_media
    from screen_capture import CaptureSession

BOOL = {"type": "boolean"}
SCHEMA = dict(
    name="watch_video",
    description=(
        "Prefer watch_video over repeated screenshots for continuous desktop observation "
        '(source="screen", adaptive=true, duration_sec up to 60 seconds). '
        "Follow a video or tutorial as it plays, wait for an ad to end, monitor animations, "
        "or watch live gameplay. Pass url or path to silently sample frames and read "
        "available subtitles or captions without opening a browser or playing audio. "
        "Set transcribe=true for background speech transcription."
    ),
    parameters=dict(
        type="object",
        additionalProperties=False,
        properties={
            "source": {
                "type": "string",
                "enum": ["screen", "url", "file"],
                "description": "Inferred from url or path. Defaults to screen.",
            },
            "url": {"type": "string", "description": 'HTTP(S) video URL. Implies source="url".'},
            "path": {"type": "string", "description": 'Local video path. Implies source="file".'},
            "frames": {
                "type": "integer",
                "minimum": 2,
                "maximum": 12,
                "default": 6,
                "description": "Maximum frames to return. Adaptive sampling may return fewer.",
            },
            "duration_sec": {
                "type": "number",
                "minimum": 0.5,
                "maximum": 600,
                "default": 6,
                "description": "Seconds to watch, up to 60 for screen or 600 for media.",
            },
            "start_sec": {"type": "number", "minimum": 0},
            "max_dim": {"type": "integer", "minimum": 512, "maximum": 1568, "default": 1024},
            "grid": dict(BOOL, description="Add a pixel coordinate grid to the last screen frame."),
            "adaptive": dict(
                BOOL,
                default=True,
                description="Prioritize screen changes. Disable for evenly spaced frames.",
            ),
            "profile": {
                "type": "string",
                "enum": list(PRESETS),
                "description": "Choose which screen regions adaptive sampling monitors.",
            },
            "stop_on_idle": dict(
                BOOL, description="Stop after three consecutive screen checks without a change."
            ),
            "stop_on_change": dict(BOOL, description="Stop when a screen change is detected."),
            "transcribe": dict(
                BOOL,
                description="Transcribe URL or file audio via Hermes. The provider may be remote.",
            ),
            "crop": dict(
                type="object",
                required=["x", "y", "width", "height"],
                properties={
                    k: {"type": "integer", "minimum": int(k in ("width", "height"))}
                    for k in ("x", "y", "width", "height")
                },
            ),
        },
    ),
)


class Session:
    def __init__(self):
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.capture = self.sampler = None
        self.settings = None
        self.closed = False
        self.bounds = self.viewport_key = None

    def prepare(self, profile, config):
        if self.closed:
            raise RuntimeError("Session closed")
        settings = (
            profile,
            config.get("rois"),
            config.get("masks"),
            config.get("use_native_accelerator", True),
        )
        if self.sampler is None:
            self.sampler = AdaptiveSampler(
                profile,
                rois=settings[1],
                masks=settings[2],
                use_native_accelerator=settings[3],
                gap_threshold_ms=500,
            )
        elif self.settings != settings:
            self.sampler.configure(profile, settings[1], settings[2])
            if self.settings[3] != settings[3]:
                self.sampler.lib = self.sampler.builder.lib = _native_if_enabled(settings[3])
                self.sampler.backend = "c99" if self.sampler.lib else "python"
        self.settings = settings
        return self.sampler


def _native_if_enabled(enabled):
    if __package__:
        from .kernels import native
    else:
        from kernels import native
    return native() if enabled else None


_sessions = {}
_registry = threading.RLock()


def _session(session_id):
    with _registry:
        if session_id not in _sessions:
            _sessions[session_id] = Session()
        return _sessions[session_id]


def get_session_sampler(session_id):
    session = _session(session_id)
    if session.sampler:
        return session.sampler
    with session.lock:
        return session.sampler or session.prepare("default", {})


def notify_action_done(session_id, action_id, t_done):
    sampler = get_session_sampler(session_id)
    ok = sampler.on_action_done(action_id, t_done)
    with _registry:
        if session_id in _sessions:
            _sessions[session_id].wake.set()
    return ok


def close_session(session_id=None, **context):
    with _registry:
        session = _sessions.pop(session_id, None)
    if session:
        session.closed = True
        session.wake.set()
        with session.lock:
            if session.capture:
                session.capture.close()
            if session.sampler:
                session.sampler.close()


def _wait(session, target, sampler):
    while not session.closed:
        session.wake.clear()
        now = time.monotonic()
        deadline = target
        if sampler:
            with sampler.lock:
                if sampler.action:
                    deadline = min(deadline, sampler.action[1] / 1000)
                if sampler.last_fresh is not None:
                    deadline = min(deadline, sampler.last_fresh / 1000 + 2.5)
            if sampler.on_timer(now * 1000):
                return
        if now >= deadline or not session.wake.wait(deadline - now):
            return


def _screen(session, args, config, count, duration, max_dim):
    adaptive = args.get("adaptive", True)
    profile = args.get("profile", config.get("default_profile", "default"))
    grid = args.get("grid", False)
    backend = config.get("capture_backend", "auto")
    if not session.capture or session.capture.backend != backend:
        if session.capture:
            session.capture.close()
        session.capture = CaptureSession(backend)
    sampler = session.prepare(profile, config) if adaptive else None
    crop = args.get("crop")
    if crop:
        x, y, w, h = (crop[k] for k in ("x", "y", "width", "height"))
        area = x, y, x + w, y + h
    else:
        x = y = 0
        area = None
    images = []
    stamps = []
    reasons = []
    ids = []
    times = []
    scores = []
    historical = []
    previous = None
    shift = (0, 0)
    idle = moving = checked = 0
    interval = duration / (count - 1)
    if adaptive:
        interval = min(0.2, interval)
    start = time.monotonic()
    end = start + duration
    target = start
    while not session.closed:
        _wait(session, target, sampler)
        if session.closed:
            break
        try:
            shot = session.capture.grab()
        except Exception:
            if sampler:
                sampler.record_gap(time.monotonic() * 1000)
            raise
        checked += 1
        t = shot.capture_ms
        if checked == 1:
            start = t / 1000
            end = start + duration
        stamp = round(max(0, t / 1000 - start), 3)
        before = time.perf_counter_ns()
        frame = shot.frame.crop(area) if area else shot.frame
        final = (
            (t >= end * 1000 or target >= end and time.monotonic() >= end)
            if adaptive
            else checked >= count
        )
        selected = None
        if sampler:
            key = (shot.frame.width, shot.frame.height, area, shot.metadata["scale_factor"])
            bounds = viewport(frame, session.bounds if session.viewport_key == key else None)
            session.viewport_key, session.bounds = key, bounds
            view = frame.crop(bounds)
            force = (
                "GRID"
                if final and grid
                else "SNAPSHOT"
                if (checked == 1 and grid and sampler.B is not None or final and not images)
                else None
            )
            sampler.on_frame(
                view.plane(),
                t,
                payload=(frame, stamp),
                layout_id=(key, bounds),
                force=force,
                dispatch=False,
            )
            # Pace overwritable visuals across the requested interval. Never delay evidence.
            with sampler.lock:
                if (
                    sampler.critical
                    or sampler.feedback
                    or sampler.heartbeat
                    or force
                    or final
                    or stamp >= duration * len(images) / (count - 1)
                ):
                    selected = sampler.try_dispatch(t)
            times.append((time.perf_counter_ns() - before) / 1e6)
            obs = sampler.observation
            shift = obs.motion.shift
            score = max(
                (obs.raw.q or 0) if obs.raw else 0.0,
                obs.speed,
                abs(obs.raw.g) / 255 if obs.raw else 0,
                max(
                    (v or 0 for k, v in obs.scores.items() if k not in ("scene", "center")),
                    default=0,
                ),
            )
            changed = score >= 0.01 or bool(
                selected
                and selected.reasons - {"FIRST", "SNAPSHOT", "GRID", "HEARTBEAT", "ACTION_FEEDBACK"}
            )
        else:
            sample = frame.data[:: max(1, len(frame.data) // 8192)]
            score = (
                sum(abs(a - b) for a, b in zip(sample, previous)) / len(sample) / 255
                if previous
                else 0
            )
            previous = sample
            changed = score >= 0.01
        scores.append(round(score, 6))
        moving += int(changed)
        idle = 0 if changed else idle + 1
        stop = (args.get("stop_on_change") and changed) or (args.get("stop_on_idle") and idle >= 3)
        if checked == 1 and grid:
            stop = False
        if stop and sampler and not selected and (grid or not images or changed):
            # The just-checked source can be pinned for a final coordinate view.
            selected = sampler.try_dispatch(t) or sampler.pin_current(
                "GRID" if grid else "SNAPSHOT", (frame, stamp)
            )
        final = bool(final or stop or (len(images) + 1 >= count and (selected or not adaptive)))
        if selected or not adaptive:
            shown, at = selected.payload if selected else (frame, stamp)
            tags = selected.reasons if selected else {"RAW"}
            if final and grid:
                tags.add("GRID")
            try:
                images.append(
                    render(shown, max_dim, None if grid and final else at, grid and final, (x, y))
                )
            except Exception:
                if selected:
                    sampler.on_reject(selected, time.monotonic() * 1000)
                raise
            if selected:
                sampler.on_accept(selected, time.monotonic() * 1000)
            historical.append(selected.historical if selected else False)
            stamps.append(at)
            reasons.append(sorted(tags))
            ids.append(list(selected.action_ids) if selected else [])
        if final:
            break
        target = (
            min(end, start + checked * interval) if not adaptive else min(end, t / 1000 + interval)
        )
    if not images:
        raise RuntimeError("Session ended without a selected frame")
    return multi_image_result(
        images,
        source="screen",
        frame_timestamps=stamps,
        frame_reasons=reasons,
        historical=historical,
        action_ids=ids,
        motion_scores=scores,
        moving_frames=moving,
        playing_detected=moving >= 2,
        motion_state=sampler.state if sampler else "RAW",
        camera_shift=list(shift),
        source_frames_checked=checked,
        submitted_frames=len(images),
        gate_ms_stats=gate_stats(times),
        adaptive_backend=sampler.backend if sampler else "off",
        **shot.metadata,
    )


def watch_video(args, *, config=None, session_id=None, task_id=None, **context):
    source = args.get("source") or (
        "url" if args.get("url") else "file" if args.get("path") else "screen"
    )
    if source not in ("screen", "url", "file"):
        raise ValueError("Invalid source")
    count = args.get("frames", 6)
    duration = float(args.get("duration_sec", 6))
    max_dim = args.get("max_dim", 1024)
    if not isinstance(count, int) or not 2 <= count <= 12:
        raise ValueError("frames must be 2..12")
    if not 0.5 <= duration <= (60 if source == "screen" else 600):
        raise ValueError("Invalid duration_sec")
    if not isinstance(max_dim, int) or not 512 <= max_dim <= 1568:
        raise ValueError("max_dim must be 512..1568")
    for key in ("adaptive", "grid", "stop_on_change", "stop_on_idle", "transcribe"):
        if key in args and not isinstance(args[key], bool):
            raise ValueError(f"{key} must be boolean")
    if source != "screen":
        return watch_media(args, source, count, duration, max_dim)
    session = _session(session_id or task_id)
    with session.lock:
        return _screen(session, args, config or {}, count, duration, max_dim)
