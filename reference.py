"""Reproducible Page 8 data, exercised through the public sampler API."""

if __package__:
    from .adaptive_replay import gate_stats
    from .adaptive_sampler import AdaptiveSampler, Views, compare, estimate_motion
else:
    from adaptive_replay import gate_stats
    from adaptive_sampler import AdaptiveSampler, Views, compare, estimate_motion

FLAT = bytes([100]) * (192 * 108)


def pattern():
    return bytes(
        16 + (73 * x + 151 * y + 47 * x * y + 19 * x * x + 31 * y * y) % 223
        for y in range(108)
        for x in range(192)
    )


def shift(frame, dx=8, mark=False):
    result = bytearray()
    for row in range(108):
        strip = frame[row * 192 : (row + 1) * 192]
        result.extend(bytes([100]) * dx + strip[: 192 - dx])
    if mark:
        for row in range(48, 54):
            for j in range(row * 192 + 88, row * 192 + 104):
                result[j] = 255 - result[j]
    return bytes(result)


def checker(count):
    buf = bytearray(FLAT)
    for y in range(6):
        for x in range(8 * count):
            buf[y * 192 + x] = 40 if (x + y) % 2 else 160
    return bytes(buf)


def clock(native, scenario):
    s = AdaptiveSampler("fps" if scenario == "turn" else "default", use_native_accelerator=native)
    history = {}
    scene = pattern() if scenario == "turn" else FLAT
    end = {"static": 10000, "turn": 240, "action": 2500}[scenario]
    for t in range(0, end + 1, 10):
        frame = FLAT
        if scenario == "turn":
            if t == 20:
                s.on_action_done("click", t)
            if t:
                scene = b"".join(
                    scene[i + 184 : i + 192] + scene[i : i + 184] for i in range(0, len(scene), 192)
                )
            frame = Views(scene, hp=0.8 if t < 150 else 0.6, similarities={"popup": float(t >= 50)})
        if scenario == "action" and t == 2420:
            s.on_action_done("click", t)
        item = s.on_frame(frame, t)
        if item:
            history[t] = sorted(item.reasons)
            s.on_accept(item, t)
    return history


def check_page8(native=True):
    def check(test, value):
        if not test:
            raise AssertionError(value)

    s = AdaptiveSampler(use_native_accelerator=native)
    lib = s.lib
    p = pattern()
    a = []
    for mark in (False, True):
        s = AdaptiveSampler(use_native_accelerator=native)
        s.on_accept(s.on_frame(p, 0), 0)
        item = s.on_frame(shift(p, mark=mark), 10)
        obs = s.observation
        m = obs.motion
        adj = obs.adjacent
        numbers = [round(x, 4) for x in (adj.R, adj.q * 100, adj.center)]
        check((m.votes, m.inliers, m.shift) == (16, 16, (8, 0)), m)
        check(numbers == ([0.8755, 0.4831, 3.5021] if mark else [0, 0, 0]), numbers)
        check((item is not None and "LOCAL_BURST" in item.reasons) == mark, "burst")
        a.append(numbers)
    check(not estimate_motion(FLAT, FLAT, lib=lib).trusted, "uniform")
    flash = compare(FLAT, bytes([130]) * len(FLAT), lib=lib)
    one = compare(FLAT, checker(1), lib=lib)
    two = compare(FLAT, checker(2), lib=lib)
    b = [flash.g, flash.scene, round(max(one.d), 4), one.scene, round(two.scene, 4)]
    check(b == [30, 0, 0.7872, 0, 2.2960], b)
    s = AdaptiveSampler("fps", use_native_accelerator=native)
    s.on_accept(s.on_frame(Views(FLAT, hp=100 / 128), 0), 0)
    scores = []
    for i in range(1, 5):
        f = s.on_frame(Views(FLAT, hp=(100 - i) / 128), 30 * i)
        scores.append(s.observation.scores["hp"])
        check(bool(f) == (i == 4), i)
        check(abs(scores[-1] - 50 * i / 128) < 1e-12, scores)
    schedule = {}
    for name, expected in (
        ("static", [0, 2500, 5000, 7500, 10000]),
        ("turn", [0, 50, 100, 220]),
        ("action", [0, 2500]),
    ):
        schedule[name] = clock(native, name)
        check(list(schedule[name]) == expected, schedule)
    check(
        schedule["turn"][50] == ["POPUP_ON"]
        and schedule["turn"][100] == ["ACTION_FEEDBACK"]
        and schedule["turn"][220] == ["VISUAL"],
        schedule,
    )
    check(schedule["action"][2500] == ["ACTION_FEEDBACK", "HEARTBEAT"], schedule)
    return dict(backend=s.backend, A=a, B=b, hp=scores, C=schedule)


def benchmark(native=True, count=200):
    # Generate the source before timing. First check includes all view initialization.
    p = pattern()
    strips = [p[i : i + 192] for i in range(0, len(p), 192)]
    sampler = AdaptiveSampler("fps", use_native_accelerator=native)
    times = []
    motion_times = []
    rgb_strips = [b"".join(bytes([v]) * 6 for v in row) for row in strips]
    for i in range(count):
        d = (8 * i) % 192
        offset = d * 6
        rgb = b"".join((row[-offset:] + row[:-offset]) * 2 for row in rgb_strips)
        t = i * 10
        item = sampler.on_frame((rgb, 384, 216), t)
        times.append(sampler.observation.gate_ms)
        if sampler.state == "HIGH_MOTION":
            motion_times.append(times[-1])
        if item:
            sampler.on_accept(item, t)
    return dict(
        backend=sampler.backend,
        cold_ms=times[0],
        gate_ms=gate_stats(times),
        high_motion_ms=gate_stats(motion_times),
        source="384x216 RGB, fps profile",
        passed=max(times) < 5,
    )
