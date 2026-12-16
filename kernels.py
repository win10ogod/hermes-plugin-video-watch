"""Double precision reference kernels and optional, ABI-local C99 equivalents."""

import ctypes as ct
import hashlib
import os
import platform
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from statistics import median

if __package__:
    from .local_io import checked, data_dir, executable
else:
    from local_io import checked, data_dir, executable

W, H = 192, 108
VALID = bytes([1]) * (W * H)


def compiler_options(system):
    if system == "win32":
        return ".dll", ("cl.exe", "clang", "gcc")
    if system == "darwin":
        return ".dylib", ("clang", "cc")
    return ".so", ("cc", "gcc", "clang")


def build_native(directory=None):
    source = Path(__file__).resolve().with_name("adaptive_sampler_native.c")
    tag = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
    suffix, choices = compiler_options(sys.platform)
    root = (Path(directory) if directory else data_dir() / "build").resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"sampler-{platform.machine()}-{ct.sizeof(ct.c_void_p) * 8}-{tag}{suffix}"
    if target.is_file():
        return target
    failures = []
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        dest = Path(tmp) / ("sampler" + suffix)
        for name in choices:
            cc = executable(name)
            if not cc:
                continue
            if name == "cl.exe":
                args = [
                    cc,
                    "/nologo",
                    "/O2",
                    "/LD",
                    "/std:c11",
                    "/fp:precise",
                    source,
                    "/Fe:" + str(dest),
                ]
            else:
                flags = ["-dynamiclib", "-fPIC"] if suffix == ".dylib" else ["-shared"]
                if suffix == ".so":
                    flags.append("-fPIC")
                args = [
                    cc,
                    "-O3",
                    *flags,
                    "-std=c99",
                    "-ffp-contract=off",
                    source,
                    "-o",
                    dest,
                    "-lm",
                ]
            try:
                checked(args, tmp, 60)
                if not target.exists():
                    os.replace(dest, target)
                return target
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                failures.append(str(exc))
    raise RuntimeError("; ".join(failures) or "No C compiler on PATH")


@lru_cache(maxsize=4)
def _library(path):
    lib = ct.CDLL(str(path))
    lib.vw_reduce.argtypes = [ct.c_char_p, ct.c_char_p] + [ct.c_int] * 8 + [ct.c_void_p] * 2
    lib.vw_reduce.restype = None
    lib.vw_hp.argtypes = [ct.c_char_p, ct.c_char_p]
    lib.vw_hp.restype = ct.c_double
    lib.vw_local.argtypes = [ct.c_char_p] * 3 + [ct.c_int] * 2
    lib.vw_local.restype = ct.c_double
    for symbol, extra, ret in [
        ("vw_votes", [ct.POINTER(ct.c_int)], ct.c_int),
        ("vw_blocks", [ct.c_int, ct.c_int, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double)], None),
        ("vw_jitter", [], ct.c_int),
    ]:
        fn = getattr(lib, symbol)
        fn.argtypes = [ct.c_char_p] * 4 + extra
        fn.restype = ret
    return lib


def native():
    try:
        return _library(build_native())
    except (OSError, RuntimeError, subprocess.SubprocessError, AttributeError):
        return None


def _pool(src):
    return [
        (src[i] + src[i + 1] + src[i + W] + src[i + W + 1]) / 4
        for r in range(0, H, 2)
        for i in range(r * W, (r + 1) * W, 2)
    ]


def _search(prev, cur, w, start, u=0, v=0, coarse=True):
    indices = [start + w * r + c for r in range(8) for c in range(8)]
    patch = [prev[i] for i in indices]
    mean = sum(patch) / 64
    if coarse and sum(x * x for x in patch) / 64 - mean * mean < 36:
        return None
    best = second = float("inf")
    rx, ry = (6, 3) if coarse else (1, 1)
    for b in range(v - ry, v + ry + 1):
        for a in range(u - rx, u + rx + 1):
            offset = b * w + a
            other = [cur[i + offset] for i in indices]
            delta = sum(other) / 64 - mean
            error = sum(min(32, abs(x - y + delta)) for x, y in zip(patch, other)) / 64
            if error < best:
                best, second, match = error, best, (a, b)
            elif error < second:
                second = error
    if coarse:
        if abs(match[0]) == 6 or abs(match[1]) == 3 or second - best < 2:
            return None
    elif best > 12:
        return None
    return match


def votes(p, y, pm, ym, lib):
    if lib:
        buf = (ct.c_int * 32)()
        n = lib.vw_votes(p, y, pm, ym, buf)
        return [(buf[i], buf[i + 1]) for i in range(0, 2 * n, 2)]
    a, b = _pool(p), _pool(y)
    out = []
    for row in (16, 40, 68, 92):
        for x in (24, 72, 120, 168):
            if any(
                0 in m[i * W + x - 20 : i * W + x + 20]
                for i in range(row - 14, row + 14)
                for m in (pm, ym)
            ):
                continue
            pair = _search(a, b, 96, (row // 2 - 4) * 96 + x // 2 - 4)
            if pair:
                fine = _search(p, y, W, (row - 4) * W + x - 4, 2 * pair[0], 2 * pair[1], False)
                if fine:
                    out.append(fine)
    return out


def jitter(p, y, pm, ym, lib):
    if lib:
        k = lib.vw_jitter(p, y, pm, ym)
        return k % 3 - 1, k // 3 - 1
    errors = {}
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shift = dy * W + dx
            diff = [
                abs(p[i - shift] - y[i])
                for r in range(2, H, 4)
                for i in range(r * W + 2, (r + 1) * W, 4)
                if ym[i] and pm[i - shift]
            ]
            if diff:
                errors[dx, dy] = sum(diff) / len(diff)
    if errors.get((0, 0)):
        best = min(errors, key=errors.get)
        if errors[best] <= 0.75 * errors[0, 0]:
            return best
    return (0, 0)


def blocks(p, y, pm, ym, dx, dy, lib):
    if lib:
        d = (ct.c_double * 432)()
        result = (ct.c_double * 2)()
        lib.vw_blocks(p, y, pm, ym, dx, dy, d, result)
        return d[:], result[0], result[1]
    terms = {}
    for i in range(432):
        x0, y0 = i % 24 * 8, i // 24 * 6
        sx = sy = xx = yy = xy = n = 0
        for row in range(y0, y0 + 6):
            if not 0 <= row - dy < H:
                continue
            for col in range(x0, x0 + 8):
                j = row * W + col
                k = j - dx - dy * W
                if 0 <= col - dx < W and pm[k] and ym[j]:
                    x, z = p[k], y[j]
                    n += 1
                    sx += x
                    sy += z
                    xx += x * x
                    yy += z * z
                    xy += z * x
        if n >= 24:
            mx, my = sx / n, sy / n
            vx, vy, cov = xx / n - mx * mx, yy / n - my * my, xy / n - mx * my
            terms[i] = (my - mx, (2 * cov + 58.5225) / (vx + vy + 58.5225))
    d = [-1.0] * 432
    if not terms:
        return d, 0, 0
    g = median(delta for delta, _ in terms.values())
    same = 0
    for i, (delta, cs) in terms.items():
        d[i] = 0.8 * min(1, max(0, 1 - cs)) + 0.2 * min(1, abs(delta - g) / 32)
        same += delta * g > 0
    return d, g, same / len(terms)


def reduce_rgb(rgb, valid, stride, box, size, channels, lib):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    ow, oh = size
    if (
        stride < 1
        or not (0 <= left < right <= stride and 0 <= top < bottom)
        or len(rgb) < bottom * stride * 3
        or (valid is not None and len(valid) < bottom * stride)
        or channels not in (1, 3)
        or not 0 < ow <= 192
        or not 0 < oh <= 108
    ):
        raise ValueError("Invalid reduction geometry")
    out = bytearray(ow * oh * channels)
    mask = bytearray(ow * oh)
    if lib:
        lib.vw_reduce(
            rgb,
            valid,
            stride,
            left,
            top,
            width,
            height,
            ow,
            oh,
            channels,
            (ct.c_ubyte * len(out)).from_buffer(out),
            (ct.c_ubyte * len(mask)).from_buffer(mask),
        )
    else:
        for j in range(ow * oh):
            col, row = j % ow, j // ow
            x0, x1 = col * width // ow, (col + 1) * width // ow
            y0, y1 = row * height // oh, (row + 1) * height // oh
            a = b = c = n = 0
            for r in range(y0, max(y0 + 1, y1)):
                i = (r + top) * stride + x0 + left
                for k in range(i, i + max(1, x1 - x0)):
                    if valid is None or valid[k]:
                        a += rgb[3 * k]
                        b += rgb[3 * k + 1]
                        c += rgb[3 * k + 2]
                        n += 1
            if n:
                mask[j] = 1
                if channels == 1:
                    out[j] = (299 * a + 587 * b + 114 * c + 500 * n) // (1000 * n)
                else:
                    out[3 * j : 3 * j + 3] = bytes((s + n // 2) // n for s in (a, b, c))
    return bytes(out), bytes(mask)
