"""RGB buffers for judgment. Rendering always works on a separate output."""

import os
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path

if __package__:
    from .kernels import reduce_rgb
    from .local_io import checked, executable
else:
    from kernels import reduce_rgb
    from local_io import checked, executable

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = None


@dataclass(frozen=True)
class RGB:
    data: bytes
    width: int
    height: int

    def __post_init__(self):
        if min(self.width, self.height) < 1 or len(self.data) != 3 * self.width * self.height:
            raise ValueError("Invalid RGB buffer")

    def plane(self):
        return self.data, self.width, self.height

    def crop(self, box):
        l, t, r, b = box
        if not (0 <= l < r <= self.width and 0 <= t < b <= self.height):
            raise ValueError("Crop is outside screen pixels")
        if (l, t, r, b) == (0, 0, self.width, self.height):
            return self
        rows = (self.data[3 * (i * self.width + l) : 3 * (i * self.width + r)] for i in range(t, b))
        return RGB(b"".join(rows), r - l, b - t)

    def pillow(self):
        return Image.frombytes("RGB", (self.width, self.height), self.data)


def decode(source):
    if isinstance(source, RGB):
        return source
    if Image:
        if isinstance(source, Image.Image):
            return RGB(source.convert("RGB").tobytes(), *source.size)
        with Image.open(BytesIO(source) if isinstance(source, bytes) else source) as frame:
            return decode(frame)
    with tempfile.TemporaryDirectory() as d:
        if isinstance(source, bytes):
            path = Path(d) / "source.png"
            path.write_bytes(source)
        else:
            path = source
        ppm = checked(
            [
                ffmpeg(),
                "-v",
                "error",
                "-i",
                path,
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "ppm",
                "-",
            ]
        )
        magic, size, maximum, data = ppm.split(b"\n", 3)
        if magic != b"P6" or maximum != b"255":
            raise ValueError("Invalid ffmpeg RGB output")
        return RGB(data, *map(int, size.split()))


def ffmpeg():
    program = executable("ffmpeg")
    if not program:
        raise RuntimeError("Install ffmpeg for video decoding or image processing without Pillow")
    return program


def viewport(frame, previous=None):
    """Trim symmetric near-black letterboxing. A blackout retains the last geometry."""
    w, h = frame.width, frame.height
    data = frame.data

    def dark(x, y):
        i = 3 * (y * w + x)
        return max(data[i : i + 3]) <= 8

    xx = range(0, w, max(1, w // 48))
    yy = range(0, h, max(1, h // 36))
    if all(dark(x, y) for y in yy for x in xx):
        return previous or (0, 0, w, h)
    a = b = 0
    while b < h // 4 and all(dark(x, b) and dark(x, h - 1 - b) for x in xx):
        b += 1
    while a < w // 4 and all(dark(a, y) and dark(w - 1 - a, y) for y in yy):
        a += 1
    return (a, b, w - a, h - b)


def extract_luma(source, lib=None):
    frame = decode(source)
    w, h = frame.width, frame.height
    return reduce_rgb(frame.data, None, w, (0, 0, w, h), (192, 108), 1, lib)[0]


def font_path():
    choices = [
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/arial.ttf",
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/System/Library/Fonts/Helvetica.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
    ]
    return next((str(path) for path in choices if path.is_file()), None)


def _overlays(width, height, scale, stamp, grid, origin):
    if grid:
        for axis, limit in enumerate((width, height)):
            start = origin[axis]
            for n in range((-start) % 100, limit, 100):
                label = n + start
                major = label % 200 == 0
                pos = round(n * scale)
                yield ("line", axis, pos, major)
                if major:
                    yield (
                        "label",
                        pos + 2 if axis == 0 else 2,
                        2 if axis == 0 else pos + 2,
                        str(label),
                    )
    if stamp is not None:
        yield ("label", 6, max(0, round(height * scale) - 27), f"+{stamp:.1f}s")


def _draw(img, decorations):
    w, h = img.size
    draw = ImageDraw.Draw(img, "RGBA")
    path = font_path()
    try:
        font = ImageFont.truetype(path, 14) if path else ImageFont.load_default()
    except OSError:
        font = ImageFont.load_default()
    for kind, a, b, c in decorations:
        if kind == "line":
            draw.line((b, 0, b, h) if a == 0 else (0, b, w, b), (30, 225, 245, 175 if c else 85))
        else:
            draw.rectangle((a, b, a + draw.textlength(c, font=font) + 6, b + 20), (6, 16, 26, 205))
            draw.text((a + 3, b + 1), c, font=font, fill="white")


@lru_cache(maxsize=8)
def _grid_overlay(w, h, width, height, origin):
    """Shared read-only layer. Coordinates refer to the unscaled screenshot."""
    overlay = Image.new("RGBA", (w, h))
    scale = max(w, h) / max(width, height)
    _draw(overlay, _overlays(width, height, scale, None, True, origin))
    return overlay


def render(frame, max_dim=1024, stamp=None, grid=False, origin=(0, 0)):
    scale = min(1, max_dim / max(frame.width, frame.height))
    w, h = [max(1, round(n * scale)) for n in (frame.width, frame.height)]
    if Image:
        img = frame.pillow()
        if img.size != (w, h):
            img = img.resize((w, h), Image.Resampling.LANCZOS)
        if grid:
            overlay = _grid_overlay(w, h, frame.width, frame.height, tuple(origin))
            img.paste(overlay, (0, 0), overlay)
        if stamp is not None:
            _draw(img, _overlays(frame.width, frame.height, scale, stamp, False, origin))
        output = BytesIO()
        img.save(output, "JPEG", quality=86)
        return output.getvalue()
    decorations = list(_overlays(frame.width, frame.height, scale, stamp, grid, origin))
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "source.ppm"
        path.write_bytes(f"P6\n{frame.width} {frame.height}\n255\n".encode() + frame.data)
        scale_filter = [f"scale={w}:{h}"]
        box_filters = list(scale_filter)
        full_filters = list(scale_filter)
        for kind, a, b, c in decorations:
            if kind == "line":
                bounds = f"{b}:0:1:ih" if a == 0 else f"0:{b}:iw:1"
                f = f"drawbox={bounds}:cyan@{0.7 if c else 0.35}:fill"
                box_filters.append(f)
                full_filters.append(f)
            else:
                full_filters.append(
                    f"drawtext=text='{c}':x={a}:y={b}:fontsize=14:fontcolor=white:box=1:boxcolor=black@0.8"
                )
        candidates = [full_filters]
        if box_filters != full_filters:
            candidates.append(box_filters)
        if scale_filter != box_filters:
            candidates.append(scale_filter)
        last_error = None
        for filters in candidates:
            try:
                return checked(
                    [
                        ffmpeg(),
                        "-v",
                        "error",
                        "-i",
                        path,
                        "-vf",
                        ",".join(filters),
                        "-frames:v",
                        "1",
                        "-q:v",
                        "3",
                        "-f",
                        "image2pipe",
                        "-vcodec",
                        "mjpeg",
                        "-",
                    ]
                )
            except RuntimeError as exc:
                last_error = exc
        raise last_error
