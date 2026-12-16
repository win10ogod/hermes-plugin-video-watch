"""Normalized ROI layouts, masked RGB acquisition and HUD features."""

from dataclasses import dataclass, field
from math import ceil

if __package__:
    from .kernels import VALID, H, W, reduce_rgb
else:
    from kernels import VALID, H, W, reduce_rgb


@dataclass(frozen=True)
class ROI:
    rect: tuple
    w: float
    theta: float

    def score(self, d):
        return self.w * d / self.theta if d is not None else None


def calibrate(roi, idle_d):
    """Return a trial ROI using Page 3's 99.5th percentile of independent idle D."""
    values = sorted(value for value in idle_d if value is not None)
    if not values:
        raise ValueError("Calibration needs at least one valid observation")
    q = values[ceil(0.995 * len(values)) - 1]
    return ROI(roi.rect, roi.w, max(roi.theta, 1.1 * roi.w * q))


SCENE = ROI((0, 0, 1, 1), 0.70, 0.24)
CENTER = ROI((1 / 3, 1 / 3, 2 / 3, 2 / 3), 1.20, 0.30)
DEFAULT = dict(scene=SCENE, center=CENTER)
FPS = dict(
    DEFAULT,
    hp=ROI((0.03, 0.86, 0.28, 0.94), 1.50, 0.03),
    popup=ROI((0.25, 0.22, 0.75, 0.72), 1.30, 0.26),
    skills=ROI((0.52, 0.83, 0.74, 0.97), 1.20, 0.24),
    crosshair=ROI((0.49, 0.48, 0.51, 0.52), 0, 1),
    ignore=ROI((5 / 6, 0, 1, 1 / 9), 0, 1),
)
PRESETS = {
    "default": DEFAULT,
    "fps": FPS,
    "honkai3": dict(
        DEFAULT,
        hp=ROI((0.36, 0.90, 0.64, 0.96), 1.50, 0.03),
        skills=ROI((0.74, 0.74, 0.97, 0.96), 1.20, 0.24),
        popup=FPS["popup"],
        ignore=ROI((0.84, 0, 1, 0.12), 0, 1),
    ),
}


def rect(value):
    l, t, r, b = map(float, value)
    if not (0 <= l < r <= 1 and 0 <= t < b <= 1):
        raise ValueError("Expected a normalized nonempty rectangle")
    return l, t, r, b


def pixels(bounds, w, h):
    return tuple(ceil(i * j) for i, j in zip(bounds, (w, h, w, h)))


def layout(profile, overrides):
    regions = PRESETS[profile].copy()
    for key, spec in (overrides or {}).items():
        if spec is None:
            regions.pop(key, None)
            continue
        if isinstance(spec, ROI):
            item = spec
        else:
            if not isinstance(spec, dict):
                spec = {"rect": spec}
            base = regions.get(key, FPS.get(key))
            if base is None:
                raise ValueError(f"Unknown ROI {key}")
            item = ROI(
                rect(spec.get("rect", base.rect)),
                float(spec.get("w", base.w)),
                float(spec.get("theta", base.theta)),
            )
        if item.theta <= 0 or item.w < 0:
            raise ValueError("Invalid weight or threshold")
        rect(item.rect)
        regions[key] = item
    return regions


def valid_map(w, h, masks):
    if not masks:
        return None
    buf = bytearray([1]) * (w * h)
    for item in masks:
        if isinstance(item, dict) and "rect" in item:
            item = item["rect"]
        if isinstance(item, (bytes, bytearray, dict)):
            data = item if not isinstance(item, dict) else item["bitmap"]
            sw, sh = (w, h) if not isinstance(item, dict) else (item["width"], item["height"])
            if sw <= 0 or sh <= 0 or len(data) != sw * sh:
                raise ValueError("Wrong bitmap mask dimensions")
            for y in range(h):
                offset = y * sh // h * sw
                for x in range(w):
                    if data[offset + x * sw // w]:
                        buf[y * w + x] = 0
        else:
            x, y, r, b = pixels(rect(item), w, h)
            for row in range(y, b):
                buf[row * w + x : row * w + r] = bytes(r - x)
    return bytes(buf)


def intersection(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return (int.from_bytes(a, "little") & int.from_bytes(b, "little")).to_bytes(len(a), "little")


@dataclass(frozen=True)
class Patch:
    rgb: bytes
    valid: bytes
    width: int
    height: int

    def __post_init__(self):
        if (
            len(self.valid) != self.width * self.height
            or len(self.rgb) != len(self.valid) * 3
            or min(self.width, self.height) <= 0
        ):
            raise ValueError("Invalid RGB patch")


@dataclass
class Views:
    luma: bytes = field(repr=False)
    valid: bytes = field(default=VALID, repr=False)
    layout: object = (W, H)
    patches: dict = field(default_factory=dict)
    hp: float | None = None
    similarities: dict = field(default_factory=dict)
    dark: float | None = None


def default_foreground(r, g, b):
    return max(r, g) >= 90 and max(r, g) > 1.25 * b and max(r, g) > 1.2 * min(r, g)


def hp_fraction(patch, predicate=default_foreground, lib=None):
    """Any fully obscured column makes the bar length uncertain."""
    if lib and predicate is default_foreground and (patch.width, patch.height) == (128, 12):
        value = lib.vw_hp(patch.rgb, patch.valid)
        return value if value >= 0 else None
    w = patch.width
    length = 0
    for col in range(w):
        count = hits = 0
        for i in range(col, len(patch.valid), w):
            if patch.valid[i]:
                count += 1
                hits += bool(predicate(*patch.rgb[i * 3 : i * 3 + 3]))
        if not count:
            return None
        if length == col and 2 * hits > count:
            length += 1
    return length / w


def similarity(patch, template):
    if isinstance(template, Patch):
        mask = intersection(patch.valid, template.valid)
        template = template.rgb
    else:
        mask = patch.valid
    if len(template) != len(patch.rgb):
        raise ValueError("Template must match the RGB patch dimensions")
    total = n = 0
    for i, ok in enumerate(mask):
        if ok:
            j = i * 3
            total += sum(abs(patch.rgb[k] - template[k]) for k in (j, j + 1, j + 2))
            n += 3
    return 1 - total / (255 * n) if n else None


def local_structure(a, b, lib=None):
    """Local contrast-structure loss plus local brightness on small RGB patches."""
    if (a.width, a.height) != (b.width, b.height):
        return None
    mask = intersection(a.valid, b.valid)
    if lib:
        value = lib.vw_local(a.rgb, b.rgb, mask, a.width, a.height)
        return value if value >= 0 else None
    peak = None
    for row in range(0, a.height, 6):
        for col in range(0, a.width, 8):
            ids = [
                i
                for r in range(row, min(row + 6, a.height))
                for i in range(r * a.width + col, r * a.width + min(col + 8, a.width))
                if mask[i]
            ]
            if len(ids) < 24:
                continue
            n = len(ids)
            losses = []
            for c in range(3):
                x = [a.rgb[i * 3 + c] for i in ids]
                y = [b.rgb[i * 3 + c] for i in ids]
                mx, my = sum(x) / n, sum(y) / n
                var = (sum(v * v for v in x) + sum(v * v for v in y)) / n - mx * mx - my * my
                cov = sum(u * v for u, v in zip(x, y)) / n - mx * my
                cs = (2 * cov + 58.5225) / (var + 58.5225)
                losses.append(0.8 * min(1, max(0, 1 - cs)) + 0.2 * min(1, abs(mx - my) / 32))
            peak = max(peak or 0, max(losses))
    return peak


class ViewBuilder:
    def __init__(
        self,
        regions,
        masks,
        lib,
        templates=None,
        hp_predicate=default_foreground,
        hp_anchor=None,
        skill_slots=3,
    ):
        self.regions, self.lib = regions, lib
        self.masks = list(masks or [])
        if "ignore" in regions:
            self.masks.append(regions["ignore"].rect)
        self.fixed = [regions[k].rect for k in ("hp", "skills", "crosshair") if k in regions]
        self.templates = templates or {}
        self.hp_predicate, self.hp_anchor = hp_predicate, hp_anchor
        self.slots = skill_slots
        self.size = None
        self.scene_mask = valid_map(W, H, self.fixed)
        self.popup_mask = valid_map(W, H, [regions["popup"].rect]) if "popup" in regions else None

    def masks_for(self, w, h):
        if self.size != (w, h):
            self.global_valid = valid_map(w, h, self.masks)
            self.size = (w, h)
        return self.global_valid

    def from_rgb(self, rgb, w, h, layout_id=None):
        if min(w, h) < 1 or max(w, h) > 100000 or len(rgb) != w * h * 3:
            raise ValueError("Invalid RGB frame")
        rgb = bytes(rgb)
        valid = self.masks_for(w, h)
        luma, mask = reduce_rgb(rgb, valid, w, (0, 0, w, h), (W, H), 1, self.lib)
        view = Views(luma, mask, (w, h, layout_id))
        for key, size in (("hp", (128, 12)), ("popup", (64, 32)), ("skills", (40, 40))):
            if key not in self.regions or not self.regions[key].w:
                continue
            x, y, r, b = pixels(self.regions[key].rect, w, h)
            slots = self.slots if key == "skills" else 1
            for slot in range(slots):
                name = f"skills.{slot}" if key == "skills" else key
                left, right = x + (r - x) * slot // slots, x + (r - x) * (slot + 1) // slots
                if left >= right or y >= b:
                    continue
                color, m = reduce_rgb(rgb, valid, w, (left, y, right, b), size, 3, self.lib)
                if key == "skills":
                    m = intersection(m, valid_map(*size, [(0.25, 0.25, 0.75, 0.75)]))
                elif key == "popup":
                    m = intersection(m, valid_map(*size, [(0.19, 0.25, 0.88, 0.75)]))
                patch = Patch(color, m, *size)
                view.patches[name] = patch
                if key == "hp":
                    if self.hp_anchor is None or self.hp_anchor(patch):
                        view.hp = hp_fraction(patch, self.hp_predicate, self.lib)
                        # Without an anchor a blank ROI carries no proof of a depleted bar.
                        if self.hp_anchor is None and view.hp == 0 and max(patch.rgb) <= 8:
                            view.hp = None
                elif name in self.templates:
                    view.similarities[name] = similarity(patch, self.templates[name])
        return view
