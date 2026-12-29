"""Read series out of figures that are embedded as images (Phase 2, pixel tracing).

About two thirds of the figures in Brandon's papers are bitmaps, so there are no vector paths to read:
FigLift renders the boxed area and works on its pixels. All results are still returned in PDF page
coordinates (points, origin top-left), like everything else in FigLift.

Steps
-----
1. **Render** the box (:func:`render_region`, 4 pixels per point by default).
2. **Plot area**: the axes box is found from long dark horizontal and vertical lines (the frame); only
   pixels inside it are traced, so tick labels, axis titles and the frame itself never become data.
3. **Colours** (:func:`dominant_colors`): the inks used inside the plot area, clustered in CIELAB with
   anti-aliasing blends (a colour faded towards the white paper) folded into their parent colour.
4. **Colour mask**: a pixel belongs to a colour when it lies on the line between the paper colour and
   that colour (any amount of anti-aliasing) within a tolerance; its position along that line is its
   *coverage*, used for sub-pixel centres.
5. **Clean-up**: legend samples (a short line or a single marker with text right next to it) are
   dropped; for black/grey, text and straight frame/grid lines are removed as well.
6. **Markers** become one point per symbol (bounding-box centre, which is where plotting programs put
   the data point; hollow symbols are filled first; overlapping symbols are split). **Lines** are
   followed column by column with continuity, and crossings are bridged
   (:mod:`figlift.extract.crossings`): bridged points are flagged ``filled``.
7. **Line output** (:func:`_polyline_out`): smoothed and thinned, then steps back in x left by the walk
   are removed (:func:`_forward_x`; real turn-backs such as loops stay), and every filled point is put
   exactly on the straight line between the nearest clean points before and after it
   (:func:`_fill_on_secant`).

8. **Error bars** (:mod:`figlift.extract.raster_errors`) are looked for on every marker, in its own colour
   and in black/grey; the bars are then erased and the markers located once more without them.

Numbers come from geometry only. Every candidate is shown over the figure for review before it becomes a
series (see :func:`figlift.extract.base.accept`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from ..core.calibration import Calibration
from ..core.model import ErrorBars
from ..pdf.document import PdfDocument
from . import crossings as cx
from .base import LINE, MARKERS, RASTER, Candidate
from .raster_errors import Bars, Ink, bar_pixels, find_bars, outline_width

DEFAULT_SCALE = 4.0          # render resolution, pixels per point
AUTO = "auto"
INK_DIST = 80.0              # RGB distance from the paper above which a pixel counts as ink
MAX_PIXELS = 4_000_000       # renders are scaled down to stay under this many pixels
DEFAULT_STEP_PT = 2.0        # lines: at most this far between output points (points)
SIMPLIFY_PT = 0.05           # lines: drop points closer than this to the simplified curve (points)
GAP_PT = 4.0                 # lines: a jump longer than this between traced points is a gap, not filled in
BACK_STEP_PT = 3.0           # lines: a step back in x shorter than this is tracing noise and is removed


# ---------------------------------------------------------------------- colour helpers
def hex_to_rgb(color: str) -> np.ndarray:
    s = color.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    return np.array([int(s[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


def rgb_to_hex(rgb) -> str:
    r, g, b = (int(round(min(255.0, max(0.0, float(v))))) for v in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


_SRGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                         [0.2126729, 0.7151522, 0.0721750],
                         [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])
_LIN_LUT = np.where(np.arange(256) / 255.0 <= 0.04045, np.arange(256) / 255.0 / 12.92,
                    ((np.arange(256) / 255.0 + 0.055) / 1.055) ** 2.4)


def rgb_to_lab(rgb) -> np.ndarray:
    """sRGB (0-255, any shape ...x3) -> CIELAB (D65), float32."""
    arr = np.asarray(rgb)
    if arr.dtype == np.uint8:
        lin = _LIN_LUT[arr]
    else:
        c = np.clip(arr.astype(np.float64) / 255.0, 0, 1)
        lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = (lin @ _SRGB_TO_XYZ.T) / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    lab = np.empty(f.shape, dtype=np.float32)
    lab[..., 0] = 116.0 * f[..., 1] - 16.0
    lab[..., 1] = 500.0 * (f[..., 0] - f[..., 1])
    lab[..., 2] = 200.0 * (f[..., 1] - f[..., 2])
    return lab


_NAMED = [("black", "#000000"), ("grey", "#808080"), ("grey", "#a0a0a0"), ("grey", "#606060"),
          ("red", "#d62728"), ("red", "#ff0000"), ("red", "#c00000"), ("dark red", "#8b0000"),
          ("orange", "#ff7f0e"), ("orange", "#ffa500"), ("yellow", "#ffd700"), ("yellow", "#f0e442"),
          ("olive", "#bcbd22"), ("olive", "#808000"), ("green", "#2ca02c"), ("green", "#00a000"),
          ("green", "#009e73"), ("dark green", "#006400"), ("teal", "#008080"), ("cyan", "#17becf"),
          ("cyan", "#00bfff"), ("blue", "#1f77b4"), ("blue", "#0000ff"), ("blue", "#0072b2"),
          ("light blue", "#56b4e9"), ("navy", "#000080"), ("purple", "#9467bd"), ("purple", "#800080"),
          ("magenta", "#ff00ff"), ("pink", "#e377c2"), ("pink", "#cc79a7"), ("brown", "#8c564b"),
          ("brown", "#a0522d")]
_NAMED_LAB = rgb_to_lab(np.array([hex_to_rgb(h) for _, h in _NAMED]))


def color_name(color: str) -> str:
    """Plain colour name ("blue", "orange", "black", ...) closest to a "#RRGGBB" colour."""
    lab = rgb_to_lab(hex_to_rgb(color)[None, :])[0]
    d = np.linalg.norm(_NAMED_LAB - lab, axis=1)
    return _NAMED[int(np.argmin(d))][0]


def _is_neutral(rgb) -> bool:
    lab = rgb_to_lab(np.asarray(rgb, float)[None, :])[0]
    return math.hypot(float(lab[1]), float(lab[2])) < 12.0


class ColorShare(NamedTuple):
    """A colour used in the figure and the fraction of the plot area it covers.

    Unpacks like ``(color, fraction)``. ``is_neutral`` marks black and greys, ``is_dark`` black/near-black:
    those are usually axes, text or frames, so treat them with care.
    """

    color: str
    fraction: float

    @property
    def lab(self) -> np.ndarray:
        return rgb_to_lab(hex_to_rgb(self.color)[None, :])[0]

    @property
    def is_neutral(self) -> bool:
        lab = self.lab
        return math.hypot(float(lab[1]), float(lab[2])) < 12.0

    @property
    def is_dark(self) -> bool:
        return self.is_neutral and float(self.lab[0]) < 35.0


# ---------------------------------------------------------------------- rendering
@dataclass
class RegionImage:
    """Pixels of a rendered page area.

    ``rgb`` is H x W x 3 uint8; ``scale`` is pixels per point; ``origin`` is the page position of the
    top-left corner of pixel (0, 0). Pixel (i, j) (column i, row j) covers page
    ``origin + (i, j) / scale`` to ``origin + (i + 1, j + 1) / scale``; its centre is ``to_page(i, j)``.
    """

    rgb: np.ndarray
    scale: float
    origin: tuple[float, float]

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    def to_page(self, px, py):
        """Pixel coordinates (column, row; may be fractional, numbers or arrays) -> page points."""
        def conv(v):
            return float(v) if np.isscalar(v) else np.asarray(v, dtype=float)

        return (self.origin[0] + (conv(px) + 0.5) / self.scale, self.origin[1] + (conv(py) + 0.5) / self.scale)

    def to_px(self, x, y):
        """Page points -> pixel coordinates (column, row; fractional)."""
        return ((x - self.origin[0]) * self.scale - 0.5, (y - self.origin[1]) * self.scale - 0.5)


def _dist(a: np.ndarray) -> np.ndarray:
    """Euclidean length along the last axis (faster than np.linalg.norm for x3 arrays)."""
    return np.sqrt(np.einsum("...k,...k->...", a, a))


def _maxmin(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)


def _rect_tuple(rect) -> tuple[float, float, float, float]:
    if hasattr(rect, "x0"):
        r = rect.normalized() if hasattr(rect, "normalized") else rect
        return (float(r.x0), float(r.y0), float(r.x1), float(r.y1))
    x0, y0, x1, y1 = (float(v) for v in rect)
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def render_region(doc: PdfDocument, page: int, rect, scale: float = DEFAULT_SCALE) -> RegionImage:
    """Render the page area `rect` (x0, y0, x1, y1 in points) at `scale` pixels per point."""
    ri = doc.render(page, scale, clip=_rect_tuple(rect))
    buf = np.frombuffer(ri.samples, dtype=np.uint8).reshape(ri.height, ri.stride)
    rgb = buf[:, :ri.width * 3].reshape(ri.height, ri.width, 3).copy()
    return RegionImage(rgb, float(ri.scale), (float(ri.origin[0]), float(ri.origin[1])))


def _on_page(doc: PdfDocument, page: int, rect) -> bool:
    """Does the box cover any of the page? (An empty box or one off the page renders no pixels.)"""
    x0, y0, x1, y1 = _rect_tuple(rect)
    w, h = doc.page_size(page)
    return min(x1, w) > max(x0, 0.0) and min(y1, h) > max(y0, 0.0)


def _fit_scale(rect, scale: float) -> float:
    x0, y0, x1, y1 = _rect_tuple(rect)
    area = max(1.0, (x1 - x0) * (y1 - y0))
    return float(min(scale, math.sqrt(MAX_PIXELS / area)))


# ---------------------------------------------------------------------- morphology (numpy only)
def _box_count(m: np.ndarray, r: int) -> np.ndarray:
    """Number of True pixels in the (2r+1) x (2r+1) square around each pixel (outside = False)."""
    a = m.astype(np.int32)
    k = 2 * r + 1
    p = np.pad(a, ((0, 0), (r + 1, r)))
    c = np.cumsum(p, axis=1)
    rows = c[:, k:] - c[:, :-k]
    p = np.pad(rows, ((r + 1, r), (0, 0)))
    c = np.cumsum(p, axis=0)
    return c[k:, :] - c[:-k, :]


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    return m.copy() if r <= 0 else _box_count(m, r) > 0


def _erode(m: np.ndarray, r: int) -> np.ndarray:
    return m.copy() if r <= 0 else _box_count(m, r) == (2 * r + 1) ** 2


def _despur(m: np.ndarray, n: int = 2) -> np.ndarray:
    """Remove one-pixel whiskers (pixels with at most one neighbour), `n` passes. They would show up as
    tiny side branches, i.e. false junctions, in the run graph."""
    m = m.copy()
    for _ in range(n):
        nb = _box_count(m, 1) - m
        lone = m & (nb <= 1)
        if not lone.any():
            break
        m &= ~lone
    return m


def _fill_holes(m: np.ndarray, max_area: float) -> np.ndarray:
    """Fill enclosed background pockets up to `max_area` pixels (the inside of hollow markers)."""
    bgc = cx.pixel_components(~m)
    h, w = m.shape
    inner = (bgc.x0 > 0) & (bgc.y0 > 0) & (bgc.x1 < w - 1) & (bgc.y1 < h - 1) & (bgc.area <= max_area)
    if not inner.any():
        return m.copy()
    return m | bgc.mask_of(inner, m.shape)


def _moments(comps: cx.PixelComponents) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per component: centroid x, centroid y, elongation sqrt(l1 / l2) and equivalent width sqrt(12 l2).

    l1 >= l2 are the variances of the pixel cloud along its principal axes; a straight stroke of width
    t has equivalent width ~t.
    """
    lens = comps.run_y1 - comps.run_y0 + 1
    n = comps.n
    lab = np.repeat(comps.run_label, lens)
    xs = np.repeat(comps.run_col, lens).astype(np.float64)
    ys = (np.repeat(comps.run_y0, lens) + (np.arange(int(lens.sum())) - np.repeat(np.cumsum(lens) - lens, lens))
          ).astype(np.float64)
    cnt = np.bincount(lab, minlength=n).astype(np.float64)
    mx = np.bincount(lab, xs, n) / cnt
    my = np.bincount(lab, ys, n) / cnt
    dx, dy = xs - mx[lab], ys - my[lab]
    sxx = np.bincount(lab, dx * dx, n) / cnt + 1 / 12
    syy = np.bincount(lab, dy * dy, n) / cnt + 1 / 12
    sxy = np.bincount(lab, dx * dy, n) / cnt
    tr, det = sxx + syy, sxx * syy - sxy * sxy
    disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
    l1, l2 = tr / 2 + disc, np.maximum(tr / 2 - disc, 1e-6)
    return mx, my, np.sqrt(l1 / l2), np.sqrt(12 * l2)


# ---------------------------------------------------------------------- plot area
def _lines_from_runs(pos: np.ndarray, a: np.ndarray, b: np.ndarray, min_len: float) -> list[list[int]]:
    """Group long runs (pos = row for horizontal runs, a..b = extent) into lines [p0, p1, a, b]."""
    sel = (b - a + 1) >= min_len
    out: list[list[int]] = []
    for p, s, e in sorted(zip(pos[sel].tolist(), a[sel].tolist(), b[sel].tolist())):
        for ln in out:
            if p - ln[1] <= 1 and s <= ln[3] and e >= ln[2] and abs(s - ln[2]) < 0.1 * (e - s + 1) + 6:
                ln[1] = p
                ln[2], ln[3] = min(ln[2], s), max(ln[3], e)
                break
        else:
            out.append([p, p, s, e])
    return [ln for ln in out if ln[1] - ln[0] <= 30]


def _detect_plot_box(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """Pixel box (x0, y0, x1, y1; exclusive end) strictly inside the axes frame, or None."""
    h, w = rgb.shape[:2]
    mx, mn = (a.astype(np.int16) for a in _maxmin(rgb))
    dark = (mx < 200) & (mx - mn < 50)          # grey or black (thin frame lines in a low-res image are grey)
    # bridge 1-2 px breaks (JPEG noise) along each direction before looking for long runs
    dh = dark.copy()
    dh[:, 1:-1] |= dark[:, :-2] & dark[:, 2:]
    dh[:, 2:-2] |= dark[:, :-4] & dark[:, 4:]
    dv = dark.copy()
    dv[1:-1, :] |= dark[:-2, :] & dark[2:, :]
    dv[2:-2, :] |= dark[:-4, :] & dark[4:, :]
    rr, rx0, rx1 = cx._axis0_runs(dh.T)         # row runs: (row, x0, x1)
    cc, cy0, cy1 = cx._axis0_runs(dv)           # column runs: (col, y0, y1)
    hl = _lines_from_runs(rr, rx0, rx1, max(30, 0.25 * w))
    vl = _lines_from_runs(cc, cy0, cy1, max(30, 0.25 * h))
    if not hl or not vl:
        return None
    best, best_area = None, 0
    for hb in hl:                                # bottom axis candidate
        for v in vl:                             # left axis candidate
            th = (hb[1] - hb[0] + 1) + (v[1] - v[0] + 1) + 6
            if abs(v[0] - hb[2]) > th or abs(v[3] - hb[1]) > th:
                continue
            x0, y1 = v[1] + 1, hb[0]
            x1, y0 = hb[3] + 1, v[2]
            for v2 in vl:                        # a right frame line ends the box earlier
                if v2 is not v and abs(v2[1] - hb[3]) <= th and v2[0] > x0 + 0.25 * (x1 - x0):
                    x1 = min(x1, v2[0])
            # top frame line: near the top of the y axis (whose end may be hidden under markers) and
            # spanning most of the box
            tops = [h2 for h2 in hl if h2 is not hb and h2[1] < y1 - 0.5 * (y1 - y0)
                    and abs(h2[0] - v[2]) <= max(th, 0.1 * (y1 - y0))
                    and min(h2[3], x1) - max(h2[2], x0) >= 0.7 * (x1 - x0)]
            if tops:
                y0 = min(tops, key=lambda h2: abs(h2[0] - v[2]))[1] + 1
            area = (x1 - x0) * (y1 - y0)
            if x1 - x0 > 20 and y1 - y0 > 20 and area > best_area:
                best, best_area = (x0, y0, x1, y1), area
    if best is None:
        return None
    m = 2
    x0, y0, x1, y1 = best
    return (x0 + m, y0 + m, x1 - m, y1 - m)


# ---------------------------------------------------------------------- the analysed scene
@dataclass
class _Scene:
    img: RegionImage
    box: tuple[int, int, int, int]               # plot interior in image pixels (x0, y0, x1, y1), end exclusive
    rgb: np.ndarray                              # float32 crop of the plot interior
    bg: np.ndarray                               # paper colour (RGB float)
    nonbg: np.ndarray                            # crop: ink of any colour
    box_found: bool
    _text: tuple | None = None
    _colors: list | None = None
    notes: list[str] = field(default_factory=list)
    bars: np.ndarray | None = None               # crop: black/grey error bars read for the coloured series
    bar_zone: np.ndarray | None = None           # crop: around the symbols that carry them

    @property
    def shape(self) -> tuple[int, int]:
        return self.rgb.shape[:2]

    def to_page(self, xs, ys):
        """Crop pixel coordinates -> page points."""
        return self.img.to_page(np.asarray(xs, float) + self.box[0], np.asarray(ys, float) + self.box[1])

    def to_crop(self, x: float, y: float) -> tuple[float, float]:
        px, py = self.img.to_px(x, y)
        return px - self.box[0], py - self.box[1]

    @property
    def colors(self) -> list[ColorShare]:
        if self._colors is None:
            self._colors = _dominant(self.rgb, self.bg, 10)
        return self._colors

    @property
    def text(self) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
        """(mask of text-like dark marks, their line boxes) inside the plot area."""
        if self._text is None:
            # text is drawn in the darkest ink; a grey series (lighter) must not be read as text
            dark_max = 120.0
            neutrals = sorted(float(hex_to_rgb(c.color).mean()) for c in self.colors if c.is_neutral)
            if len(neutrals) >= 2 and neutrals[0] < 60:
                dark_max = min(dark_max, 0.5 * (neutrals[0] + neutrals[1]))
            self._text = _find_text(self.rgb, self.bg, self.img.scale, dark_max)
        return self._text


def _scene(doc: PdfDocument, page: int, rect, scale: float, plot_area=None,
           calibration: Calibration | None = None) -> _Scene:
    img = render_region(doc, page, rect, _fit_scale(rect, scale))
    h, w = img.height, img.width
    box, found = None, False
    if plot_area is not None:
        x0, y0, x1, y1 = _rect_tuple(plot_area)
        px0, py0 = img.to_px(x0, y0)
        px1, py1 = img.to_px(x1, y1)
        box = (int(math.ceil(px0)), int(math.ceil(py0)), int(math.floor(px1)) + 1, int(math.floor(py1)) + 1)
        found = True
    else:
        box = _detect_plot_box(img.rgb)
        found = box is not None
        if box is None and calibration is not None and calibration.is_complete and not calibration.problem():
            pts = [calibration.x1, calibration.x2, calibration.y1, calibration.y2]
            xs = [img.to_px(p.x, p.y)[0] for p in pts]
            ys = [img.to_px(p.x, p.y)[1] for p in pts]
            box = (int(min(xs)), int(min(ys)), int(max(xs)) + 1, int(max(ys)) + 1)
    if box is None:
        box = (1, 1, w - 1, h - 1)
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
    if x1 - x0 < 4 or y1 - y0 < 4:
        x0, y0, x1, y1 = 0, 0, w, h
    crop = img.rgb[y0:y1, x0:x1].astype(np.float32)
    bg = _paper_color(crop)
    nonbg = _dist(crop - bg) > INK_DIST
    sc = _Scene(img, (x0, y0, x1, y1), crop, bg, nonbg, found)
    if not found:
        sc.notes.append("axes frame not found: traced the whole box")
    return sc


def _paper_color(crop: np.ndarray) -> np.ndarray:
    step = max(1, int(math.sqrt(crop.shape[0] * crop.shape[1] / 200_000)))
    sub = crop[::step, ::step].reshape(-1, 3)
    q = (sub // 16).astype(np.int32)
    key = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
    vals, counts = np.unique(key, return_counts=True)
    k = vals[np.argmax(counts)]
    sel = key == k
    bg = sub[sel].mean(axis=0)
    if bg.mean() < 128:          # a dark "paper" is implausible for a plot; assume white
        return np.array([255.0, 255.0, 255.0], dtype=np.float32)
    return bg.astype(np.float32)


# ---------------------------------------------------------------------- dominant colours
def _dominant(rgb: np.ndarray, bg: np.ndarray, n: int) -> list[ColorShare]:
    h, w = rgb.shape[:2]
    step = max(1, int(math.sqrt(h * w / 300_000)))
    sub = rgb[::step, ::step]
    hs, ws = sub.shape[:2]
    lab = rgb_to_lab(np.clip(np.rint(sub), 0, 255).astype(np.uint8))   # uint8: table lookup, fast
    ink = _dist(sub - bg) > 60
    sim = np.zeros((hs, ws), dtype=np.int8)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        sh = np.roll(lab, (dy, dx), axis=(0, 1))
        sim += (_dist(lab - sh) < 10).astype(np.int8)
    sel = ink & (sim >= 2)
    if sel.sum() < 50:
        sel = ink
    p_rgb = sub[sel].astype(np.float64)
    p_lab = lab[sel].astype(np.float64)
    p_sim = sim[sel]
    total = hs * ws
    min_px = max(12, int(0.00015 * total))
    alive = np.ones(len(p_rgb), dtype=bool)
    clusters: list[list] = []          # [rgb, count, explained-index array]
    bgd = bg.astype(np.float64)

    def blend(c):
        v = c - bgd
        vv = max(float(v @ v), 1.0)
        d = p_rgb - bgd
        a = d @ v / vv
        res = _dist(d - a[:, None] * v)
        return a, res

    for _ in range(4 * n):
        idx = np.nonzero(alive)[0]
        if idx.size < min_px:
            break
        q = np.floor(p_lab[idx] / 6.0).astype(np.int64)
        key = (q[:, 0] + 64) * 100_000 + (q[:, 1] + 64) * 300 + (q[:, 2] + 64)
        vals, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
        top = int(np.argmax(counts))
        if counts[top] < max(4, min_px // 4):
            break
        centre = p_lab[idx[inv == top]].mean(axis=0)
        for _ in range(2):
            near = idx[_dist(p_lab[idx] - centre) < 10]
            centre = p_lab[near].mean(axis=0)
        seed = p_rgb[near].mean(axis=0)
        a, res = blend(seed)
        expl = alive & (res < 28) & (a > 0.15) & (a < 1.5)
        if expl.sum() == 0:
            alive[near] = False
            continue
        a_hi = np.quantile(a[expl], 0.8) * 0.97
        core = expl & (a >= a_hi)
        c = p_rgb[core].mean(axis=0)
        a, res = blend(c)
        expl = alive & (((res < 28) & (a > 0.15) & (a < 1.35)) | (_dist(p_lab - centre) < 10))
        cnt = int(expl.sum())
        alive &= ~expl
        if cnt < min_px:
            continue
        clusters.append([c, cnt, np.nonzero(expl)[0], a])
    # a grey series hides inside black's blend line (grey = half-covered black): split it out
    extra = []
    for cl in clusters:
        c, cnt, members, a_all = cl
        if not _is_neutral(c) or c.mean() > 90:
            continue
        a = a_all[members]
        mid = (a > 0.2) & (a < 0.8) & (p_sim[members] >= 3)
        if mid.sum() < min_px:
            continue
        hist, edges = np.histogram(a[mid], bins=np.arange(0.2, 0.8001, 0.05))
        k = int(np.argmax(hist))
        if hist[k] >= max(min_px, 0.3 * int((a >= 0.85).sum())) and hist[k] >= 3 * np.median(hist):
            lo, hi = edges[k] - 0.05, edges[k + 1] + 0.05
            g = mid & (a >= lo) & (a <= hi)
            extra.append([p_rgb[members[g]].mean(axis=0), int(g.sum()), members[g], None])
            cl[1] -= int(g.sum())
    clusters += extra
    # merge near-identical colours, then drop blends of two other colours
    clusters.sort(key=lambda cl: -cl[1])
    merged: list[list] = []
    for c, cnt, *_ in clusters:
        lab_c = rgb_to_lab(c[None, :])[0]
        for m in merged:
            if np.linalg.norm(m[2] - lab_c) < 12 or _same_ink_shade(m[2], lab_c):
                m[1] += cnt
                break
        else:
            merged.append([c, cnt, lab_c])
    keep = []
    for i, (c, cnt, _) in enumerate(merged):
        mix = False
        for j in range(len(merged)):
            for k in range(j + 1, len(merged)):
                if i in (j, k) or merged[j][1] < 3 * cnt or merged[k][1] < 3 * cnt:
                    continue
                c1, c2 = merged[j][0], merged[k][0]
                v = c2 - c1
                t = float(np.clip((c - c1) @ v / max(v @ v, 1.0), 0, 1))
                if 0.15 < t < 0.85 and np.linalg.norm(c - (c1 + t * v)) < 20:
                    mix = True              # anti-aliasing between two inks
                elif cnt < 0.6 * min(merged[j][1], merged[k][1]) and _in_overlap_plane(c, c1, c2, bgd):
                    mix = True              # where two see-through symbols overlap
        light_neutral = _is_neutral(c) and float(rgb_to_lab(c[None, :])[0][0]) > 72
        if not mix and not light_neutral and cnt >= min_px:
            keep.append(ColorShare(rgb_to_hex(c), cnt / total))
    keep.sort(key=lambda s: -s.fraction)
    return keep[:n]


def _same_ink_shade(lab1: np.ndarray, lab2: np.ndarray) -> bool:
    """Two clusters that are one ink in slightly different shades (JPEG, thin strokes): same hue, similar
    chroma and lightness. Light and dark versions of a hue (a sequential palette) stay apart."""
    c1, c2 = math.hypot(lab1[1], lab1[2]), math.hypot(lab2[1], lab2[2])
    if c1 < 20 or c2 < 20:
        return False
    dh = abs(math.degrees(math.atan2(lab1[2], lab1[1]) - math.atan2(lab2[2], lab2[1]))) % 360
    dh = min(dh, 360 - dh)
    return dh < 12 and 0.6 < c1 / c2 < 1.6 and abs(float(lab1[0] - lab2[0])) < 15


def _in_overlap_plane(c, c1, c2, bg) -> bool:
    """Is colour c what two semi-transparent inks c1 and c2 give where they overlap on paper bg?

    Alpha compositing keeps the result in the triangle (paper, c1, c2); require real weights on both
    inks so a genuine third colour near one of them isn't mistaken for a blend.
    """
    m = np.column_stack([c1 - bg, c2 - bg])
    w, *_ = np.linalg.lstsq(m, c - bg, rcond=None)
    resid = float(np.linalg.norm(m @ w - (c - bg)))
    return bool(resid < 15 and w[0] > 0.15 and w[1] > 0.15 and w.sum() < 1.15)


def dominant_colors(doc: PdfDocument, page: int, rect, n: int = 8) -> list[ColorShare]:
    """The inks used inside the plot area of the boxed figure, most used first.

    Each entry unpacks as ``(color, fraction)``: a "#RRGGBB" colour and the fraction of the plot area's
    pixels drawn in it (anti-aliased edges included). White paper, light grid lines and anti-aliasing
    blends are left out. Black and greys are included but flagged (``entry.is_dark`` /
    ``entry.is_neutral``) because they are usually axes, text or frames.
    """
    if not _on_page(doc, page, rect):
        return []
    return _scene(doc, page, rect, min(DEFAULT_SCALE, 3.0)).colors[:n]


def color_at(doc: PdfDocument, page: int, x: float, y: float, radius_pt: float = 1.0) -> str | None:
    """The curve colour under a click at page position (x, y), or None on blank paper.

    Looks within `radius_pt` of the click for the most saturated, least white pixel and returns the full
    (not anti-aliased) colour of that stroke.
    """
    s = 8.0
    r = max(0.25, float(radius_pt))
    img = render_region(doc, page, (x - r - 1, y - r - 1, x + r + 1, y + r + 1), s)
    px, py = img.to_px(x, y)
    yy, xx = np.mgrid[0:img.height, 0:img.width]
    near = np.hypot(xx - px, yy - py) <= r * s
    if not near.any():
        return None
    pix = img.rgb[near].astype(np.float64)
    bg = np.array([255.0, 255.0, 255.0])
    allpix = img.rgb.reshape(-1, 3).astype(np.float64)
    bright = allpix[allpix.sum(axis=1) >= np.quantile(allpix.sum(axis=1), 0.9)].mean(axis=0)
    if np.linalg.norm(bright - bg) < 60:
        bg = bright
    d = np.linalg.norm(pix - bg, axis=1)
    if d.max() < 60:
        return None
    lab = rgb_to_lab(pix)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    best = int(np.argmax(d + 2.0 * chroma))
    v = pix[best] - bg
    a = (pix - bg) @ v / max(float(v @ v), 1.0)
    res = np.linalg.norm((pix - bg) - a[:, None] * v, axis=1)
    on = res < 25
    core = on & (a >= 0.9 * a[on].max())
    return rgb_to_hex(pix[core].mean(axis=0))


# ---------------------------------------------------------------------- colour masks
@dataclass
class _ColorMask:
    rgb: np.ndarray
    tol: float
    alpha: np.ndarray            # coverage by this colour, 0..1 (0 where not this colour)
    mask: np.ndarray             # the colour's pixels (coverage >= 0.45 next to a solid core)
    ink: np.ndarray              # other inks (non-background, not this colour)
    neutral: bool


def _auto_tolerance(sc: _Scene, rgb: np.ndarray) -> float:
    """Half-way-ish to the nearest other ink, in RGB distance from this colour's blend line."""
    v = rgb - sc.bg
    vv = max(float(v @ v), 1.0)
    dmin = math.inf
    for cs in sc.colors:
        o = hex_to_rgb(cs.color) - sc.bg
        if np.linalg.norm(o - v) < 25:
            continue
        a = float(o @ v) / vv
        dmin = min(dmin, float(np.linalg.norm(o - a * v)) if a > 0 else float(np.linalg.norm(o)))
    if not math.isfinite(dmin):
        return 45.0
    return float(np.clip(0.4 * dmin, 22.0, 60.0))


def _blend_fit(d: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position along the paper->colour line (0 = paper, 1 = full colour) and a fit score (RGB
    distance to that segment, plus how far a pixel is darker than the colour itself)."""
    vv = max(float(v @ v), 1.0)
    a = (d @ v) / vv
    ac = np.clip(a, 0.0, 1.0)
    score = _dist(d - ac[..., None] * v)
    return a, score


def _color_mask(sc: _Scene, rgb: np.ndarray, tol: float | None) -> _ColorMask:
    """Pixels of one colour, with their coverage (anti-aliasing) as alpha.

    A pixel belongs to the colour when it sits close to the line from the paper colour to that colour
    (any amount of anti-aliasing) and no other ink of the figure explains it better. Black and a grey
    share one such line; a pixel there goes to the colour whose full strength it is closest to, and
    black keeps its own anti-aliased edges (next to solid black) back.
    """
    tol = _auto_tolerance(sc, rgb) if tol is None else float(tol)
    v = (rgb - sc.bg).astype(np.float32)
    d = sc.rgb - sc.bg
    a, score = _blend_fit(d, v)
    member = (score < tol) & (a > 0.08) & (a < 1.6)
    on_line = member.copy()
    for cs in sc.colors:
        o = (hex_to_rgb(cs.color) - sc.bg).astype(np.float32)
        if np.linalg.norm(o - v) < 25:
            continue                                  # this colour itself
        sub = member
        if not sub.any():
            break
        ao, so = _blend_fit(d, o)
        tie = np.abs(score - so) <= 8
        better_other = (so < score - 8) | (tie & (np.abs(1 - ao) < np.abs(1 - a)))
        member = member & ~(better_other & (so < tol))
    alpha = np.where(member, np.clip(a, 0, 1), 0).astype(np.float32)
    core = alpha >= 0.6
    mask = (alpha >= 0.45) & _dilate(core, 2)
    # anti-aliased edges handed to a lighter colour on the same line come back next to solid pixels
    solid = member & (a >= 0.85)
    back = on_line & ~member & (a >= 0.45) & _dilate(solid, 2)
    if back.any():
        alpha = np.where(back, np.clip(a, 0, 1), alpha).astype(np.float32)
        mask |= back
        member = member | back
    neutral = _is_neutral(rgb)
    if neutral and mask.any():
        # a darker neutral (black) next to a lighter one (grey): blobs whose typical shade is the grey
        # are grey symbols with a few dark (JPEG) pixels, not black ones
        vv = max(float(v @ v), 1.0)
        levels = [float((hex_to_rgb(c.color) - sc.bg) @ v) / vv for c in sc.colors if c.is_neutral]
        levels = [lv for lv in levels if 0.3 < lv < 0.9]
        if levels:
            comps = cx.pixel_components(mask)
            lens = comps.run_y1 - comps.run_y0 + 1
            lab = np.repeat(comps.run_label, lens)
            ys_ = np.repeat(comps.run_y0, lens) + (np.arange(int(lens.sum())) - np.repeat(np.cumsum(lens) - lens, lens))
            xs_ = np.repeat(comps.run_col, lens)
            med = np.zeros(comps.n)
            np.add.at(med, lab, a[ys_, xs_])
            med /= np.maximum(np.bincount(lab, minlength=comps.n), 1)
            lv = max(levels)
            drop = np.abs(med - lv) < np.abs(med - 1.0)
            if drop.any():
                gone = comps.mask_of(drop, mask.shape)
                mask &= ~gone
                member &= ~gone
                alpha = np.where(gone, 0, alpha).astype(np.float32)
    ink = sc.nonbg & ~member
    return _ColorMask(rgb, tol, alpha, mask, ink, neutral)


# ---------------------------------------------------------------------- text and legend
def _find_text(rgb: np.ndarray, bg: np.ndarray, scale: float, dark_max: float = 120.0):
    """Dark text-like marks: rows of 2+ glyph-sized blobs of uneven size (letters, not markers)."""
    mx, mn = _maxmin(rgb)
    dark = (mx < dark_max) & (mx - mn < 80)
    h, w = dark.shape
    comps = cx.pixel_components(dark)
    if comps.n == 0:
        return np.zeros((h, w), bool), []
    cw = comps.x1 - comps.x0 + 1
    ch = comps.y1 - comps.y0 + 1
    hmax = min(0.1 * h, 14 * scale)
    glyph = (ch >= max(3, 2.5 * scale * 0.5)) & (ch <= hmax) & (cw <= 2.2 * ch + 2) & (comps.area >= 3)
    # black error bars stick out of coloured symbols; letters stand on paper
    colored = (mx - mn >= 80) & (_dist(rgb - bg) > INK_DIST)
    if colored.any():
        lens = comps.run_y1 - comps.run_y0 + 1
        beside = _dilate(colored, 2)[
            np.repeat(comps.run_y0, lens) + np.arange(int(lens.sum())) - np.repeat(np.cumsum(lens) - lens, lens),
            np.repeat(comps.run_col, lens)]
        glyph &= np.bincount(np.repeat(comps.run_label, lens), beside, comps.n) < 3
    idx = [int(i) for i in np.nonzero(glyph)[0]]
    idx.sort(key=lambda i: comps.x0[i])
    parent = {i: i for i in idx}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # join neighbouring glyphs of a line. Sorted by left edge, only glyphs starting within 2 * hmax of
    # this one's right edge can be close enough (glyphs are at most hmax tall); vectorised over that
    # window, since a page of text has thousands of glyphs
    ids = np.asarray(idx, dtype=np.int64)
    gx0, gx1, gy0, gy1, gh = comps.x0[ids], comps.x1[ids], comps.y0[ids], comps.y1[ids], ch[ids]
    ends = np.searchsorted(gx0, gx1 + 2 * hmax, side="right")
    for ai, i in enumerate(idx):
        win = slice(ai + 1, max(ai + 1, int(ends[ai])))
        gap = gx0[win] - gx1[ai]
        hm = np.maximum(gh[win], gh[ai])
        ov = np.minimum(gy1[win], gy1[ai]) - np.maximum(gy0[win], gy0[ai]) + 1
        near = (gap <= 0.6 * hm) & (gap >= -1) & (ov >= 0.5 * np.minimum(gh[win], gh[ai]))
        for k in np.nonzero(near)[0]:
            parent[find(idx[ai + 1 + int(k)])] = find(i)
    groups: dict[int, list[int]] = {}
    for i in idx:
        groups.setdefault(find(i), []).append(i)
    keep = np.zeros(comps.n, dtype=bool)
    boxes = []
    for g in groups.values():
        if len(g) < 2:
            continue
        ga = comps.area[g].astype(float)
        gw = cw[g].astype(float)
        uneven = (np.std(ga) / np.mean(ga) > 0.15) or (np.std(gw) / np.mean(gw) > 0.12)
        fill = float(np.median(ga / (gw * ch[g])))
        if fill > 0.6 or (not uneven and _glyph_variety(comps, g) < 0.18):
            continue
        keep[g] = True
        boxes.append([int(comps.x0[g].min()), int(comps.y0[g].min()), int(comps.x1[g].max()), int(comps.y1[g].max())])
    # single glyphs after a word space ("Run 2", "Gel C") join the text line next to them
    for _ in range(3):
        grew = False
        for i in idx:
            if keep[i]:
                continue
            for b in boxes:
                th = b[3] - b[1] + 1
                ov = min(comps.y1[i], b[3]) - max(comps.y0[i], b[1]) + 1
                gap = max(comps.x0[i] - b[2], b[0] - comps.x1[i])
                if ov >= 0.5 * ch[i] and -1 <= gap <= 1.3 * th and ch[i] <= 1.3 * th:
                    keep[i] = True
                    b[0], b[1] = min(b[0], int(comps.x0[i])), min(b[1], int(comps.y0[i]))
                    b[2], b[3] = max(b[2], int(comps.x1[i])), max(b[3], int(comps.y1[i]))
                    grew = True
                    break
        if not grew:
            break
    return comps.mask_of(keep, (h, w)), [tuple(b) for b in boxes]


def _glyph_variety(comps: cx.PixelComponents, g: list[int]) -> float:
    """Mean pixel difference between the shapes of blobs (scaled to 8 x 8): letters differ, markers don't."""
    pats = []
    for i in g:
        xs, ys = comps.pixels(int(i))
        bw, bh = comps.x1[i] - comps.x0[i] + 1, comps.y1[i] - comps.y0[i] + 1
        p = np.zeros((8, 8), bool)
        p[np.minimum((ys - comps.y0[i]) * 8 // bh, 7), np.minimum((xs - comps.x0[i]) * 8 // bw, 7)] = True
        pats.append(p)
    diffs = [np.mean(a != b) for k, a in enumerate(pats) for b in pats[k + 1:]]
    return float(np.mean(diffs)) if diffs else 0.0


def _legend_flags(sc: _Scene, comps: cx.PixelComponents) -> np.ndarray:
    """Components that are legend samples: a small item with a line of text just to its right."""
    _, boxes = sc.text
    flags = np.zeros(comps.n, dtype=bool)
    if not boxes:
        return flags
    h, w = sc.shape
    # vectorised over text lines and components (a box with a lot of text has thousands of each)
    tb = np.asarray(boxes, dtype=np.float64)
    tx0, ty0, ty1 = tb[:, 0], tb[:, 1], tb[:, 3]
    th_all = ty1 - ty0 + 1
    cws = comps.x1 - comps.x0 + 1
    chs = comps.y1 - comps.y0 + 1
    cys = 0.5 * (comps.y0 + comps.y1)
    small = (np.maximum(cws, chs) <= 0.3 * w) & (chs <= 0.15 * h)
    for i in np.nonzero(small)[0]:
        cy = cys[i]
        gap = tx0 - comps.x1[i]
        hit = (gap >= 0) & (gap <= 2.5 * th_all + 6) & (ty0 - 0.5 * th_all <= cy) & (cy <= ty1 + 0.5 * th_all)
        if not hit.any():
            continue
        th = th_all[int(np.argmax(hit))]          # the first text line that matches
        flags[i] = True
        # the rest of a dashed or dotted sample: pieces on the same row, further left
        x_left = comps.x0[i]
        for _ in range(8):
            nxt = (~flags & (comps.x1 < x_left) & (x_left - comps.x1 <= 0.8 * th)
                   & (np.abs(cys - cy) <= 0.5 * th) & (chs <= 1.5 * th))
            if not nxt.any():
                break
            flags |= nxt
            x_left = comps.x0[nxt].min()
    return flags


def _closed_outlines(comps: cx.PixelComponents, m: np.ndarray, min_hole: float) -> np.ndarray:
    """Components that are just a ring around a large empty hole: an annotation shape or an inset
    frame, not data. (Two curves crossing twice also enclose a hole, but they run on beyond it.)"""
    flags = np.zeros(comps.n, dtype=bool)
    h, w = m.shape
    holes = cx.pixel_components(~m)
    inner = ((holes.x0 > 0) & (holes.y0 > 0) & (holes.x1 < w - 1) & (holes.y1 < h - 1)
             & (holes.x1 - holes.x0 + 1 >= min_hole) & (holes.y1 - holes.y0 + 1 >= min_hole))
    if not inner.any():
        return flags
    lab = np.full(m.shape, -1, dtype=np.int64)
    lens = comps.run_y1 - comps.run_y0 + 1
    xs = np.repeat(comps.run_col, lens)
    ys = np.repeat(comps.run_y0, lens) + (np.arange(int(lens.sum())) - np.repeat(np.cumsum(lens) - lens, lens))
    lab[ys, xs] = np.repeat(comps.run_label, lens)
    for k in np.nonzero(inner)[0]:
        sel = np.nonzero(holes.run_label == k)[0][0]           # leftmost run of the hole
        x, y = int(holes.run_col[sel]) - 1, int(holes.run_y0[sel])
        if x < 0 or lab[y, x] < 0:
            continue
        c = lab[y, x]
        cw, ch = comps.x1[c] - comps.x0[c] + 1, comps.y1[c] - comps.y0[c] + 1
        hw, hh = holes.x1[k] - holes.x0[k] + 1, holes.y1[k] - holes.y0[k] + 1
        if hw >= 0.7 * cw and hh >= 0.7 * ch:
            flags[c] = True
    return flags


def _clean_mask(sc: _Scene, cm: _ColorMask) -> tuple[np.ndarray, int]:
    """The colour's pixels minus legend samples (and, for black/grey, text, frame and grid lines)."""
    m = cm.mask.copy()
    h, w = m.shape
    if cm.neutral:
        if sc.bars is not None:           # error bars of the coloured series, not a series of their own
            m &= ~sc.bars
        text, _ = sc.text
        m &= ~_dilate(text, 1)
        # straight lines across most of the plot (frame remnants, dark grid lines)
        rr, a, b = cx._axis0_runs(m.T)
        long = (b - a + 1) >= 0.6 * w
        if long.any():
            mt = m.T.copy()
            cx.paint_runs(mt, rr[long], a[long], b[long], False)
            m = mt.T.copy()
        cc, a, b = cx._axis0_runs(m)
        long = (b - a + 1) >= 0.6 * h
        if long.any():
            cx.paint_runs(m, cc[long], a[long], b[long], False)
    comps = cx.pixel_components(m)
    if comps.n == 0:
        return m, 0
    drop = _legend_flags(sc, comps)
    if cm.neutral:
        cw = comps.x1 - comps.x0 + 1
        chh = comps.y1 - comps.y0 + 1
        edge = (comps.x0 <= 3) | (comps.y0 <= 3) | (comps.x1 >= w - 4) | (comps.y1 >= h - 4)
        thin = np.minimum(cw, chh) <= max(3, 2.0 * sc.img.scale)
        short = np.maximum(cw, chh) <= 0.06 * max(w, h)
        drop |= edge & thin & short           # tick marks pointing into the plot
        for tx0, ty0, tx1, ty1 in sc.text[1]:  # leftovers of text (dots of i, parts of %)
            th = ty1 - ty0 + 1
            mg = 0.4 * th
            ox = np.minimum(comps.x1, tx1 + mg) - np.maximum(comps.x0, tx0 - mg) + 1
            oy = np.minimum(comps.y1, ty1 + mg) - np.maximum(comps.y0, ty0 - mg) + 1
            inside = np.clip(ox, 0, None) * np.clip(oy, 0, None) >= 0.6 * cw * chh
            drop |= inside & (chh <= 2 * th)
    drop |= comps.area < 3
    drop |= _closed_outlines(comps, m, max(14 * sc.img.scale, 0.08 * min(h, w)))   # bigger than any marker
    n_legend = int(_legend_flags(sc, comps).sum())
    return comps.mask_of(~drop, m.shape), n_legend


# ---------------------------------------------------------------------- kind decision
def _guess_kind(sc: _Scene, m: np.ndarray) -> str | None:
    """"markers" or "line" from the shapes of the colour's blobs (None if there is nothing).

    * long pieces spanning a good part of the plot -> a line;
    * mostly thin elongated pieces (dashes) -> a dashed line;
    * mostly compact symbols -> markers, unless they are tiny, numerous and evenly chained (a dotted
      line).
    """
    comps = cx.pixel_components(m)
    if comps.n == 0:
        return None
    s = sc.img.scale
    h, w = m.shape
    size = np.maximum(comps.x1 - comps.x0 + 1, comps.y1 - comps.y0 + 1)
    _, _, elong, width = _moments(comps)
    ok = comps.area >= max(4.0, (0.6 * s) ** 2)
    if not ok.any():
        return None
    area = comps.area.astype(float)
    total = area[ok].sum()
    long = ok & (size > 0.3 * min(w, h))
    dash = ok & ~long & (elong >= 2.2) & (width <= 2.2 * s)
    if area[long].sum() >= 0.4 * total or area[dash].sum() >= 0.5 * total:
        return LINE
    iso = ok & ~long & ~dash & (size <= max(6, min(0.2 * min(w, h), 25 * s)))
    if iso.sum() >= 2 and area[iso].sum() >= 0.6 * total:
        sizes = size[iso]
        med = float(np.median(sizes))
        if med <= 3.0 * s and iso.sum() >= 12:
            cxs = 0.5 * (comps.x0[iso] + comps.x1[iso])
            cys = 0.5 * (comps.y0[iso] + comps.y1[iso])
            d = np.hypot(cxs[:, None] - cxs[None, :], cys[:, None] - cys[None, :])
            np.fill_diagonal(d, np.inf)
            nn = d.min(axis=1)
            mnn = float(np.median(nn))
            regular = float(np.mean((nn >= 0.75 * mnn) & (nn <= 1.33 * mnn)))
            # dots of a line have their two nearest neighbours on opposite sides
            order = np.argsort(d, axis=1)[:, :2]
            v1 = np.column_stack([cxs[order[:, 0]] - cxs, cys[order[:, 0]] - cys])
            v2 = np.column_stack([cxs[order[:, 1]] - cxs, cys[order[:, 1]] - cys])
            cosang = (v1 * v2).sum(1) / np.maximum(np.hypot(*v1.T) * np.hypot(*v2.T), 1e-9)
            chained = float(np.mean(cosang < -0.6))
            if mnn <= 3.5 * med and regular >= 0.6 and chained >= 0.5:
                return LINE          # a dotted line (small, evenly spaced dots), not tiny markers
        return MARKERS
    return LINE


# ---------------------------------------------------------------------- markers
def _marker_shape(orig: np.ndarray, filled: np.ndarray) -> tuple[str, bool]:
    """Guess the symbol of one marker from its pixels (local boolean images) -> (shape, hollow)."""
    a_f = float(filled.sum())
    if a_f == 0:
        return "circle", False
    hollow = orig.sum() / a_f < 0.75
    ys, xs = np.nonzero(filled)
    hh, ww = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    box = a_f / (hh * ww)
    cy, cxx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    if box > 0.86:
        return "square", hollow
    if box > 0.66:
        return "circle", hollow
    if box > 0.4:
        top = float((ys < cy).sum())
        bot = float((ys > cy).sum())
        lft = float((xs < cxx).sum())
        rgt = float((xs > cxx).sum())
        asym = max(abs(top - bot), abs(lft - rgt)) / a_f
        return ("triangle" if asym > 0.12 else "diamond"), hollow
    band = (np.abs(ys - cy) <= hh / 6) | (np.abs(xs - cxx) <= ww / 6)
    return ("plus" if band.mean() > 0.75 else "x"), False


DT_MAX_WORK = 30_000_000    # pixel x boundary-pixel pairs a brute-force distance map may cost (~0.3 s)


def _dist_to_boundary(sub: np.ndarray, max_work: float | None = None) -> np.ndarray | None:
    """Distance (pixels) from each True pixel of a small image to the nearest False pixel.

    Brute force over (pixel, boundary pixel) pairs in blocks of bounded size, so memory stays small;
    returns None when that would take more than `max_work` pairs (a huge blob is not one marker)."""
    pad = np.pad(sub, 1)
    inner = pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    by, bx = np.nonzero(sub & ~inner)
    py, px = np.nonzero(sub)
    out = np.zeros(sub.shape)
    if by.size == 0:
        return out
    if max_work is not None and float(py.size) * float(by.size) > max_work:
        return None
    dmin = np.full(py.size, np.inf)
    for a in range(0, py.size, 4096):
        qy, qx = py[a:a + 4096, None], px[a:a + 4096, None]
        for k in range(0, by.size, 512):
            d = np.hypot(qy - by[None, k:k + 512], qx - bx[None, k:k + 512])
            dmin[a:a + 4096] = np.minimum(dmin[a:a + 4096], d.min(axis=1))
    out[py, px] = dmin + 0.5
    return out


def _inscribed_radius(sub: np.ndarray) -> float:
    """Largest distance from a True pixel to the edge of the shape; for huge shapes an estimate from
    repeated erosion (square), which is all a "too big to be a marker" blob needs."""
    dt = _dist_to_boundary(sub, DT_MAX_WORK)
    if dt is not None:
        return float(dt.max()) if dt.size else 0.0
    if not sub.any():
        return 0.0
    lo, hi = 0, (min(sub.shape) + 1) // 2         # largest r whose (2r+1)-square erosion leaves pixels
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _erode(sub, mid).any():
            lo = mid
        else:
            hi = mid - 1
    return lo + 0.5


def _kmeans(xs: np.ndarray, ys: np.ndarray, k: int) -> list[tuple[float, float]]:
    pts = np.column_stack([xs, ys]).astype(float)
    if len(pts) > 20_000:                  # a big cluster: an even subsample has the same centres
        pts = pts[::int(math.ceil(len(pts) / 20_000))]
    cen = [pts[np.argmin(pts[:, 0] + pts[:, 1])]]
    for _ in range(1, k):
        d = np.min([np.hypot(*(pts - c).T) for c in cen], axis=0)
        cen.append(pts[int(np.argmax(d))])
    cen = np.array(cen)
    for _ in range(15):
        lab = np.argmin(np.hypot(pts[:, None, 0] - cen[None, :, 0], pts[:, None, 1] - cen[None, :, 1]), axis=1)
        new = np.array([pts[lab == j].mean(axis=0) if (lab == j).any() else cen[j] for j in range(k)])
        if np.allclose(new, cen):
            break
        cen = new
    return [(float(a), float(b)) for a, b in cen]


@dataclass
class _Markers:
    xs: list[float]
    ys: list[float]
    shape: str
    hollow: bool
    size_px: float
    box: tuple[float, float] = (0.0, 0.0)      # one symbol's width and height, pixels
    n_split: int = 0
    n_occluded: int = 0


def _extract_markers(m: np.ndarray, ink: np.ndarray, seed: tuple[float, float] | None = None,
                     fill_holes: bool = True, min_area: float = 4) -> _Markers | None:
    """One point per marker symbol (bounding-box centre); merged symbols are split.

    Blobs smaller than `min_area` pixels are specks (anti-aliasing where two other colours meet).
    """
    h, w = m.shape
    filled = _fill_holes(m, (0.08 * min(h, w)) ** 2) if fill_holes else m
    filled = _strip_thin(filled, min_area)
    comps = cx.pixel_components(filled)
    if comps.n == 0:
        return None
    area = comps.area.astype(float)
    cw = (comps.x1 - comps.x0 + 1).astype(float)
    chh = (comps.y1 - comps.y0 + 1).astype(float)
    ok = area >= max(4.0, min_area)
    if not ok.any():
        return None
    # one symbol's size: the small end of the size distribution (clusters of overlapping symbols are
    # bigger; pieces of hidden symbols are smaller but have less area)
    sz = np.maximum(cw, chh)
    _, _, elong0, _ = _moments(comps)
    compact = ok & (elong0 < 1.8)
    pool = compact if compact.any() else ok
    # area-weighted: the size below which 30 % of the symbol ink lies (specks carry little ink)
    order = np.argsort(sz[pool], kind="stable")
    cum = np.cumsum(area[pool][order])
    q = float(sz[pool][order][np.searchsorted(cum, 0.3 * cum[-1])])
    base = pool & (sz <= 1.25 * q) & (sz >= 0.6 * q)
    s_med = float(np.median(sz[base])) if base.any() else q
    single = ok & (sz >= 0.8 * s_med) & (sz <= 1.25 * s_med)
    if single.any():
        a_s = float(np.median(area[single]))
        single &= (area >= 0.6 * a_s) & (area <= 1.4 * a_s)
    if not single.any():
        single = ok
    a0 = float(np.median(area[single]))
    w0 = float(np.median(cw[single]))
    h0 = float(np.median(chh[single]))
    # representative symbol for the shape guess
    rep = int(np.nonzero(single)[0][np.argmin(np.abs(area[single] - a0))])
    sl = (slice(comps.y0[rep], comps.y1[rep] + 1), slice(comps.x0[rep], comps.x1[rep] + 1))
    rx, ry = comps.pixels(rep)
    loc_f = np.zeros((int(chh[rep]), int(cw[rep])), bool)
    loc_f[ry - comps.y0[rep], rx - comps.x0[rep]] = True
    loc_o = loc_f & m[sl]
    shape, hollow = _marker_shape(loc_o, loc_f)
    # inscribed radius of one symbol: what a symbol's centre looks like in a distance map
    r0 = _inscribed_radius(loc_f)
    if r0 < 0.18 * min(w0, h0):            # thin strokes only: an x or a plus, not a solid shape
        band = loc_f[:, loc_f.shape[1] // 2].mean() + loc_f[loc_f.shape[0] // 2, :].mean()
        shape, hollow = ("plus" if band > 1.4 else "x"), False
    solid = shape in ("circle", "square", "diamond", "triangle")
    r0 = r0 if solid else 0.0

    xs: list[float] = []
    ys: list[float] = []
    src: list[int] = []                     # the blob each point came from (-1: pieces of a symbol)
    n_split = n_occ = 0
    partial: list[int] = []

    def centre_of(x0, x1, y0, y1):
        nonlocal n_occ
        cxx, cyy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        moved = False
        if bw < 0.85 * w0:                  # partly hidden by another colour on one side?
            lft = ink[y0:y1 + 1, max(0, x0 - 3):x0].any()
            rgt = ink[y0:y1 + 1, x1 + 1:min(w, x1 + 4)].any()
            if lft and not rgt:
                cxx, moved = x1 - (w0 - 1) / 2, True
            elif rgt and not lft:
                cxx, moved = x0 + (w0 - 1) / 2, True
        if bh < 0.85 * h0:
            top = ink[max(0, y0 - 3):y0, x0:x1 + 1].any()
            bot = ink[y1 + 1:min(h, y1 + 4), x0:x1 + 1].any()
            if top and not bot:
                cyy, moved = y1 - (h0 - 1) / 2, True
            elif bot and not top:
                cyy, moved = y0 + (h0 - 1) / 2, True
        n_occ += moved
        return cxx, cyy

    _, _, _, eq_w = _moments(comps)
    for i in np.nonzero(ok)[0]:
        x0, x1, y0, y1 = int(comps.x0[i]), int(comps.x1[i]), int(comps.y0[i]), int(comps.y1[i])
        k = area[i] / a0
        if area[i] < 0.6 * a0 and cw[i] <= 1.2 * w0 and chh[i] <= 1.2 * h0:
            if solid and eq_w[i] < 0.35 * min(w0, h0):
                continue                          # a thin sliver (error bar piece), not part of a symbol
            partial.append(int(i))
            continue
        if k < 1.3 and cw[i] <= 1.25 * w0 + 1 and chh[i] <= 1.25 * h0 + 1:
            cxx, cyy = centre_of(x0, x1, y0, y1)
            xs.append(cxx)
            ys.append(cyy)
            src.append(int(i))
            continue
        px, py = comps.pixels(int(i))
        if area[i] > 60 * a0:
            continue                              # a band, not markers
        n_split += 1
        cen: list[tuple[float, float]] = []
        sub = None
        if solid and r0 >= 1.5:
            sub = np.zeros((y1 - y0 + 1, x1 - x0 + 1), bool)
            sub[py - y0, px - x0] = True
            dt = _dist_to_boundary(sub, DT_MAX_WORK)      # None: too big to map, k-means below
            if dt is None:
                sub = None
        if sub is not None:
            rem = dt.copy()
            kmax = max(2, int(round(k)) + (1 if k - math.floor(k) > 0.3 else 0))
            while len(cen) < kmax:
                j = np.unravel_index(int(np.argmax(rem)), rem.shape)
                if rem[j] < 0.6 * r0:
                    break
                yy, xx = np.nonzero((np.hypot(np.arange(sub.shape[0])[:, None] - j[0],
                                              np.arange(sub.shape[1])[None, :] - j[1]) <= 0.35 * r0)
                                    & (dt >= dt[j] - 1.0))
                cy_, cx_ = yy.mean(), xx.mean()
                cen.append((x0 + cx_, y0 + cy_))
                gy, gx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
                rem[np.hypot(gy - cy_, gx - cx_) <= 1.0 * r0] = -1
        if len(cen) < max(2, int(round(k))):
            cen = _kmeans(px, py, max(2, int(round(k))))
        for a_, b_ in cen:
            xs.append(a_)
            ys.append(b_)
            src.append(int(i))
    # pieces of one symbol cut apart by another colour drawn over it
    used = set()
    for ii, i in enumerate(partial):
        if i in used:
            continue
        grp = [i]
        bx0, bx1, by0, by1 = comps.x0[i], comps.x1[i], comps.y0[i], comps.y1[i]
        for j in partial[ii + 1:]:
            if j in used:
                continue
            nx0, nx1 = min(bx0, comps.x0[j]), max(bx1, comps.x1[j])
            ny0, ny1 = min(by0, comps.y0[j]), max(by1, comps.y1[j])
            if nx1 - nx0 + 1 <= 1.25 * w0 + 1 and ny1 - ny0 + 1 <= 1.25 * h0 + 1:
                grp.append(j)
                bx0, bx1, by0, by1 = nx0, nx1, ny0, ny1
        used.update(grp)
        if sum(area[g] for g in grp) < 0.2 * a0:
            continue                               # specks
        cxx, cyy = centre_of(int(bx0), int(bx1), int(by0), int(by1))
        xs.append(cxx)
        ys.append(cyy)
        src.append(-1)
    if not xs:
        return None
    if seed is not None and len(xs) > 1:
        xs, ys, k_seed = _same_symbol_as_seed(comps, m, xs, ys, src, seed)
        if k_seed >= 0:                       # describe the clicked symbol, not the colour's average
            px_, py_ = comps.pixels(k_seed)
            loc = np.zeros((int(chh[k_seed]), int(cw[k_seed])), bool)
            loc[py_ - comps.y0[k_seed], px_ - comps.x0[k_seed]] = True
            sl_ = (slice(comps.y0[k_seed], comps.y1[k_seed] + 1), slice(comps.x0[k_seed], comps.x1[k_seed] + 1))
            shape, hollow = _marker_shape(loc & m[sl_], loc)
    order = np.argsort(xs, kind="stable")
    return _Markers([xs[i] for i in order], [ys[i] for i in order], shape, hollow,
                    float(max(w0, h0)), (w0, h0), n_split, n_occ)


def _same_symbol_as_seed(comps: cx.PixelComponents, m: np.ndarray, xs, ys, src, seed):
    """Keep the symbols that look like the one clicked (two series of one colour usually differ in
    shape: filled or open, round or square). Pieces and split clusters are kept when unsure."""
    def look(i):
        px, py = comps.pixels(i)
        bw, bh = comps.x1[i] - comps.x0[i] + 1, comps.y1[i] - comps.y0[i] + 1
        return comps.area[i] / (bw * bh), float(m[py, px].mean())    # box fill, ink share (open/filled)

    k = int(np.argmin(np.hypot(np.asarray(xs) - seed[0], np.asarray(ys) - seed[1])))
    if src[k] < 0:
        return xs, ys, -1
    fill0, ink0 = look(src[k])
    keep = []
    cache: dict[int, tuple[float, float]] = {}
    for j, c in enumerate(src):
        if c < 0:
            keep.append(j)
            continue
        if c not in cache:
            cache[c] = look(c)
        fill, inkr = cache[c]
        if abs(fill - fill0) <= 0.12 and abs(inkr - ink0) <= 0.15:
            keep.append(j)
    return [xs[j] for j in keep], [ys[j] for j in keep], src[k]


def _strip_thin(m: np.ndarray, min_area: float) -> np.ndarray:
    """Remove thin strokes attached to solid symbols (error bars and their caps).

    Tries openings of growing size and keeps the largest one that still leaves (nearly) every symbol;
    symbols made of thin strokes only (x, +) stop it at once, so they are never erased.
    """
    base = cx.pixel_components(m)
    sel = base.area >= max(min_area, 4)
    if not sel.any():
        return m
    med = float(np.median(base.area[sel]))
    floor = max(min_area, 0.25 * med)
    n0 = int((base.area >= floor).sum())
    best = m
    for r in (1, 2, 3):
        op = _dilate(_erode(m, r), r)
        c = cx.pixel_components(op)
        n = int((c.area >= floor).sum())
        share = float(op.sum()) / float(m.sum())
        if n < n0 and share >= 0.6:
            break
        if share < 0.6:
            # small symbols with long bars: most of the ink is bars. What is left must then be one
            # compact core of about the same size for every symbol
            core = c.area[c.area >= max(min_area, 0.1 * med)].astype(float)
            if len(core) != n0 or share < 0.15 or \
                    np.mean(np.abs(core / np.median(core) - 1) <= 0.4) < 0.8 or np.median(core) < (2 * r + 3) ** 2:
                continue
        best = op
    return best


def _markers_on_line(m: np.ndarray, thickness: float) -> np.ndarray | None:
    """Markers drawn on a line of the same colour: what survives an opening wider than the line."""
    h, w = m.shape
    filled = _fill_holes(m, (0.06 * min(h, w)) ** 2)
    r = int(math.ceil((thickness + 1.5) / 2.0))
    opened = _dilate(_erode(filled, r), r)
    comps = cx.pixel_components(opened)
    if comps.n < 3:
        return None
    size = np.maximum(comps.x1 - comps.x0 + 1, comps.y1 - comps.y0 + 1).astype(float)
    big = comps.area >= (2 * r + 1) ** 2
    if big.sum() < 3:
        return None
    med = float(np.median(size[big]))
    consistent = big & (size >= 0.6 * med) & (size <= 1.6 * med)
    if consistent.sum() < 3 or consistent.sum() < 0.6 * big.sum() or med < 1.25 * thickness or med > 0.15 * min(h, w):
        return None
    blobs = comps.mask_of(big, m.shape) & filled
    joining = float((filled & ~_dilate(blobs, 1)).sum()) / float(filled.sum())
    if joining < 0.25:                   # nothing joins them (separate symbols, a dotted line), or big
        pieces = cx.pixel_components(filled)   # symbols that hide most of a line which does join them
        if joining < 0.1 or (pieces.area >= 0.5 * np.median(comps.area[big])).sum() > 0.5 * big.sum():
            return None
    return blobs


# ---------------------------------------------------------------------- polyline output
def _markers_among_dashes(m: np.ndarray, scale: float) -> np.ndarray | None:
    """Markers of a series whose ink is mostly in thin pieces: the dashes of a fit line, bars and caps.

    What survives an opening wider than a stroke has to be at least three blobs of one size, and the thin
    pieces have to be many too (a few slivers are symbols hidden under another series)."""
    h, w = m.shape
    filled = _fill_holes(m, (0.06 * min(h, w)) ** 2)
    comps = cx.pixel_components(filled)
    if comps.n == 0:
        return None
    elong = _moments(comps)[2]
    for r in range(max(1, int(round(0.4 * scale))), int(round(1.0 * scale)) + 1):
        blobs = _dilate(_erode(filled, r), r)
        core = cx.pixel_components(blobs)
        if core.n < 3:
            return None
        size = np.maximum(core.x1 - core.x0 + 1, core.y1 - core.y0 + 1).astype(float)
        med = float(np.median(size))
        same = (size >= 0.6 * med) & (size <= 1.6 * med)
        if med < 3 * r or same.sum() < 3 or same.mean() < 0.75:
            continue
        # straight strokes and dots: an "x" or a "+" is thin too, but a symbol
        stroke = (elong >= 2.0) | (np.maximum(comps.x1 - comps.x0, comps.y1 - comps.y0) + 1 < 0.5 * med)
        thin = sum(1 for i in np.nonzero(stroke & (comps.area >= (0.5 * scale) ** 2))[0]
                   if not blobs[comps.pixels(i)[1], comps.pixels(i)[0]].any())
        return blobs & filled if thin >= max(5, 0.5 * core.n) else None
    return None


def _dist_to_polyline(p: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Distance from each point of p (n x 2) to the polyline `line` (m x 2, in order)."""
    a, b = line[:-1], line[1:]
    ab = b - a
    ab2 = np.maximum((ab * ab).sum(1), 1e-12)
    out = np.full(len(p), np.inf)
    for k in range(0, len(p), 2048):
        q = p[k:k + 2048]
        ap = q[:, None, :] - a[None]
        t = np.clip((ap * ab[None]).sum(2) / ab2, 0, 1)
        d = ap - t[..., None] * ab[None]
        out[k:k + 2048] = np.sqrt((d * d).sum(2)).min(1)
    return out


def _douglas_peucker(xy: np.ndarray, tol: float) -> np.ndarray:
    """Indices of the points kept by Douglas-Peucker simplification."""
    n = len(xy)
    if n <= 2:
        return np.arange(n)
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        p, q = xy[a], xy[b]
        seg = xy[a + 1:b]
        v = q - p
        L = math.hypot(*v)
        if L < 1e-12:
            d = np.hypot(*(seg - p).T)
        else:
            d = np.abs(v[0] * (seg[:, 1] - p[1]) - v[1] * (seg[:, 0] - p[0])) / L
        k = int(np.argmax(d))
        if d[k] > tol:
            m = a + 1 + k
            keep[m] = True
            stack.append((a, m))
            stack.append((m, b))
    return np.nonzero(keep)[0]


def _thin(sx: np.ndarray, sy: np.ndarray, step_pt: float | None, simplify_pt: float):
    """One continuous clean stretch: smooth (3 points), Douglas-Peucker, then cap the spacing."""
    if len(sx) >= 3:
        sm_y, sm_x = sy.copy(), sx.copy()
        sm_y[1:-1] = (sy[:-2] + sy[1:-1] + sy[2:]) / 3
        sm_x[1:-1] = (sx[:-2] + sx[1:-1] + sx[2:]) / 3
        sx, sy = sm_x, sm_y
    xy = np.column_stack([sx, sy])
    keep = _douglas_peucker(xy, simplify_pt) if simplify_pt > 0 else np.arange(len(xy))
    pts = xy[keep]
    if step_pt and len(pts) > 1:
        dense = [pts[0]]
        for p, q in zip(pts[:-1], pts[1:]):
            m = int(math.ceil(math.hypot(*(q - p)) / step_pt))
            for t in range(1, m):
                dense.append(p + (q - p) * t / m)
            dense.append(q)
        pts = np.array(dense)
    return pts[:, 0].tolist(), pts[:, 1].tolist()


def _trim_caps(xs, ys, filled, d: float):
    """Shorten both ends of a traced line by `d` (half the stroke width): plotting programs extend a
    line past its last data point by a square or round cap, and the cut columns there are slanted."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    fl = list(filled)
    if len(xs) < 4 or d <= 0:
        return xs, ys, fl
    for _ in range(2):
        seg = np.hypot(np.diff(xs), np.diff(ys))
        cum = np.concatenate([[0], np.cumsum(seg)])
        if cum[-1] <= 4 * d:
            break
        k = int(np.searchsorted(cum, d))
        f = (d - cum[k - 1]) / max(seg[k - 1], 1e-12)
        nx, ny = xs[k - 1] + f * (xs[k] - xs[k - 1]), ys[k - 1] + f * (ys[k] - ys[k - 1])
        xs = np.concatenate([[nx], xs[k:]])
        ys = np.concatenate([[ny], ys[k:]])
        fl = [fl[k - 1]] + fl[k:]
        xs, ys, fl = xs[::-1], ys[::-1], fl[::-1]          # then the other end
    return xs, ys, fl


def _polyline_out(xs, ys, filled, step_pt: float | None, simplify_pt: float, scale: float):
    """Smooth, simplify and space out a per-column trace (page coordinates in, page coordinates out).

    Clean stretches: 3-point moving average (removes pixel jitter), then Douglas-Peucker with
    `simplify_pt`, then extra points so no gap exceeds `step_pt` (if given). Filled stretches keep one
    point per ~1 pt (or `step_pt`) so the bridged part stays visible.
    """
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    fl = np.asarray(filled, bool)
    out_x: list[float] = []
    out_y: list[float] = []
    out_f: list[bool] = []
    n = len(xs)
    i = 0
    fstep = step_pt or 1.0
    while i < n:
        j = i
        while j + 1 < n and fl[j + 1] == fl[i]:
            j += 1
        sx, sy = xs[i:j + 1], ys[i:j + 1]
        if fl[i]:
            d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(sx), np.diff(sy)))])
            last = -math.inf
            for k in range(len(sx)):
                if d[k] - last >= fstep - 1e-9 or k == len(sx) - 1:
                    out_x.append(float(sx[k]))
                    out_y.append(float(sy[k]))
                    out_f.append(True)
                    last = d[k]
        else:
            # never densify across a jump (a blank gap or a stretch left open): split there
            jumps = np.nonzero(np.hypot(np.diff(sx), np.diff(sy)) > GAP_PT)[0]
            for a, b in zip(np.concatenate([[0], jumps + 1]), np.concatenate([jumps + 1, [len(sx)]])):
                px_, py_ = _thin(sx[a:b], sy[a:b], step_pt, simplify_pt)
                out_x += px_
                out_y += py_
                out_f += [False] * len(px_)
        i = j + 1
    return out_x, out_y, out_f


def _fill_on_secant(xs, ys, filled) -> tuple[list[float], list[float]]:
    """Put every filled point exactly on the straight line between the nearest clean output points
    before and after its stretch (the secant the user is promised), after smoothing and thinning moved
    the clean points a little.

    Flat stretches keep their x and take y from the line; steep or turning stretches (traced row by row)
    are spread along the line by their position along the path. A stretch with no clean point on one side
    is left as it is (it can't be bridged)."""
    xs, ys = [float(v) for v in xs], [float(v) for v in ys]
    n = len(xs)
    i = 0
    while i < n:
        if not filled[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and filled[j + 1]:
            j += 1
        if i > 0 and j + 1 < n:
            px, py, qx, qy = xs[i - 1], ys[i - 1], xs[j + 1], ys[j + 1]
            dx, dy = qx - px, qy - py
            inner = xs[i:j + 1]
            lo, hi = min(px, qx), max(px, qx)
            ordered = all((b - a) * dx >= 0 for a, b in zip([px, *inner], [*inner, qx]))
            if abs(dx) >= abs(dy) and dx != 0 and ordered and all(lo <= x <= hi for x in inner):
                for k in range(i, j + 1):
                    ys[k] = py + dy * (xs[k] - px) / dx
            else:
                path_x, path_y = [px, *inner, qx], [py, *ys[i:j + 1], qy]
                cum = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(path_x), np.diff(path_y)))])
                total = float(cum[-1])
                for k in range(i, j + 1):
                    t = float(cum[k - i + 1]) / total if total > 0 else (k - i + 1) / (j - i + 2)
                    xs[k], ys[k] = px + t * dx, py + t * dy
        i = j + 1
    return xs, ys


def _near_fraction(pts: np.ndarray, line: np.ndarray, near: float) -> float:
    """Share of `pts` lying within `near` of the polyline `line`."""
    if len(pts) == 0:
        return 0.0
    if len(line) == 0:
        return 0.0
    if len(line) == 1:
        d = np.hypot(pts[:, 0] - line[0, 0], pts[:, 1] - line[0, 1])
    else:
        d = _dist_to_polyline(pts, line)
    return float(np.mean(d <= near))


def _jumps(pts) -> bool:
    """Does the path through `pts` (x, y, filled) make a jump (a step longer than GAP_PT)?"""
    return any(math.hypot(q[0] - p[0], q[1] - p[1]) > GAP_PT for p, q in zip(pts, pts[1:]))


def _followed(pts, span: float) -> bool:
    """At least three clean points, spread over `span` or more in x."""
    clean = [p[0] for p in pts if not p[2]]
    return len(clean) >= 3 and max(clean) - min(clean) >= span


def _forward_x(xs, ys, filled, near: float, small: float = BACK_STEP_PT, eps: float = 1e-6):
    """Remove the steps back in x that tracing leaves on an ordinary curve y(x), keep real turn-backs.

    Walking along the trace, an *excursion* is a run of points behind the furthest x reached so far.

    * Shallow ones (less than `small` points back, e.g. where the walk switches between column and row
      runs on a steep stretch) are removed: whichever is shorter, the excursion or the points just before
      it that it overlaps (at the start or end of the trace, the one that clearly reaches further).
    * Deeper ones are removed only when they retrace the curve: the trace went past the end of a stroke
      and came back along it (a hook at either end), or went down a branch and back up the same way.
      The copy that runs backward is dropped. A jump back at an end of the trace (a bridge into another
      curve, fewer than three clean points followed backward) is dropped too.
    * Anything else is a real turn-back (a loop, a curve bending back) and stays as traced.

    Page coordinates in and out; `near` is how close (points) two passes along one stroke lie."""
    pts = [(float(x), float(y), bool(f)) for x, y, f in zip(xs, ys, filled)]
    if len(pts) < 3:
        return [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]

    def arr(seq):
        return np.array([(p[0], p[1]) for p in seq], float).reshape(-1, 2)

    def furthest(lo: int, hi: int) -> int | None:
        return max(range(lo, hi), key=lambda q: pts[q][0], default=None)

    seg_start = 0                     # after a real turn-back the check starts afresh
    k, fi, guard = 0, None, 0
    while k < len(pts) and guard < 4 * len(xs) + 100:
        guard += 1
        if fi is None or pts[k][0] >= pts[fi][0] - eps:
            if fi is None or pts[k][0] > pts[fi][0]:
                fi = k                 # the furthest point so far
            k += 1
            continue
        top = pts[fi][0]
        a = b = k
        while b + 1 < len(pts) and pts[b + 1][0] < top - eps:
            b += 1
        exc = pts[a:b + 1]
        x_min = min(p[0] for p in exc)
        s = a - 1                      # the points just before the excursion that it overlaps in x
        while s - 1 >= seg_start and pts[s - 1][0] >= x_min - eps:
            s -= 1
        if top - x_min < small:
            # at an end of the trace keep the copy that clearly reaches further, else the longer one
            reach = 0.5
            if s == seg_start and x_min < min(p[0] for p in pts[s:a]) - reach:
                drop_before = True
            elif b == len(pts) - 1 and top > max(p[0] for p in exc) + reach:
                drop_before = False
            else:
                drop_before = a - s < b - a + 1
            if drop_before:
                del pts[s:a]
                k = s
            else:
                del pts[a:b + 1]
            fi = furthest(seg_start, k)
            continue
        m = a + min(range(len(exc)), key=lambda q: exc[q][0])
        back = pts[fi:m]               # from the furthest point back to the turn
        ret = pts[m:min(len(pts), b + 1 + 3)]
        # the way back counts as retraced only if the trace comes forward again at least as far
        reach = max(p[0] for p in ret) >= top - 0.5 * near
        if len(back) and reach and _near_fraction(arr(back), arr(ret), near) >= 0.6:
            del pts[fi:m]              # went down a branch (or past an end) and came back the same way
            k = fi
            fi = furthest(seg_start, k)
            continue
        if b == len(pts) - 1:          # the trace ends behind its furthest point: a hook at the end?
            if m < b and _near_fraction(arr(pts[m + 1:]), arr(pts[fi:m + 1]), near) >= 0.6:
                del pts[m + 1:]        # it turned and came back along the stroke: drop the way back
                k = a
                continue
            if _near_fraction(arr(exc), arr(pts[seg_start:a]), near) >= 0.6:
                del pts[a:]            # it ran past the end and came back along the stroke
                continue
        if s == seg_start and max(p[0] for p in exc) >= top - 0.5 * near and \
                _near_fraction(arr(pts[s:a]), arr(exc), near) >= 0.6:
            del pts[s:a]               # a hook at the start
            k = s
            fi = furthest(seg_start, k)
            continue
        # a jump back at either end of the trace (a bridge into another curve, a stray stub) is not a
        # turn-back: that follows the curve backward with at least three clean points over `small` or more
        if b == len(pts) - 1 and _jumps(pts[a - 1:]) and \
                not _followed([p for p in exc if p[0] < top - small], small):
            del pts[a:]
            continue
        if s == seg_start and _jumps(pts[s:a + 1]) and \
                not _followed([p for p in pts[s:a] if p[0] > x_min + small], small):
            del pts[s:a]
            k = s
            fi = furthest(seg_start, k)
            continue
        seg_start, k, fi = b, b + 1, b  # a real turn-back: keep it
    while pts and pts[0][2]:           # filled points belong between clean ones, never at an end
        del pts[0]
    while pts and pts[-1][2]:
        del pts[-1]
    if len(pts) < 2:
        return [float(x) for x in xs], [float(y) for y in ys], [bool(f) for f in filled]
    return [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]


# ---------------------------------------------------------------------- tracing one colour
def _chains(tracer: cx.CurveTracer) -> tuple[np.ndarray, np.ndarray]:
    """Simple chains of runs (each linked to exactly one run on each side): chain id and length."""
    r = tracer.r
    a, b = [], []
    for i in range(r.n):
        j = tracer.unique_next(i, 1)
        if j is not None:
            a.append(i)
            b.append(j)
    lab = cx.connected_labels(r.n, np.array(a, np.int64), np.array(b, np.int64))
    return lab, np.bincount(lab, minlength=r.n)


def _joins_markers(tr: cx.TraceResult, markers: np.ndarray, t: float, msize: float) -> bool:
    """Is this traced line just straight segments from marker to marker (a guide line)?

    The markers it passes through are found; between consecutive ones the line must stay on the chord,
    and it must not run on far beyond the first and last of them. A fitted curve bends away.
    """
    pts = np.column_stack([tr.xs, tr.ys])
    if len(pts) < 3:
        return True
    d = np.hypot(pts[:, None, 0] - markers[None, :, 0], pts[:, None, 1] - markers[None, :, 1])
    on = np.nonzero(d.min(axis=0) <= 0.5 * msize + 2 + t)[0]       # the line stops at the symbol's edge
    if len(on) < 2:
        return False
    idx = np.sort(d[:, on].argmin(axis=0))
    # one series per colour: the line follows the dot-to-dot path through all the markers
    if float(np.median(_dist_to_polyline(pts, markers))) <= 0.5 * t + 1.0:
        return True
    # several series of one colour: straight from marker to marker (a hidden marker or a crossing
    # can bend one stretch, so most stretches suffice)
    tol = 0.5 * t + 1.5
    straight = [bool(_dist_to_polyline(pts[a:b + 1], pts[[a, b]]).max() <= tol)
                for a, b in zip(idx[:-1], idx[1:]) if b - a >= 2]
    tail = max(idx[0], len(pts) - 1 - idx[-1])           # columns beyond the outer markers
    return bool(straight) and float(np.mean(straight)) >= 0.6 and tail <= 6 * t + msize + 10


def _line_traces(sc: _Scene, cm: _ColorMask, m: np.ndarray, seed_px, bridge: str, all_branches: bool,
                 t_hint: float | None = None):
    if t_hint:
        # small enclosed pockets (hollow markers on the line, a gap inside a thick band) are not
        # crossings: fill them so the stroke reads as one band
        m = _fill_holes(m, max(3 * t_hint, 2 * sc.img.scale) ** 2)
    m = _despur(m)
    alpha = np.where(_dilate(m, 2), np.where(m & (cm.alpha < 0.45), 1.0, cm.alpha), 0).astype(np.float32)
    merge_gap = int(max(4, 3 * sc.img.scale))
    runs = cx.column_runs(m, alpha, sc.nonbg, cm.ink, merge_gap=merge_gap)
    if runs.n == 0:
        return [], 1.0
    rows = cx.column_runs(m.T, alpha.T, sc.nonbg.T, cm.ink.T, merge_gap=merge_gap)
    t = cx.stroke_thickness(runs)
    tracer = cx.CurveTracer(runs, t, bridge=bridge, rows=rows)
    h, w = m.shape
    if seed_px is not None:
        i0 = tracer.start_near(seed_px[0], seed_px[1], radius=max(4 * t, 4 * sc.img.scale))
        if i0 is None:
            return [], t
        return [tracer.trace(i0)], t
    results: list[cx.TraceResult] = []
    consumed = np.zeros(runs.n, bool)
    min_span = max(10, 0.05 * w)
    chain_id, chain_len = _chains(tracer)
    members: dict[int, list[int]] = {}
    for i, c in enumerate(chain_id.tolist()):
        members.setdefault(c, []).append(i)
    order = sorted(members, key=lambda c: -len(members[c]))
    min_chain = max(3, int(round(min(6.0, t))))
    n_traced = 0
    for c in order:
        if n_traced >= 12 or len(members[c]) < min_chain:
            break
        mem = [i for i in members[c] if not consumed[i]]
        if len(mem) < max(min_chain, 0.5 * len(members[c])):
            continue
        seed = None
        for q in (0.5, 0.3, 0.7, 0.15, 0.85):
            i = mem[int(q * (len(mem) - 1))]
            if tracer.clean(i, tracer.start_slope(i)):
                seed = i
                break
        if seed is None:
            continue
        n_traced += 1
        res = tracer.trace(seed)
        consumed[list(res.runs_used)] = True
        for x, y in zip(res.xs, res.ys):
            xi = int(round(x))
            if 0 <= xi < runs.width:
                half = 0.5 * tracer.h_exp(0) + 2
                for i in runs.runs_in(xi):
                    if runs.y0[i] <= y + half and runs.y1[i] >= y - half:
                        consumed[i] = True
        if res.span >= min_span:
            results.append(res)
        if not all_branches:
            break
    # one curve traced twice (from two seeds): keep the longer
    results.sort(key=lambda r: -r.span)
    kept: list[cx.TraceResult] = []
    for r in results:
        dup = False
        for k in kept:
            ky = dict(zip((int(round(x)) for x in k.xs), k.ys))
            same = sum(1 for x, y in zip(r.xs, r.ys) if int(round(x)) in ky and abs(ky[int(round(x))] - y) <= t + 1)
            if same >= 0.7 * len(r.xs):
                dup = True
                break
        if not dup:
            kept.append(r)
    return kept, t


def _bar_inks(sc: _Scene, cm: _ColorMask) -> list[Ink]:
    """The inks error bars may be drawn in: the symbols' colour, and the figure's blacks and greys."""
    inks = [Ink(cm.alpha, cm.ink)]
    for cs in sc.colors:
        rgb = hex_to_rgb(cs.color)
        if cs.is_neutral and np.linalg.norm(rgb - cm.rgb) > 25:
            other = _color_mask(sc, rgb, None)
            inks.append(Ink(other.alpha, other.ink, own=False))
    return inks


def _center_on_fill(symbol: np.ndarray, res: _Markers) -> None:
    """Centre outlined symbols on their whole fill, in place.

    Looking for thin strokes takes the tips off triangles and diamonds; a fill inside an outline of
    another colour has no strokes attached. Symbols that touch or hide each other are left alone."""
    comps = cx.pixel_components(symbol)
    label = np.full(symbol.shape, -1)
    for i in range(comps.n):
        x, y = comps.pixels(i)
        label[y, x] = i
    h, w = symbol.shape
    at = [int(label[min(max(int(round(y)), 0), h - 1), min(max(int(round(x)), 0), w - 1)])
          for x, y in zip(res.xs, res.ys)]
    alone = [k for k, i in enumerate(at) if i >= 0 and at.count(i) == 1]
    if not alone:
        return
    size = np.array([(comps.x1[at[k]] - comps.x0[at[k]] + 1, comps.y1[at[k]] - comps.y0[at[k]] + 1) for k in alone],
                    dtype=float)
    med = np.median(size, axis=0)
    if np.any(med > 1.5 * np.asarray(res.box)):
        return
    for k, sz in zip(alone, size):
        if np.all(np.abs(sz - med) <= 0.06 * med + 1):
            i = at[k]
            res.xs[k], res.ys[k] = 0.5 * float(comps.x0[i] + comps.x1[i]), 0.5 * float(comps.y0[i] + comps.y1[i])
    res.box = (float(med[0]), float(med[1]))


def _markers_and_bars(sc: _Scene, cm: _ColorMask, mm: np.ndarray, res: _Markers, seed_px, **how
                      ) -> tuple[_Markers, Bars]:
    """The error bars on the symbols of one series, and the symbols once more without them.

    Bars and caps in the symbols' colour distort the symbols' outlines, so the bars found first are erased
    and the symbols located again. A bar runs exactly through its data point, so it also gives the
    symbol's position across its own direction."""
    h, w = sc.shape
    symbol = _fill_holes(cm.mask, (0.08 * min(h, w)) ** 2)
    inks = _bar_inks(sc, cm)
    s = sc.img.scale
    outlines = [0.0 if ink.own else outline_width(ink, symbol, res.xs, res.ys, res.box, s) for ink in inks]
    if any(outlines):
        _center_on_fill(symbol, res)
    bars = find_bars(res.xs, res.ys, res.box, symbol, inks, s, outlines)
    if not bars.n_points:
        return res, bars
    if not inks[bars.ink].own:
        drawn = bar_pixels(bars, res.xs, res.ys, mm.shape, s, symbols=True)
        sc.bars = drawn if sc.bars is None else sc.bars | drawn
        zone = np.zeros(mm.shape, dtype=bool)
        r = int(round(0.5 * max(res.box) + 3 * s))
        for x, y, sides in zip(res.xs, res.ys, bars.sides):
            if sides:
                zone[max(0, int(y) - r):int(y) + r + 1, max(0, int(x) - r):int(x) + r + 1] = True
        sc.bar_zone = zone if sc.bar_zone is None else sc.bar_zone | zone
    else:
        again = _extract_markers(mm & ~bar_pixels(bars, res.xs, res.ys, mm.shape, s), cm.ink, seed_px, **how)
        if again is not None and 0.6 * len(res.xs) <= len(again.xs) <= len(res.xs):
            bars2 = find_bars(again.xs, again.ys, again.box, symbol, inks, s, outlines)
            if bars2.n_ends >= bars.n_ends * len(again.xs) / len(res.xs) - 1:
                res, bars = again, bars2
    for k, sides in enumerate(bars.sides):
        for axis, pos, size in (("y", res.xs, res.box[0]), ("x", res.ys, res.box[1])):
            at = [r.centre for (a, _), r in sides.items() if a == axis and r.centre is not None]
            if at and abs(float(np.mean(at)) - pos[k]) <= 0.25 * size:
                pos[k] = float(np.mean(at))
    return res, bars


def _bar_remains(sc: _Scene, c: Candidate) -> bool:
    """Is this black or grey candidate only what is left of the error bars of the coloured series?"""
    near = _dilate(sc.bars, int(round(1.5 * sc.img.scale))) | sc.bar_zone
    h, w = sc.shape
    px = np.array([sc.to_crop(x, y) for x, y in c.points])
    xi, yi = (np.clip(np.rint(px[:, a]).astype(int), 0, n - 1) for a, n in ((0, w), (1, h)))
    return bool(near[yi, xi].mean() >= 0.6)


def _page_errors(sc: _Scene, bars: Bars) -> tuple[list[ErrorBars | None], str]:
    """The bars in page coordinates, one entry per symbol, and a note about them."""
    errors: list[ErrorBars | None] = []
    for sides in bars.sides:
        err = ErrorBars()
        for (axis, _), side in sides.items():
            px, py = sc.to_page(*side.end)
            getattr(err, axis).append((float(px), float(py)))
        errors.append(err or None)
    n = bars.n_points
    if not n:
        return errors, ""
    note = f"error bars read on {n} point{'s' if n != 1 else ''}"
    if bars.n_missing:
        note += f" ({bars.n_missing} bar end{'s' if bars.n_missing != 1 else ''} hidden or unclear, left empty)"
    return errors, note


def _trace_color(sc: _Scene, rgb: np.ndarray, kind: str = AUTO, seed=None, tolerance=None,
                 x_step_pt: float | None = DEFAULT_STEP_PT, bridge: str = cx.SECANT, all_branches: bool = False,
                 simplify_pt: float = SIMPLIFY_PT) -> list[Candidate]:
    if kind not in (AUTO, LINE, MARKERS):
        raise ValueError("kind must be 'auto', 'line' or 'markers'")
    cm = _color_mask(sc, rgb, tolerance)
    m, n_legend = _clean_mask(sc, cm)
    if not m.any():
        return []
    hexc = rgb_to_hex(rgb)
    cname = color_name(hexc)
    s = sc.img.scale
    seed_px = sc.to_crop(*seed) if seed is not None else None
    k = _guess_kind(sc, m) if kind == AUTO else kind
    if k is None:
        return []
    notes_common = []
    if n_legend:
        notes_common.append("legend sample ignored")
    notes_common += sc.notes
    conf_scale = 0.6 if cm.neutral else 1.0
    out: list[Candidate] = []
    on_line = None
    t_line = None
    if k == LINE:
        runs = cx.column_runs(m, cm.alpha, sc.nonbg, cm.ink)
        t_line = cx.stroke_thickness(runs) if runs.n else 1.0
        if kind == AUTO:
            on_line = _markers_on_line(m, t_line)
            if on_line is None:          # mostly long vertical error bars: their width is across the columns
                rows = cx.column_runs(m.T, cm.alpha.T, sc.nonbg.T, cm.ink.T)
                t_row = cx.stroke_thickness(rows) if rows.n else t_line
                if t_row < 0.8 * t_line:
                    on_line = _markers_on_line(m, t_row)
    elif kind == AUTO:
        on_line = _markers_among_dashes(m, s)
    if k == MARKERS or on_line is not None:
        mm = on_line if on_line is not None else m
        how = {"fill_holes": on_line is None, "min_area": (0.9 * s) ** 2}
        res = _extract_markers(mm, cm.ink, seed_px, **how)
        if res is None or (cm.neutral and len(res.xs) < 3):
            return []
        res, bars = _markers_and_bars(sc, cm, mm, res, seed_px, **how)
        px, py = sc.to_page(res.xs, res.ys)
        notes = list(notes_common)
        if on_line is not None:
            notes.insert(0, "markers on a line of the same colour")
        if res.n_split:
            notes.append(f"split {res.n_split} clusters of overlapping markers")
        if res.n_occluded:
            notes.append(f"{res.n_occluded} markers partly hidden (centre from the visible edge)")
        errors, bar_note = _page_errors(sc, bars)
        if bar_note:
            notes.append(bar_note)
        conf = conf_scale * max(0.3, 0.9 - 0.3 * (res.n_split + res.n_occluded) / max(1, len(res.xs)))
        out.append(Candidate(f"{cname.capitalize()} markers", hexc, MARKERS,
                             [(float(a), float(b)) for a, b in zip(px, py)], RASTER, marker=res.shape,
                             confidence=round(conf, 2), notes="; ".join(notes),
                             style={"marker_size_pt": round(res.size_px / s, 2), "hollow": bool(res.hollow),
                                    "tolerance": round(cm.tol, 1)}, errors=errors))
        if on_line is None or not all_branches:
            return out
        marker_path = np.column_stack([res.xs, res.ys])
        marker_size = res.size_px
        # the line through the markers is often a separate series (a model fit): trace it too
        m = m & ~_dilate(on_line, 2)
        notes_common = ["line through markers of the same colour (a fit or guide line?)"] + notes_common
        conf_scale *= 0.8
    else:
        marker_path = None
    traces, t = _line_traces(sc, cm, m, seed_px, bridge, all_branches, t_line)
    if marker_path is not None and len(marker_path) >= 2:
        # a line that just joins the markers dot to dot adds nothing: keep only lines that leave that
        # path (a fitted model curve, say)
        traces = [tr for tr in traces if not _joins_markers(tr, marker_path, t, marker_size)]
        out[0].notes = out[0].notes.replace(
            "markers on a line of the same colour",
            "markers on a line of the same colour (" + ("line returned separately" if traces else
                                                         "the line only joins them") + ")")
    for n_tr, tr in enumerate(traces):
        if len(tr.xs) < 2:
            continue
        px, py, pf = _trim_caps(*sc.to_page(tr.xs, tr.ys), tr.filled, 0.5 * t / s)
        ox, oy, of = _polyline_out(px, py, pf, x_step_pt, simplify_pt, s)
        ox, oy, of = _forward_x(ox, oy, of, near=max(1.2, 1.5 * t / s))
        if bridge == cx.SECANT:
            ox, oy = _fill_on_secant(ox, oy, of)
        notes = []
        if tr.n_bridges:
            notes.append(f"bridged {tr.n_bridges} crossing{'s' if tr.n_bridges > 1 else ''} "
                         f"({tr.n_filled} px columns filled, {sum(of)} points shown hollow)")
        if tr.long_gaps:
            notes.append(f"left {len(tr.long_gaps)} hidden stretch{'es' if len(tr.long_gaps) > 1 else ''} "
                         "open: longer than 15% of the plot width")
        if tr.n_dash_gaps > 3:
            notes.append("dashed or dotted line: dashes joined")
        notes += notes_common
        filled_frac = tr.n_filled / max(1, len(tr.xs))
        conf = conf_scale * max(0.2, 0.95 - filled_frac - 0.1 * len(tr.long_gaps))
        name = f"{cname.capitalize()} line" + (f" {n_tr + 1}" if len(traces) > 1 else "")
        out.append(Candidate(name, hexc, LINE, list(zip(ox, oy)), RASTER, marker="circle", filled=of,
                             confidence=round(conf, 2), notes="; ".join(notes),
                             style={"stroke_pt": round(t / s, 2), "tolerance": round(cm.tol, 1),
                                    "bridge": bridge}))
    return out


# ---------------------------------------------------------------------- public API
def trace(doc: PdfDocument, page: int, rect, color: str, kind: str = AUTO, seed=None,
          tolerance: float | None = None, x_step_pt: float | None = DEFAULT_STEP_PT, plot_area=None,
          calibration: Calibration | None = None, *, bridge: str = cx.SECANT,
          scale: float = DEFAULT_SCALE) -> Candidate | None:
    """Trace one series of colour `color` inside the boxed figure.

    Parameters
    ----------
    doc, page, rect
        The PDF, 0-based page and the figure box (x0, y0, x1, y1 in points, or a ``Rect``).
    color
        "#RRGGBB" of the series (e.g. from :func:`color_at` on a click).
    kind
        "line" (continuous curve), "markers" (one point per symbol) or "auto" (decide from the shapes).
        A line carrying markers of the same colour gives the markers.
    seed
        Page position (x, y) of a click on the series. Lines: when several curves share the colour,
        only the one through the click is traced, left and right from it (without a seed the longest
        curve is returned). Markers: only symbols that look like the clicked one (filled or open,
        same outline) are kept, which separates e.g. filled circles from open squares of one colour.
    tolerance
        How far (RGB distance, 0-441) a pixel may sit from the colour's anti-aliasing line and still
        count; automatic by default (40 % of the distance to the nearest other ink, 22-60).
    x_step_pt
        Largest spacing between output points along a line (points, default 2). Points are first thinned
        where the curve is straight (Douglas-Peucker, 0.05 pt, so bends and peaks keep their points),
        then extra points are added on long straight stretches so none is more than `x_step_pt` apart.
        None = thinned points only.
    plot_area
        The axes box (page rect) if known; otherwise it is detected from the frame lines.
    calibration
        Optional; only used to guess the plot area when no frame is found.
    bridge
        How crossings are filled: "secant" (straight line, default) or "smooth" (cubic Hermite).
    scale
        Render resolution in pixels per point.

    Returns the :class:`~figlift.extract.base.Candidate` (page coordinates; bridged points have
    ``filled=True``) or None if nothing of that colour was found.
    """
    if not _on_page(doc, page, rect):
        return None
    sc = _scene(doc, page, rect, scale, plot_area, calibration)
    cands = _trace_color(sc, hex_to_rgb(color), kind, seed, tolerance, x_step_pt, bridge,
                         all_branches=False)
    if not cands:
        return None
    best = max(cands, key=lambda c: (len(c.points), c.confidence))
    if best.kind == LINE:
        best.name = best.name.rstrip("0123456789").rstrip()
    return best


def find_series(doc: PdfDocument, page: int, rect, calibration: Calibration | None = None, *,
                scale: float = DEFAULT_SCALE, max_colors: int = 8, bridge: str = cx.SECANT,
                x_step_pt: float | None = DEFAULT_STEP_PT) -> list[Candidate]:
    """Find every series in an image figure automatically.

    Each ink colour inside the plot area is traced (markers or line, decided from the shapes); a colour
    used by several separate curves gives one candidate per curve. Black and grey series are tried too,
    after text, frame, ticks and legend are removed, with a lower confidence. Candidates are named after
    their colour ("Blue line", "Orange markers"); the user reviews and accepts them.
    """
    if not _on_page(doc, page, rect):
        return []
    sc = _scene(doc, page, rect, scale, None, calibration)
    found: dict[int, list[Candidate]] = {}
    colors = [(i, cs) for i, cs in enumerate(sc.colors[:max_colors]) if cs.fraction >= 0.0002]
    # coloured series first: black or grey error bars read for them are then no series of their own
    for i, cs in sorted(colors, key=lambda c: c[1].is_neutral):
        found[i] = _trace_color(sc, hex_to_rgb(cs.color), AUTO, None, None, x_step_pt, bridge, all_branches=True)
        if cs.is_neutral and sc.bars is not None:
            found[i] = [c for c in found[i] if not _bar_remains(sc, c)]
    out = [c for i in sorted(found) for c in found[i]]
    names: dict[str, int] = {}
    for c in out:
        names[c.name] = names.get(c.name, 0) + 1
    seen: dict[str, int] = {}
    for c in out:
        if names[c.name] > 1:
            seen[c.name] = seen.get(c.name, 0) + 1
            c.name = f"{c.name} {seen[c.name]}"
    return out
