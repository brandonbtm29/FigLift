"""Find data series in a vector figure by reading the PDF's drawing paths.

A figure exported as vector graphics (Origin, matplotlib, Excel, MATLAB, ...) still contains every line
and marker as a path with exact coordinates. This module reads those paths inside the figure box and
returns them as :class:`~figlift.extract.base.Candidate` series, in page coordinates, without rounding:
a marker's centre or a line's vertex is exactly where the plotting program put the data point.

What is thrown away
-------------------
* anything hidden by the PDF's clip regions (the part of a curve running past the axes), and anything
  whose centre is outside the plot area (tick labels and titles drawn as outlines, neighbouring panels);
* the axes frame (spines), tick marks, grid lines and long straight lines parallel to an axis (reference
  lines such as a marked gel point);
* white or background fills;
* the legend: a framed box holding text (with its sample lines and symbols), or, without a frame, the
  short line and/or symbol right before a text line. The legend text becomes the series **name**,
  matched by drawing style (or by colour when the style differs slightly);
* text drawn as outlines (glyph shapes) inside the plot, tables of fit results, annotation arrows,
  brackets and call-out circles, and inset plots (smaller axes inside the plot area);
* error bars (bars through a marker in its colour or grey, with or without caps): noted on the series,
  not extracted yet.

What is kept
------------
Everything else is grouped by drawing style (stroke colour, fill colour, line width, dash pattern):

* **lines**: consecutive path pieces are joined into polylines; Bézier curves are sampled at a few
  points; vertices are returned left to right. Same-style curves that overlap in x (stacked spectra)
  stay separate series; pieces that follow one another (a dashed line drawn dash by dash) are joined.
* **markers**: small closed shapes (or the crossing strokes of x and +), one point per symbol, at the
  centre of the symbol's bounding box, which is the data point for symmetric symbols and matplotlib's
  triangles; equilateral triangles (Origin, Excel) use their centroid. A filled symbol whose outline is
  drawn as a second path (Origin) is merged with it. The shape is mapped to the closest of FigLift's
  markers (circle, square, triangle, diamond, x, plus).
* a line whose vertices are the marker centres of a same-colour marker series (a "line + symbol" plot),
  or that stops at each symbol's edge, is folded into that marker series.

The calibration is optional and only used to drop points that would have no value (zero or negative on
a log axis). Point positions never depend on it.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pymupdf

from .axes import parse_number
from .base import LINE, MARKERS, VECTOR, Candidate

_EPS = 1e-3


# ---------------------------------------------------------------------- reading paths
@dataclass(eq=False)
class _Piece:
    """One subpath of a drawing (page coordinates)."""

    shape: int                          # index of the drawing it belongs to
    seq: int                            # drawing order
    stroke: str | None
    fill: str | None
    width: float
    dashes: str
    pts: np.ndarray                     # (n, 2) vertices, Bézier curves sampled
    closed: bool
    n_curves: int = 0
    is_rect: bool = False
    n_items: int = 1                    # path items in the whole drawing (glyph outlines have many)
    removed: str = ""                   # why it was dropped ("" = still in play)

    @property
    def key(self) -> tuple:
        return (self.stroke, self.fill, round(self.width, 2) if self.stroke else 0.0, self.dashes if self.stroke else "")

    @cached_property
    def bbox(self) -> tuple[float, float, float, float]:
        return (float(self.pts[:, 0].min()), float(self.pts[:, 1].min()),
                float(self.pts[:, 0].max()), float(self.pts[:, 1].max()))

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bbox
        return ((x0 + x1) / 2, (y0 + y1) / 2)

    @property
    def size(self) -> float:
        x0, y0, x1, y1 = self.bbox
        return max(x1 - x0, y1 - y0)

    @property
    def is_segment(self) -> bool:
        """A single straight open segment."""
        return not self.closed and self.n_curves == 0 and len(self.pts) == 2

    @property
    def color(self) -> str:
        return _visible_color(self.stroke, self.fill)


def _visible_color(stroke: str | None, fill: str | None) -> str:
    """The colour a reader sees: the fill, unless the symbol is white-filled (an "open" symbol)."""
    if fill and stroke and _lum(fill) > 0.9 and _is_gray(fill):
        return stroke
    return fill or stroke or "#000000"


def _hex(c) -> str | None:
    if c is None:
        return None
    c = tuple(float(v) for v in c)
    if len(c) == 1:
        c = (c[0], c[0], c[0])
    elif len(c) == 4:  # CMYK
        k = c[3]
        c = tuple((1 - v) * (1 - k) for v in c[:3])
    return "#{:02X}{:02X}{:02X}".format(*(max(0, min(255, round(v * 255))) for v in c[:3]))


def _rgb(h: str) -> tuple[float, float, float]:
    return tuple(int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))


def _lum(h: str | None) -> float:
    if h is None:
        return 1.0
    r, g, b = _rgb(h)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _is_gray(h: str | None, tol: float = 0.06) -> bool:
    if h is None:
        return True
    r, g, b = _rgb(h)
    return max(r, g, b) - min(r, g, b) < tol


def _bezier(p0, p1, p2, p3, n: int = 4) -> list[tuple[float, float]]:
    out = []
    for k in range(1, n + 1):
        t = k / n
        u = 1 - t
        out.append((u ** 3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t ** 3 * p3[0],
                    u ** 3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t ** 3 * p3[1]))
    return out


def _item_points(items) -> list[float]:
    out: list[float] = []
    for it in items:
        if it[0] in ("l", "c"):
            for q in it[1:]:
                out += [q.x, q.y]
        elif it[0] == "re":
            out += list(it[1])
        elif it[0] == "qu":
            for q in (it[1].ul, it[1].ur, it[1].ll, it[1].lr):
                out += [q.x, q.y]
    return out


def _same_geometry(a: dict, b: dict) -> bool:
    """Two drawings with the same outline (to within 0.02 pt)."""
    if len(a["items"]) != len(b["items"]) or any(x[0] != y[0] for x, y in zip(a["items"], b["items"])):
        return False
    pa, pb = _item_points(a["items"]), _item_points(b["items"])
    return len(pa) == len(pb) and bool(np.allclose(pa, pb, atol=0.02))


def _read_pieces(doc, page: int, rect) -> list[_Piece]:
    """All drawing subpaths touching `rect`, in page coordinates (rotation applied)."""
    pg = doc._doc[page]
    m = pg.rotation_matrix
    r = pymupdf.Rect(*rect)
    # clip regions: a drawing is only visible inside the clips opened at lower nesting levels
    drawings = []
    stack: list[pymupdf.Rect | None] = []
    for d in pg.get_drawings(extended=True):
        lvl = int(d.get("level") or 0)
        del stack[lvl:]
        stack.extend([None] * (lvl - len(stack)))
        kind = d.get("type")
        if kind == "clip":
            sc = d.get("scissor")
            stack.append(pymupdf.Rect(sc) * m if sc is not None else None)
            continue
        if kind == "group":
            stack.append(None)
            continue
        if kind not in ("f", "s", "fs"):
            continue
        clip = None
        for c in stack:
            if c is not None:
                clip = pymupdf.Rect(c) if clip is None else clip & c
        d["_clip"] = clip
        drawings.append(d)
    # Origin and others fill a symbol and then stroke the same outline as a second path: merge them
    merged: list[dict] = []
    for d in drawings:
        if merged:
            prev = merged[-1]
            if (prev.get("type") in ("f", "s") and d.get("type") in ("f", "s") and prev["type"] != d["type"]
                    and _same_geometry(prev, d)):
                f, s = (prev, d) if prev["type"] == "f" else (d, prev)
                merged[-1] = dict(prev, type="fs", fill=f.get("fill"), fill_opacity=f.get("fill_opacity"),
                                  color=s.get("color"), width=s.get("width"), dashes=s.get("dashes"),
                                  stroke_opacity=s.get("stroke_opacity"))
                continue
        merged.append(d)

    ma, mb, mc, md, me, mf = m.a, m.b, m.c, m.d, m.e, m.f

    def tf(q) -> tuple[float, float]:  # page rotation, without PyMuPDF's slow Point arithmetic
        return (ma * q.x + mc * q.y + me, mb * q.x + md * q.y + mf)

    pieces: list[_Piece] = []
    for idx, d in enumerate(merged):
        dr = pymupdf.Rect(d["rect"]) * m
        if dr.x1 < r.x0 - 1 or dr.x0 > r.x1 + 1 or dr.y1 < r.y0 - 1 or dr.y0 > r.y1 + 1:
            continue
        t = d.get("type") or ""
        stroke = _hex(d.get("color")) if "s" in t and (d.get("stroke_opacity") or 1) > 0.05 else None
        fill = _hex(d.get("fill")) if "f" in t and (d.get("fill_opacity") or 1) > 0.05 else None
        if stroke is None and fill is None:
            continue
        width = float(d.get("width") or 0.0)
        dashes = str(d.get("dashes") or "").strip()
        if dashes in ("[] 0", "[] 0.0", "[]"):
            dashes = ""
        seq = int(d.get("seqno", idx))
        subs: list[tuple[list, bool, int, bool]] = []   # (points, closed, n_curves, is_rect)
        cur: list = []
        ncur = 0
        for it in d["items"]:
            op = it[0]
            if op == "l":
                a, b = tf(it[1]), tf(it[2])
                if cur and math.hypot(a[0] - cur[-1][0], a[1] - cur[-1][1]) > _EPS:
                    subs.append((cur, False, ncur, False))
                    cur, ncur = [], 0
                if not cur:
                    cur = [a]
                cur.append(b)
            elif op == "c":
                p0, p1, p2, p3 = (tf(q) for q in it[1:5])
                if cur and math.hypot(p0[0] - cur[-1][0], p0[1] - cur[-1][1]) > _EPS:
                    subs.append((cur, False, ncur, False))
                    cur, ncur = [], 0
                if not cur:
                    cur = [p0]
                cur.extend(_bezier(p0, p1, p2, p3))
                ncur += 1
            elif op in ("re", "qu"):
                if cur:
                    subs.append((cur, False, ncur, False))
                    cur, ncur = [], 0
                q = (pymupdf.Rect(it[1]).quad if op == "re" else it[1]) * m
                corners = [(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y), (q.ul.x, q.ul.y)]
                subs.append((corners, True, 0, True))
        if cur:
            subs.append((cur, False, ncur, False))
        for k, (pts, closed, nc, is_rect) in enumerate(subs):
            arr = np.asarray(pts, dtype=float)
            if len(arr) < 2 and not is_rect:
                continue
            if not closed and len(arr) > 2 and np.hypot(*(arr[0] - arr[-1])) < _EPS:
                closed = True
            if not closed and d.get("closePath") and k == len(subs) - 1 and len(arr) > 2:
                closed = True
            if fill is not None and not closed and len(arr) > 2:
                closed = True  # a filled outline is implicitly closed
            for part, part_closed in _clipped(arr, closed, d.get("_clip")):
                x0, y0 = part.min(axis=0)
                x1, y1 = part.max(axis=0)
                if x1 < r.x0 or x0 > r.x1 or y1 < r.y0 or y0 > r.y1:
                    continue
                pieces.append(_Piece(idx, seq, stroke, fill, width, dashes, part, part_closed, nc, is_rect,
                                     len(d["items"])))
    return pieces


def _clipped(arr: np.ndarray, closed: bool, clip) -> list[tuple[np.ndarray, bool]]:
    """The visible parts of a subpath: an open line is cut where it leaves the clip region (the
    invisible vertices of a curve running off the axes or out of an inset); a closed outline (a symbol)
    is kept whole if its centre is visible, else dropped."""
    if clip is None or clip.is_empty:
        return [(arr, closed)] if clip is None else []
    tol = 0.5
    inside = ((arr[:, 0] >= clip.x0 - tol) & (arr[:, 0] <= clip.x1 + tol)
              & (arr[:, 1] >= clip.y0 - tol) & (arr[:, 1] <= clip.y1 + tol))
    if inside.all():
        return [(arr, closed)]
    if closed:
        cx, cy = (arr.min(axis=0) + arr.max(axis=0)) / 2
        return [(arr, closed)] if clip.x0 - tol <= cx <= clip.x1 + tol and clip.y0 - tol <= cy <= clip.y1 + tol else []
    out = []
    start = None
    for i, ok in enumerate(list(inside) + [False]):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            if i - start >= 2:
                out.append((arr[start:i], False))
            start = None
    return out


# ---------------------------------------------------------------------- plot area
def _axis_segments(pieces: list[_Piece]):
    """(orientation, const, lo, hi, piece) for straight axis-parallel pieces and rectangle sides."""
    out = []
    for p in pieces:
        if p.is_segment:
            (ax, ay), (bx, by) = p.pts
            if abs(ax - bx) < 0.05:
                out.append(("v", (ax + bx) / 2, min(ay, by), max(ay, by), p))
            elif abs(ay - by) < 0.05:
                out.append(("h", (ay + by) / 2, min(ax, bx), max(ax, bx), p))
        elif p.closed and p.n_curves == 0 and 4 <= len(p.pts) <= 5:
            x0, y0, x1, y1 = p.bbox
            pts = p.pts
            if all(abs(a[0] - b[0]) < 0.05 or abs(a[1] - b[1]) < 0.05 for a, b in zip(pts, pts[1:])):
                if x1 - x0 < 1.5 and y1 - y0 > 3 and p.fill:     # thin filled bar = a vertical line
                    out.append(("v", (x0 + x1) / 2, y0, y1, p))
                elif y1 - y0 < 1.5 and x1 - x0 > 3 and p.fill:
                    out.append(("h", (y0 + y1) / 2, x0, x1, p))
                else:
                    out += [("h", y0, x0, x1, p), ("h", y1, x0, x1, p), ("v", x0, y0, y1, p), ("v", x1, y0, y1, p)]
    return out


def _find_plot_area(pieces: list[_Piece], rect) -> tuple[float, float, float, float] | None:
    rx0, ry0, rx1, ry1 = rect
    segs = _axis_segments(pieces)
    min_w = max(30.0, 0.25 * (rx1 - rx0))
    min_h = max(30.0, 0.25 * (ry1 - ry0))

    def dark(p: _Piece) -> bool:
        c = p.stroke if (p.stroke and not p.is_rect or not p.fill) else p.fill
        return _lum(c) < 0.6 and not p.dashes

    for need_dark in (True, False):
        hs = [s for s in segs if s[0] == "h" and s[3] - s[2] >= min_w and (dark(s[4]) or not need_dark)]
        vs = [s for s in segs if s[0] == "v" and s[3] - s[2] >= min_h and (dark(s[4]) or not need_dark)]
        best = None
        for b in hs:
            # left spine: vertical line meeting the bottom line's left end
            lefts = [v for v in vs if abs(v[1] - b[2]) < 3 and abs(v[3] - b[1]) < 3]
            if not lefts:
                continue
            left = max(lefts, key=lambda v: v[3] - v[2])
            area = (b[2], left[2], b[3], b[1])
            score = (b[3] - b[2]) * (left[3] - left[2])
            if best is None or score > best[0]:
                best = (score, area)
        if best is not None:
            x0, y0, x1, y1 = best[1]
            if x1 - x0 > 20 and y1 - y0 > 20:
                return best[1]
        if not need_dark:
            break
    # no spines: the extent of the long grid lines (Excel-style charts)
    hs = [s for s in segs if s[0] == "h" and s[3] - s[2] >= min_w]
    if len(hs) >= 2:
        y0, y1 = min(s[1] for s in hs), max(s[1] for s in hs)
        x0 = float(np.median([s[2] for s in hs]))
        x1 = float(np.median([s[3] for s in hs]))
        if y1 - y0 > 20 and x1 - x0 > 20:
            return (x0, y0, x1, y1)
    return None


def plot_area(doc, page: int, rect) -> tuple[float, float, float, float] | None:
    """The inner axes rectangle (x0, y0, x1, y1, page points) inside `rect`, from the axis lines.

    Taken from the longest dark horizontal line (the x-axis) and the vertical line meeting its left end
    (the y-axis); a closed frame works the same way. Without axis lines, the extent of long grid lines
    is used. ``None`` if no axes are drawn as vector lines (image figures).
    """
    rect = _norm_rect(rect)
    area = _find_plot_area(_read_pieces(doc, page, rect), rect)
    if area is None:
        return None
    # axis lines that merely pass through the box (a box drawn across a plot) reach beyond it
    x0, y0 = max(area[0], rect[0]), max(area[1], rect[1])
    x1, y1 = min(area[2], rect[2]), min(area[3], rect[3])
    return (x0, y0, x1, y1) if x1 - x0 > 1.0 and y1 - y0 > 1.0 else None


def _norm_rect(rect) -> tuple[float, float, float, float]:
    if hasattr(rect, "x0"):
        rect = (rect.x0, rect.y0, rect.x1, rect.y1)
    x0, y0, x1, y1 = (float(v) for v in rect)
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


# ---------------------------------------------------------------------- text
@dataclass
class _TextLine:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    color: str | None = None            # set for text drawn as outlines

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


def _text_lines(doc, page: int, rect) -> list[_TextLine]:
    """Horizontal text lines inside `rect` (words grouped by PyMuPDF's block/line numbers)."""
    pg = doc._doc[page]
    m = pg.rotation_matrix
    r = pymupdf.Rect(*rect)
    groups: dict[tuple[int, int], list] = defaultdict(list)
    for w in pg.get_text("words"):
        wr = pymupdf.Rect(w[:4]) * m
        if wr.intersects(r) and w[4].strip():
            groups[(w[5], w[6])].append((wr, w[4]))
    out = []
    for words in groups.values():
        words.sort(key=lambda a: a[0].x0)
        # split a "line" where words are far apart (two legend entries side by side)
        cur = [words[0]]
        for wr, t in words[1:]:
            prev = cur[-1][0]
            if wr.x0 - prev.x1 > 2.0 * prev.height or abs((wr.y0 + wr.y1) - (prev.y0 + prev.y1)) > prev.height:
                out.append(cur)
                cur = []
            cur.append((wr, t))
        out.append(cur)
    lines = []
    for ws in out if out and isinstance(out[0], list) else []:
        x0 = min(a[0].x0 for a in ws)
        y0 = min(a[0].y0 for a in ws)
        x1 = max(a[0].x1 for a in ws)
        y1 = max(a[0].y1 for a in ws)
        if y1 - y0 > 1.6 * (x1 - x0) and len(ws) == 1 and len(ws[0][1]) > 2:
            continue  # vertical text
        lines.append(_TextLine(" ".join(a[1] for a in ws), x0, y0, x1, y1))
    return lines


def _glyph_lines(pieces: list[_Piece]) -> list[_TextLine]:
    """Text drawn as outlines (filled glyph shapes) grouped into lines, so it can be recognised as text.

    A glyph: a filled, unstroked drawing a few points tall with a complex outline (a dozen or more path
    items; a circle symbol has 4-8). Glyphs side by side on a common band form a line (its text is
    unknown); simple shapes of the same colour inside or right next to it (the dot of "3.9", the bars of
    "=") join it.
    """
    by_shape: dict[int, list[_Piece]] = defaultdict(list)
    for p in pieces:
        if p.fill and not p.stroke and not p.removed:
            by_shape[p.shape].append(p)
    boxes = []
    for ps in by_shape.values():
        x0 = min(p.bbox[0] for p in ps)
        y0 = min(p.bbox[1] for p in ps)
        x1 = max(p.bbox[2] for p in ps)
        y1 = max(p.bbox[3] for p in ps)
        dims = np.array([[p.bbox[2] - p.bbox[0], p.bbox[3] - p.bbox[1]] for p in ps])
        varied = len(ps) >= 2 and float(np.ptp(dims[:, 0])) > 0.15 * float(dims[:, 0].max())
        boxes.append((x0, y0, x1, y1, ps[0].n_items, ps[0].fill, varied))
    # a glyph, or a whole word drawn as one path (glyphs of varied widths in a row)
    glyphs = sorted(b[:6] for b in boxes if 2.0 <= b[3] - b[1] <= 14 and b[4] >= 12
                    and (b[2] - b[0] <= 2.5 * (b[3] - b[1]) or b[6]))
    lines: list[list] = []
    for g in glyphs:
        for ln in lines:
            last = ln[-1]
            h = max(last[3] - last[1], g[3] - g[1])
            if last[5] == g[5] and -0.3 * h <= g[0] - last[2] < 0.8 * h and \
                    abs((g[1] + g[3]) - (last[1] + last[3])) < 0.9 * h:
                ln.append(g)
                break
        else:
            lines.append([g])
    out = []
    for ln in lines:
        x0, y0 = min(g[0] for g in ln), min(g[1] for g in ln)
        x1, y1 = max(g[2] for g in ln), max(g[3] for g in ln)
        color = ln[0][5]
        for _ in range(2):  # absorb simple same-colour shapes inside or next to the line
            h = y1 - y0
            for b in boxes:
                if b[5] != color or b[3] - b[1] > 1.2 * h or b[2] - b[0] > 1.5 * h:
                    continue
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                if x0 - 0.8 * h <= cx <= x1 + 0.8 * h and y0 - 0.3 * h <= cy <= y1 + 0.3 * h:
                    x0, y0, x1, y1 = min(x0, b[0]), min(y0, b[1]), max(x1, b[2]), max(y1, b[3])
        out.append(_TextLine("", x0, y0, x1, y1, color))
    return out


# ---------------------------------------------------------------------- cleaning
def _drop_frame_and_grid(pieces: list[_Piece], area) -> None:
    x0, y0, x1, y1 = area
    w, h = x1 - x0, y1 - y0
    for p in pieces:
        if p.removed:
            continue
        colors = [c for c in (p.stroke, p.fill) if c]
        if all(_lum(c) > 0.94 and _is_gray(c) for c in colors):
            p.removed = "white"
            continue
        bx0, by0, bx1, by1 = p.bbox
        if p.fill and not p.stroke and (bx1 - bx0) * (by1 - by0) > 0.25 * w * h:
            p.removed = "background"
            continue
        if p.closed and p.n_curves == 0 and len(p.pts) <= 5 and \
                abs(bx0 - x0) < 2 and abs(bx1 - x1) < 2 and abs(by0 - y0) < 2 and abs(by1 - y1) < 2:
            p.removed = "frame"
            continue
        if p.is_segment or (p.is_rect and min(bx1 - bx0, by1 - by0) < 1.5):
            dx, dy = bx1 - bx0, by1 - by0
            if dy < 0.05 * max(dx, 1e-6) + 0.05:          # horizontal
                if dx >= 0.5 * w:
                    p.removed = "axis/grid line"
                elif dx < 15 and (abs(bx0 - x0) < 1 or abs(bx1 - x0) < 1 or abs(bx0 - x1) < 1 or abs(bx1 - x1) < 1):
                    p.removed = "tick"
            elif dx < 0.05 * max(dy, 1e-6) + 0.05:        # vertical
                if dy >= 0.5 * h:
                    p.removed = "axis/grid line"
                elif dy < 15 and (abs(by0 - y0) < 1 or abs(by1 - y0) < 1 or abs(by0 - y1) < 1 or abs(by1 - y1) < 1):
                    p.removed = "tick"


def _insets(pieces: list[_Piece], area, lines: list[_TextLine]) -> list[tuple[float, float, float, float]]:
    """Smaller axes drawn inside the plot area (an inset plot), as boxes including their tick labels.

    An inset is a frame (or an L of two axis lines) at least 15% of the plot area on each side, inside
    it, with at least two tick marks on its bottom or left edge, or at least two numbers (tick labels)
    printed just left of or below it.
    """
    x0, y0, x1, y1 = area
    w, h = x1 - x0, y1 - y0
    live = [p for p in pieces if not p.removed]
    segs = _axis_segments(live)
    hs = [s for s in segs if s[0] == "h" and s[3] - s[2] >= 0.15 * w]
    vs = [s for s in segs if s[0] == "v" and s[3] - s[2] >= 0.15 * h]
    boxes = []
    for b in hs:
        for v in vs:
            if abs(v[1] - b[2]) < 2 and abs(v[3] - b[1]) < 2:
                bx = (b[2], v[2], b[3], b[1])
                cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
                same = abs(bx[0] - x0) < 3 and abs(bx[3] - y1) < 3
                if not same and x0 < cx < x1 and y0 < cy < y1:
                    boxes.append(bx)
    out = []
    for bx in boxes:
        ticks = 0
        for s in segs:
            if s[3] - s[2] > 0.12 * max(bx[2] - bx[0], bx[3] - bx[1]):
                continue
            if s[0] == "v" and bx[0] <= s[1] <= bx[2] and (abs(s[2] - bx[3]) < 1 or abs(s[3] - bx[3]) < 1):
                ticks += 1
            elif s[0] == "h" and bx[1] <= s[1] <= bx[3] and (abs(s[2] - bx[0]) < 1 or abs(s[3] - bx[0]) < 1):
                ticks += 1
        labels = 0
        for ln in lines:
            if ln.text and parse_number(ln.text) is None:
                continue
            cx, cy = (ln.x0 + ln.x1) / 2, ln.cy
            if bx[0] - 25 <= ln.x1 <= bx[0] + 1 and bx[1] - 3 <= cy <= bx[3] + 3:
                labels += 1
            elif bx[3] - 1 <= ln.y0 <= bx[3] + 15 and bx[0] - 3 <= cx <= bx[2] + 3:
                labels += 1
        if (ticks >= 2 or labels >= 2) and bx not in out:
            out.append(bx)
    grown = []
    for bx0, by0, bx1, by1 in out:
        mx, my = 0.15 * (bx1 - bx0), 0.15 * (by1 - by0)
        grown.append((bx0 - mx, by0 - 2, bx1 + 2, by1 + my))
    return grown


def _inside(pt, area, tol: float = 1.5) -> bool:
    x0, y0, x1, y1 = area
    return x0 - tol <= pt[0] <= x1 + tol and y0 - tol <= pt[1] <= y1 + tol


def _find_legend(pieces: list[_Piece], lines: list[_TextLine], area) -> dict[tuple, str]:
    """Remove legend frames and samples; return {style key: legend text}."""
    names: dict[tuple, str] = {}
    live = [p for p in pieces if not p.removed]
    ax_w = (area[2] - area[0]) if area else 1e9
    ax_h = (area[3] - area[1]) if area else 1e9

    # framed legend: a closed box holding at least one text line; drop what is drawn on top of it
    framed: set[int] = set()
    for box in live:
        if box.removed or not _boxlike(box):
            continue
        bx0, by0, bx1, by1 = box.bbox
        bw, bh = bx1 - bx0, by1 - by0
        if bw < 12 or bh < 6 or bw * bh > 0.45 * ax_w * ax_h:
            continue
        inside = [ln for ln in lines if bx0 - 0.5 <= ln.x0 and ln.x1 <= bx1 + 0.5 and by0 - 0.5 <= ln.y0 and ln.y1 <= by1 + 0.5]
        if not inside or bh < 1.2 * min(ln.h for ln in inside):
            continue
        box.removed = "legend"
        framed.update(id(ln) for ln in inside)
        for p in live:
            if p is box or p.removed or p.seq < box.seq:
                continue
            cx, cy = p.center
            if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                p.removed = "legend"
                ln = _line_right_of(p, inside)
                if ln is not None and ln.text:
                    names.setdefault(p.key, ln.text)

    # samples without a frame: the short line and/or symbol closest before a text line
    for ln in lines:
        if id(ln) in framed:
            continue
        h = max(ln.h, 2.0)
        cands = []
        for p in live:
            if p.removed:
                continue
            bx0, by0, bx1, by1 = p.bbox
            if not (ln.x0 - 2.5 * h <= bx1 <= ln.x0 + 0.5 and bx1 - bx0 <= 5 * h and by1 - by0 <= 1.4 * h):
                continue
            if abs((by0 + by1) / 2 - ln.cy) > 0.45 * h:
                continue
            flat = p.n_curves == 0 and not p.closed and by1 - by0 < 0.5 and bx1 - bx0 > 0.8 * h
            if flat or p.size <= 1.4 * h:
                cands.append((ln.x0 - bx1, p))
        if not cands:
            continue
        cands.sort(key=lambda a: a[0])
        g0, first = cands[0]
        fx0, _, fx1, _ = first.bbox
        for g, p in cands:
            bx0, _, bx1, _ = p.bbox
            if p is first or g <= g0 + 0.25 * h or (bx0 < fx1 and bx1 > fx0):
                p.removed = "legend"
                if ln.text:
                    names.setdefault(p.key, ln.text)
    return names


def _boxlike(p: _Piece) -> bool:
    """A closed outline, or a rectangle drawn as an open polyline of 4-5 axis-parallel sides."""
    if p.closed:
        return True
    if p.n_curves or not 4 <= len(p.pts) <= 5:
        return False
    d = np.diff(p.pts, axis=0)
    return bool(np.all((np.abs(d[:, 0]) < 0.05) | (np.abs(d[:, 1]) < 0.05)))


def _drop_tables(pieces: list[_Piece]) -> None:
    """Rows or columns of a table (a fit-results box): three or more parallel lines of one style with the
    same ends."""
    groups: dict[tuple, list[_Piece]] = defaultdict(list)
    for p in pieces:
        if p.removed or not p.is_segment:
            continue
        (ax, ay), (bx, by) = p.pts
        if abs(ay - by) < 0.05 and abs(ax - bx) >= 15:
            groups[("h", round(min(ax, bx) * 2), round(max(ax, bx) * 2), p.key)].append(p)
        elif abs(ax - bx) < 0.05 and abs(ay - by) >= 15:
            groups[("v", round(min(ay, by) * 2), round(max(ay, by) * 2), p.key)].append(p)
    boxes = []
    for g in groups.values():
        if len(g) >= 3:
            for p in g:
                p.removed = "table"
            pts = np.vstack([p.pts for p in g])
            boxes.append((*pts.min(axis=0), *pts.max(axis=0)))
    # the table's outer border and column lines, often drawn in another colour
    for x0, y0, x1, y1 in boxes:
        for p in pieces:
            if p.removed or not p.is_segment:
                continue
            bx0, by0, bx1, by1 = p.bbox
            if x0 - 1 <= bx0 and bx1 <= x1 + 1 and y0 - 1.5 * max(1.0, (y1 - y0) / 6) <= by0 and \
                    by1 <= y1 + 1.5 * max(1.0, (y1 - y0) / 6) and p.size >= 0.5 * min(x1 - x0, max(y1 - y0, 1.0)):
                p.removed = "table"


def _drop_arrows(pieces: list[_Piece], small: float) -> None:
    """Annotation arrows: a straight stroke with a small filled head of its colour at one end only."""
    heads = [p for p in pieces if not p.removed and p.closed and p.fill and p.size <= small]
    if not heads:
        return
    hb = np.array([h.bbox for h in heads])
    for p in pieces:
        if p.removed or not p.is_segment or not p.stroke or p.size < 3:
            continue
        ends = []
        for e in p.pts:
            hit = np.nonzero((hb[:, 0] - 0.5 <= e[0]) & (e[0] <= hb[:, 2] + 0.5)
                             & (hb[:, 1] - 0.5 <= e[1]) & (e[1] <= hb[:, 3] + 0.5))[0]
            ends.append([k for k in hit if heads[k].fill == p.stroke and not heads[k].removed])
        if bool(ends[0]) != bool(ends[1]):
            p.removed = "arrow"
            for k in ends[0] or ends[1]:
                heads[k].removed = "arrow"


def _line_right_of(p: _Piece, lines: list[_TextLine]) -> _TextLine | None:
    cx, cy = p.center
    best = None
    for ln in lines:
        if ln.x0 >= p.bbox[2] - 1 and abs(ln.cy - cy) < 0.7 * ln.h:
            d = ln.x0 - p.bbox[2]
            if best is None or d < best[0]:
                best = (d, ln)
    return best[1] if best else None


# ---------------------------------------------------------------------- markers
@dataclass(eq=False)
class _Unit:
    """One plotted symbol: one or more pieces sharing a centre."""

    pieces: list[_Piece]
    center: tuple[float, float] = (0.0, 0.0)
    size: float = 0.0
    shape: str = "circle"

    def finish(self) -> _Unit:
        pts = np.vstack([p.pts for p in self.pieces])
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        self.center = (float((x0 + x1) / 2), float((y0 + y1) / 2))
        self.size = float(max(x1 - x0, y1 - y0))
        self.shape = _shape_of(self.pieces)
        if self.shape == "triangle" and min(x1 - x0, y1 - y0) > 0:
            # matplotlib's triangles are as wide as tall and centred on their bounding box; equilateral
            # ones (Origin, Excel) are centred on their centroid, a sixth of the height off the box centre
            if max(x1 - x0, y1 - y0) / min(x1 - x0, y1 - y0) > 1.08:
                v = _distinct_vertices(max(self.pieces, key=lambda q: len(q.pts)).pts)
                if len(v) == 3:
                    c = np.mean(v, axis=0)
                    self.center = (float(c[0]), float(c[1]))
        return self


def _distinct_vertices(pts: np.ndarray) -> list[np.ndarray]:
    """Vertices of a closed outline without the repeated closing point or duplicates."""
    if len(pts) > 1 and np.hypot(*(pts[0] - pts[-1])) < _EPS:
        pts = pts[:-1]
    keep = [pts[0]]
    for q in pts[1:]:
        if np.hypot(*(q - keep[-1])) > _EPS:
            keep.append(q)
    return keep


def _shape_of(pieces: list[_Piece]) -> str:
    if any(p.n_curves for p in pieces):
        return "circle"
    segs = [p for p in pieces if p.is_segment]
    if len(segs) >= 2 and len(segs) == len(pieces):
        axis_aligned = all(abs(p.pts[0, 0] - p.pts[1, 0]) < 0.05 or abs(p.pts[0, 1] - p.pts[1, 1]) < 0.05 for p in segs)
        return "plus" if axis_aligned else "x"
    p = max(pieces, key=lambda q: len(q.pts))
    keep = _distinct_vertices(p.pts)
    n = len(keep)
    if n == 2 and len(segs) == 1:
        return "plus"  # a lone bar used as a symbol ("|" or "_")
    if n == 3:
        return "triangle"
    if n == 4:
        k = np.asarray(keep)
        edges = np.diff(np.vstack([k, k[:1]]), axis=0)
        aligned = all(abs(e[0]) < 0.05 * np.hypot(*e) or abs(e[1]) < 0.05 * np.hypot(*e) for e in edges)
        return "square" if aligned else "diamond"
    return "circle"


def _units(pieces: list[_Piece], small: float) -> tuple[list[_Unit], list[_Piece], list[_Piece]]:
    """Split one style group into (symbols, loose straight segments, line pieces)."""
    by_shape: dict[int, list[_Piece]] = defaultdict(list)
    for p in pieces:
        by_shape[p.shape].append(p)
    units: list[_Unit] = []
    loose: list[_Piece] = []
    lines: list[_Piece] = []
    for ps in by_shape.values():
        smalls = [p for p in ps if p.size <= small]
        lines += [p for p in ps if p.size > small]
        # cluster this drawing's small pieces by shared centre (the two strokes of a "+" or "x")
        clusters: list[list[_Piece]] = []
        for p in smalls:
            c = p.center
            for cl in clusters:
                q = cl[0]
                tol = 0.2 * max(q.size, p.size) + 0.05
                if abs(q.center[0] - c[0]) <= tol and abs(q.center[1] - c[1]) <= tol:
                    cl.append(p)
                    break
            else:
                clusters.append([p])
        for cl in clusters:
            if any(p.closed for p in cl) or sum(p.is_segment for p in cl) >= 2:
                units.append(_Unit(cl).finish())
            elif all(p.is_segment for p in cl):
                loose += cl
            else:
                # an open polyline: a symbol drawn without closing it, or a piece of a curve
                p = cl[0]
                x0, y0, x1, y1 = p.bbox
                if len(p.pts) >= 3 and min(x1 - x0, y1 - y0) > 0.5 * max(x1 - x0, y1 - y0) and \
                        np.hypot(*(p.pts[0] - p.pts[-1])) < 0.5 * p.size:
                    units.append(_Unit(cl).finish())
                else:
                    lines += cl
    # strokes of one "+" or "x" drawn as separate paths
    if loose:
        used = [False] * len(loose)
        rest = []
        for i, a in enumerate(loose):
            if used[i]:
                continue
            group = [a]
            for j in range(i + 1, len(loose)):
                b = loose[j]
                if used[j]:
                    continue
                tol = 0.15 * max(a.size, b.size) + 0.05
                da = a.pts[1] - a.pts[0]
                db = b.pts[1] - b.pts[0]
                cross = abs(da[0] * db[1] - da[1] * db[0]) / max(np.hypot(*da) * np.hypot(*db), 1e-9)
                if abs(a.center[0] - b.center[0]) <= tol and abs(a.center[1] - b.center[1]) <= tol and cross > 0.7 \
                        and abs(a.size - b.size) < 0.2 * max(a.size, b.size):
                    group.append(b)
                    used[j] = True
            used[i] = True
            if len(group) >= 2:
                units.append(_Unit(group).finish())
            else:
                rest.append(a)
        loose = rest
    return units, loose, lines


# ---------------------------------------------------------------------- lines
def _chains(pieces: list[_Piece]) -> list[np.ndarray]:
    """Join pieces whose ends touch into polylines (in drawing order first, then any order)."""
    chains: list[list[np.ndarray]] = []
    for p in sorted(pieces, key=lambda q: q.seq):
        pts = p.pts
        if chains:
            last = chains[-1]
            if np.hypot(*(last[-1][-1] - pts[0])) < 0.05:
                last.append(pts[1:])
                continue
        chains.append([pts])
    arrs = [np.vstack(c) for c in chains]
    changed = True
    while changed and len(arrs) > 1:
        changed = False
        for i in range(len(arrs)):
            for j in range(len(arrs)):
                if i == j:
                    continue
                a, b = arrs[i], arrs[j]
                for aa, bb in ((a, b), (a, b[::-1]), (a[::-1], b), (a[::-1], b[::-1])):
                    if np.hypot(*(aa[-1] - bb[0])) < 0.05:
                        arrs[i] = np.vstack([aa, bb[1:]])
                        del arrs[j]
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break
    return arrs


def _tracks(chains: list[np.ndarray], gap_limit: float) -> list[np.ndarray]:
    """Join chains that follow each other left to right (dashes, gaps); overlapping ones stay apart."""
    oriented = [c if c[0, 0] <= c[-1, 0] else c[::-1] for c in chains]
    oriented.sort(key=lambda c: c[:, 0].min())
    tracks: list[list[np.ndarray]] = []
    for c in oriented:
        best = None
        for t in tracks:
            end = t[-1][-1]
            tx1 = max(seg[:, 0].max() for seg in t)
            if tx1 <= c[:, 0].min() + 1.0:
                d = float(np.hypot(*(end - c[0])))
                if d <= gap_limit and (best is None or d < best[0]):
                    best = (d, t)
        if best is not None:
            best[1].append(c)
        else:
            tracks.append([c])
    return [np.vstack(t) for t in tracks]


def _dedupe(pts: np.ndarray) -> np.ndarray:
    if len(pts) < 2:
        return pts
    keep = [0]
    for i in range(1, len(pts)):
        if np.hypot(*(pts[i] - pts[keep[-1]])) > _EPS:
            keep.append(i)
    return pts[keep]


# ---------------------------------------------------------------------- naming
_NAMED = {"black": "#000000", "grey": "#808080", "red": "#D62728", "orange": "#FF7F0E", "yellow": "#E6D200",
          "olive": "#8C8C1E", "green": "#2CA02C", "teal": "#17BECF", "blue": "#1F57D4", "navy": "#1F2F80",
          "purple": "#9467BD", "magenta": "#D62CC0", "pink": "#E377C2", "brown": "#8C564B"}


def color_name(hex_color: str) -> str:
    """A plain colour word ("red", "blue", ...) for a "#RRGGBB" colour."""
    r, g, b = _rgb(hex_color)
    if max(r, g, b) - min(r, g, b) < 0.1:
        return "black" if max(r, g, b) < 0.25 else "grey"
    best = min(_NAMED.items(), key=lambda kv: sum((a - c) ** 2 for a, c in zip((r, g, b), _rgb(kv[1])))
               if kv[0] not in ("black", "grey") else 9)
    return best[0]


# ---------------------------------------------------------------------- main
def _clean(doc, page: int, rect) -> tuple[list[_Piece], tuple | None, dict[tuple, str]]:
    """Read the paths in `rect` and mark everything that is not data (``_Piece.removed`` says why).

    Returns (all pieces, plot area or None, {style key: legend text}).
    """
    pieces = _read_pieces(doc, page, rect)
    if not pieces:
        return [], None, {}
    area = _find_plot_area(pieces, rect)
    work = area or rect
    _drop_frame_and_grid(pieces, work)
    small_pre = float(np.clip(0.06 * max(work[2] - work[0], work[3] - work[1]), 6.0, 14.0))
    _drop_tables(pieces)
    text = _text_lines(doc, page, rect)
    glyphs = _glyph_lines(pieces)
    names = _find_legend(pieces, text + glyphs, area)
    # glyph outlines (text drawn as paths) are not data
    for p in pieces:
        if p.removed or not (p.fill and not p.stroke):
            continue
        cx, cy = p.center
        if any(g.color == p.fill and g.x0 - 0.2 <= cx <= g.x1 + 0.2 and g.y0 - 0.2 <= cy <= g.y1 + 0.2 for g in glyphs):
            p.removed = "text outline"

    insets = _insets(pieces, area, text + glyphs) if area is not None else []
    for p in pieces:
        if not p.removed and any(_inside(p.center, bx, 0.0) for bx in insets):
            p.removed = "inset"
    for p in pieces:
        # a circle or ellipse drawn around a region (a zoom call-out), not a curve
        if not p.removed and p.closed and not p.fill and p.size > small_pre and p.n_curves >= 4 and \
                len(p.pts) <= 4 * 8 + 2 and p.n_curves * 4 + 1 >= len(p.pts) - 1:
            p.removed = "call-out"

    _drop_arrows(pieces, small_pre)

    if area is not None:
        for p in pieces:
            if p.removed:
                continue
            if p.size > 15 and not p.closed:
                inside = [_inside(q, area, 0.5) for q in p.pts]
                if not any(inside):
                    p.removed = "outside"
            elif not _inside(p.center, area):
                p.removed = "outside"
    return pieces, area, names


def find_series(doc, page: int, rect, calibration=None) -> list[Candidate]:
    """Find the data series drawn as vector paths inside `rect` (x0, y0, x1, y1, page points).

    Returns candidates sorted by number of points (largest first), each with page-coordinate points,
    the drawn colour, kind (line or markers), closest marker shape, a confidence (0..1) and notes in
    plain words. `calibration` is optional and only used to ignore points that would be invalid on a
    log axis (zero or negative); it never moves a point. An empty list means no vector series were found
    (an image figure, or a box without data paths).
    """
    rect = _norm_rect(rect)
    pieces, area, names = _clean(doc, page, rect)
    work = area or rect
    live = [p for p in pieces if not p.removed]
    if not live:
        return []
    ax_w, ax_h = work[2] - work[0], work[3] - work[1]
    small = float(np.clip(0.06 * max(ax_w, ax_h), 6.0, 14.0))

    groups: dict[tuple, list[_Piece]] = defaultdict(list)
    for p in live:
        groups[p.key].append(p)

    marker_sets: list[tuple[tuple, list[_Unit]]] = []
    line_sets: list[tuple[tuple, list[np.ndarray]]] = []
    loose_all: list[tuple[tuple, _Piece]] = []
    for key, ps in groups.items():
        units, loose, lines = _units(ps, small)
        # a straight segment touching no other piece of its style may be an error bar (checked below)
        ends = np.vstack([np.vstack([q.pts[0], q.pts[-1]]) for q in loose + lines]) if loose + lines else None
        solo = []
        for q in lines:
            if q.is_segment and ends is not None:
                touching = np.sum(np.min(np.hypot(*(ends[:, None, :] - q.pts[None, :, :]).transpose(2, 0, 1)),
                                         axis=1) < 0.05)
                if touching <= 2:  # only its own two ends
                    solo.append(q)
        solo_ids = {id(q) for q in solo}
        lines = [q for q in lines if id(q) not in solo_ids]
        if units:
            marker_sets.append((key, units))
        if lines:
            line_sets.append((key, lines))
        loose_all += [(key, p) for p in loose + solo]

    # error bars: loose bars through a marker centre (or line vertex), and the caps at their ends
    centers: list[tuple[float, float]] = []
    colors: list[set] = []
    for key, us in marker_sets:
        centers += [u.center for u in us]
        colors += [{c for c in key[:2] if c}] * len(us)
    for key, ls in line_sets:
        if sum(len(p.pts) for p in ls) <= 60:  # a few-point line (error bars on a dense curve are rare)
            for p in ls:
                centers += [tuple(q) for q in p.pts]
                colors += [{c for c in key[:2] if c}] * len(p.pts)
    cen = np.asarray(centers) if centers else np.zeros((0, 2))
    bars: list[tuple[tuple, _Piece]] = []
    bar_ends: list[np.ndarray] = []
    rest: list[tuple[tuple, _Piece]] = []
    for key, p in loose_all:
        (ax_, ay_), (bx_, by_) = p.pts
        hit = False
        if cen.size:
            if abs(ax_ - bx_) < 0.05:     # vertical bar
                lo, hi = min(ay_, by_), max(ay_, by_)
                near = (np.abs(cen[:, 0] - ax_) < 0.3) & (cen[:, 1] >= lo - 0.3) & (cen[:, 1] <= hi + 0.3)
            elif abs(ay_ - by_) < 0.05:   # horizontal bar
                lo, hi = min(ax_, bx_), max(ax_, bx_)
                near = (np.abs(cen[:, 1] - ay_) < 0.3) & (cen[:, 0] >= lo - 0.3) & (cen[:, 0] <= hi + 0.3)
            else:
                near = np.zeros(len(cen), dtype=bool)
            # bars are drawn in the symbol's colour, or in black/grey
            hit = any(p.stroke in colors[k] or _is_gray(p.stroke) for k in np.nonzero(near)[0])
        if hit and p.size > 0.5:
            bars.append((key, p))
            bar_ends += [p.pts[0], p.pts[1]]
        else:
            rest.append((key, p))
    caps = 0
    loose_left: list[tuple[tuple, _Piece]] = []
    ends = np.asarray(bar_ends) if bar_ends else np.zeros((0, 2))
    for key, p in rest:
        c = np.asarray(p.center)
        if ends.size and np.min(np.hypot(*(ends - c).T)) < 0.3:
            caps += 1
        else:
            loose_left.append((key, p))
    # markers whose own style is just caps/bars ("_" markers matplotlib uses for caps)
    if bar_ends:
        kept = []
        for key, us in marker_sets:
            hits = sum(1 for u in us if np.min(np.hypot(*(ends - np.asarray(u.center)).T)) < 0.3)
            if hits >= 0.8 * len(us):
                caps += len(us)
            else:
                kept.append((key, us))
        marker_sets = kept
    n_bars = len(bars)

    # remaining loose segments are pieces of lines
    for key, p in loose_left:
        for lk, ls in line_sets:
            if lk == key:
                ls.append(p)
                break
        else:
            line_sets.append((key, [p]))

    cands: list[Candidate] = []
    gap_limit = 0.2 * max(ax_w, ax_h)
    for key, ls in line_sets:
        stroke, fill, width, dashes = key
        chains = _chains(ls)
        for tr in _tracks(chains, gap_limit):
            pts = _dedupe(tr)
            dropped = 0
            if area is not None:
                ok = np.array([_inside(q, area, 0.5) for q in pts])
                dropped = int((~ok).sum())
                pts = pts[ok]
            if len(pts) < 2:
                continue
            ext = float(np.ptp(pts[:, 0]) + np.ptp(pts[:, 1]))
            if ext < 3.0:
                continue
            if (np.ptp(pts[:, 0]) < 0.5 and np.ptp(pts[:, 1]) > 0.3 * ax_h) or \
                    (np.ptp(pts[:, 1]) < 0.5 and np.ptp(pts[:, 0]) > 0.3 * ax_w):
                continue  # a straight line parallel to an axis: a marker line or baseline, not data
            steps = np.diff(pts, axis=0)
            if len(pts) <= 6 and np.all((np.abs(steps[:, 0]) < 0.05) | (np.abs(steps[:, 1]) < 0.05)) and \
                    len(pts) >= 3:
                continue  # a bracket or box drawn around a region (annotation)
            color = stroke or fill or "#000000"
            notes = [f"line with {len(pts)} vertices"]
            if dashes:
                notes.append("dashed")
            if dropped:
                notes.append(f"{dropped} vertices outside the axes dropped")
            conf = 0.9 if len(pts) >= 5 else (0.6 if len(pts) >= 3 else 0.35)
            cands.append(Candidate(name=names.get(key, ""), color=color, kind=LINE,
                                   points=[(float(x), float(y)) for x, y in pts], method=VECTOR, marker="circle",
                                   confidence=conf, notes="; ".join(notes),
                                   style={"stroke": stroke, "fill": fill, "width": width, "dashes": dashes}))

    for key, us in marker_sets:
        stroke, fill, width, dashes = key
        sizes = np.array([u.size for u in us])
        med = float(np.median(sizes))
        consistent = float(np.mean((sizes > 0.6 * med) & (sizes < 1.6 * med)))
        shapes = defaultdict(int)
        for u in us:
            shapes[u.shape] += 1
        shape = max(shapes, key=shapes.get)
        pts = sorted(u.center for u in us)
        color = _visible_color(stroke, fill)
        is_open = fill is None or (stroke is not None and color == stroke and fill != stroke)
        notes = [f"{len(pts)} {'open' if is_open else 'filled'} {shape} markers"]
        if consistent < 1:
            notes.append(f"{round(100 * (1 - consistent))}% differ in size")
        conf = 0.95 * consistent if len(pts) >= 3 else 0.4
        cands.append(Candidate(name=names.get(key, ""), color=color, kind=MARKERS,
                               points=[(float(x), float(y)) for x, y in pts], method=VECTOR, marker=shape,
                               confidence=round(conf, 3), notes="; ".join(notes),
                               style={"stroke": stroke, "fill": fill, "width": width, "dashes": dashes,
                                      "marker_size": round(med, 2)}))

    cands = _fold_lines_into_markers(cands)
    if n_bars:
        _note_error_bars(cands, bars)
    if calibration is not None:
        _drop_invalid(cands, calibration)
    _keep_inside(cands, rect)
    _name(cands, names)
    cands = [c for c in cands if c.points]
    if any(len(c.points) >= 5 for c in cands):
        # a lone symbol next to real series is a fragment (a clipped or overdrawn marker), not a series
        cands = [c for c in cands if not (c.kind == MARKERS and len(c.points) == 1)]
    cands.sort(key=lambda c: (-len(c.points), -c.confidence))
    return cands


def _fold_lines_into_markers(cands: list[Candidate]) -> list[Candidate]:
    """Fold a "line + symbol" plot's line into its marker series.

    The line belongs to a same-colour marker series when its vertices are the marker centres, or, for
    programs that leave a gap inside each symbol (Origin), when every vertex sits on a symbol's edge.
    """
    lines = [c for c in cands if c.kind == LINE]
    marks = [c for c in cands if c.kind == MARKERS]
    drop = set()
    for ln in lines:
        lp = np.asarray(ln.points)
        lc = ln.style.get("stroke") or ln.color
        best = None
        for mk in marks:
            mcols = [c for c in (mk.style.get("stroke"), mk.style.get("fill"), mk.color) if c]
            if not any(_rgb_dist(lc, c) <= 0.05 for c in mcols):
                continue
            mp = np.asarray(mk.points)
            reach = 0.8 * float(mk.style.get("marker_size") or 0.0) + 0.5
            d_lm = np.min(np.hypot(lp[:, None, 0] - mp[None, :, 0], lp[:, None, 1] - mp[None, :, 1]), axis=1)
            d_ml = np.min(np.hypot(mp[:, None, 0] - lp[None, :, 0], mp[:, None, 1] - lp[None, :, 1]), axis=1)
            on = np.mean(d_lm < 0.5) >= 0.75 and np.mean(d_ml < 0.5) >= 0.5
            gapped = np.mean(d_lm < reach) >= 0.9 and np.mean(d_ml < reach) >= 0.8
            if on or gapped:
                score = float(np.mean(d_lm))
                if best is None or score < best[0]:
                    best = (score, mk)
        if best is not None:
            mk = best[1]
            drop.add(id(ln))
            if "joined by a line" not in mk.notes:
                mk.notes += "; joined by a line"
            if not mk.name and ln.name:
                mk.name = ln.name
    return [c for c in cands if id(c) not in drop]


def _rgb_dist(a: str, b: str) -> float:
    return max(abs(x - y) for x, y in zip(_rgb(a), _rgb(b)))


def _note_error_bars(cands: list[Candidate], bars) -> None:
    for c in cands:
        pts = np.asarray(c.points)
        n = 0
        for _, p in bars:
            (ax_, ay_), (bx_, by_) = p.pts
            if abs(ax_ - bx_) < 0.05:
                lo, hi = min(ay_, by_), max(ay_, by_)
                n += bool(np.any((np.abs(pts[:, 0] - ax_) < 0.3) & (pts[:, 1] >= lo - 0.3) & (pts[:, 1] <= hi + 0.3)))
            else:
                lo, hi = min(ax_, bx_), max(ax_, bx_)
                n += bool(np.any((np.abs(pts[:, 1] - ay_) < 0.3) & (pts[:, 0] >= lo - 0.3) & (pts[:, 0] <= hi + 0.3)))
        if n:
            c.notes += f"; error bars found on {min(n, len(c.points))} points (not extracted yet)"


def _drop_invalid(cands: list[Candidate], cal) -> None:
    """With a calibration, drop points that land at zero/negative values on a log axis."""
    if cal.problem():
        return
    for c in cands:
        keep = []
        for p in c.points:
            try:
                x, y = cal.to_data(*p)
            except (ValueError, OverflowError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                keep.append(p)
        if len(keep) != len(c.points):
            c.notes += f"; {len(c.points) - len(keep)} points with invalid values dropped"
            c.points = keep
            c.filled = [False] * len(keep)


def _clip_segment(a, b, box) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """The part of segment a-b inside `box` (Liang-Barsky), or None."""
    x0, y0, x1, y1 = box
    dx, dy = b[0] - a[0], b[1] - a[1]
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, a[0] - x0), (dx, x1 - a[0]), (-dy, a[1] - y0), (dy, y1 - a[1])):
        if p == 0:
            if q < 0:
                return None
        else:
            t = q / p
            if p < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
    if t0 > t1:
        return None
    return (a[0] + t0 * dx, a[1] + t0 * dy), (a[0] + t1 * dx, a[1] + t1 * dy)


def _keep_inside(cands: list[Candidate], rect, tol: float = 1.0) -> None:
    """Cut every candidate to the figure box: a path that only passes through the box (a curve of the
    next panel, a box drawn across a plot) keeps just its part inside, like points clicked by hand."""
    box = (rect[0] - tol, rect[1] - tol, rect[2] + tol, rect[3] + tol)

    def inside(p) -> bool:
        return box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]

    for c in cands:
        flags = [inside(p) for p in c.points]
        if all(flags):
            continue
        n_out = len(flags) - sum(flags)
        if c.kind == MARKERS or len(c.points) < 2:
            keep = [p for p, ok in zip(c.points, flags) if ok]
        else:
            keep = []
            for a, b in zip(c.points, c.points[1:]):
                seg = _clip_segment(a, b, box)
                if seg is None:
                    continue
                if not keep or math.hypot(seg[0][0] - keep[-1][0], seg[0][1] - keep[-1][1]) > 1e-9:
                    keep.append(seg[0])
                keep.append(seg[1])
            if len(keep) < 2:
                keep = []
        c.points = [(float(x), float(y)) for x, y in keep]
        c.filled = [False] * len(c.points)
        c.notes += f"; {n_out} point{'s' if n_out != 1 else ''} outside the figure box left out"


def _name(cands: list[Candidate], names: dict[tuple, str]) -> None:
    """Legend names by colour when the exact style didn't match; otherwise "Red circles" style names."""
    by_color: dict[str, set[str]] = defaultdict(set)
    for (stroke, fill, _w, _d), n in names.items():
        for c in (stroke, fill):
            if c:
                by_color[c].add(n)
    taken: dict[str, int] = defaultdict(int)
    for c in cands:
        if not c.name:
            options = by_color.get(c.color, set()) | by_color.get(c.style.get("stroke") or "", set())
            if len(options) == 1:
                c.name = next(iter(options))
        if c.name:
            c.notes = f"legend '{c.name}'; " + c.notes
            c.confidence = round(min(1.0, c.confidence + 0.05), 3)
        else:
            what = f"{c.marker} markers" if c.kind == MARKERS else ("dashed line" if c.style.get("dashes") else "line")
            c.name = f"{color_name(c.color).capitalize()} {what}"
        taken[c.name] += 1
    seen: dict[str, int] = defaultdict(int)
    for c in cands:
        if taken[c.name] > 1:
            seen[c.name] += 1
            c.name = f"{c.name} {seen[c.name]}"
