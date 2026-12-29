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
  lines such as a marked gel point), also when drawn as thin filled rectangles or outlined strokes, and
  zero-length ticks (a dot on the axis line);
* white or background fills;
* the legend: a framed box holding text (with its sample lines and symbols), or, without a frame, the
  short line and/or symbol right before a text line. The legend text becomes the series **name**,
  matched by drawing style (or by colour when the style differs slightly);
* text drawn as outlines (glyph shapes) inside the plot, tables of fit results, annotation arrows,
  brackets and call-out circles, and inset plots (smaller axes inside the plot area);
* error bars (bars through a marker, or starting at its centre as Excel draws them, in its colour or
  grey, with or without caps): noted on the series, not extracted yet. A symbol is never taken for a cap.

Lines drawn as filled shapes
----------------------------
* an **outlined stroke** (a line drawn as the thin filled outline of its stroke: Illustrator's "outline
  stroke", Nature figures) is read along its centreline (``_outline_centreline``); one running past the
  axes is cut at the clip edge;
* a **dotted line** drawn as a row of tiny filled dots (Mathematica) becomes one line through the dot
  centres, named "dotted";
* repeated identical outlines scattered over the plot (square rings) are symbols, not text.

What is kept
------------
Everything else is grouped by drawing style (stroke colour, fill colour, line width, dash pattern):

* **lines**: consecutive path pieces are joined into polylines; Bézier curves are sampled at a few
  points; vertices are returned left to right. Same-style curves that overlap in x (stacked spectra)
  stay separate series; pieces that follow one another (a dashed line drawn dash by dash) are joined.
* **markers**: small closed shapes (or the crossing strokes or filled bars of x, + and *), one point per
  symbol, at the centre of the symbol's bounding box, which is the data point for symmetric symbols and
  matplotlib's triangles; equilateral triangles (Origin, Excel) use their centroid. A filled symbol whose
  outline is drawn as a second path (Origin) is merged with it. The shape is mapped to the closest of
  FigLift's markers (circle, square, triangle, diamond, x, plus).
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

from ..core.model import ErrorBars
from .axes import parse_number
from .base import LINE, MARKERS, VECTOR, Candidate

_EPS = 1e-3
DOTTED = "dotted"                       # dash style given to dotted lines drawn as separate dots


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
    order: int = 0                      # position in drawing order (subpaths of one drawing in sequence)
    outline: float = 0.0                # > 0: centreline of a filled outline ("outlined stroke") this wide
    clip: tuple | None = None           # clip rectangle still to apply (a partly hidden filled outline)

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
            clip = d.get("_clip")
            if _partly_clipped_outline(arr, closed, fill, stroke, clip):
                # a line drawn as a filled outline that runs past the axes: kept whole for now, cut to the
                # visible part once its centreline is known (_outlines_to_strokes)
                parts = [(arr, closed)]
            else:
                parts = _clipped(arr, closed, clip)
                clip = None
            for part, part_closed in parts:
                x0, y0 = part.min(axis=0)
                x1, y1 = part.max(axis=0)
                if x1 < r.x0 or x0 > r.x1 or y1 < r.y0 or y0 > r.y1:
                    continue
                pieces.append(_Piece(idx, seq, stroke, fill, width, dashes, part, part_closed, nc, is_rect,
                                     len(d["items"]), order=len(pieces),
                                     clip=(clip.x0, clip.y0, clip.x1, clip.y1) if clip is not None else None))
    return pieces


def _partly_clipped_outline(arr: np.ndarray, closed: bool, fill, stroke, clip) -> bool:
    """A filled, unstroked closed outline bigger than a symbol, thin enough to be an outlined stroke,
    partly inside the clip region."""
    if clip is None or clip.is_empty or not closed or fill is None or stroke is not None or len(arr) < 6:
        return False
    x0, y0 = arr.min(axis=0)
    x1, y1 = arr.max(axis=0)
    if max(x1 - x0, y1 - y0) < 15:
        return False
    inside = ((arr[:, 0] >= clip.x0) & (arr[:, 0] <= clip.x1)
              & (arr[:, 1] >= clip.y0) & (arr[:, 1] <= clip.y1))
    if inside.all() or not inside.any():
        return False
    per = float(np.hypot(*np.diff(np.vstack([arr, arr[:1]]), axis=0).T).sum())
    return per > 0 and 2 * _polygon_area(arr) / per <= MAX_OUTLINE_WIDTH


def _cut_to_rect(line: np.ndarray, box) -> list[np.ndarray]:
    """The parts of a polyline inside `box` (x0, y0, x1, y1), cut exactly at its edges."""
    out: list[list] = []
    cur: list = []
    for a, b in zip(line[:-1], line[1:]):
        seg = _clip_segment(tuple(a), tuple(b), box)
        if seg is None:
            if cur:
                out.append(cur)
                cur = []
            continue
        p, q = seg
        if cur and math.hypot(p[0] - cur[-1][0], p[1] - cur[-1][1]) > 1e-6:
            out.append(cur)
            cur = []
        if not cur:
            cur = [p]
        cur.append(q)
        if math.hypot(q[0] - b[0], q[1] - b[1]) > 1e-6:      # left the box here
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [np.asarray(c, dtype=float) for c in out if len(c) >= 2]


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
        elif p.closed and not (p.n_curves == 0 and 4 <= len(p.pts) <= 5):
            bar = _thin_bar(p)           # an axis line drawn as the outline of a stroke
            if bar is not None and p.fill:
                out.append((bar[0], bar[1], bar[2], bar[3], p))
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
    "=") join it. A lone "glyph" repeated three or more times with the same outline, not along one text
    row, is a plot symbol drawn as a complex outline (a square ring), not text.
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
    # identical lone outlines scattered over the plot are symbols; a letter of vertical text (a rotated
    # axis title) is lone too, but has other letters right next to it
    lone = [ln[0] for ln in lines if len(ln) == 1]

    def same_shape(a, b) -> bool:
        return a[4] == b[4] and a[5] == b[5] and abs((a[2] - a[0]) - (b[2] - b[0])) <= 0.3 and \
            abs((a[3] - a[1]) - (b[3] - b[1])) <= 0.3

    def has_other_letter_near(g) -> bool:
        tol = 0.5 * max(g[2] - g[0], g[3] - g[1])
        return any(not same_shape(g, o) and o[0] - tol <= g[2] and g[0] - tol <= o[2] and o[1] - tol <= g[3]
                   and g[1] - tol <= o[3] for o in glyphs if o is not g)

    symbols = set()
    for g in lone:
        if id(g) in symbols:
            continue
        same = [o for o in lone if same_shape(g, o)]
        cys = [(o[1] + o[3]) / 2 for o in same]
        if len(same) >= 3 and max(cys) - min(cys) > g[3] - g[1] and \
                not any(has_other_letter_near(o) for o in same):
            symbols.update(id(o) for o in same)
    lines = [ln for ln in lines if not (len(ln) == 1 and id(ln[0]) in symbols)]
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


# ---------------------------------------------------------------------- outlined strokes
MAX_OUTLINE_WIDTH = 2.0     # thickest filled outline still read as a line (points)


def _polyline_project(p: np.ndarray, line: np.ndarray, p_arc: np.ndarray | None = None,
                      margin: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each point of `p` (n, 2): the nearest point on polyline `line`, its distance and its arc
    position along `line`. Worked in blocks of points to keep memory small; with `p_arc` (each point's
    expected arc position along `line`) a block only looks at the stretch of `line` within `margin` of
    its expected positions, which keeps long outlines fast."""
    a, b = line[:-1], line[1:]
    ab = b - a
    ll = np.maximum((ab ** 2).sum(axis=1), 1e-18)
    seg_len = np.sqrt(ll)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    qs, ds, ts = [], [], []
    for i in range(0, len(p), 256):
        blk = p[i:i + 256]
        lo, hi = 0, len(a)
        if p_arc is not None:
            lo = max(0, int(np.searchsorted(cum, p_arc[i:i + 256].min() - margin)) - 1)
            hi = min(len(a), int(np.searchsorted(cum, p_arc[i:i + 256].max() + margin)) + 1)
        sa, sab, sll = a[lo:hi], ab[lo:hi], ll[lo:hi]
        t = np.clip(((blk[:, None, :] - sa[None, :, :]) * sab[None, :, :]).sum(axis=2) / sll[None, :], 0.0, 1.0)
        q = sa[None, :, :] + t[:, :, None] * sab[None, :, :]
        d = np.hypot(q[:, :, 0] - blk[:, None, 0], q[:, :, 1] - blk[:, None, 1])
        k = np.argmin(d, axis=1)
        rows = np.arange(len(blk))
        qs.append(q[rows, k])
        ds.append(d[rows, k])
        ts.append(cum[lo + k] + t[rows, k] * seg_len[lo + k])
    return np.vstack(qs), np.concatenate(ds), np.concatenate(ts)


def _outline_centreline(pts: np.ndarray) -> tuple[np.ndarray, float] | None:
    """The centreline of a thin filled outline (a line drawn as the outline of its stroke, as
    Illustrator's "outline stroke" and Nature's figures do), or None if the shape isn't one.

    The outline runs along one side of the line, round the cap, back along the other side and round the
    other cap. Seen from a cap's tip the outline is locally a mirror image of itself (and roughly so as a
    whole): the tips are where that holds best. Between the tips are the two sides; the stroke width is
    the median distance from one side to the other. The outline is accepted if the width is at most
    MAX_OUTLINE_WIDTH and even along most of the line (60 % within half a width; the sides of a thick,
    noisy line touch where it turns sharply), the line is at least three
    widths long and its ends don't meet (a ring is a symbol). The centreline is the midpoint between each
    point of one side and its nearest point on the other, ending where the outline first reaches its full
    width behind each tip (the centre of a round cap, the tip of a butt cap). Returns (centreline vertices
    from one end to the other, stroke width).
    """
    if len(pts) > 1 and np.hypot(*(pts[0] - pts[-1])) > _EPS:
        pts = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(pts, axis=0).T)
    per = float(seg.sum())
    if per < 4.0 or len(pts) < 5:
        return None
    if 2 * _polygon_area(pts[:-1]) / per > MAX_OUTLINE_WIDTH:
        return None
    x, y = pts[:, 0], pts[:, 1]
    cum = np.concatenate([[0.0], np.cumsum(seg)])

    def at(a) -> np.ndarray:
        a = np.mod(np.asarray(a, dtype=float), per)
        return np.stack([np.interp(a, cum, x), np.interp(a, cum, y)], axis=-1)

    # tips: coarse search on a uniform resampling (whole-outline mirror symmetry), then a fine local one
    m = int(np.clip(per / 0.25, 64, 512))
    m -= m % 2
    s = np.linspace(0.0, per, m, endpoint=False)
    rs = at(s)
    half = m // 2
    j = np.arange(1, half)
    fwd = (np.arange(m)[:, None] + j[None, :]) % m
    bwd = (np.arange(m)[:, None] - j[None, :]) % m
    cost = np.hypot(rs[fwd, 0] - rs[bwd, 0], rs[fwd, 1] - rs[bwd, 1]).mean(axis=1)
    k0 = int(np.argmin(cost))
    win = max(2, int(0.05 * m))
    ks = (k0 + half + np.arange(-win, win + 1)) % m
    k1 = int(ks[np.argmin(cost[ks])])
    local = np.linspace(0.0, min(per / 4, 4.0), 81)[1:]

    def refine(s0: float) -> float:
        cand = s0 + np.linspace(-per / m, per / m, 41)
        pa = at(cand[:, None] + local[None, :])
        pb = at(cand[:, None] - local[None, :])
        cost = np.hypot(pa[..., 0] - pb[..., 0], pa[..., 1] - pb[..., 1]).mean(axis=1)
        return float(cand[np.argmin(cost)]) % per

    tip1, tip2 = refine(s[k0]), refine(s[k1])

    def side(a0: float, a1: float) -> np.ndarray:
        """Outline from arc position a0 forward to a1 (wrapping), with the original vertices."""
        span = (a1 - a0) % per
        inner = sorted(((c - a0) % per, i) for i, c in enumerate(cum[:-1]))
        out = [at(a0)] + [pts[i] for d, i in inner if 0 < d < span] + [at(a1)]
        return np.array(out)

    a_raw, b_raw = side(tip1, tip2), side(tip2, tip1)[::-1]
    len_a = float(np.hypot(*np.diff(a_raw, axis=0).T).sum())
    step = max(0.1, len_a / 1500)
    len_b = float(np.hypot(*np.diff(b_raw, axis=0).T).sum())
    a_side = _densify(a_raw, step)
    b_side = _densify(b_raw, step)
    # the partner of a point on one side is at about the same fraction of the way along the other side
    t_a = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(a_side, axis=0).T))])
    t_b = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(b_side, axis=0).T))])
    band = max(10.0, 0.1 * max(len_a, len_b))
    q_ab, d_ab, _ = _polyline_project(a_side, b_raw, t_a * len_b / max(len_a, 1e-9), band)
    q_ba, d_ba, t_ba = _polyline_project(b_side, a_raw, t_b * len_a / max(len_b, 1e-9), band)
    width = float(np.median(d_ab))
    if width <= 0.02 or width > MAX_OUTLINE_WIDTH or len_a - width < max(3 * width, 1.5):
        return None
    body = d_ab[(t_a > 2 * width) & (t_a < len_a - 2 * width)]
    # (where a thick, noisy line turns sharply its two sides touch: 60 % even is enough)
    if body.size == 0 or np.mean(np.abs(body - width) <= 0.5 * width + 0.1) < 0.6:
        return None
    mids = np.vstack([(a_side + q_ab) / 2, (b_side + q_ba) / 2])
    gap = np.concatenate([d_ab, d_ba])
    pos = np.concatenate([t_a, t_ba])        # order along the line: arc position on side A
    keep = gap >= 0.8 * width                # inside the caps the two sides close in
    line = mids[keep][np.argsort(pos[keep], kind="stable")]

    def cap_end(tip: float) -> np.ndarray:
        js = np.arange(1, int((2 * width + 0.5) / 0.02)) * 0.02
        pa, pb = at(tip + js), at(tip - js)
        hit = np.nonzero(np.hypot(*(pa - pb).T) >= 0.95 * width)[0]
        if not hit.size:
            return at(tip)
        return (pa[hit[0]] + pb[hit[0]]) / 2

    end1, end2 = cap_end(tip1), cap_end(tip2)
    inner = (np.hypot(*(line - end1).T) > 0.5 * width) & (np.hypot(*(line - end2).T) > 0.5 * width)
    line = _dedupe(_simplify(np.vstack([end1, line[inner], end2]), min(0.05, 0.2 * width)))
    if len(line) < 2 or np.hypot(*(line[0] - line[-1])) < 2 * width + 0.5:
        return None                      # a closed loop (a ring-shaped symbol), not a line
    return line, width


def _densify(poly: np.ndarray, step: float) -> np.ndarray:
    """The polyline with extra points on its segments, at most `step` apart (its vertices kept)."""
    out = [poly[:1]]
    for a, b in zip(poly[:-1], poly[1:]):
        n = int(math.ceil(float(np.hypot(*(b - a))) / step))
        if n > 1:
            t = np.linspace(0.0, 1.0, n + 1)[1:, None]
            out.append(a + t * (b - a))
        else:
            out.append(b[None, :])
    return np.vstack(out)


def _outlines_to_strokes(pieces: list[_Piece], glyphs: list, area) -> None:
    """Read thin filled outlines (lines drawn as filled shapes) as stroked lines along their centre.

    Glyph outlines (text drawn as paths) and thin filled rectangles (frames, ticks, rules, the arms of
    "+" symbols) are left alone. A curve outline shorter than 6 pt that doesn't continue another one is a
    bracket or a letter of outlined text, not data: it is dropped. The piece keeps its drawing order and
    becomes an open stroke in its fill colour; its `outline` is the width.
    """
    extra: list[_Piece] = []
    curves: list[_Piece] = []
    for p in pieces:
        if p.removed or not p.fill or p.stroke or not p.closed:
            if p.clip is not None and not p.removed:
                p.removed = "hidden (clipped)"
            continue
        x0, y0, x1, y1 = p.bbox
        cx, cy = p.center
        if any(g.color == p.fill and g.x0 - 0.2 <= cx <= g.x1 + 0.2 and g.y0 - 0.2 <= cy <= g.y1 + 0.2
               for g in glyphs):
            continue
        if _thin_bar(p) is not None:
            continue                     # frames, ticks, rules and symbol arms stay as they are
        if p.is_rect or len(p.pts) < 6 or max(x1 - x0, y1 - y0) < 2.0:
            if p.clip is not None:
                p.removed = "hidden (clipped)"
            continue
        res = _outline_centreline(p.pts)
        if res is None:
            if p.clip is not None:
                p.removed = "hidden (clipped)"
            continue
        line, width = res
        if p.clip is not None:
            parts = _cut_to_rect(line, p.clip)
            if not parts:
                p.removed = "hidden (clipped)"
                continue
            line = parts[0]
            for part in parts[1:]:
                q = _Piece(p.shape, p.seq, p.fill, None, round(width, 2), p.dashes, part, False,
                           n_items=p.n_items, order=p.order, outline=width)
                extra.append(q)
        if area is not None:
            ax0, ay0, ax1, ay1 = area
            tol = 1.0 + width
            on_frame = (np.abs(line[:, 0] - ax0) < tol) | (np.abs(line[:, 0] - ax1) < tol) | \
                (np.abs(line[:, 1] - ay0) < tol) | (np.abs(line[:, 1] - ay1) < tol)
            if on_frame.all() and len(line) <= 5:
                p.removed = "axis/grid line"     # axis lines drawn as one outline (an "L")
                continue
        p.pts = line
        p.closed = False
        p.n_curves = 0
        p.stroke, p.fill = p.fill, None
        p.width = round(width, 2)
        p.outline = width
        p.__dict__.pop("bbox", None)    # cached_property
        curves.append(p)
    pieces.extend(extra)
    curves += extra
    for p in pieces:
        if p.clip is not None and not p.outline and not p.removed:
            p.removed = "hidden (clipped)"
    ends = [(p, e) for p in curves for e in (p.pts[0], p.pts[-1])]
    for p in curves:
        if float(np.hypot(*np.diff(p.pts, axis=0).T).sum()) >= 6.0:
            continue
        tol = max(1.0, 2 * p.outline)
        joined = any(q is not p and q.stroke == p.stroke
                     and min(np.hypot(*(e - p.pts[0])), np.hypot(*(e - p.pts[-1]))) < tol for q, e in ends)
        if not joined:
            p.removed = "short outline (a bracket or letter)"
    # pieces of one line measure a little differently: one width per colour and similar width (style key)
    by_color: dict[str, list[_Piece]] = defaultdict(list)
    for p in pieces:
        if p.outline:
            by_color[p.stroke].append(p)
    for ps in by_color.values():
        ps.sort(key=lambda q: q.outline)
        group = [ps[0]]
        for q in ps[1:] + [None]:
            if q is not None and q.outline <= 1.3 * group[0].outline:
                group.append(q)
                continue
            w = round(float(np.median([g.outline for g in group])), 2)
            for g in group:
                g.width = w
            group = [q]


# ---------------------------------------------------------------------- cleaning
def _drop_frame_and_grid(pieces: list[_Piece], area) -> None:
    x0, y0, x1, y1 = area
    w, h = x1 - x0, y1 - y0
    by_shape: dict[int, list[_Piece]] = defaultdict(list)
    for p in pieces:
        by_shape[p.shape].append(p)
    dots: dict[str, list[_Piece]] = defaultdict(list)    # dots right on an axis line
    for p in pieces:
        if p.removed:
            continue
        colors = [c for c in (p.stroke, p.fill) if c]
        if all(_lum(c) > 0.94 and _is_gray(c) for c in colors):
            p.removed = "white"
            continue
        bx0, by0, bx1, by1 = p.bbox
        if p.fill and not p.stroke and (bx1 - bx0) * (by1 - by0) > 0.25 * w * h and \
                _polygon_area(p.pts) > 0.3 * (bx1 - bx0) * (by1 - by0):
            p.removed = "background"     # (a thin outline across the plot is a line: _outlines_to_strokes)
            continue
        if p.closed and p.n_curves == 0 and len(p.pts) <= 5 and \
                abs(bx0 - x0) < 2 and abs(bx1 - x1) < 2 and abs(by0 - y0) < 2 and abs(by1 - y1) < 2:
            p.removed = "frame"
            continue
        cx, cy = p.center
        if p.size <= 1.0 and p.closed:
            for edge, on in (("x0", abs(cx - x0) < 0.4), ("x1", abs(cx - x1) < 0.4),
                             ("y0", abs(cy - y0) < 0.4), ("y1", abs(cy - y1) < 0.4)):
                inside = y0 - 1 <= cy <= y1 + 1 if edge[0] == "x" else x0 - 1 <= cx <= x1 + 1
                if on and inside:
                    dots[edge].append(p)         # (a corner dot lies on two edges)
        bar = _thin_bar(p)
        if bar is not None:
            kind, const, lo, hi, thick = bar
            # a tick touches the axis line (a filled one reaches its middle); the arm of a "+" symbol next
            # to the axis (another bar of its drawing crossing it in the middle) is not a tick
            reach = 1.0 if not thick else 0.6 + thick / 2
            if thick and hi - lo < 15 and any(q is not p and math.hypot(q.center[0] - cx, q.center[1] - cy)
                                               < 0.3 * p.size for q in by_shape[p.shape]):
                continue
            if kind == "h":
                # (one that ends inside the plot on both sides may be a long error bar)
                if hi - lo >= 0.5 * w and (lo <= x0 + 2 or hi >= x1 - 2):
                    p.removed = "axis/grid line"
                elif hi - lo < 15 and y0 - reach <= const <= y1 + reach and \
                        min(abs(lo - x0), abs(hi - x0), abs(lo - x1), abs(hi - x1)) < reach:
                    p.removed = "tick"
            else:
                if hi - lo >= 0.5 * h and (lo <= y0 + 2 or hi >= y1 - 2):
                    p.removed = "axis/grid line"
                elif hi - lo < 15 and x0 - reach <= const <= x1 + reach and \
                        min(abs(lo - y0), abs(hi - y0), abs(lo - y1), abs(hi - y1)) < reach:
                    p.removed = "tick"
    # zero-length ticks (the round cap alone): a row of dots on an axis line, well apart (a dotted data
    # line running along the axis has its dots close together)
    for edge, ds in dots.items():
        pos = sorted(p.center[1] if edge[0] == "x" else p.center[0] for p in ds)
        pos = [q for k, q in enumerate(pos) if k == 0 or q - pos[k - 1] > 0.3]   # one dot drawn twice
        if len(pos) >= 3 and min(np.diff(pos)) >= 3.0:
            for p in ds:
                p.removed = "tick"


def _polygon_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)))


def _thin_bar(p: _Piece) -> tuple[str, float, float, float, float] | None:
    """A straight axis-parallel stroke: a segment, a thin filled rectangle, or the filled outline of a
    straight stroke with rounded ends (how Mathematica, Illustrator and others draw tick marks, frames and
    axis lines). Returns (orientation "h"/"v", position across, start, end along, thickness), or None."""
    x0, y0, x1, y1 = p.bbox
    dx, dy = x1 - x0, y1 - y0
    if p.is_segment:
        if dy < 0.05 * max(dx, 1e-6) + 0.05:
            return ("h", (y0 + y1) / 2, x0, x1, 0.0)
        if dx < 0.05 * max(dy, 1e-6) + 0.05:
            return ("v", (x0 + x1) / 2, y0, y1, 0.0)
        return None
    if not (p.closed and min(dx, dy) < 1.5):
        return None
    if p.n_curves == 0 and 4 <= len(p.pts) <= 5:
        d = np.diff(p.pts, axis=0)
        if not np.all((np.abs(d[:, 0]) < 0.05) | (np.abs(d[:, 1]) < 0.05)):
            return None                  # a rotated bar
        ratio = 1.25
    elif p.fill is not None and p.stroke is None and max(dx, dy) >= 1.5:
        # an outlined straight stroke (round or square ends): axis-parallel only if its thin side is just
        # the stroke width (a slightly sloped data segment is thin too, but wider than its stroke)
        per = float(np.hypot(*np.diff(np.vstack([p.pts, p.pts[:1]]), axis=0).T).sum())
        width = 2 * _polygon_area(p.pts) / per if per > 0 else 0.0
        if min(dx, dy) > 1.15 * width + 0.05:
            return None
        ratio = 2.5
    else:
        return None
    if dx >= ratio * dy:
        return ("h", (y0 + y1) / 2, x0, x1, dy)
    if dy >= ratio * dx:
        return ("v", (x0 + x1) / 2, y0, y1, dx)
    return None


def _insets(pieces: list[_Piece], area, lines: list[_TextLine]) -> list[tuple[float, float, float, float]]:
    """Smaller axes drawn inside the plot area (an inset plot), as boxes including their tick labels.

    An inset is a frame (or an L of two axis lines) at least 15% of the plot area on each side, inside
    it, with at least two tick marks on its bottom or left edge, or at least two numbers (tick labels)
    printed just left of or below it.
    """
    x0, y0, x1, y1 = area
    w, h = x1 - x0, y1 - y0
    # an inset's frame is long enough to have been taken for a grid line already
    live = [p for p in pieces if not p.removed or p.removed == "axis/grid line"]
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
        sample_shapes = set()
        for g, p in cands:
            bx0, _, bx1, _ = p.bbox
            if p is first or g <= g0 + 0.25 * h or (bx0 < fx1 and bx1 > fx0):
                p.removed = "legend"
                sample_shapes.add(p.shape)
                if ln.text:
                    names.setdefault(p.key, ln.text)
        # the rest of a sample drawn as several subpaths (a dotted sample line drawn dot by dot)
        for p in live:
            if not p.removed and p.shape in sample_shapes and ln.x0 - 6 * h <= p.bbox[0] and \
                    p.bbox[2] <= ln.x0 + 0.5 and abs(p.center[1] - ln.cy) <= 0.45 * h:
                p.removed = "legend"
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


def _point_symmetric(p: _Piece) -> bool:
    """True if the outline looks the same turned half round about its box centre (circle, square,
    diamond, hexagon): a plotted symbol. An arrowhead points one way and doesn't."""
    pts = np.asarray(p.pts, dtype=float)
    if len(pts) < 3 or p.size <= 0:
        return False
    a, b = pts, np.roll(pts, -1, axis=0)
    ab = b - a
    ab2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-300)
    mirrored = 2 * np.asarray(p.center) - pts
    ap = mirrored[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("ijk,jk->ij", ap, ab) / ab2, 0.0, 1.0)
    d = ap - t[:, :, None] * ab[None, :, :]
    return float(np.sqrt(np.einsum("ijk,ijk->ij", d, d)).min(axis=1).max()) <= 0.08 * p.size


def _bar_on_symbol(p: _Piece, head: _Piece, k_end: int) -> bool:
    """True if stroke `p`, whose end `k_end` lies inside `head`, is an error bar on a plotted symbol and
    not an arrow's shaft.

    An error bar is parallel to an axis and aimed at the symbol's centre. It either starts at the centre
    (a bar drawn on one side only; Excel draws each half that way) or runs through it and stops inside
    the symbol (its short side stays hidden behind the symbol). A stroke centred on the symbol is a bar
    or the cap of a short one. An arrow's shaft stops short of the head's centre or runs on to its tip. A head that looks the same turned half round (circle, square,
    diamond) has no tip.
    """
    a, b = np.asarray(p.pts[k_end], dtype=float), np.asarray(p.pts[1 - k_end], dtype=float)
    if min(abs(a[0] - b[0]), abs(a[1] - b[1])) >= 0.05:
        return False
    d = (a - b) / max(float(np.hypot(*(a - b))), 1e-9)       # along the stroke, into the head
    x0, y0, x1, y1 = head.bbox
    reach = abs(d[0]) * (x1 - x0) / 2 + abs(d[1]) * (y1 - y0) / 2
    centres = [np.asarray(head.center)]
    v = _distinct_vertices(head.pts)
    if len(v) == 3:                                          # an equilateral triangle sits on its centroid
        centres.append(np.mean(v, axis=0))
    for c in centres:
        rel = a - c
        if abs(float(((a + b) / 2 - c) @ d)) < 0.3:          # centred on the symbol: a cap, or a short bar
            return True
        if abs(float(rel[0] * d[1] - rel[1] * d[0])) > 0.3:  # not aimed at the centre
            continue
        along = float(rel @ d)
        if abs(along) < 0.3:
            return True
        if along > 0 and (_point_symmetric(head) or along < reach - 0.1 * head.size):
            return True
    return False


def _drop_arrows(pieces: list[_Piece], small: float) -> None:
    """Annotation arrows: a straight stroke with a small filled head of its colour at one end only.
    Error bars that end inside their own symbol are left alone (:func:`_bar_on_symbol`)."""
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
            k_end = 0 if ends[0] else 1
            if any(_bar_on_symbol(p, heads[k], k_end) for k in ends[k_end]):
                continue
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


def _bar_shape(p: _Piece) -> bool | None:
    """A closed four-corner outline at least 2.5 times as long as wide (one arm of a "+" or "x" drawn as
    a filled bar): True if axis-parallel, False if rotated, None if not a bar."""
    if not p.closed or p.n_curves:
        return None
    k = _distinct_vertices(p.pts)
    if len(k) != 4:
        return None
    e1, e2 = k[1] - k[0], k[2] - k[1]
    a, b = float(np.hypot(*e1)), float(np.hypot(*e2))
    if min(a, b) <= 0 or max(a, b) < 2.5 * min(a, b):
        return None
    return all(abs(e[0]) < 0.05 * np.hypot(*e) or abs(e[1]) < 0.05 * np.hypot(*e) for e in (e1, e2))


def _shape_of(pieces: list[_Piece]) -> str:
    if any(p.n_curves for p in pieces):
        return "circle"
    segs = [p for p in pieces if p.is_segment]
    if len(segs) >= 2 and len(segs) == len(pieces):
        axis_aligned = all(abs(p.pts[0, 0] - p.pts[1, 0]) < 0.05 or abs(p.pts[0, 1] - p.pts[1, 1]) < 0.05 for p in segs)
        return "plus" if axis_aligned else "x"
    if len(pieces) >= 2:
        # crossing filled bars: "+" (axis-parallel), "x" or "*" (some of them rotated)
        bars = [_bar_shape(p) for p in pieces]
        if all(b is not None for b in bars):
            return "plus" if all(bars) else "x"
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
    if n > 4:
        # a many-cornered outline (a ring: outer and inner outline in one path, rounded corners)
        k = np.asarray(keep)
        (x0, y0), (x1, y1) = k.min(axis=0), k.max(axis=0)
        s = max(x1 - x0, y1 - y0)

        def near(pt, tol):
            return float(np.min(np.hypot(*(k - np.asarray(pt)).T))) < tol * s

        corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
        mids = [((x0 + x1) / 2, y0), ((x0 + x1) / 2, y1), (x0, (y0 + y1) / 2), (x1, (y0 + y1) / 2)]
        if s > 0 and all(near(c, 0.15) for c in corners):
            return "square"
        if s > 0 and all(near(m, 0.1) for m in mids) and not any(near(c, 0.25) for c in corners):
            return "diamond"
    return "circle"


def _dotted_runs(units: list[_Unit]) -> tuple[list[list[_Unit]], list[_Unit]]:
    """Dotted lines drawn as a row of tiny filled dots, one after another (Mathematica does this).

    A run is at least 8 filled dots of one size (at most 1.6 pt; hollow symbols are never dots), each
    drawn right after the previous one at
    0.5-4 dot sizes from it, evenly spaced (80 % of the gaps within -25 %/+33 % of the median gap). Dots
    of the same size just past a run's ends (the pattern restarting, or drawn out of order) join it.
    Returns (runs of dots in line order, the other units).
    """
    dots = [u for u in units if 0 < u.size <= 1.6 and all(q.closed and q.fill and not q.stroke for q in u.pieces)]
    if len(dots) < 8:
        return [], units
    dots.sort(key=lambda u: min(q.order for q in u.pieces))
    runs: list[list[_Unit]] = []
    cur = [dots[0]]
    for u in dots[1:]:
        a = cur[-1]
        s = max(a.size, u.size)
        d = math.hypot(a.center[0] - u.center[0], a.center[1] - u.center[1])
        if abs(a.size - u.size) <= 0.25 * s and 0.5 * s <= d <= 4.0 * s + 0.5:
            cur.append(u)
        else:
            runs.append(cur)
            cur = [u]
    runs.append(cur)
    good = []
    for r in runs:
        if len(r) < 8:
            continue
        c = np.array([u.center for u in r])
        gaps = np.hypot(*np.diff(c, axis=0).T)
        m = float(np.median(gaps))
        if m > 0 and np.mean((gaps > 0.75 * m) & (gaps < 1.33 * m)) >= 0.8:
            good.append(r)
    if not good:
        return [], units
    used = {id(u) for r in good for u in r}
    changed = True
    while changed:
        changed = False
        for u in dots:
            if id(u) in used:
                continue
            for r in good:
                s = float(np.median([v.size for v in r]))
                if abs(u.size - s) > 0.25 * s:
                    continue
                for end, at in ((r[0], 0), (r[-1], len(r))):
                    if math.hypot(end.center[0] - u.center[0], end.center[1] - u.center[1]) <= 4.0 * s + 0.5:
                        r.insert(at, u)
                        used.add(id(u))
                        changed = True
                        break
                if id(u) in used:
                    break
    return good, [u for u in units if id(u) not in used]


def _simplify(pts: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker: drop vertices within `tol` of the line through their neighbours."""
    if len(pts) < 3:
        return pts
    keep = np.zeros(len(pts), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        ab = b - a
        n = float(np.hypot(*ab))
        seg = pts[i + 1:j]
        if n < 1e-12:
            d = np.hypot(*(seg - a).T)
        else:
            d = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / n
        k = int(np.argmax(d))
        if d[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return pts[keep]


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


def _merge_close(pts: np.ndarray, tol: float) -> np.ndarray:
    """Replace runs of consecutive vertices closer than `tol` by their mean."""
    if len(pts) < 2:
        return pts
    out, run = [], [pts[0]]
    for q in pts[1:]:
        if np.hypot(*(q - run[-1])) < tol:
            run.append(q)
        else:
            out.append(np.mean(run, axis=0))
            run = [q]
    out.append(np.mean(run, axis=0))
    return np.asarray(out)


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
    _outlines_to_strokes(pieces, glyphs, area)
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
    line_sets: list[tuple[tuple, list[_Piece]]] = []
    n_dots: dict[tuple, int] = {}
    loose_all: list[tuple[tuple, _Piece]] = []
    for key, ps in groups.items():
        units, loose, lines = _units(ps, small)
        runs, units = _dotted_runs(units)
        for r in runs:
            # a dotted line drawn dot by dot: one line through the dot centres (straight stretches simplified)
            size = float(np.median([u.size for u in r]))
            centres = _simplify(np.array([u.center for u in r]), 0.05)
            color = key[1] or key[0]
            dkey = (color, None, round(size, 2), DOTTED)
            first = min((q for u in r for q in u.pieces), key=lambda q: q.order)
            piece = _Piece(-1, first.seq, color, None, size, DOTTED, centres, False, order=first.order)
            for lk, ls in line_sets:
                if lk == dkey:
                    ls.append(piece)
                    break
            else:
                line_sets.append((dkey, [piece]))
            n_dots[dkey] = n_dots.get(dkey, 0) + len(r)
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

    bars, marker_sets, loose_left, cap_sizes = _error_bars(marker_sets, line_sets, loose_all)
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
    outlined = {p.key for p in live if p.outline}
    for key, ls in line_sets:
        stroke, fill, width, dashes = key
        chains = _chains(ls)
        for tr in _tracks(chains, gap_limit):
            pts = _dedupe(tr)
            if key in outlined:
                pts = _merge_close(pts, max(0.1, 0.6 * width))   # the touching ends of two outline pieces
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
            if dashes == DOTTED:
                notes.append(f"dotted (drawn as {n_dots.get(key, 0)} separate dots)")
            elif dashes:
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
        _assign_error_bars(cands, bars, cap_sizes)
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


def _error_bars(marker_sets: list[tuple[tuple, list[_Unit]]], line_sets: list[tuple[tuple, list[_Piece]]],
                loose_all: list[tuple[tuple, _Piece]]):
    """Find error bars among the loose straight segments.

    A **bar** is an axis-parallel segment on the vertical (or horizontal) line through a data point (a
    symbol's centre, or a vertex of a few-point line) that covers the point, drawn in the symbol's colour
    or in grey/black. It may run through the point (matplotlib, Origin) or start at it: Excel draws the
    upper and the lower half separately from the symbol's centre, and with a near-zero error such a half
    is only a fraction of a point long. A **cap** is a short segment centred on a bar's end. A symbol
    is never a cap: only "_"-like symbols (strokes, no closed outline) sitting on the far ends of bars
    (the ends away from the data point) are, and strokes crossing right on another series' symbol (the
    bars and caps of a zero-length error, in grey or the symbol's colour) are error-bar pieces too.

    Returns (bars as (style key, piece), marker sets without caps, the other loose segments, the
    lengths of the caps found).
    """
    marker_sets, freed = _free_bar_crosses(marker_sets)
    loose_all = loose_all + freed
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
    bar_ends: list[np.ndarray] = []     # every end of every bar
    far_ends: list[np.ndarray] = []     # the ends away from the data point
    rest: list[tuple[tuple, _Piece]] = []
    for key, p in loose_all:
        (ax_, ay_), (bx_, by_) = p.pts
        hit = False
        near = np.zeros(len(cen), dtype=bool)
        if cen.size:
            if abs(ax_ - bx_) < 0.05:     # vertical bar
                lo, hi = min(ay_, by_), max(ay_, by_)
                near = (np.abs(cen[:, 0] - ax_) < 0.3) & (cen[:, 1] >= lo - 0.3) & (cen[:, 1] <= hi + 0.3)
            elif abs(ay_ - by_) < 0.05:   # horizontal bar
                lo, hi = min(ax_, bx_), max(ax_, bx_)
                near = (np.abs(cen[:, 1] - ay_) < 0.3) & (cen[:, 0] >= lo - 0.3) & (cen[:, 0] <= hi + 0.3)
            # bars are drawn in the symbol's colour, or in black/grey
            near &= np.array([p.stroke in colors[k] or _is_gray(p.stroke) for k in range(len(cen))],
                             dtype=bool)
            hit = bool(near.any())
        hits = cen[near]
        starts_at_point = hit and min(float(np.min(np.hypot(*(hits - e).T))) for e in p.pts) < 0.3
        if hit and (p.size > 0.5 or starts_at_point):
            bars.append((key, p))
            for e in p.pts:
                bar_ends.append(e)
                if float(np.min(np.hypot(*(hits - e).T))) > 0.3:
                    far_ends.append(e)
        else:
            rest.append((key, p))
    loose_left: list[tuple[tuple, _Piece]] = []
    ends = np.asarray(bar_ends) if bar_ends else np.zeros((0, 2))
    cap_sizes: list[float] = []
    for key, p in rest:
        c = np.asarray(p.center)
        if not (ends.size and np.min(np.hypot(*(ends - c).T)) < 0.3):   # else: a cap
            loose_left.append((key, p))
        else:
            cap_sizes.append(p.size)
    far = np.asarray(far_ends) if far_ends else np.zeros((0, 2))
    symbols = [(u.center, {c for c in key[:2] if c}) for key, us in marker_sets for u in us
               if any(q.closed for q in u.pieces)]
    sym_xy = np.asarray([s[0] for s in symbols]) if symbols else np.zeros((0, 2))
    kept = []
    for key, us in marker_sets:
        strokes = [u for u in us if not any(q.closed for q in u.pieces)]
        if far.size and strokes and len(strokes) == len(us):
            # "_" symbols (matplotlib draws its caps as markers) on the far ends of bars
            on_ends = sum(1 for u in us if np.min(np.hypot(*(far - np.asarray(u.center)).T)) < 0.3)
            if on_ends >= 0.8 * len(us):
                cap_sizes += [u.size for u in us]
                continue
        if strokes and sym_xy.size and bars:
            mine = {c for c in key[:2] if c}
            gray = all(_is_gray(c) for c in mine)
            drop = set()
            for u in strokes:
                for k in np.nonzero(np.hypot(*(sym_xy - np.asarray(u.center)).T) < 0.5)[0]:
                    if gray or mine & symbols[k][1]:
                        drop.add(id(u))
            us = [u for u in us if id(u) not in drop]
        if us:
            kept.append((key, us))
    return bars, kept, loose_left, cap_sizes


def _free_bar_crosses(marker_sets: list[tuple[tuple, list[_Unit]]]):
    """Short x and y error bars that cross on a symbol look like a "+" symbol of their own (two small
    strokes sharing a centre, caps included). Take such a unit apart again when it is made of
    axis-parallel strokes only and one of them runs through the centre of a closed symbol drawn in its
    colour (or the unit is grey or black): its strokes are bars and caps.

    Returns (marker sets without those units, their strokes as loose (style key, piece) pairs).
    """
    symbols = [(u.center, {c for c in key[:2] if c}) for key, us in marker_sets for u in us
               if any(q.closed for q in u.pieces)]
    if not symbols:
        return marker_sets, []
    sym = np.asarray([c for c, _ in symbols])
    kept, freed = [], []
    for key, us in marker_sets:
        mine = {c for c in key[:2] if c}
        gray = all(_is_gray(c) for c in mine)
        stay = []
        for u in us:
            parallel = all(q.is_segment and min(abs(q.pts[0][0] - q.pts[1][0]), abs(q.pts[0][1] - q.pts[1][1])) < 0.05
                           for q in u.pieces)
            through = False
            if parallel and len(u.pieces) >= 2:
                for q in u.pieces:
                    (x0, y0), (x1, y1) = q.pts
                    if abs(x0 - x1) < 0.05:
                        on = (np.abs(sym[:, 0] - x0) < 0.3) & (sym[:, 1] >= min(y0, y1) - 0.3) & \
                             (sym[:, 1] <= max(y0, y1) + 0.3)
                    else:
                        on = (np.abs(sym[:, 1] - y0) < 0.3) & (sym[:, 0] >= min(x0, x1) - 0.3) & \
                             (sym[:, 0] <= max(x0, x1) + 0.3)
                    if any(gray or mine & symbols[k][1] for k in np.nonzero(on)[0]):
                        through = True
                        break
            if through:
                freed += [(key, q) for q in u.pieces]
            else:
                stay.append(u)
        if stay:
            kept.append((key, stay))
    return kept, freed


def image_check(doc, page: int, rect, found: list[Candidate] | None = None) -> str:
    """Why the figure's image should be traced as well as its drawing read; "" when the drawing will do.

    * pictures cover 30 % or more of the plot area: the plot is (partly) an embedded image, and what the
      drawing holds may only be annotations on top of it;
    * three or more small pictures sit inside the plot area: symbols pasted in as pictures (Nature
      figures do this), which the drawing doesn't contain;
    * `found` (vector candidates) has nothing usable: no series of three or more points with a
      confidence of at least 50 % spanning a tenth of the plot.

    Returns the reason in plain words.
    """
    rect = _norm_rect(rect)
    area = plot_area(doc, page, rect) or rect
    ax0, ay0, ax1, ay1 = area
    aw, ah = ax1 - ax0, ay1 - ay0
    if aw <= 0 or ah <= 0:
        return ""
    pg = doc._doc[page]
    m = pg.rotation_matrix
    n = 64
    mask = np.zeros((n, n), dtype=bool)
    small = 0
    for info in pg.get_image_info():
        r = pymupdf.Rect(info["bbox"]) * m
        if r.is_empty or r.x1 <= ax0 or r.x0 >= ax1 or r.y1 <= ay0 or r.y0 >= ay1:
            continue
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if max(r.width, r.height) <= max(12.0, 0.1 * max(aw, ah)) and ax0 <= cx <= ax1 and ay0 <= cy <= ay1:
            small += 1
        i0 = int(np.clip((r.x0 - ax0) / aw * n, 0, n))
        i1 = int(np.clip(math.ceil((r.x1 - ax0) / aw * n), 0, n))
        j0 = int(np.clip((r.y0 - ay0) / ah * n, 0, n))
        j1 = int(np.clip(math.ceil((r.y1 - ay0) / ah * n), 0, n))
        mask[j0:j1, i0:i1] = True
    if mask.mean() >= 0.3:
        return "the plot is partly or wholly a picture"
    if small >= 3:
        return "some symbols are pictures"
    if found is not None:
        usable = False
        for c in found:
            pts = np.asarray(c.points) if c.points else np.zeros((0, 2))
            if c.confidence >= 0.5 and len(pts) >= 3 and \
                    (np.ptp(pts[:, 0]) >= 0.1 * aw or np.ptp(pts[:, 1]) >= 0.1 * ah):
                usable = True
                break
        if found and not usable:
            return "the drawing has nothing that looks like a data series"
    return ""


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


def _assign_error_bars(cands: list[Candidate], bars, cap_sizes=()) -> None:
    """Give every error bar to the data point it belongs to, and note the count on each series.

    A bar belongs to a point that lies on it: within 0.3 pt of its line and inside its length. Each bar
    goes to one point only: a point drawn in the bar's colour before one of another colour (bars of two
    series can share an x), then the point nearest the bar's middle. The ends kept are the ones away from
    the point: both for a bar drawn through the point (matplotlib, Origin), the far one for a half that
    starts at the point (Excel draws the upper and lower half separately; a half of zero length is an
    error of zero and is kept as such). Vertical bars are y errors, horizontal bars x errors.

    The caps of a bar of (almost) no length lie across the point like a bar of the other direction. A
    stroke is taken for such a cap when it is centred on the end of a bar of the other direction, is long
    enough to see (1 pt) and no longer than the figure's other caps (`cap_sizes`, with 30 % to spare);
    a figure without caps has none. Excel also draws an error of zero as two stubs a fraction of a point
    long: when no bar of a series is longer than half a point along an axis, that axis has no error bars.
    """
    owners: list[tuple[Candidate, int]] = []
    xy: list[tuple[float, float]] = []
    for c in cands:
        for k, q in enumerate(c.points):
            owners.append((c, k))
            xy.append(q)
    if not xy:
        return
    pts = np.asarray(xy, dtype=float)
    colors = [{col for col in (c.color, c.style.get("stroke"), c.style.get("fill")) if col} for c in cands]
    color_of = {id(c): cols for c, cols in zip(cands, colors)}
    segs = [(np.asarray(p.pts[0], dtype=float), np.asarray(p.pts[1], dtype=float)) for _, p in bars]
    upright = [abs(a[0] - b[0]) <= abs(a[1] - b[1]) for a, b in segs]
    longest_cap = max(cap_sizes, default=0.0)

    def is_cap(k: int) -> bool:
        a, b = segs[k]
        size = float(np.hypot(*(a - b)))
        if not 1.0 <= size <= 1.3 * longest_cap:
            return False
        mid = (a + b) / 2
        return any(upright[j] != upright[k] and min(float(np.hypot(*(e - mid))) for e in segs[j]) < 0.3
                   for j in range(len(segs)) if j != k)

    for n, (_, p) in enumerate(bars):
        if is_cap(n):
            continue
        a, b = segs[n]
        vertical = upright[n]
        along, across = (1, 0) if vertical else (0, 1)
        lo, hi = min(a[along], b[along]), max(a[along], b[along])
        on = (np.abs(pts[:, across] - a[across]) < 0.3) & (pts[:, along] >= lo - 0.3) & (pts[:, along] <= hi + 0.3)
        hits = np.nonzero(on)[0]
        if not len(hits):
            continue
        mid = (a + b) / 2
        best = min(hits, key=lambda k: (not any(_rgb_dist(p.stroke, col) <= 0.05
                                                for col in color_of[id(owners[k][0])]) if p.stroke else True,
                                        float(np.hypot(*(pts[k] - mid)))))
        c, k = owners[best]
        q = pts[best]
        d = [float(np.hypot(*(e - q))) for e in (a, b)]
        if min(d) < 0.3:    # starts at the point: the other end is the bar's end, however short the bar
            ends = [b if d[0] <= d[1] else a]
        else:
            ends = [a, b]
        if c.errors[k] is None:
            c.errors[k] = ErrorBars()
        target = c.errors[k].y if vertical else c.errors[k].x
        for e in ends:
            if len(target) < 2:
                target.append((float(e[0]), float(e[1])))
    for c in cands:
        for axis in ("x", "y"):
            lengths = [float(np.hypot(e[0] - q[0], e[1] - q[1]))
                       for q, err in zip(c.points, c.errors) if err for e in getattr(err, axis)]
            if lengths and max(lengths) < 0.5:   # stubs of an error of zero: nothing to read on this axis
                for err in c.errors:
                    if err:
                        getattr(err, axis).clear()
        c.errors = [e or None for e in c.errors]
        n = c.n_errors
        if n:
            c.notes += f"; error bars read on {n} point{'s' if n != 1 else ''}"


def _drop_invalid(cands: list[Candidate], cal) -> None:
    """With a calibration, drop points that land at zero/negative values on a log axis."""
    if cal.problem():
        return
    for c in cands:
        keep, errors = [], []
        for p, e in zip(c.points, c.errors):
            try:
                x, y = cal.to_data(*p)
            except (ValueError, OverflowError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                keep.append(p)
                errors.append(e)
        if len(keep) != len(c.points):
            c.notes += f"; {len(c.points) - len(keep)} points with invalid values dropped"
            c.points = keep
            c.filled = [False] * len(keep)
            c.errors = errors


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
        old = list(c.points)
        n_out = len(flags) - sum(flags)
        errors = None
        if c.kind == MARKERS or len(c.points) < 2:
            keep = [p for p, ok in zip(c.points, flags) if ok]
            errors = [e for e, ok in zip(c.errors, flags) if ok]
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
        if errors is None:   # a clipped line has new vertices: keep the bars of those that stayed in place
            had = [(p, e) for p, e in zip(old, c.errors) if e]
            errors = [next((e for p, e in had if math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-6), None)
                      for q in c.points]
        c.errors = errors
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
            dashes = c.style.get("dashes")
            line = "dotted line" if dashes == DOTTED else "dashed line" if dashes else "line"
            what = f"{c.marker} markers" if c.kind == MARKERS else line
            c.name = f"{color_name(c.color).capitalize()} {what}"
        taken[c.name] += 1
    seen: dict[str, int] = defaultdict(int)
    for c in cands:
        if taken[c.name] > 1:
            seen[c.name] += 1
            c.name = f"{c.name} {seen[c.name]}"
