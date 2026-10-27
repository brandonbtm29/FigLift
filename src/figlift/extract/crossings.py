"""Follow one curve through crossings, overlaps and gaps (Phase 2, image figures).

The idea (Brandon's): where curves cross, the pixels of the hidden stretch can't be read, so use the
nearest *unambiguous* points on each side and draw a straight line (a secant) between them. Those
bridged points are kept but flagged ``filled=True``: they are an interpolation, not a reading.

How a curve is followed
-----------------------
The curve's pixels (a colour mask, see :mod:`figlift.extract.raster`) are cut into vertical *runs*, one
per pixel column and stroke (:class:`ColumnRuns`). Runs that touch in neighbouring columns are linked, so
a clean curve is a simple chain: each run has exactly one neighbour on the left and one on the right.

:class:`CurveTracer` walks along that chain column by column. A column is **clean** when exactly one
run sits where the curve is expected (a linear fit of the last few clean points predicts it), that run
is no thicker than ~1.6x the stroke at the current slope, it is not a junction (two strokes merging or
splitting) and it isn't partly covered by another colour. Anything else starts an **ambiguous stretch**:

* two or more runs inside the continuity window (another curve is too close to tell apart),
* one run that is too thick (two strokes of the same colour merged),
* a junction in the run graph (strokes meeting),
* a run that is thinner than the stroke and touches another colour (partly hidden),
* no run at all (hidden under another curve, a dash gap, or the end of the curve).

At the end of the stretch the curve re-appears, possibly next to another branch (two lines of the same
colour crossing). Every clean run in a cone around the extrapolated path is a candidate; each is followed
a few columns ahead to get *its* slope, and the candidate is scored from **both sides**: how far it is
from the left extrapolation, and how far the left point is from the candidate's own back-extrapolation.
The branch that agrees with the curve's trend on both sides wins, so the trace doesn't swap curves at an
X crossing.

The stretch in between is then

* bridged with a secant (default) or a cubic Hermite curve using the slopes on both sides
  (``bridge="smooth"``), one point per pixel column, flagged ``filled`` -- if there is ink there
  (another curve on top, or merged strokes);
* left without points if it is blank (the gap of a dashed or dotted line: the polyline joins the dashes,
  nothing is invented);
* left open (no filled points, with a note) if it is longer than ``max_fill`` (15 % of the plot width
  by default): too long to guess.

Steep stretches
---------------
Column runs get long and vague where a curve is steep (a sigmoid's jump, a narrow peak). When the
fitted slope passes 1.5 the walk switches to *row* runs (the same structure built on the transposed
image) and follows the curve row by row, then switches back where it flattens. At a turn (the top of a
peak) where the trail ends on one axis, the other axis is tried before giving up.

Everything here works in pixel units of the analysed image (columns = x, rows = y, y down).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

SECANT = "secant"
SMOOTH = "smooth"


# ---------------------------------------------------------------------- runs
def _axis0_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs of True along each column of a 2-D mask: (column, first row, last row), column-major order."""
    h, w = mask.shape
    pad = np.zeros((w, h + 2), dtype=np.int8)
    pad[:, 1:-1] = mask.T
    d = np.diff(pad, axis=1)
    cs, ys = np.nonzero(d == 1)
    _, ye = np.nonzero(d == -1)
    return cs.astype(np.int64), ys.astype(np.int64), (ye - 1).astype(np.int64)


def _link(col: np.ndarray, y0: np.ndarray, y1: np.ndarray, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Pairs (a, b) of runs in neighbouring columns (b in column a+1) that touch (8-connected)."""
    if col.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    k = height + 4
    key0 = col * k + (y0 + 2)
    key1 = col * k + (y1 + 2)
    nxt = (col + 1) * k
    lo = np.searchsorted(key1, nxt + (y0 - 1 + 2), side="left")
    hi = np.searchsorted(key0, nxt + (y1 + 1 + 2), side="right")
    cnt = np.maximum(hi - lo, 0)
    a = np.repeat(np.arange(col.size), cnt)
    offs = np.arange(a.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    b = np.repeat(lo, cnt) + offs
    return a, b


def connected_labels(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Connected-component label (smallest member index) of n nodes joined by edges a[i]-b[i]."""
    lab = np.arange(n)
    if a.size == 0:
        return lab
    while True:
        new = lab.copy()
        np.minimum.at(new, a, lab[b])
        np.minimum.at(new, b, lab[a])
        new = new[new]
        new = new[new]
        if np.array_equal(new, lab):
            return lab
        lab = new


@dataclass
class PixelComponents:
    """Connected groups of True pixels (8-connected), described by their vertical runs."""

    run_col: np.ndarray
    run_y0: np.ndarray
    run_y1: np.ndarray
    run_label: np.ndarray        # component index (0..n-1) of each run
    n: int
    x0: np.ndarray
    x1: np.ndarray
    y0: np.ndarray
    y1: np.ndarray
    area: np.ndarray

    def mask_of(self, keep: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        """Boolean image of the components where ``keep[label]`` is True."""
        out = np.zeros(shape, dtype=bool)
        sel = keep[self.run_label]
        paint_runs(out, self.run_col[sel], self.run_y0[sel], self.run_y1[sel])
        return out

    def pixels(self, label: int) -> tuple[np.ndarray, np.ndarray]:
        """(xs, ys) of the pixels of one component."""
        sel = np.nonzero(self.run_label == label)[0]
        lens = self.run_y1[sel] - self.run_y0[sel] + 1
        xs = np.repeat(self.run_col[sel], lens)
        ys = np.repeat(self.run_y0[sel], lens) + (np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens))
        return xs, ys


def paint_runs(img: np.ndarray, col: np.ndarray, y0: np.ndarray, y1: np.ndarray, value=True) -> None:
    """Set the pixels of vertical runs in `img` (in place)."""
    if col.size == 0:
        return
    lens = y1 - y0 + 1
    xs = np.repeat(col, lens)
    ys = np.repeat(y0, lens) + (np.arange(int(lens.sum())) - np.repeat(np.cumsum(lens) - lens, lens))
    img[ys, xs] = value


def pixel_components(mask: np.ndarray) -> PixelComponents:
    """Label the 8-connected components of a boolean image (numpy only, run based)."""
    col, y0, y1 = _axis0_runs(mask)
    a, b = _link(col, y0, y1, mask.shape[0])
    lab = connected_labels(col.size, a, b)
    uniq, inv = np.unique(lab, return_inverse=True)
    n = uniq.size
    x0 = np.full(n, np.iinfo(np.int64).max)
    x1 = np.full(n, -1)
    ya = np.full(n, np.iinfo(np.int64).max)
    yb = np.full(n, -1)
    np.minimum.at(x0, inv, col)
    np.maximum.at(x1, inv, col)
    np.minimum.at(ya, inv, y0)
    np.maximum.at(yb, inv, y1)
    area = np.bincount(inv, weights=y1 - y0 + 1, minlength=n).astype(np.int64)
    return PixelComponents(col, y0, y1, inv, n, x0, x1, ya, yb, area)


@dataclass
class ColumnRuns:
    """The curve pixels of one colour cut into vertical runs, linked between neighbouring columns.

    ``start[x]:start[x + 1]`` indexes the runs of column x (top to bottom). Lists, not arrays, because the
    tracer reads single values in a Python loop.
    """

    width: int
    height: int
    start: list[int]
    col: list[int]
    y0: list[int]
    y1: list[int]
    c: list[float]               # centre row (sub-pixel)
    straddle: list[bool]         # run joined across another colour lying on top of it
    edge_ink: list[bool]         # another colour touches the run's top or bottom
    rptr: list[int]
    ridx: list[int]
    lptr: list[int]
    lidx: list[int]
    nonbg_cs: np.ndarray         # (W, H + 1) cumulative count per column of drawn pixels (other inks + this colour)
    contested: list[bool] = field(default_factory=list)   # inside a merge-split stretch (two strokes in one)

    @property
    def n(self) -> int:
        return len(self.y0)

    def runs_in(self, x: int) -> range:
        return range(self.start[x], self.start[x + 1])

    def right(self, r: int) -> list[int]:
        return self.ridx[self.rptr[r]:self.rptr[r + 1]]

    def left(self, r: int) -> list[int]:
        return self.lidx[self.lptr[r]:self.lptr[r + 1]]

    def next(self, r: int, d: int) -> list[int]:
        return self.right(r) if d > 0 else self.left(r)

    def height_of(self, r: int) -> int:
        return self.y1[r] - self.y0[r] + 1

    def ink_near(self, x: int, y: float, half: float) -> bool:
        """True if column x has ink (another colour, or this colour's solid pixels) within `half` rows of y."""
        a = max(0, int(math.floor(y - half)))
        b = min(self.height, int(math.ceil(y + half)) + 1)
        if b <= a:
            return False
        return bool(self.nonbg_cs[x, b] - self.nonbg_cs[x, a] > 0)


def column_runs(mask: np.ndarray, alpha: np.ndarray, nonbg: np.ndarray, ink: np.ndarray,
                merge_gap: int = 8) -> ColumnRuns:
    """Build :class:`ColumnRuns` from a curve mask.

    mask
        Pixels of the curve's colour (bool, H x W).
    alpha
        Coverage of each pixel by that colour, 0..1 (anti-aliasing), for sub-pixel centres.
    nonbg
        Pixels that are not background (any ink, any colour).
    ink
        Pixels of *other* colours (non-background and not explained by this colour).
    merge_gap
        Two runs in one column separated only by other ink, at most this many pixels, are joined: the
        curve passes *under* a thinner stroke of another colour and both of its edges are visible.
    """
    h, w = mask.shape
    col, y0, y1 = _axis0_runs(mask)
    nb_cs = np.zeros((w, h + 1), dtype=np.int32)
    np.cumsum(nonbg.T, axis=1, out=nb_cs[:, 1:])
    # "something drawn here" for the gap test: other inks or this colour's solid pixels (not its faint
    # anti-aliased fringe, which would make every dash gap look inked)
    ink_cs = np.zeros((w, h + 1), dtype=np.int32)
    np.cumsum((ink | mask).T, axis=1, out=ink_cs[:, 1:])
    straddle = np.zeros(col.size, dtype=bool)
    if col.size > 1:
        same = col[1:] == col[:-1]
        gap = y0[1:] - y1[:-1] - 1
        gap_nb = nb_cs[col[1:], y0[1:]] - nb_cs[col[1:], np.minimum(y1[:-1] + 1, h)]
        join = same & (gap > 0) & (gap <= merge_gap) & (gap_nb == gap)
        if join.any():
            newgrp = np.concatenate([[True], ~join])
            gid = np.cumsum(newgrp) - 1
            first = np.nonzero(newgrp)[0]
            last = np.concatenate([first[1:] - 1, [col.size - 1]])
            straddle = (last - first) > 0
            col, y0, y1 = col[first], y0[first], y1[last]
            del gid
    # sub-pixel centres
    a_t = alpha.T.astype(np.float32)
    acs = np.zeros((w, h + 1), np.float32)
    np.cumsum(a_t, axis=1, out=acs[:, 1:])
    ycs = np.zeros((w, h + 1), np.float32)
    np.cumsum(a_t * np.arange(h, dtype=np.float32)[None, :], axis=1, out=ycs[:, 1:])
    lo = np.maximum(y0 - 1, 0)
    hi = np.minimum(y1 + 1, h - 1)
    sa = (acs[col, hi + 1] - acs[col, lo]).astype(np.float64)
    sy = (ycs[col, hi + 1] - ycs[col, lo]).astype(np.float64)
    c = np.where(sa > 0, sy / np.maximum(sa, 1e-12), (y0 + y1) / 2.0)
    if straddle.any():
        above = np.where(y0 > 0, a_t[col, np.maximum(y0 - 1, 0)], 0.0)
        below = np.where(y1 < h - 1, a_t[col, np.minimum(y1 + 1, h - 1)], 0.0)
        mid = (y0 + y1) / 2.0 + 0.5 * (below - above)
        c = np.where(straddle, mid, c)
    # another colour right at the run's top or bottom edge (1-2 px away)
    ink_t = ink.T
    edge = np.zeros(col.size, dtype=bool)
    for off in (1, 2):
        up = y0 - off
        dn = y1 + off
        edge |= np.where(up >= 0, ink_t[col, np.maximum(up, 0)], False)
        edge |= np.where(dn < h, ink_t[col, np.minimum(dn, h - 1)], False)
    a, b = _link(col, y0, y1, h)
    order_r = np.argsort(a, kind="stable")
    rptr = np.zeros(col.size + 1, dtype=np.int64)
    np.cumsum(np.bincount(a, minlength=col.size), out=rptr[1:])
    ridx = b[order_r]
    order_l = np.argsort(b, kind="stable")
    lptr = np.zeros(col.size + 1, dtype=np.int64)
    np.cumsum(np.bincount(b, minlength=col.size), out=lptr[1:])
    lidx = a[order_l]
    start = np.searchsorted(col, np.arange(w + 1), side="left")
    runs = ColumnRuns(w, h, start.tolist(), col.tolist(), y0.tolist(), y1.tolist(), c.tolist(),
                      straddle.tolist(), edge.tolist(), rptr.tolist(), ridx.tolist(), lptr.tolist(),
                      lidx.tolist(), ink_cs)
    runs.contested = _contested(runs, max_len=max(30, 8 * stroke_thickness(runs)))
    return runs


def _contested(runs: ColumnRuns, max_len: float) -> list[bool]:
    """Runs of a short chain that starts where two strokes merge and ends where they split.

    At an X crossing of two strokes of the same colour the merged part can look like one clean stroke
    (when the strokes nearly coincide), so its runs are flagged: their centre is not either curve.
    """
    n = runs.n
    out = [False] * n
    seen = [False] * n
    for i in range(n):
        if seen[i]:
            continue
        # walk back to the start of the simple chain containing i
        a = i
        while True:
            lf = runs.left(a)
            if len(lf) != 1 or len(runs.right(lf[0])) != 1:
                break
            a = lf[0]
        chain = [a]
        b = a
        while True:
            rt = runs.right(b)
            if len(rt) != 1 or len(runs.left(rt[0])) != 1:
                break
            b = rt[0]
            chain.append(b)
        for j in chain:
            seen[j] = True
        merge = len(runs.left(a)) >= 2           # two strokes come in from the left ...
        split = len(runs.right(b)) >= 2          # ... and leave to the right
        if merge and split and len(chain) <= max_len:
            for j in chain:
                out[j] = True
    return out


def stroke_thickness(runs: ColumnRuns) -> float:
    """Typical stroke thickness of the curve in pixels (as a vertical run on a flat stretch).

    Every run that is a simple chain link (one neighbour each side) gives an estimate: its height
    corrected for the slope implied by its neighbours, ``(h - |s|) / sqrt(1 + s^2)``. Markers sitting on
    the line give larger values, so a low percentile (30th) is used. Falls back to the median height.
    """
    est = []
    for r in range(runs.n):
        lf, rt = runs.left(r), runs.right(r)
        if len(lf) == 1 and len(rt) == 1 and not runs.straddle[r]:
            s = (runs.c[rt[0]] - runs.c[lf[0]]) / 2.0
            if abs(s) < 3.0:
                est.append((runs.height_of(r) - abs(s)) / math.sqrt(1.0 + s * s))
    if len(est) < 5:
        est = [runs.height_of(r) for r in range(runs.n)]
        return float(np.median(est)) if est else 1.0
    return float(max(1.0, np.percentile(est, 30)))


# ---------------------------------------------------------------------- tracing
@dataclass
class TraceResult:
    """One followed curve, in pixel units: x = column, y = row (sub-pixel)."""

    xs: list[float] = field(default_factory=list)
    ys: list[float] = field(default_factory=list)
    filled: list[bool] = field(default_factory=list)
    runs_used: set[int] = field(default_factory=set)
    n_bridges: int = 0               # stretches bridged with filled points
    long_gaps: list[tuple[float, float]] = field(default_factory=list)  # (x from, x to) left open
    n_dash_gaps: int = 0             # blank gaps joined without points (dashed/dotted lines)

    @property
    def n_filled(self) -> int:
        return sum(self.filled)

    @property
    def span(self) -> float:
        return (max(self.xs) - min(self.xs)) if self.xs else 0.0


@dataclass
class _Reentry:
    run: int
    x: int
    y: float
    slope: float
    score: float
    chain: list[tuple[int, float]]


class CurveTracer:
    """Follow a curve in :class:`ColumnRuns`, bridging crossings (see module docstring).

    Parameters
    ----------
    runs
        The colour's runs.
    thickness
        Stroke thickness in pixels (vertical, on flat stretches); :func:`stroke_thickness` by default.
    bridge
        ``"secant"`` (straight line between the nearest clean points, default) or ``"smooth"`` (cubic
        Hermite curve using the slopes on both sides).
    max_fill
        Longest stretch (pixels) that is bridged with filled points; longer ones are left open with a
        note. Default: 15 % of the image width.
    max_blank
        Longest blank stretch (no ink near the path) crossed while looking for the curve again; beyond
        it the curve is considered to end. Default: max(5 x thickness, 3 % of the width, 12 px).
    rows
        The same pixels cut into row runs (``column_runs`` of the transposed masks); lets the walk
        follow steep stretches row by row. Optional.
    """

    def __init__(self, runs: ColumnRuns, thickness: float | None = None, bridge: str = SECANT,
                 max_fill: float | None = None, max_blank: float | None = None,
                 rows: ColumnRuns | None = None):
        if bridge not in (SECANT, SMOOTH):
            raise ValueError("bridge must be 'secant' or 'smooth'")
        self.R = [runs, rows]                    # column runs, and row runs (the transposed image) if given
        self.mode = 0
        self.r = runs
        self.t = max(1.0, float(thickness if thickness is not None else stroke_thickness(runs)))
        self.bridge = bridge
        self.max_fill = float(max_fill if max_fill is not None else 0.15 * runs.width)
        self.max_blank = float(max_blank if max_blank is not None else max(5 * self.t, 0.03 * runs.width, 12))
        self.max_search = int(max(2 * self.max_fill, 3 * self.max_blank, 20))
        self.k_fit = max(4, int(round(1.5 * self.t)))
        self.m_chain = max(3, int(round(1.2 * self.t)))
        self.log: list[str] | None = None       # set to a list to record why walks stop (debugging)

    def _use(self, mode: int) -> None:
        """Work on column runs (mode 0: u = x, v = y) or row runs (mode 1: u = y, v = x)."""
        self.mode = mode
        self.r = self.R[mode]

    def _glob(self, u: float, v: float) -> tuple[float, float]:
        return (u, v) if self.mode == 0 else (v, u)

    # ------------------------------------------------------------------ geometry tests
    def h_exp(self, s: float) -> float:
        """Expected height of a column run of the stroke at slope s (rows per column)."""
        return self.t * math.sqrt(1.0 + s * s) + abs(s)

    def window(self, s: float) -> float:
        return 0.5 * self.h_exp(s) + max(2.0, 0.5 * self.t)

    def is_junction(self, i: int) -> bool:
        r = self.r
        return (r.lptr[i + 1] - r.lptr[i]) > 1 or (r.rptr[i + 1] - r.rptr[i]) > 1

    def clean(self, i: int, s: float) -> bool:
        """Is run i an unambiguous piece of a single stroke at slope s?"""
        if self.is_junction(i) or self.r.contested[i]:
            return False
        h = self.r.height_of(i)
        he = self.h_exp(s)
        if self.r.straddle[i]:
            return 0.7 * he - 1 <= h <= 1.5 * he + 1
        if self.r.edge_ink[i] and h < 0.8 * he - 0.5:
            return False                       # thinner than the stroke and touching another colour
        return h <= 1.6 * he + 1.5

    def unique_next(self, i: int, d: int) -> int | None:
        """The single run linked to i in direction d, if that run links back only to i."""
        nx = self.r.next(i, d)
        if len(nx) != 1:
            return None
        j = nx[0]
        back = self.r.next(j, -d)
        return j if len(back) == 1 else None

    # ------------------------------------------------------------------ fitting
    @staticmethod
    def _fit(hist) -> tuple[float, float, float]:
        """Least-squares line through the history: (x_last, y at x_last, slope)."""
        n = len(hist)
        xl, yl = hist[-1]
        if n < 2:
            return xl, yl, 0.0
        sx = sy = sxx = sxy = 0.0
        for x, y in hist:
            dx = x - xl
            sx += dx
            sy += y
            sxx += dx * dx
            sxy += dx * y
        den = n * sxx - sx * sx
        if den <= 1e-9:
            return xl, yl, 0.0
        s = (n * sxy - sx * sy) / den
        b = (sy - s * sx) / n            # value at x = xl
        return xl, b, s

    def _chain(self, i: int, d: int, s0: float) -> list[tuple[int, float]] | None:
        """Follow run i up to `m_chain` columns in direction d through unique links.

        The chain's own slope (from its centres) decides whether its runs are clean, so a steep piece
        (tall runs) qualifies. Returns the (column, centre) list, or None if run i isn't a usable
        restart point.
        """
        r = self.r
        idx = [i]
        cur = i
        ended = False
        while len(idx) < self.m_chain:
            j = self.unique_next(cur, d)
            if j is None:
                ended = not r.next(cur, d)          # stroke simply ends (dash end, curve end)
                break
            idx.append(j)
            cur = j
        if len(idx) >= 2:
            s = (r.c[idx[-1]] - r.c[idx[0]]) / (r.col[idx[-1]] - r.col[idx[0]])
        else:
            s = s0
        out = []
        for j in idx:
            if not self.clean(j, s):
                ended = False
                break
            out.append((r.col[j], r.c[j]))
        if not out:
            return None
        if len(out) >= min(3, self.m_chain) or (ended and len(out) >= 2) or (ended and len(idx) == 1):
            return out
        return None

    def _chain_line(self, ch: list[tuple[int, float]], s_default: float):
        """Least-squares line through a chain, using only full-height runs (not the slanted ends of a
        dash, whose centres are off the centreline). Returns (slope, function x -> y)."""
        if len(ch) < 2:
            y0 = ch[0][1]
            x0 = ch[0][0]
            return s_default, lambda x: y0 + s_default * (x - x0)
        s0 = (ch[-1][1] - ch[0][1]) / ((ch[-1][0] - ch[0][0]) or 1)
        full = [q for q in ch if self._height_at(q) >= 0.6 * self.h_exp(s0) or self._height_at(q) >= self.t]
        pts = full if len(full) >= 2 else ch
        xs = [q[0] for q in pts]
        ys = [q[1] for q in pts]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxx = sum((q - mx) ** 2 for q in xs)
        sr = sum((q - mx) * (v - my) for q, v in zip(xs, ys)) / sxx if sxx > 0 else s0
        if len(pts) < 3 and len(ch) < 3:
            sr = s0 if len(ch) >= 2 else s_default
        return sr, (lambda x: my + sr * (x - mx))

    def _full(self, i: int) -> bool:
        """A full cross-section of the stroke: not within one column of a stroke end (the slanted end of
        a dash, whose centre is off the centreline) and not a sliver."""
        r = self.r
        if r.height_of(i) < 0.5 * self.t:
            return False
        for d in (1, -1):
            nx = r.next(i, d)
            if not nx or (len(nx) == 1 and not r.next(nx[0], d)):
                return False
        return True

    def _height_at(self, q: tuple[int, float]) -> int:
        x, y = q
        for i in self.r.runs_in(int(x)):
            if self.r.y0[i] <= y <= self.r.y1[i]:
                return self.r.height_of(i)
        return 0

    # ------------------------------------------------------------------ re-entry after an ambiguous stretch
    def _reenter(self, xl: int, yl: float, sl: float, d: int, exclude: set[int]) -> tuple[_Reentry | None, bool]:
        """Find where the curve continues after the last clean point (xl, yl) with slope sl.

        Returns (re-entry or None, whether the search stopped on blank paper).
        """
        r = self.r
        best: _Reentry | None = None
        first_k = None
        extra = max(4, int(round(self.t)))
        blank = 0
        w0 = self.window(sl)
        half_ink = 0.5 * self.h_exp(sl) + 1.5
        for k in range(1, self.max_search + 1):
            x = xl + d * k
            if not 0 <= x < r.width:
                break
            if first_k is not None and k > first_k + extra:
                break
            p = yl + sl * (x - xl)
            if r.ink_near(x, p, half_ink + 0.15 * k * (1 + abs(sl))):
                blank = 0
            else:
                blank += 1
                if blank > self.max_blank:
                    return best, True
            cone = w0 + (0.25 + 0.25 * abs(sl)) * k
            for i in r.runs_in(x):
                if r.y1[i] < p - cone or r.y0[i] > p + cone or i in exclude:
                    continue
                ch = self._chain(i, d, sl)
                if ch is None:
                    continue
                yi = r.c[i]
                sr, y_at = self._chain_line(ch, sl)
                e1 = abs(y_at(x) - p)
                e2 = abs(yl - y_at(xl)) if len(ch) >= 3 else e1
                f = math.sqrt(1.0 + (0.5 * (sl + sr)) ** 2)     # vertical -> perpendicular distance
                score = 0.5 * (e1 + e2) / f + 0.3 * k
                thr = 2.0 + 0.6 * self.t + 0.3 * k
                if score > thr:
                    continue
                if first_k is None:
                    first_k = k
                if best is None or score < best.score:
                    best = _Reentry(i, x, yi, sr, score, ch)
        return best, False

    # ------------------------------------------------------------------ walking
    SWITCH = 1.5        # |slope| beyond which the walk changes to the other axis (with hysteresis)

    def _switch(self, hist, d: int, s: float, prev: int | None, u: int, xdir: int):
        """Change between column and row runs at a steep stretch; returns (hist, d, prev, u)."""
        if prev is not None:
            pu, pv = u, self.r.c[prev]
        else:
            pu, pv = hist[-1]
        new_hist = deque(((v, uu) for uu, v in hist), maxlen=self.k_fit)
        if self.mode == 0:
            nd = d if s > 0 else -d                # moving d in x moves y by s * d
        else:
            nd = xdir                              # back on columns: keep going the same way in x
        self._use(1 - self.mode)
        nu = int(round(pv))
        nprev = None
        if 0 <= nu < self.r.width:
            best = None
            for i in self.r.runs_in(nu):
                gap = 0.0 if self.r.y0[i] <= pu <= self.r.y1[i] else min(abs(self.r.y0[i] - pu), abs(self.r.y1[i] - pu))
                if gap <= 1.0 and (best is None or gap < best[0]):
                    best = (gap, i)
            if best is not None and not self.is_junction(best[1]):
                nprev = best[1]
        if nprev is not None:
            # fresh slope from the strokes around this point on the new axis (the swapped history lags
            # behind at a turn)
            s_new = self.start_slope(nprev)
            new_hist = deque(maxlen=self.k_fit)
            for j in range(self.k_fit - 1, 0, -1):
                new_hist.append((nu - nd * j, self.r.c[nprev] - s_new * nd * j))
            new_hist.append((nu, self.r.c[nprev]))
        return new_hist, nd, nprev, nu

    def _walk(self, i0: int, d: int, s0: float, res: TraceResult) -> list[tuple[float, float, bool]]:
        """Walk from column run i0 in direction d (+1 right, -1 left); points (global x, y, filled)
        exclude the start run. Steep stretches are followed on row runs when available."""
        self._use(0)
        r = self.r
        pts: list[tuple[float, float, bool]] = []
        hist: deque[tuple[float, float]] = deque(maxlen=self.k_fit)
        u0 = r.col[i0]
        for j in range(self.k_fit - 1, 0, -1):      # synthetic history carrying the start slope
            hist.append((u0 - d * j, r.c[i0] - s0 * d * j))
        hist.append((u0, r.c[i0]))
        prev: int | None = i0
        u = u0
        visited = {(0, i0)}
        can_switch = self.R[1] is not None
        xdir = d
        tried_switch = False
        since_switch = self.k_fit
        steps = 0
        max_steps = 4 * (self.R[0].width + (self.R[1].width if can_switch else 0)) + 10

        def accept(i: int, nu: int, full_check: bool = True) -> bool:
            nonlocal prev, u, tried_switch, since_switch
            key = (self.mode, i)
            if key in visited:
                if self.log is not None:
                    self.log.append(f"loop mode={self.mode} at run {i} u={nu}")
                return False                       # been here: a loop, stop
            visited.add(key)
            tried_switch = False
            since_switch += 1
            pts.append((*self._glob(nu, self.r.c[i]), False))
            if not full_check or self._full(i):
                hist.append((nu, self.r.c[i]))
            if self.mode == 0:
                res.runs_used.add(i)
            prev, u = i, nu
            return True

        while steps < max_steps:
            steps += 1
            r = self.r
            ul, vl, s = self._fit(hist)
            if can_switch and abs(s) > self.SWITCH and since_switch > self.k_fit // 2:
                hist, d, prev, u = self._switch(hist, d, s, prev, u, xdir)
                since_switch = 0
                continue
            nu = u + d
            if not 0 <= nu < r.width:
                if self.log is not None:
                    self.log.append(f"edge mode={self.mode} u={u}")
                break
            # 1) plain chain following
            j = self.unique_next(prev, d) if prev is not None else None
            if j is not None:
                ok = self.clean(j, s)
                s_use = s
                if not ok and not self.is_junction(j) and not r.straddle[j]:
                    jj = self.unique_next(j, d)         # steep stretch: slope from the neighbours
                    if jj is not None:
                        s_imp = (r.c[jj] - r.c[prev]) / (2.0 * d)
                        ok = self.clean(j, s_imp)
                        s_use = s_imp
                if ok and abs(r.c[j] - (vl + s_use * (nu - ul))) <= 0.5 * self.h_exp(s_use) + self.window(s_use):
                    if not accept(j, nu):
                        break
                    continue
            # 2) prediction window
            p = vl + s * (nu - ul)
            w = self.window(s)
            cands = [i for i in r.runs_in(nu) if r.y1[i] >= p - w and r.y0[i] <= p + w]
            if len(cands) == 1 and self.clean(cands[0], s) and abs(r.c[cands[0]] - p) <= w:
                if not accept(cands[0], nu):
                    break
                continue
            # 3) ambiguous or blank: look for the curve further on, judged from both sides
            exclude = {i for i in cands if not self.clean(i, s)} if len(cands) > 1 else set()
            y_left = vl + s * (u - ul)
            ent, blank = self._reenter(u, y_left, s, d, exclude)
            if ent is None and can_switch and not tried_switch:
                # a turn (peak, step) can end the trail on this axis: try the other axis once
                tried_switch = True
                hist, d, prev, u = self._switch(hist, d, s, prev, u, xdir)
                since_switch = 0
                continue
            if ent is None:
                if self.log is not None:
                    self.log.append(f"stop mode={self.mode} d={d} at u={u} v={y_left:.1f} s={s:.2f} "
                                    f"cands={[(r.y0[i], r.y1[i]) for i in cands]} blank={blank}")
                break
            if self.log is not None:
                self.log.append(f"reenter mode={self.mode} d={d} from u={u} v={y_left:.1f} s={s:.2f} -> "
                                f"u={ent.x} v={ent.y:.1f} s={ent.slope:.2f} score={ent.score:.2f}")
            if (self.mode, ent.run) in visited:
                # the curve comes back to itself (a loop): stop here, before bridging, so filled points
                # never dangle at the end of the trace without a clean point after them
                break
            if abs(ent.x - u) > 1:
                self._bridge(pts, res, u, y_left, s, ent, d)
            hist.clear()
            for jx in range(self.k_fit - 1, 0, -1):
                hist.append((ent.x - d * jx, ent.y - ent.slope * d * jx))
            if not accept(ent.run, ent.x, full_check=False):
                break
        self._use(0)
        return pts

    def _bridge(self, pts, res: TraceResult, xl: int, yl: float, sl: float, ent: _Reentry, d: int) -> None:
        """Fill the stretch strictly between xl and the re-entry (local coordinates), or leave it open."""
        xs = list(range(xl + d, ent.x, d))
        span = abs(ent.x - xl)
        ys = [self._interp(x, xl, yl, sl, ent.x, ent.y, ent.slope) for x in xs]
        if not all(-1.0 <= y <= self.r.height for y in (yl, *ys)):
            # the predicted start lies off the image (a near-vertical fit at a sharp turn): a bridge from
            # there would invent points outside the figure, so the stretch is left open
            return
        s_sec = (ent.y - yl) / (ent.x - xl)
        half = 0.5 * self.h_exp(s_sec) + 1.0
        inked = sum(self.r.ink_near(x, y, half) and not self._visible(x, y, s_sec) for x, y in zip(xs, ys))
        if inked < 0.25 * len(xs):
            res.n_dash_gaps += 1               # blank gap: join without inventing points
            return
        if span > self.max_fill:
            a, b = self._glob(xl, yl), self._glob(ent.x, ent.y)
            res.long_gaps.append((min(a[0], b[0]), max(a[0], b[0])))
            return
        res.n_bridges += 1
        for x, y in zip(xs, ys):
            pts.append((*self._glob(x, y), True))

    def _visible(self, x: int, y: float, s: float) -> bool:
        """Is there a clean run of this curve at (x, y)? (e.g. the end of a dash inside the stretch)"""
        w = self.window(s)
        near = [i for i in self.r.runs_in(x) if self.r.y1[i] >= y - w and self.r.y0[i] <= y + w]
        return len(near) == 1 and self.clean(near[0], s)

    def _interp(self, x, x0, y0, s0, x1, y1, s1) -> float:
        if self.bridge == SECANT or x1 == x0:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 != x0 else y0
        hlen = x1 - x0
        t = (x - x0) / hlen
        h00 = 2 * t ** 3 - 3 * t ** 2 + 1
        h10 = t ** 3 - 2 * t ** 2 + t
        h01 = -2 * t ** 3 + 3 * t ** 2
        h11 = t ** 3 - t ** 2
        return h00 * y0 + h10 * hlen * s0 + h01 * y1 + h11 * hlen * s1

    # ------------------------------------------------------------------ public
    def start_slope(self, i: int) -> float:
        """Slope of the curve at run i from the clean chain on both sides."""
        pts = [(self.r.col[i], self.r.c[i])]
        for d in (1, -1):
            cur = i
            for _ in range(self.m_chain):
                j = self.unique_next(cur, d)
                if j is None:
                    break
                pts.append((self.r.col[j], self.r.c[j]))
                cur = j
        if len(pts) < 2:
            return 0.0
        xs = np.array([p[0] for p in pts], float)
        ys = np.array([p[1] for p in pts], float)
        if np.ptp(xs) == 0:
            return 0.0
        return float(np.polyfit(xs, ys, 1)[0])

    def trace(self, i0: int) -> TraceResult:
        """Follow the curve through column run i0 both ways; points are ordered left to right."""
        self._use(0)
        res = TraceResult()
        s0 = self.start_slope(i0)
        res.runs_used.add(i0)
        right = self._walk(i0, 1, s0, res)
        left = self._walk(i0, -1, s0, res)
        r = self.R[0]
        allpts = left[::-1] + [(float(r.col[i0]), r.c[i0], False)] + right
        res.xs = [float(p[0]) for p in allpts]
        res.ys = [float(p[1]) for p in allpts]
        res.filled = [bool(p[2]) for p in allpts]
        return res

    def start_near(self, x: float, y: float, radius: float) -> int | None:
        """The clean run nearest to (x, y), searching columns outward up to `radius` pixels."""
        r = self.r
        xi = int(round(x))
        best, best_d = None, math.inf
        for k in range(0, int(radius) + 1):
            for xc in {xi - k, xi + k}:
                if not 0 <= xc < r.width:
                    continue
                for i in r.runs_in(xc):
                    dy = 0.0 if r.y0[i] <= y <= r.y1[i] else min(abs(r.y0[i] - y), abs(r.y1[i] - y))
                    dd = math.hypot(dy, xc - x)
                    if dd > radius or dd >= best_d:
                        continue
                    if self.clean(i, self.start_slope(i)):
                        best, best_d = i, dd
            if best is not None and best_d <= k:
                break
        return best
