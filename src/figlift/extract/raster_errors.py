"""Error bars of the symbols found in an image figure.

:mod:`figlift.extract.raster` finds the symbols; this module looks for the bars drawn on them. From every
symbol it walks outward along each axis direction, pixel row by pixel row, and follows a thin straight
stroke in the symbol's own colour or in black/grey:

* the stroke has to leave the symbol at its centre and stay straight along the axis (a connecting line
  drifts sideways, or runs on into the next symbol);
* a short wide stretch at its end is the **cap**: the error value ends at the cap's centre line. Without a
  cap it ends where the stroke fades out, to a fraction of a pixel;
* where another series is drawn over the bar, the walk goes on if the bar comes out again on the other
  side. If it doesn't, the end can't be seen and that side is left empty, never guessed;
* a side whose stroke runs into a symbol, the frame or a line is left empty too.

A bar shorter than its symbol is hidden behind it and is not reported. Positions are pixels of the plot
area here; the caller converts them to page coordinates. Numbers come from geometry only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MIN_ALPHA = 0.3          # coverage that can be part of a (thin, blurred) stroke
STUB_PT = 1.5            # an uncapped stroke in the symbol's colour shorter than this may be the symbol's tip
MAX_CAP_PT = 2.2         # a wide stretch taller than this is a symbol or a line, not a cap
MAX_COVER_PT = 14.0      # longest stretch of a bar that may be hidden under other inks
MAX_OUTLINE_PT = 1.8     # thickest outline drawn round a symbol in another ink
MAX_GAP_PT = 5.0         # longest gap between two dashes of a line
SIDES = (("y", -1), ("y", 1), ("x", -1), ("x", 1))


@dataclass
class Ink:
    """One ink that bars may be drawn in: its coverage (0..1) and where other inks cover the paper."""

    alpha: np.ndarray
    other: np.ndarray
    own: bool = True     # the symbols' own colour


@dataclass
class Side:
    """One half of an error bar: where it ends, or why the end is unknown."""

    end: tuple[float, float] | None = None       # pixel position (column, row)
    capped: bool = False
    dist: float = 0.0                            # distance of the end from the symbol's centre, pixels
    weak: bool = False                           # could be the symbol's own tip or outline: needs support
    reach: float | None = None                   # how far ink goes at the centre when no bar was seen
    cap: float = 0.0                             # thickness of the cap, pixels
    edge: float | None = None                    # where the symbol itself ends (bars in another ink only)
    own: bool = True                             # drawn in the symbols' own colour
    centre: float | None = None                  # the bar's own position across its direction
    unclear: bool = False                        # a bar is there but its end can't be seen


@dataclass
class Bars:
    sides: list[dict[tuple[str, int], Side]] = field(default_factory=list)   # per symbol: side -> end
    ink: int = 0                                                             # index of the ink they are drawn in
    n_missing: int = 0            # ends that should be there but could not be read
    reach: float = 0.0            # how far the symbols reach from their centre, pixels

    @property
    def n_points(self) -> int:
        return sum(1 for s in self.sides if s)

    @property
    def n_ends(self) -> int:
        return sum(len(s) for s in self.sides)


def _run(line: np.ndarray, c: int) -> tuple[int, int]:
    """First and last index of the True run of `line` holding index `c` (c itself must be True)."""
    off = np.nonzero(~line[:c])[0]
    a = int(off[-1]) + 1 if off.size else 0
    off = np.nonzero(~line[c + 1:])[0]
    b = c + int(off[0]) if off.size else len(line) - 1
    return a, b


def outline_width(ink: Ink, symbol: np.ndarray, xs, ys, size: tuple[float, float], scale: float) -> float:
    """Thickness in pixels of the outline drawn round the symbols in this ink; 0 if they have none.

    Looks outward from every symbol's centre in the slanting directions: an outline is there too, a bar and
    its cap only straight up, down, left and right."""
    h, w = symbol.shape
    ang = np.arange(0.0, 360.0, 5.0) + 2.5
    ang = np.deg2rad(ang[np.abs(ang % 90 - 45) < 20])
    r = np.arange(0.0, 0.8 * max(size) + (MAX_OUTLINE_PT + 1) * scale, 0.5)
    n_ring, thick = [], []
    for x, y in zip(xs, ys):
        c = np.clip(np.rint(x + np.outer(np.cos(ang), r)).astype(int), 0, w - 1)
        q = np.clip(np.rint(y + np.outer(np.sin(ang), r)).astype(int), 0, h - 1)
        fill, dark = symbol[q, c], ink.alpha[q, c] >= MIN_ALPHA
        n = 0
        for f, d in zip(fill, dark):
            out = np.nonzero(~f)[0]
            if not f[0] or out.size == 0:
                continue
            near = d[out[0]:out[0] + int(1.5 * scale)]       # up to 3/4 pt of blended edge may come first
            if near.any():
                n += 1
                a = out[0] + int(np.argmax(near))
                stop = np.nonzero(~d[a:])[0]
                thick.append(0.5 * (int(stop[0]) if stop.size else len(r)))
        n_ring.append(n / len(ang))
    if not n_ring or np.median(n_ring) < 0.6:
        return 0.0
    return float(min(np.median(thick), MAX_OUTLINE_PT * scale))


def _grown(m: np.ndarray, n: int) -> np.ndarray:
    """The mask grown by n pixels on every side."""
    out = m
    for axis in (0, 1):
        src, out = out, out.copy()
        for k in range(1, n + 1):
            lo, hi = [slice(None)] * 2, [slice(None)] * 2
            lo[axis], hi[axis] = slice(None, -k), slice(k, None)
            out[tuple(hi)] |= src[tuple(lo)]
            out[tuple(lo)] |= src[tuple(hi)]
    return out


def _walk(alpha: np.ndarray, other: np.ndarray, symbol: np.ndarray, cx: float, cy: float, sw: float, sh: float,
          scale: float, own: bool) -> Side:
    """Follow a bar from the symbol centred at (cx, cy), size sw x sh, towards increasing row numbers.

    `alpha` is the bar ink's coverage, `symbol` the symbols' own pixels (holes filled), `other` the pixels
    of any other ink.
    """
    h, w = alpha.shape
    half = int(round(max(2.5 * scale, 0.9 * sw))) + 3            # columns looked at on either side
    c0, c1 = max(0, int(round(cx)) - half), min(w, int(round(cx)) + half + 1)
    r0 = int(round(cy))
    if not (0 <= r0 < h) or c1 - c0 < 5:
        return Side()
    a = alpha[r0:, c0:c1]
    ink = a >= MIN_ALPHA
    solid = ink | symbol[r0:, c0:c1]
    cov = other[r0:, c0:c1]
    mid = cx - c0
    im = int(round(mid))
    if not 1 <= im < a.shape[1] - 1:
        return Side()
    thin = max(1.8 * scale, 5.0)
    if sw < 2 * thin:
        thin = max(0.5 * sw, 3.0)
    # 1. the edge of the symbol: the first row where only a thin stroke (or nothing) is left at the centre
    edge = solid if own else symbol[r0:, c0:c1]
    k = int(0.25 * sh)
    k_max = min(len(a), int(0.8 * sh + 1.5 * scale) + 2)
    lo, hi = max(0, im - 2), min(a.shape[1], im + 3)
    while k < k_max:
        near = np.nonzero(edge[k, lo:hi])[0]
        if near.size == 0:
            break
        p, q = _run(edge[k], lo + int(near[np.argmin(np.abs(near + lo - mid))]))
        if q - p + 1 <= thin:
            break
        k += 1
    else:
        return Side()
    side = _follow(a, ink, cov, edge, k, thin, mid, r0, c0, cy, sw, scale, own)
    side.edge = None if own else k + r0 - cy
    return side


def _follow(a: np.ndarray, ink: np.ndarray, cov: np.ndarray, edge: np.ndarray, k0: int, thin: float,
            mid: float, r0: int, c0: int, cy: float, sw: float, scale: float, own: bool) -> Side:
    """The rest of :func:`_walk`, in its window (first row r0, first column c0): the stroke from row k0 on."""
    k = k0
    off0 = r0 - cy                  # row k of the window is k + off0 below the symbol's centre
    # 2. the stroke: rows where the bar's ink is thin (T), wide (W), covered by another ink (C)
    tol = 0.12 * sw + 1.5
    centre = None
    rows: list[int] = []            # thin rows
    centres: list[float] = []
    peaks: list[float] = []
    widths: list[int] = []
    wide: list[int] = []            # the current wide stretch
    covered = 0
    clipped = True                  # ran off the plot area
    end_row = k0
    while k < len(a):
        c = mid if centre is None else centre
        lo, hi = max(0, int(round(c - (tol if centre is None else 1.5)))), \
            min(a.shape[1], int(round(c + (tol if centre is None else 1.5))) + 1)
        seg = a[k, lo:hi]
        if seg.size and seg.max() >= MIN_ALPHA:
            j = lo + int(np.argmax(seg))
            p, q = _run(ink[k], j)
            if covered:
                # it has to come out as a thin stroke in line with the part before (or as a cap)
                covered = 0
                wide = []
            if q - p + 1 <= thin:
                if len(wide) > MAX_CAP_PT * scale:
                    return Side(unclear=bool(rows))
                wide = []
                pos = np.arange(p, q + 1)
                ctr = float((a[k, p:q + 1] * pos).sum() / a[k, p:q + 1].sum())
                rows.append(k)
                centres.append(ctr)
                widths.append(q - p + 1)
                peaks.append(float(a[k, p:q + 1].max()))
                centre = float(np.median(centres[-9:]))
            else:
                wide.append(k)
                if len(wide) > MAX_CAP_PT * scale + 1:
                    return Side(unclear=len(rows) >= STUB_PT * scale)   # a symbol or a line
            end_row = k
            k += 1
            continue
        if cov[k, max(0, int(round(c)) - 1):int(round(c)) + 2].any():
            covered += 1
            if covered > MAX_COVER_PT * scale:
                return Side(unclear=bool(rows))
            k += 1
            continue
        if not own and not rows and not wide and k - k0 < 0.6 * scale:
            k += 1                      # the blend of the symbol's edge with a black bar is neither ink
            continue
        clipped = False
        break
    n_thin = len(rows)
    if covered:                     # it went under another ink and never came out
        # a rim of a pixel or two is the blend of a cap or a stroke end with the paper, not a cover
        if covered > 0.5 * scale + 1:
            return Side(unclear=n_thin >= STUB_PT * scale)
    if clipped and not covered:
        return Side(unclear=n_thin > 0)
    if n_thin == 0 and not wide:
        if own and k0 >= 2 and not edge[k0].any():      # ends as wide as it is: a flat symbol, or a cap on it
            return _flat_end(a, k0, mid, off0, r0, c0, full_w=sw)
        return Side(reach=k0 + off0)
    last_cap = wide
    if n_thin == 0:
        rows, centres, peaks, n_thin = [wide[0]], [mid], [1.0], 0
    ctr = np.asarray(centres)
    if n_thin >= 8:                 # straight along the axis? (the first rows still blend with the symbol)
        third = max(2, (n_thin - 2) // 3)
        drift = abs(float(np.median(ctr[-third:])) - float(np.median(ctr[2:2 + third])))
        if drift > 0.35 * scale + 0.02 * (rows[-1] - rows[0]):
            return Side()
    c = float(np.median(ctr))
    if last_cap and n_thin <= 2 and abs(c - mid) > 1.5:
        c = mid                     # a cap right at the symbol: its first row is broken up by the symbol's edge
    if abs(c - mid) > tol:
        return Side()
    # 3. nothing of this ink may run on beyond the end (a line bending away does)
    b0 = end_row + 2
    b1 = min(len(a), end_row + 2 + int(round(1.0 * scale)))
    near = int(round(1.25 * scale))
    if b0 < b1 and ink[b0:b1, max(0, int(round(c)) - near):int(round(c)) + near + 1].any(axis=1).sum() >= 2:
        return Side(unclear=False)
    if not last_cap and _goes_on(ink, end_row, c, thin, scale):
        return Side()
    full = max(float(np.median(peaks)), MIN_ALPHA)
    if last_cap:
        # the cap's centre line, from the columns beside the bar's own stroke
        ka, kb = max(0, last_cap[0] - 2), min(len(a), last_cap[-1] + 3)
        p, q = _run(ink[last_cap[len(last_cap) // 2]], int(round(c)))\
            if ink[last_cap[len(last_cap) // 2], int(round(c))] else (0, -1)
        t = thin / 2
        cols = np.array([x for x in range(p, q + 1) if abs(x - c) > t * 0.7], dtype=int)
        if cols.size < 2 or min((cols < c).sum(), (cols > c).sum()) < 1:
            return Side(unclear=True)
        prof = a[ka:kb][:, cols].sum(axis=1)
        if prof.sum() <= 0 or abs(0.5 * (p + q) - c) > tol + 1:
            return Side(unclear=True)
        pos = float((prof * np.arange(ka, kb)).sum() / prof.sum())
        return Side((c + c0, pos + r0), True, pos + off0, weak=n_thin < 2, cap=float(len(last_cap)),
                    centre=c + c0 if n_thin >= 2 else None)
    # sub-pixel end of an uncapped stroke: half of its strength
    i0 = max(0, int(round(c)) - 1)
    prof = a[:, i0:i0 + 3].max(axis=1)
    k = rows[-1]
    while k > k0 and prof[k] < 0.5 * full:
        k -= 1
    nxt = float(prof[k + 1]) if k + 1 < len(prof) else 0.0
    f = (float(prof[k]) - 0.5 * full) / max(float(prof[k]) - nxt, 1e-6)
    pos = k + min(max(f, 0.0), 1.0)
    if own:                         # a symbol's tip tapers off, a bar keeps its width
        w_end = float(np.median(widths[-max(3, n_thin // 2):]))
        n_thin = int(np.sum(np.asarray(widths) <= 1.3 * w_end + 0.5))
    weak = n_thin < (STUB_PT if own else 0.5 * STUB_PT) * scale
    return Side((c + c0, pos + r0), False, pos + off0, weak=weak, reach=pos + off0 if weak else None,
                centre=None if weak else c + c0)


def _goes_on(ink: np.ndarray, end_row: int, c: float, thin: float, scale: float) -> bool:
    """Is the stroke that ends at `end_row` a dash, with the next dash of the line after a gap?"""
    seen = 0
    for k in range(end_row + 2, min(len(ink), end_row + 2 + int(round((MAX_GAP_PT + 1.0) * scale)))):
        half = (0.6 + 0.35 * (k - end_row) / scale) * scale          # the line may slope or bend
        lo, hi = max(0, int(round(c - half))), min(ink.shape[1], int(round(c + half)) + 1)
        near = np.nonzero(ink[k, lo:hi])[0]
        if near.size:
            p, q = _run(ink[k], lo + int(near[np.argmin(np.abs(near + lo - c))]))
            seen = seen + 1 if q - p + 1 <= thin else 0
            if seen >= 0.75 * scale:
                return True
        else:
            seen = 0
    return False


def _flat_end(a: np.ndarray, k0: int, mid: float, off0: float, r0: int, c0: int, full_w: float) -> Side:
    """The symbol's ink ends at row k0 without a stroke: its own flat edge, or a cap touching it."""
    prof = a[:, max(0, int(round(mid)) - 1):int(round(mid)) + 2].max(axis=1)
    k = k0 - 1
    nxt = float(prof[k0])
    f = (float(prof[k]) - 0.5) / max(float(prof[k]) - nxt, 1e-6)
    pos = k + min(max(f, 0.0), 1.0)
    p, q = _run(a[k0 - 2] >= MIN_ALPHA, int(round(mid))) if a[k0 - 2, int(round(mid))] >= MIN_ALPHA else (0, 0)
    if q - p + 1 >= 0.6 * full_w and abs(0.5 * (p + q) - mid) <= 0.12 * full_w + 1.5:
        return Side((mid + c0, pos + r0), True, pos + off0, weak=True, reach=pos + off0, cap=-1.0)
    return Side(reach=pos + off0)


def _walk_side(ink: Ink, symbol: np.ndarray, x: float, y: float, sw: float, sh: float, scale: float,
               side: tuple[str, int]) -> Side:
    axis, sign = side
    a, o, s = ink.alpha, ink.other, symbol
    if axis == "x":
        a, o, s, x, y, sw, sh = a.T, o.T, s.T, y, x, sh, sw
    n = a.shape[0]
    if sign < 0:
        a, o, s, y = a[::-1], o[::-1], s[::-1], n - 1 - y
    res = _walk(a, o, s, x, y, sw, sh, scale, ink.own)
    res.own = ink.own
    if res.end is not None:
        c, r = res.end
        r = n - 1 - r if sign < 0 else r
        res.end = (r, c) if axis == "x" else (c, r)
    return res


def _symbol_reach(found: list[dict], size: tuple[float, float], scale: float) -> float:
    """How far the symbols themselves reach from their centre: the sides without a bar show it."""
    edges = [r.edge for f in found for r in f.values() if r.edge is not None]
    if edges:
        return float(np.median(edges))
    seen = [r.reach for axis in ("x", "y") for f in found for s, r in f.items()
            if s[0] == axis and r.reach is not None]
    if len(seen) >= max(3, 0.5 * len(found)):
        return float(np.quantile(seen, 0.3))
    return 0.5 * max(size) + 0.6 * scale


def _settle(found: list[dict], size: tuple[float, float], scale: float) -> float:
    """Decide, in place, what the sides of a whole series mean; returns how far the symbols reach.

    A weak side (a short stub, or a cap touching the symbol) counts only when other symbols of the series
    have clear bars along the same axis and it ends beyond the symbol. An axis where hardly any symbol has
    a bar has none."""
    n = len(found)
    reach = _symbol_reach(found, size, scale)
    for axis, half in (("y", 0.5 * size[1]), ("x", 0.5 * size[0])):
        keys = [s for s in SIDES if s[0] == axis]
        for f in found:
            for k in keys:                   # inside the symbol's own box: an arm of a "+", not a bar
                if f[k].end and f[k].own and f[k].dist < half + 0.35 * scale:
                    f[k] = Side(reach=f[k].dist)
        sides = [f[k] for f in found for k in keys if f[k].end]
        strong = [r for r in sides if not r.weak]
        capped = sum(r.capped for r in strong)
        n_with = sum(1 for f in found if any(f[k].end and not f[k].weak for k in keys))
        need = min(n, max(2, 0.2 * n) if capped >= 0.5 * len(strong) else max(3, 0.3 * n))
        if strong and not strong[0].own:             # black bars on coloured symbols can't be symbol tips
            n_with = sum(1 for f in found if any(f[k].end for k in keys))
        ok = bool(strong) and n_with >= need
        cap = float(np.median([r.cap for r in strong if r.capped])) if capped else 0.0
        # where the symbols end on this very side (a triangle's or hexagon's tip, a black outline):
        # the same distance on many symbols
        tip = {}
        for k in keys:
            at = np.sort([r.reach if r.reach is not None else r.dist for r in (f[k] for f in found)
                          if r.reach is not None or (r.end and r.weak)])
            tip[k] = reach
            for v in at[::-1]:
                if not found[0][k].own and v > reach + 0.6 * scale:
                    continue                 # further out than an outline: caps
                if np.sum(np.abs(at - v) <= 0.15 * scale) >= max(3, 0.4 * n):
                    tip[k] = max(reach, float(v))
                    break
        for f in found:
            for k in keys:
                r = f[k]
                if not ok:
                    f[k] = Side(reach=r.reach, own=r.own)
                elif r.end and r.weak:
                    other = f[(axis, -k[1])]
                    span = r.dist + (other.dist or other.reach or reach)
                    # where the others have caps, a stub without one is the symbol's tip
                    no_cap = r.own and not r.capped and capped >= 0.7 * len(strong)
                    if no_cap or r.dist < tip[k] + (0.6 if r.cap < 0 else 0.35) * scale or \
                            (r.cap < 0 and (not cap or span < 2 * reach + 1.0 * scale)):
                        f[k] = Side(reach=r.reach, own=r.own)
                    elif r.cap < 0:          # the cap touches the symbol: its outer edge is known
                        sign, d = k[1], 0.5 * cap
                        x, y = r.end
                        r.end = (x, y - sign * d) if axis == "y" else (x - sign * d, y)
                        r.dist, r.cap = r.dist - d, cap
        ends = [f[k] for f in found for k in keys if f[k].end]
        if ends and _is_rim(np.array([r.dist for r in ends]) - half, float(np.mean([r.capped for r in ends])), scale):
            for f in found:
                for k in keys:
                    f[k] = Side(reach=f[k].reach, own=f[k].own)
    return reach


def _is_rim(out: np.ndarray, capped: float, scale: float) -> bool:
    """Are the "bars" of a series only the blurred rim of its symbols? `out` is how far they stick out of the
    symbol, `capped` the share with a cap.

    Without caps, short ones all of the same length (an outline, JPEG noise) can't be told from a rim, and
    neither can a couple of short ones on a series where the other symbols have none."""
    med = float(np.median(out)) / scale
    if capped >= 0.6:
        return False
    if len(out) < 3:
        return med < 5.0
    spread = float(np.quantile(out, 0.9) - np.quantile(out, 0.1)) / scale
    return med < 1.2 or (med < 3.0 and spread < 1.1)


def _drop_shared(found: list[dict], scale: float) -> None:
    """Leave out, in place, ends that several symbols claim: a bar belongs to one point, so at least one of
    them is a piece of a symbol, and which one can't be told."""
    for side in SIDES:
        at = [(f, *f[side].end) for f in found if f[side].end]
        for f, x, y in at:
            if any(g is not f and abs(x - u) <= 0.5 * scale and abs(y - v) <= 0.5 * scale for g, u, v in at):
                f[side] = Side(own=f[side].own, unclear=True)


def _n_missing(found: list[dict]) -> int:
    """Bar ends that should be there but weren't read: covered, unclear, or hidden behind the symbol."""
    n = 0
    for axis in ("y", "x"):
        ends = [(bool(f[(axis, -1)].end), bool(f[(axis, 1)].end)) for f in found]
        if not any(a or b for a, b in ends):
            continue
        if sum(a and b for a, b in ends) >= 0.5 * sum(a or b for a, b in ends):   # two-sided bars
            n += sum(2 - a - b for a, b in ends)
        else:
            n += sum(f[(axis, k)].unclear for f in found for k in (-1, 1))
    return n


def find_bars(xs, ys, box: tuple[float, float], fill: np.ndarray, inks: list[Ink], scale: float,
              outlines: list[float] | None = None) -> Bars:
    """The error bars on the symbols centred at (xs, ys), `box` pixels wide and high.

    `fill` marks the pixels of the symbols' colour (holes filled), `inks` the inks bars may be drawn in;
    the ink that gives the most bar ends is used for the whole series. `scale` is pixels per point and
    `outlines` the width of the symbols' outline in each ink (:func:`outline_width`, 0 = none).

    Fill and outline together are the symbol, so a bar has to leave the outline, not the fill.
    """
    best = Bars([{} for _ in xs])
    best_n = 0
    for i, ink in enumerate(inks):
        size, symbol = box, fill
        t = max(outlines or [0.0])
        if t and not ink.own:
            size = (box[0] + 2 * t, box[1] + 2 * t)
            symbol = _grown(fill, 2)                     # the blend of fill and outline is neither ink
            if not outlines[i]:                          # an outline in yet another ink
                rim = np.logical_or.reduce([k.alpha >= MIN_ALPHA for k, o in zip(inks, outlines) if o])
                symbol = symbol | (_grown(fill, int(round(2.3 * t)) + 2) & _grown(rim, 2))
            ink = Ink(ink.alpha, ink.other, own=True)
        found = [{s: _walk_side(ink, symbol, float(x), float(y), *size, scale, s) for s in SIDES}
                 for x, y in zip(xs, ys)]
        reach = _settle(found, size, scale)
        _drop_shared(found, scale)
        n = sum(1 for f in found for r in f.values() if r.end)
        if n > best_n:
            best = Bars([{s: r for s, r in f.items() if r.end} for f in found], i, _n_missing(found), reach)
            best_n = n
    return best


def bar_pixels(bars: Bars, xs, ys, shape: tuple[int, int], scale: float, *, symbols: bool = False) -> np.ndarray:
    """Mask of the bars and caps that were read, outside the symbols (or through them with `symbols`)."""
    out = np.zeros(shape, dtype=bool)
    h, w = shape
    wide = int(round(4.0 * scale))                # half a cap, generously
    for x, y, sides in zip(xs, ys, bars.sides):
        for (axis, sign), r in sides.items():
            ex, ey = r.end
            start = 0.0 if symbols else bars.reach + 1.0
            thick = max(r.cap, 1.0 * scale)
            along = sorted((start * sign, r.dist * sign + sign * thick))
            cap_at = sorted((r.dist * sign - sign * thick, r.dist * sign + sign * thick))
            stroke = int(round(1.2 * scale))
            for (a, b), half in ((along, stroke), (cap_at, wide if r.capped else stroke)):
                if not symbols:                   # never cut into the symbol itself
                    a, b = (max(a, start), b) if sign > 0 else (a, min(b, -start))
                if b <= a:
                    continue
                if axis == "y":
                    r0, r1, c0, c1 = y + a, y + b, ex - half, ex + half
                else:
                    r0, r1, c0, c1 = ey - half, ey + half, x + a, x + b
                out[max(0, int(round(r0))):min(h, int(round(r1)) + 1),
                    max(0, int(round(c0))):min(w, int(round(c1)) + 1)] = True
    return out
