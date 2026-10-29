"""Propose an axis calibration from a vector figure's own tick labels and tick marks.

Most figures exported from Origin, matplotlib, Excel or MATLAB keep their tick labels as real text in the
PDF. This module reads those numbers, works out which row of numbers belongs to the x-axis and which
column to the y-axis, finds the tick mark that each label belongs to, and proposes a
:class:`~figlift.core.calibration.Calibration` on the outermost two labels of each axis. The user still
confirms it: the proposal is drawn on the figure like a hand-placed calibration.

How it decides
--------------
* **Labels.** Every number in the box is read with :func:`parse_number`. Superscripts are recognised
  from the font size and baseline (``10`` followed by a small raised ``3`` is 10^3). A number that sits
  right next to a word on the same text line ("Run 2", "5 wt%") is not a tick label.
* **x-axis** = the longest row of numbers that share a baseline, increase (or decrease) steadily from
  left to right and fit a straight line (linear axis) or a straight line in log10 (log axis).
* **y-axis** = the longest column of numbers sharing a right edge, left of the x labels, that fits the
  same way from bottom to top. In a box holding several panels the longest consistent row and column
  win; values that restart ("0 50 100 0 50 100") split a row into separate panels.
* **Ticks.** For each label the short line segment perpendicular to the axis, closest to the label's
  centre, is its tick; the tick position is where it meets the axis line. Without tick marks (or grid
  lines) the label's centre is projected onto the axis.
* **Scale.** Labels written as powers (``10^3``, ``1E+8``, ``10³``) or values in a geometric progression
  with even page spacing make a log axis; evenly spaced values in an arithmetic progression make a
  linear one. Every label is used to check the fit; the residual sets the confidence.
* **Offset text.** A lone ``×10^3`` near the end of an axis (matplotlib's scientific offset) multiplies
  that axis's labels.
* **Plausibility.** Numbers in running text can line up by chance ("in 2015 ... 2016"), so a proposal
  needs three labels per axis, or two that each have a tick mark; an axis without any tick marks or
  axis line must also meet the other one like the axes of one plot. Otherwise there is no proposal.

Labels drawn as outlines (glyph paths rather than text, as some journals do) can't be read here; the
function then returns ``None`` and the user calibrates by hand (Phase 4 adds OCR).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import pymupdf

from ..core.calibration import LINEAR, LOG, AxisPoint, Calibration
from .base import AxisProposal, TickLabel

# ---------------------------------------------------------------------- number parsing
_SUPERSCRIPTS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺"
_SUP_TABLE = str.maketrans(_SUPERSCRIPTS, "0123456789-+")
_MINUSES = "−‒–—﹣－"
_SPACES = "      "
_TIMES = "×xX·*⋅∙"
_MANT = r"[+-]?(?:\d[\d,.]*|[.,]\d+)"
_POW_RE = re.compile(rf"^(?:(?P<m>{_MANT})\s*[{_TIMES}]\s*)?(?P<s>[+-]?)10\s*\^\s*(?P<e>[+-]?\d+(?:\.\d+)?)$")
_SCI_RE = re.compile(rf"^(?P<m>{_MANT})[eE](?P<e>[+-]?\d+)$")
_THOUSANDS_RE = re.compile(r"^[+-]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?$")
_PLAIN_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")


def _normalize(text: str) -> str:
    s = text.strip()
    for ch in _MINUSES:
        s = s.replace(ch, "-")
    for ch in _SPACES:
        s = s.replace(ch, " ")
    s = s.replace("$", "").replace("\\mathdefault", "").replace("\\times", "×").replace("\\cdot", "·")
    s = s.replace("{", "").replace("}", "")
    s = re.sub(f"[{_SUPERSCRIPTS}]+", lambda m: "^" + m.group(0).translate(_SUP_TABLE), s)
    s = s.strip()
    if s.endswith("%"):
        s = s[:-1].strip()
    # digits grouped by spaces ("10 000") -> "10000"
    if re.fullmatch(r"[+-]?\d{1,3}(?: \d{3})+(?:[.,]\d+)?", s):
        s = s.replace(" ", "")
    return s


def _mantissa(s: str, decimal_comma: bool | None) -> float | None:
    """A plain decimal number with an optional decimal comma or thousands separators."""
    if "," in s:
        if "." in s:  # both: the last one is the decimal separator
            s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
        elif decimal_comma is True:
            if s.count(",") > 1:
                return None
            s = s.replace(",", ".")
        elif decimal_comma is False or _THOUSANDS_RE.match(s):
            if not _THOUSANDS_RE.match(s):
                return None
            s = s.replace(",", "")
        else:
            if s.count(",") > 1:
                return None
            s = s.replace(",", ".")
    if not _PLAIN_RE.match(s):
        return None
    v = float(s)
    return v if math.isfinite(v) else None


def parse_number(text: str, decimal_comma: bool | None = None) -> float | None:
    """Read a tick label as a number; ``None`` if it isn't one.

    Understands ``12``, ``-0.5``, a Unicode minus (``−5``), ``1E+8``/``1e-3``, powers of ten written
    ``10^3``, ``10^{-3}`` or with superscripts (``10³``, ``10⁻³``), mantissa times a power
    (``2×10^3``, ``2x10^3``, ``2·10³``), a trailing percent sign (``50%`` -> 50) and surrounding spaces.

    Commas: with both ``.`` and ``,`` present, the last one is the decimal separator (``1,234.5``,
    ``1.234,5``). With only commas the rule is: a first group of 1-3 digits (not ``0``) followed by groups
    of exactly three digits is a thousands separator (``1,000`` -> 1000, ``12,500`` -> 12500); any other
    single comma is a decimal comma (``0,1`` -> 0.1, ``2,5`` -> 2.5, ``0,001`` -> 0.001). Pass
    ``decimal_comma=True`` when the figure is known to use decimal commas (then ``1,000`` -> 1.0) or
    ``False`` to force thousands; :func:`propose_calibration` decides this from all labels of a figure.
    """
    if not text:
        return None
    s = _normalize(text)
    if not s:
        return None
    m = _POW_RE.match(s)
    if m:
        try:
            e = float(m.group("e"))
            v = 10.0 ** e
        except OverflowError:
            return None
        if m.group("m"):
            mant = _mantissa(m.group("m"), decimal_comma)
            if mant is None:
                return None
            v *= mant
        if m.group("s") == "-":
            v = -v
        return v if math.isfinite(v) else None
    m = _SCI_RE.match(s)
    if m:
        mant = _mantissa(m.group("m"), decimal_comma)
        if mant is None:
            return None
        try:
            v = mant * 10.0 ** int(m.group("e"))
        except OverflowError:
            return None
        return v if math.isfinite(v) else None
    return _mantissa(s, decimal_comma)


def _is_power_form(text: str) -> bool:
    """Label written as a power of ten (``10^3``, ``1E+8``, ``10³``, ``2×10^3``): a hint for a log axis."""
    s = _normalize(text)
    return bool(_POW_RE.match(s) or _SCI_RE.match(s))


def _offset_multiplier(text: str) -> float | None:
    """matplotlib-style offset text: ``×10^3`` / ``x10^-2`` / ``×1e3`` -> 1000, 0.01, 1000."""
    s = _normalize(text)
    if not s or s[0] not in _TIMES:
        return None
    rest = s[1:].strip()
    if not rest:
        return None
    v = parse_number(rest)
    return v if v and v > 0 else None


# ---------------------------------------------------------------------- text tokens
@dataclass
class _Token:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    size: float
    line: int                 # text line id (tokens on one line share it)
    value: float | None = None
    power: bool = False

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0


def _tokens(doc, page: int, rect) -> list[_Token]:
    """Horizontal text in `rect` split into tokens, with superscripts written as ``^`` exponents.

    Works from single characters (``rawdict``) so that ``10`` + a small raised ``3`` becomes ``10^3``
    rather than the ``103`` that plain word extraction gives.
    """
    pg = doc._doc[page]
    m = pg.rotation_matrix
    r = pymupdf.Rect(*rect)
    out: list[_Token] = []
    line_id = 0
    for block in pg.get_text("rawdict", clip=r * pg.derotation_matrix)["blocks"]:
        for line in block.get("lines", []):
            line_id += 1
            d = pymupdf.Point(line["dir"]) * pymupdf.Matrix(m.a, m.b, m.c, m.d, 0, 0)
            if abs(d.y) > 0.2 * max(abs(d.x), 1e-9) or d.x <= 0:
                continue  # rotated text (axis titles) is never a tick label here
            chars = []
            for span in line["spans"]:
                size = float(span["size"])
                for ch in span["chars"]:
                    bb = pymupdf.Rect(ch["bbox"]) * m
                    org = pymupdf.Point(ch["origin"]) * m
                    chars.append((ch["c"], bb, org.y, size))
            if not chars:
                continue
            base_size = max(c[3] for c in chars)
            tok: list = []
            base_y = None
            sup = False

            def flush(line_id=line_id):
                nonlocal tok, sup
                if tok:
                    text = "".join(t[0] for t in tok).strip()
                    if text:
                        x0 = min(t[1].x0 for t in tok)
                        y0 = min(t[1].y0 for t in tok)
                        x1 = max(t[1].x1 for t in tok)
                        y1 = max(t[1].y1 for t in tok)
                        cr = pymupdf.Rect(x0, y0, x1, y1)
                        if cr.intersects(r):
                            out.append(_Token(text, x0, y0, x1, y1, max(t[2] for t in tok), line_id))
                tok = []
                sup = False

            prev_x1 = None
            for c, bb, oy, size in chars:
                if c.isspace():
                    flush()
                    prev_x1 = None
                    continue
                if prev_x1 is not None and bb.x0 - prev_x1 > 0.45 * base_size:
                    flush()
                is_sup = (size < 0.9 * base_size and base_y is not None and oy < base_y - 0.15 * base_size)
                if not is_sup and size >= 0.9 * base_size:
                    base_y = oy
                if is_sup and not sup and tok:
                    tok.append(("^", bb, size))
                sup = is_sup
                tok.append((c, bb, size))
                prev_x1 = bb.x1
            flush()
    return out


def _numeric_tokens(tokens: list[_Token]) -> tuple[list[_Token], list[_Token]]:
    """(tick-label candidates with values, offset texts like ``×10^3``)."""
    texts = [t.text for t in tokens]
    decimal_comma = _decimal_comma(texts)
    numbers, offsets = [], []
    for t in tokens:
        if _offset_multiplier(t.text) is not None:
            offsets.append(t)
            continue
        if t.text.rstrip().endswith(","):
            continue  # "2016," is a number in a sentence, never a tick label
        v = parse_number(t.text, decimal_comma)
        if v is None:
            continue
        t.value = v
        t.power = _is_power_form(t.text)
        numbers.append(t)
    # a number right next to a word on the same text line ("Run 2", "5 wt%") is not a tick label
    words = [t for t in tokens if t.value is None and t not in offsets and re.search(r"[A-Za-z]", t.text)]
    keep = []
    for t in numbers:
        near = any(w.line == t.line and (abs(w.x0 - t.x1) < 1.5 * t.size or abs(t.x0 - w.x1) < 1.5 * t.size)
                   for w in words)
        if not near:
            keep.append(t)
    return keep, offsets


def _decimal_comma(texts: list[str]) -> bool | None:
    """True if any label uses a comma that can only be a decimal comma ("0,1", "2,5", "0,001")."""
    for s in texts:
        s = _normalize(s)
        if "," in s and "." not in s and re.fullmatch(r"[+-]?\d*,\d+", s) and not _THOUSANDS_RE.match(s):
            return True
    return None


# ---------------------------------------------------------------------- axis candidates
@dataclass
class _Axis:
    labels: list[_Token]          # in page order (left->right or bottom->top)
    scale: str = LINEAR
    residual: float = 1.0          # max fit residual / page span
    score: float = 0.0
    ticks: list[tuple[float, float]] = field(default_factory=list)  # tick position per label
    has_tick: list[bool] = field(default_factory=list)
    multiplier: float = 1.0
    axis_line: float | None = None   # page y (x-axis) or x (y-axis) of the drawn axis line, if found

    @property
    def drawn(self) -> bool:
        """Is there drawing to back the labels up: tick marks on at least two of them, or an axis line?"""
        return sum(self.has_tick) >= 2 or self.axis_line is not None

    def values(self) -> np.ndarray:
        return np.array([t.value * self.multiplier for t in self.labels], dtype=float)


def _fit(values: np.ndarray, pos: np.ndarray, scale: str) -> float:
    """Max residual of a straight-line fit of page position on (log) value, as a fraction of the span."""
    if scale == LOG:
        if np.any(values <= 0):
            return math.inf
        values = np.log10(values)
    span = float(np.ptp(pos))
    if span <= 0 or float(np.ptp(values)) <= 0:
        return math.inf
    if values.size == 2:
        return 0.0
    a, b = np.polyfit(values, pos, 1)
    return float(np.max(np.abs(a * values + b - pos))) / span


def _choose_scale(labels: list[_Token], pos: np.ndarray, multiplier: float = 1.0) -> tuple[str, float]:
    v = np.array([t.value * multiplier for t in labels], dtype=float)
    r_lin = _fit(v, pos, LINEAR)
    r_log = _fit(v, pos, LOG)
    powers = sum(t.power for t in labels) >= max(2, len(labels) // 2)
    if len(labels) == 2:
        both_pow10 = all(x > 0 and abs(math.log10(x) - round(math.log10(x))) < 1e-9 for x in v)
        ratio = max(v) / min(v) if min(v) > 0 else 0
        if (powers and both_pow10) or (both_pow10 and ratio >= 100):
            return LOG, r_log  # "10^0 10^1" or "0.01 100": nobody labels a linear axis like that
        return LINEAR, r_lin
    if powers and r_log < 0.03:
        return LOG, r_log
    if r_log < 0.5 * r_lin and r_log < 0.03:
        return LOG, r_log
    return LINEAR, r_lin


def _monotonic_runs(labels: list[_Token], key) -> list[list[_Token]]:
    """Split labels (sorted by page position) into runs of strictly monotonic values with even-ish gaps."""
    runs: list[list[_Token]] = []
    cur: list[_Token] = []
    direction = 0
    for t in labels:
        if not cur:
            cur, direction = [t], 0
            continue
        dv = t.value - cur[-1].value
        d = (dv > 0) - (dv < 0)
        gap = key(t) - key(cur[-1])
        gaps = [key(b) - key(a) for a, b in zip(cur, cur[1:])]
        too_far = bool(gaps) and gap > 2.6 * max(gaps)
        if d == 0 or (direction and d != direction) or too_far:
            runs.append(cur)
            cur, direction = [t], 0
            continue
        direction = d
        cur.append(t)
    if cur:
        runs.append(cur)
    return [r for r in runs if len(r) >= 2]


def _rows(nums: list[_Token]) -> list[_Axis]:
    """x-axis candidates: numbers sharing a baseline, monotonic left to right."""
    out = []
    used: set[int] = set()
    by_y = sorted(nums, key=lambda t: t.cy)
    for i, t in enumerate(by_y):
        if i in used:
            continue
        row = [t]
        used.add(i)
        for j in range(i + 1, len(by_y)):
            u = by_y[j]
            if j not in used and abs(u.cy - t.cy) < 0.35 * max(t.h, u.h):
                row.append(u)
                used.add(j)
        row.sort(key=lambda a: a.cx)
        # labels in a row must not overlap each other
        row = [a for k, a in enumerate(row) if k == 0 or a.x0 >= row[k - 1].x1 - 0.5]
        for run in _monotonic_runs(row, lambda a: a.cx):
            pos = np.array([a.cx for a in run])
            scale, res = _choose_scale(run, pos)
            out.append(_Axis(run, scale, res))
    return out


def _columns(nums: list[_Token]) -> list[_Axis]:
    """y-axis candidates: numbers sharing a right edge (or centre), monotonic from bottom to top."""
    out = []
    seen: set[tuple[int, ...]] = set()
    for key in (lambda t: t.x1, lambda t: t.cx):
        by_x = sorted(nums, key=key)
        used: set[int] = set()
        for i, t in enumerate(by_x):
            if i in used:
                continue
            col = [t]
            used.add(i)
            for j in range(i + 1, len(by_x)):
                u = by_x[j]
                if j not in used and abs(key(u) - key(t)) < max(1.5, 0.25 * t.size):
                    col.append(u)
                    used.add(j)
            col.sort(key=lambda a: -a.cy)  # bottom to top
            col = [a for k, a in enumerate(col) if k == 0 or a.y1 <= col[k - 1].y0 + 0.5]
            for run in _monotonic_runs(col, lambda a: -a.cy):
                ident = tuple(sorted(id(a) for a in run))
                if ident in seen:
                    continue
                seen.add(ident)
                pos = np.array([-a.cy for a in run])
                scale, res = _choose_scale(run, pos)
                out.append(_Axis(run, scale, res))
    return out


def _axis_score(ax: _Axis) -> float:
    if not math.isfinite(ax.residual) or ax.residual > 0.04:
        return -1.0
    return len(ax.labels) * (1.0 - ax.residual / 0.04)


# ---------------------------------------------------------------------- tick marks
@dataclass
class _Seg:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def vertical(self) -> bool:
        return abs(self.x1 - self.x0) < 0.05 * max(abs(self.y1 - self.y0), 1e-6) + 0.05

    @property
    def horizontal(self) -> bool:
        return abs(self.y1 - self.y0) < 0.05 * max(abs(self.x1 - self.x0), 1e-6) + 0.05

    @property
    def length(self) -> float:
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)


def _thin_rect_seg(x0: float, y0: float, x1: float, y1: float) -> list[_Seg]:
    """A rectangle as drawing: a thin one (under 1.5 pt across) is a line along its long side, through
    its middle (how Mathematica, Illustrator and Nature draw tick marks and axis lines); a bigger one is
    its four sides."""
    w, h = x1 - x0, y1 - y0
    if min(w, h) < 1.5 and max(w, h) >= 1.15 * min(w, h):
        if w >= h:
            return [_Seg(x0, (y0 + y1) / 2, x1, (y0 + y1) / 2)]
        return [_Seg((x0 + x1) / 2, y0, (x0 + x1) / 2, y1)]
    if min(w, h) < 1.5:
        return []                       # a dot
    return [_Seg(x0, y0, x1, y0), _Seg(x0, y1, x1, y1), _Seg(x0, y0, x0, y1), _Seg(x1, y0, x1, y1)]


def _midlines(edges: list[_Seg]) -> tuple[list[_Seg], list[_Seg]]:
    """Pair the parallel edges of a filled outline that lie under 1.5 pt apart and overlap (the two sides
    of a thin bar or of an L-shaped pair of axes): (their middle lines, the unpaired edges)."""
    mids: list[_Seg] = []
    used: set[int] = set()
    for horiz in (True, False):
        es = [(k, e) for k, e in enumerate(edges) if (e.horizontal if horiz else e.vertical)]
        for i, (ki, a) in enumerate(es):
            if ki in used:
                continue
            ca = (a.y0 + a.y1) / 2 if horiz else (a.x0 + a.x1) / 2
            alo, ahi = (min(a.x0, a.x1), max(a.x0, a.x1)) if horiz else (min(a.y0, a.y1), max(a.y0, a.y1))
            best = None
            for kj, b in es[i + 1:]:
                if kj in used:
                    continue
                cb = (b.y0 + b.y1) / 2 if horiz else (b.x0 + b.x1) / 2
                blo, bhi = (min(b.x0, b.x1), max(b.x0, b.x1)) if horiz else (min(b.y0, b.y1), max(b.y0, b.y1))
                overlap = min(ahi, bhi) - max(alo, blo)
                if 0.05 < abs(ca - cb) < 1.5 and overlap > 0.5 * min(ahi - alo, bhi - blo):
                    if best is None or abs(ca - cb) < best[0]:
                        best = (abs(ca - cb), kj, cb, min(alo, blo), max(ahi, bhi))
            if best is not None:
                _, kj, cb, lo, hi = best
                c = (ca + cb) / 2
                mids.append(_Seg(lo, c, hi, c) if horiz else _Seg(c, lo, c, hi))
                used.update((ki, kj))
    return mids, [e for k, e in enumerate(edges) if k not in used]


def _segments(doc, page: int, rect) -> list[_Seg]:
    """Straight, axis-parallel line pieces (ticks, axis lines, grid lines) in `rect`, page coordinates.

    Stroked paths give their segments. Filled shapes give their middle lines: a thin rectangle (drawn as
    a rectangle or as four lines) is the line along its middle, an L-shaped outline round two axes is the
    two axis lines; edges of a filled shape that pair with nothing are kept only when longer than 3 pt
    (the border of a filled panel), never the short ends of a bar.
    """
    pg = doc._doc[page]
    m = pg.rotation_matrix
    r = pymupdf.Rect(*rect)
    r = pymupdf.Rect(r.x0 - 5, r.y0 - 5, r.x1 + 5, r.y1 + 5)
    out = []
    for d in pg.get_drawings():
        if d.get("color") is None and d.get("fill") is None:
            continue
        dr = pymupdf.Rect(d["rect"]) * m      # (zero height for a horizontal line: no Rect.intersects)
        if dr.x1 < r.x0 or dr.x0 > r.x1 or dr.y1 < r.y0 or dr.y0 > r.y1:
            continue
        filled_only = d.get("color") is None
        segs: list[_Seg] = []
        edges: list[_Seg] = []          # sides of a filled-only outline
        for it in d["items"]:
            if it[0] == "l":
                a, b = it[1] * m, it[2] * m
                (edges if filled_only else segs).append(_Seg(a.x, a.y, b.x, b.y))
            elif it[0] == "re":
                q = pymupdf.Rect(it[1]) * m
                segs += _thin_rect_seg(q.x0, q.y0, q.x1, q.y1)
        if edges:
            mids, rest = _midlines([e for e in edges if e.vertical or e.horizontal])
            segs += mids + [e for e in rest if e.length > 3.0]
        for s in segs:
            if s.length < 0.3 or not (s.vertical or s.horizontal):
                continue
            if not (r.contains(pymupdf.Point(s.x0, s.y0)) or r.contains(pymupdf.Point(s.x1, s.y1))):
                continue
            out.append(s)
    return out


def _pick_ticks(ax: _Axis, label_pos: list[float], cands: list[list[float]], bias: float
                ) -> tuple[list[float | None], np.ndarray]:
    """Choose one tick per label (or None) so that all ticks fall on one straight line in (log) value.

    Returns the chosen tick positions and, for every label, its position on the fitted axis line (used
    for labels without a tick). The label centres give a first line; a label's nearest tick can be a
    minor tick when the major one isn't drawn (Excel draws log axes like that), so with three or more
    labels each pair of candidate ticks proposes a line, which must agree with the label line in slope
    (1 %) and offset (`bias`: labels are centred on their tick to well under a point horizontally, less
    exactly vertically); the one that the most labels' ticks fall on (within 0.6 pt) wins. Without such a
    line, ticks within 0.6 pt of the label line are used and the rest come from the label line.
    """
    v = np.array([t.value for t in ax.labels], dtype=float)
    tv = np.log10(v) if ax.scale == LOG and np.all(v > 0) else v
    pos = np.asarray(label_pos, dtype=float)
    n = len(tv)
    if n < 3:
        picks = [min(c, key=lambda p: abs(p - pos[k])) if c else None for k, c in enumerate(cands)]
        line = np.array([p if p is not None else pos[k] for k, p in enumerate(picks)], dtype=float)
        return picks, line
    a, b = np.polyfit(tv, pos, 1)
    label_line = a * tv + b
    size = float(np.mean([t.h for t in ax.labels]))
    best = None
    options = [(i, p) for i in range(n) for p in cands[i]]
    for o1 in range(len(options)):
        for o2 in range(o1 + 1, len(options)):
            (i, pi), (j, pj) = options[o1], options[o2]
            if i == j or tv[i] == tv[j]:
                continue
            slope = (pj - pi) / (tv[j] - tv[i])
            if abs(slope / a - 1) > 0.01:
                continue
            pred = pi + slope * (tv - tv[i])
            off = pred - pos
            if abs(float(np.mean(off))) > bias * max(size, 4.0) or float(np.ptp(off)) > max(1.5, 0.3 * size):
                continue
            hits, cost = 0, 0.0
            for k in range(n):
                d = min((abs(p - pred[k]) for p in cands[k]), default=math.inf)
                if d < 0.6:
                    hits += 1
                    cost += d
            if best is None or (hits, -cost) > best[0]:
                best = ((hits, -cost), pred)
    line = best[1] if best is not None and best[0][0] >= 2 else label_line
    picks: list[float | None] = []
    for k in range(n):
        near = [p for p in cands[k] if abs(p - line[k]) < 0.6]
        picks.append(min(near, key=lambda p: abs(p - line[k])) if near else None)
    return picks, line


def _x_ticks(ax: _Axis, segs: list[_Seg]) -> None:
    """Find each x label's tick mark; tick position = where it meets the axis line."""
    labels = ax.labels
    top = min(t.y0 for t in labels)
    span = labels[-1].cx - labels[0].cx
    # axis line: a long horizontal segment just above the labels, covering them
    axis_y = None
    for s in segs:
        if not s.horizontal:
            continue
        y = (s.y0 + s.y1) / 2
        lo, hi = min(s.x0, s.x1), max(s.x0, s.x1)
        cover = max(0.0, min(hi, labels[-1].cx) - max(lo, labels[0].cx))
        if top - 30 <= y <= top + 0.5 and cover >= 0.6 * span and hi - lo > 0.5 * span:
            if axis_y is None or y > axis_y:
                axis_y = y
    cands: list[list[float]] = []
    ends: dict[float, tuple[float, float]] = {}
    for t in labels:
        tol = max(1.5, 0.3 * t.w)
        c = []
        for s in segs:
            if not s.vertical:
                continue
            x = (s.x0 + s.x1) / 2
            if abs(x - t.cx) > tol:
                continue
            ylo, yhi = min(s.y0, s.y1), max(s.y0, s.y1)
            if axis_y is not None:
                if not (abs(ylo - axis_y) < 1.0 or abs(yhi - axis_y) < 1.0):
                    continue
            elif not (top - 30 <= yhi <= top + 1):
                continue
            c.append(x)
            ends[x] = (ylo, yhi)
        cands.append(c)
    picks, line = _pick_ticks(ax, [t.cx for t in labels], cands, 0.08)
    ax.axis_line = axis_y
    ax.ticks, ax.has_tick = [], []
    for x, xl in zip(picks, line):
        if x is not None:
            ylo, yhi = ends[x]
            y = axis_y if axis_y is not None else (ylo if abs(ylo - top) > abs(yhi - top) else yhi)
            ax.ticks.append((x, y))
            ax.has_tick.append(True)
        else:
            ax.ticks.append((float(xl), axis_y if axis_y is not None else top - 2.0))
            ax.has_tick.append(False)


def _y_ticks(ax: _Axis, segs: list[_Seg]) -> None:
    """Find each y label's tick mark; tick position = where it meets the axis line."""
    labels = ax.labels
    right = max(t.x1 for t in labels)
    span = labels[0].cy - labels[-1].cy
    axis_x = None
    for s in segs:
        if not s.vertical:
            continue
        x = (s.x0 + s.x1) / 2
        lo, hi = min(s.y0, s.y1), max(s.y0, s.y1)
        cover = max(0.0, min(hi, labels[0].cy) - max(lo, labels[-1].cy))
        if right - 0.5 <= x <= right + 30 and cover >= 0.6 * span and hi - lo > 0.5 * span:
            if axis_x is None or x < axis_x:
                axis_x = x
    cands: list[list[float]] = []
    ends: dict[float, tuple[float, float]] = {}
    for t in labels:
        tol = max(1.5, 0.35 * t.h)
        c = []
        for s in segs:
            if not s.horizontal:
                continue
            y = (s.y0 + s.y1) / 2
            if abs(y - t.cy) > tol:
                continue
            xlo, xhi = min(s.x0, s.x1), max(s.x0, s.x1)
            if axis_x is not None:
                if not (abs(xlo - axis_x) < 1.0 or abs(xhi - axis_x) < 1.0):
                    continue
            elif not (right - 1 <= xlo <= right + 30):
                continue
            c.append(y)
            ends[y] = (xlo, xhi)
        cands.append(c)
    picks, line = _pick_ticks(ax, [t.cy for t in labels], cands, 0.25)
    ax.axis_line = axis_x
    ax.ticks, ax.has_tick = [], []
    for y, yl in zip(picks, line):
        if y is not None:
            xlo, xhi = ends[y]
            x = axis_x if axis_x is not None else (xhi if abs(xhi - right) > abs(xlo - right) else xlo)
            ax.ticks.append((x, y))
            ax.has_tick.append(True)
        else:
            ax.ticks.append((axis_x if axis_x is not None else right + 2.0, float(yl)))
            ax.has_tick.append(False)


# ---------------------------------------------------------------------- plausibility
MAX_PAIRS = 12        # row/column pairs tried, best score first, before giving up


def _plausible(xa: _Axis, ya: _Axis) -> bool:
    """Do the chosen label row and column look like the axes of a plot, not numbers in running text?

    * An axis read from only two labels needs a tick mark under each: two numbers alone (a year and a
      page number, say) always "fit" a straight line.
    * Three or more labels already have to be evenly spaced for their values (linear or log fit). When
      an axis has no drawing behind it (no tick marks, no axis line: an image plot with text labels, or
      a table), the row and the column must also meet like the two axes of one plot: the x labels just
      below the lowest y label, starting just right of the y labels.
    """
    for ax in (xa, ya):
        if len(ax.labels) < 2:
            return False
        if len(ax.labels) == 2 and not all(ax.has_tick):
            return False
    if xa.drawn and ya.drawn:
        return True
    h = float(np.median([t.h for t in (*xa.labels, *ya.labels)]))
    step_x = float(np.median(np.diff([t.cx for t in xa.labels])))
    step_y = float(np.median(-np.diff([t.cy for t in ya.labels])))
    x_top = min(t.cy for t in xa.labels)
    gap_v = x_top - ya.labels[0].cy                       # lowest y label down to the x labels
    gap_h = xa.labels[0].x0 - max(t.x1 for t in ya.labels)  # y labels across to the first x label
    return -h <= gap_v <= 1.2 * abs(step_y) + 3 * h and -h <= gap_h <= 1.2 * abs(step_x) + 3 * h


# ---------------------------------------------------------------------- public
def _fmt(v: float) -> str:
    return f"{v:g}"


def propose_calibration(doc, page: int, rect) -> AxisProposal | None:
    """Propose a calibration for the vector figure inside `rect` (x0, y0, x1, y1, page points).

    Returns ``None`` when no x-axis row and y-axis column of numeric tick labels can be found (labels
    drawn as outlines, image figures, a box without axes), or when the numbers found don't look like the
    axes of a plot (a box around body text, a table; see :func:`_plausible`). See the module docstring
    for the method.
    """
    if hasattr(rect, "x0"):
        rect = (rect.x0, rect.y0, rect.x1, rect.y1)
    rect = (min(rect[0], rect[2]), min(rect[1], rect[3]), max(rect[0], rect[2]), max(rect[1], rect[3]))
    tokens = _tokens(doc, page, rect)
    nums, offsets = _numeric_tokens(tokens)
    if len(nums) < 4:
        return None
    rows = [a for a in _rows(nums) if _axis_score(a) > 0]
    cols = [a for a in _columns(nums) if _axis_score(a) > 0]
    if not rows or not cols:
        return None

    pairs = []
    for rw in rows:
        r_left = rw.labels[0].cx
        r_cy = sum(t.cy for t in rw.labels) / len(rw.labels)
        r_ids = {id(t) for t in rw.labels}
        for cl in cols:
            if r_ids & {id(t) for t in cl.labels}:
                continue
            c_right = max(t.x1 for t in cl.labels)
            c_bottom = cl.labels[0].cy
            if c_right > r_left + 0.5 * rw.labels[0].w + 2:
                continue  # the y labels must sit left of the x labels
            if r_cy < c_bottom - 0.5 * cl.labels[0].h:
                continue  # the x labels must sit at or below the lowest y label
            # the two axes should meet: y column's bottom near the x row, x row's left near the column
            gap = max(0.0, r_cy - c_bottom) + max(0.0, r_left - c_right)
            span = max(rw.labels[-1].cx - r_left, c_bottom - cl.labels[-1].cy, 1.0)
            pairs.append((_axis_score(rw) + _axis_score(cl) - 2.0 * gap / span, len(pairs), rw, cl))
    if not pairs:
        return None

    # the best-scoring row and column that also look like the axes of a plot (see _plausible)
    segs = _segments(doc, page, rect)
    for _score, _k, xa, ya in sorted(pairs, key=lambda p: (-p[0], p[1]))[:MAX_PAIRS]:
        # matplotlib's "×10^n" offset text near the end of an axis multiplies its labels
        xa.multiplier = ya.multiplier = 1.0
        for o in offsets:
            mult = _offset_multiplier(o.text)
            x_end = (xa.labels[-1].cx, xa.labels[-1].cy)
            y_end = (max(t.x1 for t in ya.labels), ya.labels[-1].cy)
            dx = math.hypot(o.cx - x_end[0], o.cy - x_end[1])
            dy = math.hypot(o.x0 - y_end[0], o.cy - y_end[1])
            target = xa if dx < dy else ya
            if min(dx, dy) < 80:
                target.multiplier = mult
        _x_ticks(xa, segs)
        _y_ticks(ya, segs)
        if _plausible(xa, ya):
            break
    else:
        return None

    notes, conf = [], 1.0
    axes_out = {}
    for name, ax, coord in (("x", xa, 0), ("y", ya, 1)):
        vals = ax.values()
        pos = np.array([p[coord] for p in ax.ticks])
        scale, res = _choose_scale(ax.labels, pos if name == "x" else -pos, ax.multiplier)
        if ax.scale == LOG and scale == LINEAR and len(ax.labels) == 2:
            scale = LOG
        ax.scale, ax.residual = scale, res
        idx = [i for i, h in enumerate(ax.has_tick) if h]
        if len(idx) < 2:
            idx = list(range(len(ax.labels)))
        i1, i2 = idx[0], idx[-1]
        ticks = [TickLabel(float(v), float(x), float(y), t.text)
                 for v, (x, y), t in zip(vals, ax.ticks, ax.labels)]
        axes_out[name] = (ticks, i1, i2)
        n_ticks = sum(ax.has_tick)
        lo, hi = ax.labels[0].text, ax.labels[-1].text
        mult = f" ×{_fmt(ax.multiplier)}" if ax.multiplier != 1 else ""
        fit = "fits within 0.1% of the span" if res < 0.001 else f"fit residual {100 * res:.1f}% of the span"
        notes.append(f"{name}: {len(ax.labels)} labels {lo}…{hi}{mult}, {scale}; "
                     f"{n_ticks} tick marks found; {fit}")
        c = 1.0
        if len(ax.labels) == 2:
            c *= 0.6
        elif len(ax.labels) == 3:
            c *= 0.85
        if math.isfinite(res):
            c *= max(0.2, 1.0 - res / 0.02)
        else:
            c *= 0.2
        if n_ticks < len(ax.labels):
            c *= 0.9 if n_ticks >= 2 else 0.75
        conf = min(conf, c)

    (xt, xi1, xi2), (yt, yi1, yi2) = axes_out["x"], axes_out["y"]
    cal = Calibration(AxisPoint(xt[xi1].x, xt[xi1].y, xt[xi1].value), AxisPoint(xt[xi2].x, xt[xi2].y, xt[xi2].value),
                      AxisPoint(yt[yi1].x, yt[yi1].y, yt[yi1].value), AxisPoint(yt[yi2].x, yt[yi2].y, yt[yi2].value),
                      xa.scale, ya.scale)
    if cal.problem():
        return None
    return AxisProposal(cal, xt, yt, round(float(conf), 3), "; ".join(notes))
