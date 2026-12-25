"""The page canvas: shows one PDF page and everything drawn on it.

Coordinates
-----------
Scene coordinates are PDF page coordinates (points, origin top-left, y down), the same space as the
data model. The rendered page is drawn in :meth:`PageView.drawBackground` at its page rectangle, so every
item (figure boxes, calibration markers, data points, overlay lines) is placed directly at its page
position and nothing in the model ever depends on zoom or screen resolution.

Rendering
---------
The whole page is rendered once at ``settings.render_scale`` pixels per point. When zoomed in beyond
that, the visible area (plus a margin) is re-rendered at the zoom's own scale, capped at
``MAX_RENDER_SCALE``, after a short pause (debounced), so text and lines stay crisp at any zoom.

Modes
-----
Each mode is a small *tool* object (``SelectTool``, ``BoxTool``, ``CalibrateTool``, ``PointsTool``,
``TraceTool``, ``DeleteTool``) that turns mouse presses into edits (``TraceTool`` only reports the click:
the Auto tab runs the tracer and shows the result). All edits go through the shared ``Editor`` (undo
stack + signals). Public methods such as :meth:`PageView.add_figure_box`,
:meth:`PageView.place_calibration_point` and :meth:`PageView.add_point` are what the tools call, and
what tests and future automatic extractors (Phase 2) can call too.

Preview
-------
Results of automatic extraction that the user hasn't accepted yet (series *candidates* and a proposed
calibration) are drawn by :meth:`PageView.set_preview` as a translucent, dashed overlay. They are not part
of the project and can't be clicked. Points with ``filled=True`` (bridged across a crossing, not read from
the figure) are drawn hollow.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from PySide6.QtCore import QLineF, QPoint, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFont,
    QFontMetricsF,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QTransform,
)
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QInputDialog,
    QWidget,
)

from ..core.calibration import LOG, AxisPoint, Calibration
from ..core.model import Figure, Point, Rect, Series
from .editor import CAL_POINTS, Editor, format_value, parse_value

MIN_ZOOM, MAX_ZOOM = 0.1, 40.0      # screen pixels per point
MAX_RENDER_SCALE = 8.0               # rendered pixels per point, at most
MAX_DETAIL_PIXELS = 24_000_000       # a detail render larger than this only covers the visible area
HIT_PX = 7                           # how close (screen pixels) a click must be to grab a point/marker
BOX_MARGIN_PT = 12                   # clicks this far outside a figure box still count as inside
MIN_BOX_PT = 8                       # smaller drags in Draw-box mode are treated as clicks
NUDGE_PT, NUDGE_BIG_PT = 0.1, 1.0    # arrow keys / Shift+arrow keys


class Mode:
    SELECT = "select"
    BOX = "box"
    CALIBRATE = "calibrate"
    POINTS = "points"
    DELETE = "delete"
    TRACE = "trace"
    ALL = (SELECT, BOX, CALIBRATE, POINTS, TRACE, DELETE)


CAL_COLORS = {"x1": "#C2185B", "x2": "#C2185B", "y1": "#6A1B9A", "y2": "#6A1B9A"}
BOX_COLOR = QColor("#5B6B7F")
BOX_SELECTED = QColor("#1565C0")
FILLED_TIP = "Filled in across a crossing — not read from the figure"
CAPTION_LABEL_RE = re.compile(r"^\s*(?:fig\.?|figure)\s*(\d+[a-z]?)", re.I)


def label_from_caption(caption: str, taken: set[str] | None = None) -> str:
    """"Fig. 3" from a caption like "Figure 3. Stress-strain curves …", unique among `taken`."""
    m = CAPTION_LABEL_RE.match(caption or "")
    if not m:
        return ""
    label = f"Fig. {m.group(1)}"
    taken = taken or set()
    if label not in taken:
        return label
    n = 2
    while f"{label} ({n})" in taken:
        n += 1
    return f"{label} ({n})"


def suggest_tick_value(words: list[tuple[float, float, float, float, str]], x: float, y: float,
                       axis: str) -> str:
    """The number printed next to a clicked tick: below it for the x-axis, left of it for the y-axis.

    `words` are (x0, y0, x1, y1, text) from ``PdfDocument.words_in``. Returns "" if nothing fits.
    """
    best, best_d = "", float("inf")
    for x0, y0, x1, y1, text in words:
        try:
            parse_value(text)
        except ValueError:
            continue
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if axis == "x":
            if abs(cx - x) > max(6.0, (x1 - x0) / 2 + 2) or not (y - 2 <= cy <= y + 30):
                continue
            d = abs(cx - x) * 2 + abs(cy - y)
        else:
            if abs(cy - y) > max(5.0, (y1 - y0) / 2 + 2) or not (x - 60 <= cx <= x + 2):
                continue
            d = abs(cy - y) * 2 + abs(x - x1)
        if d < best_d:
            best, best_d = text, d
    return best


def insert_index(points: list[Point], x: float, y: float) -> int | None:
    """Where a point at (x, y) goes in a series kept in its own order (a loop): right after the nearest
    point, or right before it when (x, y) lies along the segment coming into that point (and not along
    the one leaving it). None (append) for an empty series."""
    if not points:
        return None
    n = len(points)
    k = min(range(n), key=lambda i: math.hypot(points[i].x - x, points[i].y - y))

    def along(a: Point, b: Point) -> float | None:
        """Distance from (x, y) to segment a-b if (x, y) projects inside it, else None."""
        dx, dy = b.x - a.x, b.y - a.y
        sq = dx * dx + dy * dy
        if sq == 0:
            return None
        t = ((x - a.x) * dx + (y - a.y) * dy) / sq
        return math.hypot(a.x + t * dx - x, a.y + t * dy - y) if 0 < t < 1 else None

    d_in = along(points[k - 1], points[k]) if k > 0 else None
    d_out = along(points[k], points[k + 1]) if k + 1 < n else None
    if d_in is not None and (d_out is None or d_in < d_out):
        return k          # between points k-1 and k
    return k + 1          # after the nearest point


def _xy(p) -> tuple[float, float]:
    if isinstance(p, (QPointF, QPoint)):
        return float(p.x()), float(p.y())
    return float(p[0]), float(p[1])


# ====================================================================== graphics items
def marker_path(marker: str, r: float) -> QPainterPath:
    """Outline of a point marker centred on (0, 0), `r` pixels from the centre to the edge."""
    path = QPainterPath()
    if marker == "square":
        path.addRect(QRectF(-r * 0.85, -r * 0.85, r * 1.7, r * 1.7))
    elif marker == "triangle":
        path.addPolygon(QPolygonF([QPointF(0, -r * 1.1), QPointF(r, r * 0.75), QPointF(-r, r * 0.75)]))
        path.closeSubpath()
    elif marker == "diamond":
        path.addPolygon(QPolygonF([QPointF(0, -r * 1.15), QPointF(r * 1.15, 0), QPointF(0, r * 1.15),
                                   QPointF(-r * 1.15, 0)]))
        path.closeSubpath()
    elif marker in ("x", "plus"):
        w = r * 0.38
        arm = QPainterPath()
        arm.addRect(QRectF(-r, -w / 2, 2 * r, w))
        arm2 = QPainterPath()
        arm2.addRect(QRectF(-w / 2, -r, w, 2 * r))
        path = arm.united(arm2)
        if marker == "x":
            path = QTransform().rotate(45).map(path)
    else:
        path.addEllipse(QPointF(0, 0), r, r)
    return path


class MarkerItem(QGraphicsItem):
    """A data point: a small marker in the series colour, the same size on screen at any zoom."""

    R = 4.0

    def __init__(self, series: Series, point: Point, dim: bool = False):
        super().__init__()
        self.series, self.point = series, point
        self.selected = False
        self.dim = dim
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        self.setPos(point.x, point.y)
        self.setZValue(30)
        self._path = marker_path(series.marker, self.R)
        if point.filled:
            self.setToolTip(FILLED_TIP)

    @property
    def hollow(self) -> bool:
        """Filled points (bridged, not read) are drawn as an outline only."""
        return self.point.filled

    def boundingRect(self):
        r = self.R + 4
        return QRectF(-r, -r, 2 * r, 2 * r)

    def paint(self, painter: QPainter, option, widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(self.series.color)
        if self.dim:
            color.setAlpha(140)
        if self.selected:
            painter.setPen(QPen(QColor("#FFC107"), 3.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(0, 0), self.R + 2.5, self.R + 2.5)
        if self.hollow:
            pen = QPen(color, 1.4, Qt.PenStyle.DashLine)
            pen.setDashPattern([2.0, 1.5])
            painter.setPen(QPen(QColor(255, 255, 255, 200 if not self.dim else 120), 3.0))
            painter.setBrush(QColor(255, 255, 255, 150 if not self.dim else 90))
            painter.drawPath(self._path)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(self._path)
            return
        painter.setPen(QPen(QColor(255, 255, 255, 230 if not self.dim else 140), 1.0))
        painter.setBrush(color)
        painter.drawPath(self._path)


def paint_error_bars(painter: QPainter, x: float, y: float, err, color: QColor, halo: QColor,
                     cap_px: float = 3.0) -> None:
    """Draw a point's error bars as read (page coordinates): a line from the point to each bar end and a
    short cap across it, so the ends that give the error values can be checked against the figure."""
    scale = max(painter.worldTransform().m11(), 1e-6)   # device pixels per point
    cap = cap_px / scale
    lines = []
    for ends, (cx, cy) in ((err.y, (cap, 0.0)), (err.x, (0.0, cap))):
        for ex, ey in ends:
            lines.append(QLineF(x, y, ex, ey))
            lines.append(QLineF(ex - cx, ey - cy, ex + cx, ey + cy))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    for pen in (_cosmetic(halo, 3.2), _cosmetic(color, 1.4)):
        painter.setPen(pen)
        painter.drawLines(lines)


class ErrorBarItem(QGraphicsItem):
    """The error bars of one point, drawn over the figure in the series colour. Not clickable."""

    def __init__(self, series: Series, point: Point, dim: bool = False):
        super().__init__()
        self.series, self.point, self.dim = series, point, dim
        self.setZValue(29)   # just under the point markers
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        xs = [point.x] + [e[0] for e in point.err.x + point.err.y]
        ys = [point.y] + [e[1] for e in point.err.x + point.err.y]
        self._bounds = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)).adjusted(-6, -6, 6, 6)

    def boundingRect(self):
        return self._bounds

    def paint(self, painter: QPainter, option, widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(self.series.color)
        color.setAlpha(140 if self.dim else 255)
        paint_error_bars(painter, self.point.x, self.point.y, self.point.err, color,
                         QColor(255, 255, 255, 120 if self.dim else 210))


class CalMarkerItem(QGraphicsItem):
    """A calibration point (X1, X2, Y1, Y2): crosshair with a label and its value."""

    def __init__(self, name: str, value: float | None, active: bool = True):
        super().__init__()
        self.name = name
        self.text = name.upper() + (f" = {format_value(value)}" if value is not None else "")
        self.color = QColor(CAL_COLORS.get(name, "#C2185B"))
        if not active:
            self.color.setAlpha(110)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        self.setZValue(40)
        self._font = QFont()
        self._font.setPointSizeF(8.5)
        self._font.setBold(True)
        fm = QFontMetricsF(self._font)
        self._tw, self._th = fm.horizontalAdvance(self.text) + 8, fm.height() + 2
        # tag inside the plot (above-right for x, right for y), so the printed tick numbers stay visible
        self._label_at = QPointF(7, -self._th - 9) if name.startswith("x") else QPointF(9, -self._th / 2)

    def boundingRect(self):
        return QRectF(-12, -12, 24, 24).united(QRectF(self._label_at, QSize(int(self._tw) + 1, int(self._th) + 1)))

    def paint(self, painter: QPainter, option, widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        white = QPen(QColor(255, 255, 255, 220), 3.5)
        pen = QPen(self.color, 1.5)
        for p in (white, pen):
            painter.setPen(p)
            painter.drawLine(QPointF(-11, 0), QPointF(-3, 0))
            painter.drawLine(QPointF(3, 0), QPointF(11, 0))
            painter.drawLine(QPointF(0, -11), QPointF(0, -3))
            painter.drawLine(QPointF(0, 3), QPointF(0, 11))
            painter.drawEllipse(QPointF(0, 0), 6, 6)
        r = QRectF(self._label_at, QSize(int(self._tw), int(self._th)))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self.color)
        painter.drawRoundedRect(r, 3, 3)
        painter.setPen(QColor("white"))
        painter.setFont(self._font)
        painter.drawText(r, Qt.AlignmentFlag.AlignCenter, self.text)


class ProposalMarkerItem(CalMarkerItem):
    """A calibration point *proposed* from the PDF, not applied yet: dashed, with a "?" on its tag."""

    def __init__(self, name: str, value: float):
        super().__init__(name, value)
        self.text += " ?"
        fm = QFontMetricsF(self._font)
        self._tw = fm.horizontalAdvance(self.text) + 8
        self.setZValue(42)

    def paint(self, painter: QPainter, option, widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        dashed = QPen(self.color, 1.6, Qt.PenStyle.DashLine)
        dashed.setDashPattern([2.5, 2.0])
        for p in (QPen(QColor(255, 255, 255, 220), 3.5), dashed):
            painter.setPen(p)
            painter.drawLine(QPointF(-12, 0), QPointF(-4, 0))
            painter.drawLine(QPointF(4, 0), QPointF(12, 0))
            painter.drawLine(QPointF(0, -12), QPointF(0, -4))
            painter.drawLine(QPointF(0, 4), QPointF(0, 12))
            painter.drawEllipse(QPointF(0, 0), 7, 7)
        r = QRectF(self._label_at, QSize(int(self._tw), int(self._th)))
        painter.setPen(dashed)
        painter.setBrush(QColor(255, 255, 255, 235))
        painter.drawRoundedRect(r, 3, 3)
        painter.setPen(self.color)
        painter.setFont(self._font)
        painter.drawText(r, Qt.AlignmentFlag.AlignCenter, self.text)


class CandidateItem(QGraphicsItem):
    """A series found automatically and not accepted yet: a translucent dashed curve (lines) or dashed
    rings (markers), the same size on screen at any zoom. Filled points get a small hollow square.

    `state` is "normal", "highlight" (the row under the mouse in the Auto tab) or "faded"."""

    RING = 7.0      # smallest marker ring radius, screen pixels (drawn around the symbol it found)
    DOT = 2.2       # dot at each point read, screen pixels

    def __init__(self, candidate, zoom: float = 1.0, state: str = "normal"):
        super().__init__()
        self.candidate = candidate
        self.state = state
        self.color = QColor(getattr(candidate, "color", "#888888") or "#888888")
        pts = list(getattr(candidate, "points", []) or [])
        self.points = [QPointF(float(x), float(y)) for x, y in pts]
        self.filled = list(getattr(candidate, "filled", []) or [False] * len(pts))
        errors = list(getattr(candidate, "errors", []) or [])
        self.errors = errors if len(errors) == len(pts) else [None] * len(pts)
        self.is_line = getattr(candidate, "kind", "line") != "markers"
        style = getattr(candidate, "style", None) or {}
        try:   # symbol size in points, when the extractor knows it: the ring goes just outside the symbol
            self.symbol_pt = max(0.0, float(style.get("marker_size") or style.get("marker_size_pt") or 0.0))
        except (TypeError, ValueError):
            self.symbol_pt = 0.0
        self.setZValue(29 if state == "highlight" else 28)
        ends = [QPointF(ex, ey) for e in self.errors if e for ex, ey in e.x + e.y]
        self._bounds = QPolygonF(self.points + ends).boundingRect() if self.points else QRectF()
        self._margin = 1.0
        self.set_zoom(zoom)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)

    def set_zoom(self, zoom: float) -> None:
        margin = self.symbol_pt / 2 + (self.RING + 6) / max(zoom, 1e-3)
        if abs(margin - self._margin) > 1e-9:
            self.prepareGeometryChange()
            self._margin = margin

    def boundingRect(self):
        m = self._margin
        return self._bounds.adjusted(-m, -m, m, m)

    def paint(self, painter: QPainter, option, widget=None):
        if not self.points:
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        scale = max(painter.worldTransform().m11(), 1e-6)   # device pixels per point
        alpha = {"highlight": 255, "faded": 60}.get(self.state, 170)
        color = QColor(self.color)
        color.setAlpha(alpha)
        halo = QColor(255, 255, 255, min(alpha, 200))
        wide = self.state == "highlight"
        for q, e in zip(self.points, self.errors):   # the error bars read with the points
            if e:
                paint_error_bars(painter, q.x(), q.y(), e, color, halo)
        if self.is_line:
            path = QPainterPath(self.points[0])
            for q in self.points[1:]:
                path.lineTo(q)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(_cosmetic(halo, 5.0 if wide else 4.0))
            painter.drawPath(path)
            painter.setPen(_cosmetic(color, 2.6 if wide else 1.8, Qt.PenStyle.DashLine))
            painter.drawPath(path)
            if wide or len(self.points) <= 80:
                r = self.DOT / scale
                painter.setPen(_cosmetic(color, 1.0))
                painter.setBrush(halo)
                for q, f in zip(self.points, self.filled):
                    if not f:
                        painter.drawEllipse(q, r, r)
        else:
            r = max(self.RING / scale, self.symbol_pt / 2 + 3 / scale)
            d = self.DOT / scale
            ring = _cosmetic(color, 2.0 if wide else 1.5, Qt.PenStyle.DashLine)
            ring.setDashPattern([2.0, 1.6])
            for q, f in zip(self.points, self.filled):
                if f:
                    continue
                painter.setPen(_cosmetic(halo, 3.5))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(q, r, r)
                painter.setPen(ring)
                painter.drawEllipse(q, r, r)
                painter.setPen(_cosmetic(color, 1.0))     # the centre: the position that will be read
                painter.setBrush(halo)
                painter.drawEllipse(q, d, d)
        # filled (bridged) points: small hollow grey squares, so it's clear they weren't seen
        s = 2.6 / scale
        grey = QColor(90, 90, 90, alpha)
        painter.setPen(_cosmetic(grey, 1.2))
        painter.setBrush(halo)
        for q, f in zip(self.points, self.filled):
            if f:
                painter.drawRect(QRectF(q.x() - s, q.y() - s, 2 * s, 2 * s))


@dataclass
class Preview:
    """What the Auto tab wants shown over a figure: candidates, a proposed calibration, the row under
    the mouse (-1 for none)."""

    figure: Figure
    candidates: list = field(default_factory=list)
    highlight: int = -1
    proposal: object = None            # extract.base.AxisProposal or None


class LabelItem(QGraphicsItem):
    """A small tag with a figure's name, drawn just above the top-left corner of its box."""

    def __init__(self, text: str, color: QColor):
        super().__init__()
        self.text, self.color = text, color
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        self.setZValue(20)
        self._font = QFont()
        self._font.setPointSizeF(8.5)
        self._font.setBold(True)
        fm = QFontMetricsF(self._font)
        self._w, self._h = fm.horizontalAdvance(text) + 10, fm.height() + 3

    def boundingRect(self):
        return QRectF(0, -self._h - 1, self._w, self._h)

    def paint(self, painter: QPainter, option, widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.boundingRect()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self.color)
        painter.drawRoundedRect(r, 3, 3)
        painter.setPen(QColor("white"))
        painter.setFont(self._font)
        painter.drawText(r, Qt.AlignmentFlag.AlignCenter, self.text)


class HandleItem(QGraphicsItem):
    """Resize handle on a selected figure box (constant size on screen)."""

    S = 7.0

    def __init__(self, name: str, pos: QPointF):
        super().__init__()
        self.name = name
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        self.setPos(pos)
        self.setZValue(25)

    def boundingRect(self):
        s = self.S / 2 + 1
        return QRectF(-s, -s, 2 * s, 2 * s)

    def paint(self, painter: QPainter, option, widget=None):
        s = self.S / 2
        painter.setPen(QPen(BOX_SELECTED, 1.2))
        painter.setBrush(QColor("white"))
        painter.drawRect(QRectF(-s, -s, 2 * s, 2 * s))


def _cosmetic(color: QColor | str, width: float = 1.0, style=Qt.PenStyle.SolidLine) -> QPen:
    pen = QPen(QColor(color), width, style)
    pen.setCosmetic(True)
    return pen


@dataclass
class FigureItems:
    """The scene items belonging to one figure, rebuilt whenever that figure changes."""

    box: QGraphicsRectItem
    label: LabelItem | None
    handles: list[HandleItem] = field(default_factory=list)
    cal: dict[str, CalMarkerItem] = field(default_factory=dict)
    points: dict[int, MarkerItem] = field(default_factory=dict)   # id(Point) -> item
    overlay: list[QGraphicsItem] = field(default_factory=list)
    bars: list[QGraphicsItem] = field(default_factory=list)       # error bars of points that have them

    def all(self) -> list[QGraphicsItem]:
        items: list[QGraphicsItem] = [self.box, *self.handles, *self.cal.values(), *self.points.values(),
                                      *self.overlay, *self.bars]
        if self.label is not None:
            items.append(self.label)
        return items


# ====================================================================== overlay geometry
def clip_line(px: float, py: float, dx: float, dy: float, rect: Rect) -> tuple[QPointF, QPointF] | None:
    """The part of the infinite line through (px, py) with direction (dx, dy) inside `rect`."""
    t0, t1 = -math.inf, math.inf
    for p, d, lo, hi in ((px, dx, rect.x0, rect.x1), (py, dy, rect.y0, rect.y1)):
        if abs(d) < 1e-12:
            if not lo <= p <= hi:
                return None
            continue
        a, b = (lo - p) / d, (hi - p) / d
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    if t0 >= t1:
        return None
    return QPointF(px + t0 * dx, py + t0 * dy), QPointF(px + t1 * dx, py + t1 * dy)


def nice_ticks(lo: float, hi: float, scale: str, max_lines: int = 12) -> list[float]:
    """Round values between lo and hi to draw faint gridlines at (decades on log axes)."""
    lo, hi = min(lo, hi), max(lo, hi)
    if scale == LOG:
        if hi <= 0:
            return []
        lo = max(lo, hi * 1e-12)
        a, b = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
        step = max(1, math.ceil((b - a) / max_lines))
        return [10.0 ** k for k in range(a, b + 1, step) if lo <= 10.0 ** k <= hi]
    span = hi - lo
    if not span > 0 or not math.isfinite(span):
        return []
    raw = span / 8
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    first = math.ceil(lo / step) * step
    out, v = [], first
    while v <= hi + step * 1e-9 and len(out) <= max_lines:
        out.append(round(v, 12))
        v += step
    return out


# ====================================================================== magnifier
class Loupe(QWidget):
    """A round magnifier that follows the cursor, showing the page and markers enlarged.

    The page inside the loupe is rendered from the PDF at the loupe's own scale (cached around the
    cursor), so it stays sharp; items are drawn over it with ``QGraphicsScene.render``.
    """

    SIZE = 130
    MAG = 4.0

    def __init__(self, view: PageView):
        super().__init__(view.viewport())
        self.view = view
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.center = QPointF()
        self._cache: tuple[QImage, QRectF, float, int] | None = None   # image, page rect, scale, page
        self.hide()

    def invalidate(self):
        self._cache = None

    def show_at(self, view_pos: QPoint, scene_pos: QPointF):
        self.center = QPointF(scene_pos)
        vp = self.view.viewport().rect()
        x, y = view_pos.x() + 24, view_pos.y() + 24
        if x + self.SIZE > vp.right():
            x = view_pos.x() - 24 - self.SIZE
        if y + self.SIZE > vp.bottom():
            y = view_pos.y() - 24 - self.SIZE
        self.move(max(0, x), max(0, y))
        if not self.isVisible():
            self.show()
            self.raise_()
        self.update()

    def _page_image(self, source: QRectF) -> tuple[QImage, QRectF] | None:
        doc, page = self.view.document, self.view.page
        if doc is None:
            return None
        scale = min(self.view.zoom * self.MAG * self.devicePixelRatioF(), MAX_RENDER_SCALE * 2)
        if self._cache is not None:
            img, rect, s, pg = self._cache
            if pg == page and abs(s - scale) < 1e-6 and rect.contains(source):
                return img, rect
        span = source.width() * 4
        want = QRectF(source.center().x() - span / 2, source.center().y() - span / 2, span, span)
        img, rect = self.view.render_region(want, scale)
        if img is None:
            return None
        self._cache = (img, rect, scale, page)
        return img, rect

    def paintEvent(self, ev):
        d = self.SIZE
        half = d / 2 / (self.view.zoom * self.MAG)
        source = QRectF(self.center.x() - half, self.center.y() - half, 2 * half, 2 * half)
        target = QRectF(0, 0, d, d)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        clip = QPainterPath()
        clip.addEllipse(target.adjusted(2, 2, -2, -2))
        p.setClipPath(clip)
        p.fillRect(target, QColor("#f2f2f2"))
        found = self._page_image(source)
        if found is not None:
            img, rect = found
            # map page rect -> loupe pixels
            sx = d / source.width()
            tgt = QRectF((rect.x() - source.x()) * sx, (rect.y() - source.y()) * sx, rect.width() * sx,
                         rect.height() * sx)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(tgt, img)
        self.view.scene().render(p, target, source, Qt.AspectRatioMode.IgnoreAspectRatio)
        p.setClipping(False)
        # crosshair with a gap in the middle so the exact spot stays visible
        c = d / 2
        for pen in (QPen(QColor(255, 255, 255, 200), 3), QPen(QColor("#d32f2f"), 1)):
            p.setPen(pen)
            p.drawLine(QPointF(c - 22, c), QPointF(c - 4, c))
            p.drawLine(QPointF(c + 4, c), QPointF(c + 22, c))
            p.drawLine(QPointF(c, c - 22), QPointF(c, c - 4))
            p.drawLine(QPointF(c, c + 4), QPointF(c, c + 22))
        p.setPen(QPen(QColor("#37474f"), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(target.adjusted(2, 2, -2, -2))
        p.end()


# ====================================================================== drags
class _Drag:
    """Something being dragged with the left button: updated live, committed as one undo step on release."""

    def move(self, pos: QPointF) -> None: ...
    def finish(self, pos: QPointF) -> None: ...
    def cancel(self) -> None: ...


class _PanDrag(_Drag):
    def __init__(self, view: PageView, view_pos: QPoint):
        self.view, self.last = view, QPoint(view_pos)
        view.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)

    def move_view(self, view_pos: QPoint):
        d = view_pos - self.last
        self.last = QPoint(view_pos)
        h, v = self.view.horizontalScrollBar(), self.view.verticalScrollBar()
        h.setValue(h.value() - d.x())
        v.setValue(v.value() - d.y())

    def finish(self, pos):
        self.view.update_cursor()

    cancel = finish


class _PointDrag(_Drag):
    def __init__(self, view: PageView, fig: Figure, entries: list[tuple[Series, Point]], start: QPointF):
        self.view, self.fig, self.start = view, fig, QPointF(start)
        self.entries = [(s, p, (p.x, p.y)) for s, p in entries]
        self.moved = False

    def _items(self):
        items = self.view.items_for(self.fig)
        for s, p, old in self.entries:
            item = items.points.get(id(p)) if items else None
            yield s, p, old, item

    def move(self, pos):
        dx, dy = pos.x() - self.start.x(), pos.y() - self.start.y()
        if not self.moved and math.hypot(dx, dy) * self.view.zoom < 2:
            return
        self.moved = True
        for _s, _p, (ox, oy), item in self._items():
            if item is not None:
                item.setPos(ox + dx, oy + dy)

    def finish(self, pos):
        if not self.moved:
            return
        dx, dy = pos.x() - self.start.x(), pos.y() - self.start.y()
        moves = [(s, p, old, (old[0] + dx, old[1] + dy)) for s, p, old in self.entries]
        self.view.editor.move_points(self.fig, moves)

    def cancel(self):
        for _s, _p, (ox, oy), item in self._items():
            if item is not None:
                item.setPos(ox, oy)


class _CalDrag(_Drag):
    """Drag a calibration marker. If the mouse doesn't move, `on_click` runs instead (X1 and Y1 often
    share the origin, so a click on X1's marker may mean "place Y1 here")."""

    def __init__(self, view: PageView, fig: Figure, name: str, start: QPointF,
                 on_click: Callable[[], None] | None = None):
        self.view, self.fig, self.name, self.start = view, fig, name, QPointF(start)
        cp = getattr(fig.calibration, name)
        self.origin = QPointF(cp.x, cp.y)
        self.moved = False
        self.on_click = on_click

    def _item(self):
        items = self.view.items_for(self.fig)
        return items.cal.get(self.name) if items else None

    def move(self, pos):
        d = pos - self.start
        if not self.moved and math.hypot(d.x(), d.y()) * self.view.zoom < 2:
            return
        self.moved = True
        item = self._item()
        if item is not None:
            item.setPos(self.origin + d)

    def finish(self, pos):
        if self.moved:
            p = self.origin + (pos - self.start)
            self.view.editor.move_calibration_point(self.fig, self.name, p.x(), p.y())
        elif self.on_click is not None:
            self.on_click()

    def cancel(self):
        item = self._item()
        if item is not None:
            item.setPos(self.origin)


class _BoxDrag(_Drag):
    """Resize (handle name like "tl", "r") or move ("move") a figure box."""

    def __init__(self, view: PageView, fig: Figure, handle: str, start: QPointF):
        self.view, self.fig, self.handle, self.start = view, fig, handle, QPointF(start)
        self.orig = fig.rect.normalized()
        self.rect = self.orig
        self.moved = False

    def move(self, pos):
        dx, dy = pos.x() - self.start.x(), pos.y() - self.start.y()
        if not self.moved and math.hypot(dx, dy) * self.view.zoom < 2:
            return
        self.moved = True
        o = self.orig
        x0, y0, x1, y1 = o.x0, o.y0, o.x1, o.y1
        h = self.handle
        if h == "move":
            x0, x1, y0, y1 = x0 + dx, x1 + dx, y0 + dy, y1 + dy
        else:
            if "l" in h:
                x0 += dx
            if "r" in h:
                x1 += dx
            if "t" in h:
                y0 += dy
            if "b" in h:
                y1 += dy
        self.rect = Rect(x0, y0, x1, y1).normalized()
        items = self.view.items_for(self.fig)
        if items is not None:
            r = self.rect
            items.box.setRect(QRectF(r.x0, r.y0, r.width, r.height))
            if items.label is not None:
                items.label.setPos(r.x0, r.y0)

    def finish(self, pos):
        if self.moved and self.rect.width >= MIN_BOX_PT and self.rect.height >= MIN_BOX_PT:
            self.view.editor.set_figure_rect(self.fig, self.rect)
        else:
            self.cancel()

    def cancel(self):
        self.view.rebuild_figure(self.fig)


class _RubberDrag(_Drag):
    """A rectangle being dragged out: a new figure box, or (Shift in Select mode) a point selection."""

    def __init__(self, view: PageView, start: QPointF, on_done: Callable[[Rect], None], dashed: bool = True):
        self.view, self.start, self.on_done = view, QPointF(start), on_done
        self.item = QGraphicsRectItem()
        self.item.setPen(_cosmetic(BOX_SELECTED, 1.5, Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine))
        self.item.setBrush(QColor(21, 101, 192, 25))
        self.item.setZValue(50)
        view.scene().addItem(self.item)

    def _rect(self, pos) -> Rect:
        return Rect(self.start.x(), self.start.y(), pos.x(), pos.y()).normalized()

    def move(self, pos):
        r = self._rect(pos)
        self.item.setRect(QRectF(r.x0, r.y0, r.width, r.height))

    def finish(self, pos):
        self.cancel()
        self.on_done(self._rect(pos))

    def cancel(self):
        if self.item.scene() is not None:
            self.item.scene().removeItem(self.item)


# ====================================================================== tools (modes)
class Tool:
    """One editing mode. Gets left-button presses in page coordinates; returns a _Drag to follow the
    mouse, "pan" to pan the view, or None when the click is fully handled."""

    mode = ""
    cursor = Qt.CursorShape.ArrowCursor
    loupe = False

    def __init__(self, view: PageView):
        self.view = view

    @property
    def editor(self) -> Editor:
        return self.view.editor

    def activate(self) -> None: ...

    def hint(self) -> str:
        return ""

    def press(self, pos: QPointF, mods) -> _Drag | str | None:
        return None


class SelectTool(Tool):
    mode = Mode.SELECT
    cursor = Qt.CursorShape.ArrowCursor

    def hint(self):
        return ("Click a figure box or a point to select it. Drag to pan, Shift+drag to select several points, "
                "Ctrl+wheel to zoom.")

    def press(self, pos, mods):
        v = self.view
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        fig = v.current_figure_on_page()
        if fig is not None:
            handle = v.box_handle_at(pos, fig)
            if handle:
                return _BoxDrag(v, fig, handle, pos)
            name = v.cal_point_at(pos, fig)
            if name:
                return _CalDrag(v, fig, name, pos)
        hit = v.point_at(pos)
        if hit is not None:
            hfig, series, point = hit
            v.editor.select_figure(hfig)
            if shift:
                v.toggle_selection(hfig, series, point)
                return None
            if not v.is_selected(point):
                v.set_selection([(hfig, series, point)])
            return _PointDrag(v, hfig, [(s, p) for f, s, p in v.selection if f is hfig], pos)
        if shift:
            return _RubberDrag(v, pos, v.select_points_in, dashed=False)
        under = v.figure_at(pos)
        v.clear_selection()
        if under is not None and under is not v.editor.current_figure:
            v.editor.select_figure(under)
            return None
        return "pan"


class BoxTool(Tool):
    mode = Mode.BOX
    cursor = Qt.CursorShape.CrossCursor

    def hint(self):
        return "Drag a box around one plot, including its axis numbers. Click an existing box to select it."

    def press(self, pos, mods):
        v = self.view

        def done(rect: Rect):
            if rect.width < MIN_BOX_PT or rect.height < MIN_BOX_PT:
                fig = v.figure_at(pos)
                if fig is not None:
                    v.editor.select_figure(fig)
                return
            fig = v.add_figure_box(rect)
            v.message.emit(f"Added {fig.display_name(v.editor.project.figures.index(fig))}. "
                           "Now calibrate its axes.")
            if v.auto_advance:
                v.set_mode(Mode.CALIBRATE)

        return _RubberDrag(v, pos, done)


class CalibrateTool(Tool):
    """Guided X1 -> X2 -> Y1 -> Y2: click a tick, type its value.

    The point the next click places (:attr:`step`) is worked out from the figure's calibration every time,
    never counted by the tool: it is the first of X1..Y2 not placed yet. So undo and redo (Ctrl+Z after X2
    goes back to X2) and switching between figures always leave the tool on the right point.

    Starting over ("Calibrate again from X1", or a click once all four are placed) waits for the new X1:
    placing it replaces the old calibration in one undo step (scales kept), then X2..Y2 follow as usual.
    Cancelling the value, undoing, or going to another figure or mode drops a pending start-over.
    """

    mode = Mode.CALIBRATE
    cursor = Qt.CursorShape.CrossCursor
    loupe = True
    PROMPTS = {
        "x1": "Click a labeled tick mark on the x-axis (X1). You'll type its value next.",
        "x2": "Click another labeled tick on the x-axis, far from X1 (X2).",
        "y1": "Click a labeled tick mark on the y-axis (Y1).",
        "y2": "Click another labeled tick on the y-axis, far from Y1 (Y2).",
    }

    def __init__(self, view):
        super().__init__(view)
        self.restart_figure: str | None = None   # id of the figure waiting for a new X1 (start over)

    def activate(self):
        self.restart_figure = None

    def start_over(self) -> None:
        """The next click places a new X1, which replaces the selected figure's whole calibration."""
        fig = self.editor.current_figure
        self.restart_figure = fig.id if fig is not None else None

    def forget_start_over(self, fig: Figure | None = None) -> None:
        """Drop a pending start-over (of `fig`, or of whichever figure)."""
        if fig is None or self.restart_figure == fig.id:
            self.restart_figure = None

    @property
    def step(self) -> int | None:
        """Index in CAL_POINTS of the point the next click places, from the selected figure's calibration:
        the first one not placed yet (0 while starting over), None when all four are placed."""
        fig = self.editor.current_figure
        if fig is None:
            return 0
        if self.restart_figure == fig.id:
            return 0
        cal = fig.calibration
        return next((i for i, n in enumerate(CAL_POINTS) if getattr(cal, n) is None), None)

    def hint(self):
        fig = self.view.current_figure_on_page()
        if fig is None:
            return "Select a figure on this page first (or draw a box around one)."
        step = self.step
        if step is None:
            problem = fig.calibration.problem()
            if problem:
                return f"Calibration problem: {problem} Drag a marker to fix it, or click to start over at X1."
            return "Axes calibrated. Drag a marker to fine-tune it, or click to start over at X1."
        if self.restart_figure == fig.id and fig.calibration.x1 is not None:
            return ("Starting over: click a labeled tick mark on the x-axis (X1). It replaces the old calibration "
                    "(Ctrl+Z brings that back).")
        return self.PROMPTS[CAL_POINTS[step]]

    def press(self, pos, mods):
        v = self.view
        fig = v.current_figure_on_page()
        if fig is None:
            under = v.figure_at(pos)
            if under is not None:
                v.editor.select_figure(under)
                v.refresh_hint()
            else:
                v.message.emit("Select a figure on this page first (or draw a box around one).")
            return None
        name = v.cal_point_at(pos, fig)
        if name:
            # drag moves the marker; a plain click places the next point (often on the same spot)
            on_click = (lambda: self.place(fig, pos)) if self.step is not None else None
            return _CalDrag(v, fig, name, pos, on_click)
        r = fig.rect.normalized()
        if not Rect(r.x0 - 40, r.y0 - 40, r.x1 + 40, r.y1 + 40).contains(pos.x(), pos.y()):
            under = v.figure_at(pos)
            if under is not None:
                v.editor.select_figure(under)
                v.refresh_hint()
                return None
            v.message.emit("That's outside the selected figure. Click a tick mark on its axes.")
            return None
        if self.step is None:     # all four placed: a click starts over at X1 (only once X1 is typed)
            self.start_over()
            self.place(fig, pos, cancel_start_over=True)
            return None
        self.place(fig, pos)
        return None

    def place(self, fig: Figure, pos: QPointF, cancel_start_over: bool = False) -> None:
        """Place the current step's point at `pos`: ask its value, then move on to the next one."""
        v = self.view
        step = self.step
        if step is None:
            return
        name = CAL_POINTS[step]
        suggestion = v.suggest_value(pos, name[0])
        temp = CalMarkerItem(name, None)
        temp.setPos(pos)
        v.scene().addItem(temp)
        try:
            value = v.value_prompt(name, suggestion)
        finally:
            if temp.scene() is not None:
                v.scene().removeItem(temp)
        if value is None:
            if cancel_start_over:
                self.forget_start_over(fig)
            v.refresh_hint()
            return
        if self.restart_figure == fig.id:
            self.restart_figure = None
            old = fig.calibration
            x, y = _xy(pos)
            fresh = Calibration(x1=AxisPoint(x, y, float(value)), x_scale=old.x_scale, y_scale=old.y_scale)
            self.editor.set_calibration(fig, fresh, "Calibrate again from X1")
        else:
            v.place_calibration_point(name, pos, value, fig)
        if self.step is None and not fig.calibration.problem() and v.auto_advance:
            v.message.emit("Axes calibrated. Click on the data to add points.")
            v.set_mode(Mode.POINTS)
            return
        v.refresh_hint()


class PointsTool(Tool):
    mode = Mode.POINTS
    cursor = Qt.CursorShape.CrossCursor
    loupe = True

    def hint(self):
        fig = self.view.current_figure_on_page()
        if fig is None:
            return "Select a figure on this page first (or draw a box around one)."
        s = self.editor.active_series(fig)
        name = f"“{s.name}”" if s else "a new series"
        extra = "" if not fig.calibration.problem() else "  (Axes not calibrated yet: values will appear once they are.)"
        return (f"Click on the data to add points to {name}. Drag a point to move it, arrow keys nudge it, "
                f"Ctrl+click adds right next to another point.{extra}")

    def press(self, pos, mods):
        v = self.view
        fig = v.current_figure_on_page()
        if fig is None:
            under = v.figure_at(pos)
            if under is not None:
                v.editor.select_figure(under)
            else:
                v.message.emit("Select a figure on this page first (or draw a box around one).")
            return None
        series = self.editor.active_series(fig)
        if series is not None and not (mods & Qt.KeyboardModifier.ControlModifier):
            hit = v.point_at(pos, fig, series)
            if hit is not None:
                _, s, p = hit
                if not v.is_selected(p):
                    v.set_selection([(fig, s, p)])
                return _PointDrag(v, fig, [(s, q) for f, s, q in v.selection if f is fig], pos)
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        point = v.add_point(pos, fig, insert_near=ctrl)
        if point is None:
            under = v.figure_at(pos)
            if under is not None and under is not fig:
                v.editor.select_figure(under)
                v.message.emit(f"Selected {under.display_name()}. Click again to add points to it.")
            else:
                v.message.emit("Click inside the selected figure's box to add points.")
        else:
            v.clear_selection()
        return None


class TraceTool(Tool):
    """Click on a curve or a marker: the Auto tab traces everything drawn in that colour."""

    mode = Mode.TRACE
    cursor = Qt.CursorShape.CrossCursor
    loupe = True

    def hint(self):
        fig = self.view.current_figure_on_page()
        if fig is None:
            return "Select a figure on this page first (or draw a box around one)."
        return ("Click right on a curve or a marker to trace it (its colour is picked up from the click). "
                "Kind, colour tolerance and point spacing are in the Auto tab. Esc or V to stop.")

    def press(self, pos, mods):
        v = self.view
        fig = v.current_figure_on_page()
        if fig is None or not fig.rect.contains(pos.x(), pos.y()):
            under = v.figure_at(pos)
            if under is not None and under is not fig:
                v.editor.select_figure(under)
                v.message.emit(f"Selected {under.display_name()}. Click on one of its curves to trace it.")
            else:
                v.message.emit("Click on a curve inside the selected figure's box.")
            return None
        v.traceClicked.emit(fig, pos.x(), pos.y())
        return None


class DeleteTool(Tool):
    mode = Mode.DELETE
    cursor = Qt.CursorShape.PointingHandCursor

    def hint(self):
        return "Click a point to delete it (Ctrl+Z brings it back)."

    def press(self, pos, mods):
        if not self.view.delete_point_at(pos):
            self.view.message.emit("No point there. Click right on a point to delete it.")
        return None


TOOLS: dict[str, type[Tool]] = {t.mode: t for t in (SelectTool, BoxTool, CalibrateTool, PointsTool, TraceTool,
                                                      DeleteTool)}


# ====================================================================== the view
class PageView(QGraphicsView):
    """Shows one page of the open PDF with the project's figures drawn on it."""

    pageChanged = Signal(int)
    zoomChanged = Signal(float)
    modeChanged = Signal(str)
    hintChanged = Signal(str)
    message = Signal(str)                   # short status-bar message
    cursorMoved = Signal(float, float)      # page position under the mouse (nan, nan when outside)
    traceClicked = Signal(object, float, float)   # Trace mode: (figure, x, y) clicked on a curve

    def __init__(self, editor: Editor, parent=None, base_scale: float = 2.0):
        super().__init__(parent)
        self.editor = editor
        self.document = None                # PdfDocument
        self.page = 0
        self.base_scale = max(0.5, min(float(base_scale or 2.0), 4.0))
        self.auto_advance = True            # box -> calibrate -> points after each step
        self.show_overlay = True
        self.loupe_enabled = True
        # asks for a calibration value: (name, suggested text) -> float or None (cancelled)
        self.value_prompt: Callable[[str, str], float | None] = self._ask_value

        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.SmartViewportUpdate)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setMouseTracking(True)
        self.setAcceptDrops(False)          # dropped files go to the main window
        self.viewport().setAcceptDrops(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setBackgroundBrush(QColor("#d9dce1"))

        self._base: tuple[QImage, QRectF] | None = None
        self._detail: tuple[QImage, QRectF, float] | None = None
        self._items: dict[str, FigureItems] = {}
        self.preview: Preview | None = None
        self._preview_items: list[QGraphicsItem] = []
        self.selection: list[tuple[Figure, Series, Point]] = []
        self._drag: _Drag | None = None
        self._pan: _PanDrag | None = None
        self._space = False
        self._press_view_pos = QPoint()
        self.loupe = Loupe(self)

        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(120)
        self._render_timer.timeout.connect(self._update_detail)
        self.horizontalScrollBar().valueChanged.connect(self._schedule_detail)
        self.verticalScrollBar().valueChanged.connect(self._schedule_detail)

        self._tools = {m: cls(self) for m, cls in TOOLS.items()}
        self.tool: Tool = self._tools[Mode.SELECT]

        editor.projectReset.connect(self.rebuild)
        editor.figuresChanged.connect(self.rebuild)
        editor.figureChanged.connect(self.rebuild_figure)
        editor.calibrationChanged.connect(self._on_calibration)
        editor.seriesChanged.connect(self.rebuild_figure)
        editor.pointsChanged.connect(lambda fig, _s: self.rebuild_figure(fig))
        editor.currentChanged.connect(self._on_current)

    # ------------------------------------------------------------------ document & pages
    @property
    def zoom(self) -> float:
        return self.transform().m11()

    @property
    def page_count(self) -> int:
        return self.document.page_count if self.document is not None else 0

    def set_document(self, doc) -> None:
        """Show `doc` (a PdfDocument, or None). Starts at page 1, fitted to the window."""
        self.document = doc
        self.page = 0
        self._base = self._detail = None
        self.loupe.invalidate()
        if doc is None:
            self.scene().setSceneRect(QRectF())
            self.rebuild()
            self.viewport().update()
            return
        self.show_page(0)
        self.fit_page()

    def page_rect(self) -> QRectF:
        if self.document is None:
            return QRectF()
        w, h = self.document.page_size(self.page)
        return QRectF(0, 0, w, h)

    def show_page(self, page: int) -> None:
        if self.document is None:
            return
        page = max(0, min(int(page), self.page_count - 1))
        changed = page != self.page or self._base is None
        self.page = page
        if changed:
            self.cancel_drag()
            self.clear_selection()
            pr = self.page_rect()
            m = max(pr.width(), pr.height()) * 0.05
            self.scene().setSceneRect(pr.adjusted(-m, -m, m, m))
            self._render_base()
            self.loupe.invalidate()
            self.rebuild()
            self.pageChanged.emit(page)
            self.refresh_hint()
            self._schedule_detail()

    def next_page(self):
        self.show_page(self.page + 1)

    def prev_page(self):
        self.show_page(self.page - 1)

    # ------------------------------------------------------------------ rendering
    @staticmethod
    def _to_qimage(r) -> QImage:
        return QImage(r.samples, r.width, r.height, r.stride, QImage.Format.Format_RGB888).copy()

    def render_region(self, rect: QRectF, scale: float) -> tuple[QImage | None, QRectF]:
        """Render part of the current page (page coordinates) at `scale` pixels per point."""
        pr = self.page_rect()
        rect = rect.intersected(pr)
        if self.document is None or rect.isEmpty():
            return None, QRectF()
        r = self.document.render(self.page, scale, (rect.left(), rect.top(), rect.right(), rect.bottom()))
        out = QRectF(r.origin[0], r.origin[1], r.width / scale, r.height / scale)
        return self._to_qimage(r), out

    def _render_base(self):
        img, rect = self.render_region(self.page_rect(), self.base_scale)
        self._base = (img, rect) if img is not None else None
        self._detail = None
        self.viewport().update()

    def _schedule_detail(self, *_):
        if self.document is not None:
            self._render_timer.start()

    def _update_detail(self):
        if self.document is None or self._base is None:
            return
        want = min(self.zoom * self.devicePixelRatioF(), MAX_RENDER_SCALE)
        if want <= self.base_scale * 1.1:
            if self._detail is not None:
                self._detail = None
                self.viewport().update()
            return
        visible = self.mapToScene(self.viewport().rect()).boundingRect().intersected(self.page_rect())
        if visible.isEmpty():
            return
        if self._detail is not None:
            _img, rect, s = self._detail
            if abs(s - want) < 1e-6 and rect.contains(visible):
                return
        mx, my = visible.width() * 0.25, visible.height() * 0.25
        region = visible.adjusted(-mx, -my, mx, my)
        if region.width() * region.height() * want * want > MAX_DETAIL_PIXELS:
            region = visible
        img, rect = self.render_region(region, want)
        if img is not None:
            self._detail = (img, rect, want)
            self.viewport().update()

    def drawBackground(self, painter: QPainter, rect: QRectF):
        painter.fillRect(rect, self.backgroundBrush())
        if self._base is None:
            return
        pr = self.page_rect()
        shadow = QColor(0, 0, 0, 40)
        s = 3 / max(self.zoom, 1e-6)
        painter.fillRect(pr.translated(s, s), shadow)
        painter.fillRect(pr, QColor("white"))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        img, r = self._base
        painter.drawImage(r, img)
        if self._detail is not None:
            img, r, _s = self._detail
            painter.drawImage(r, img)

    # ------------------------------------------------------------------ zoom
    def set_zoom(self, z: float, anchor_under_mouse: bool = False) -> None:
        z = max(MIN_ZOOM, min(MAX_ZOOM, z))
        f = z / self.zoom
        if abs(f - 1) < 1e-9:
            return
        old = self.transformationAnchor()
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse if anchor_under_mouse
                                     else QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.scale(f, f)
        self.setTransformationAnchor(old)
        self._zoomed()

    def zoom_in(self):
        self.set_zoom(self.zoom * 1.25)

    def zoom_out(self):
        self.set_zoom(self.zoom / 1.25)

    def fit_rect(self, rect: QRectF, margin: float = 0.06) -> None:
        if rect.isEmpty():
            return
        mx, my = rect.width() * margin, rect.height() * margin
        self.fitInView(rect.adjusted(-mx, -my, mx, my), Qt.AspectRatioMode.KeepAspectRatio)
        z = max(MIN_ZOOM, min(MAX_ZOOM, self.zoom))
        if abs(z - self.zoom) > 1e-9:
            self.setTransform(QTransform.fromScale(z, z))
        self.centerOn(rect.center())
        self._zoomed()

    def fit_page(self):
        self.fit_rect(self.page_rect(), 0.04)

    def fit_figure(self, fig: Figure | None = None):
        fig = fig or self.editor.current_figure
        if fig is None:
            return
        if fig.page != self.page:
            self.show_page(fig.page)
        r = fig.rect.normalized()
        self.fit_rect(QRectF(r.x0, r.y0, r.width, r.height), 0.08)

    def _zoomed(self):
        for it in self._preview_items:
            if isinstance(it, CandidateItem):
                it.set_zoom(self.zoom)
        self.loupe.invalidate()
        self._schedule_detail()
        self.zoomChanged.emit(self.zoom)
        self.viewport().update()

    def wheelEvent(self, ev):
        if ev.modifiers() & Qt.KeyboardModifier.ControlModifier:
            steps = ev.angleDelta().y() / 120.0
            if steps:
                self.set_zoom(self.zoom * (1.2 ** steps), anchor_under_mouse=True)
            ev.accept()
            return
        super().wheelEvent(ev)

    # ------------------------------------------------------------------ modes
    @property
    def mode(self) -> str:
        return self.tool.mode

    def set_mode(self, mode: str) -> None:
        if mode not in self._tools:
            raise ValueError(mode)
        self.cancel_drag()
        self.tool = self._tools[mode]
        self.tool.activate()
        self.update_cursor()
        if not self.tool.loupe:
            self.loupe.hide()
        self.modeChanged.emit(mode)
        self.refresh_hint()

    def refresh_hint(self):
        if self.document is None:
            self.hintChanged.emit("Open a PDF to start (File > Open PDF…, or drop it on this window).")
            return
        self.hintChanged.emit(self.tool.hint())

    def update_cursor(self):
        if self._space or self._pan is not None:
            shape = Qt.CursorShape.ClosedHandCursor if self._pan else Qt.CursorShape.OpenHandCursor
        else:
            shape = self.tool.cursor
        self.viewport().setCursor(QCursor(shape))

    # ------------------------------------------------------------------ public editing API
    def current_figure_on_page(self) -> Figure | None:
        fig = self.editor.current_figure
        return fig if fig is not None and fig.page == self.page else None

    def add_figure_box(self, rect: Rect, label: str | None = None) -> Figure:
        """Create a figure on the current page from a box (page coordinates), with its caption and a
        label suggested from it ("Fig. 3"), and one empty series. One undo step."""
        r = rect.normalized()
        caption = ""
        if self.document is not None:
            try:
                caption = self.document.caption_for(self.page, (r.x0, r.y0, r.x1, r.y1))
            except Exception:  # text extraction is a nicety; never block drawing a box
                caption = ""
        if label is None:
            label = label_from_caption(caption, {f.label for f in self.editor.project.figures})
        fig = Figure(page=self.page, rect=r, label=label, caption=caption)
        fig.add_series()
        self.editor.add_figure(fig)
        return fig

    def place_calibration_point(self, name: str, pos, value: float, fig: Figure | None = None) -> None:
        """Put X1/X2/Y1/Y2 of `fig` (default: the selected figure) at page position `pos`."""
        fig = fig or self.editor.current_figure
        if fig is None:
            raise ValueError("No figure selected.")
        x, y = _xy(pos)
        self.editor.set_calibration_point(fig, name, AxisPoint(x, y, float(value)))

    def add_point(self, pos, fig: Figure | None = None, series: Series | None = None,
                  insert_near: bool = False) -> Point | None:
        """Add a point at page position `pos` to `series` (default: the active series of the selected
        figure, created if there is none). None if the position isn't inside/near the figure's box.

        New points go at the end (click order). With `insert_near` (Ctrl+click next to another point) and a
        series that keeps its point order (``sort_by_x`` False, a loop), the point goes in next to the
        nearest point instead, see :func:`insert_index`."""
        fig = fig or self.editor.current_figure
        if fig is None:
            return None
        x, y = _xy(pos)
        r = fig.rect.normalized()
        m = BOX_MARGIN_PT
        if not Rect(r.x0 - m, r.y0 - m, r.x1 + m, r.y1 + m).contains(x, y):
            return None
        series = series or self.editor.active_series(fig) or self.editor.add_series(fig)
        index = insert_index(series.points, x, y) if insert_near and not series.sort_by_x else None
        return self.editor.add_point(fig, series, Point(x, y), index)

    def delete_point_at(self, pos) -> bool:
        hit = self.point_at(QPointF(*_xy(pos)))
        if hit is None:
            return False
        fig, series, point = hit
        self.selection = [e for e in self.selection if e[2] is not point]
        self.editor.delete_points(fig, [(series, point)])
        return True

    def delete_selection(self) -> bool:
        """Delete the selected points (one undo step). False if nothing was selected."""
        if not self.selection:
            return False
        by_fig: dict[int, list] = {}
        for f, s, p in self.selection:
            by_fig.setdefault(id(f), [f, []])[1].append((s, p))
        self.selection = []
        if len(by_fig) > 1:
            self.editor.undo_stack.beginMacro("Delete points")
        for f, items in by_fig.values():
            self.editor.delete_points(f, items)
        if len(by_fig) > 1:
            self.editor.undo_stack.endMacro()
        return True

    def nudge_selection(self, dx: float, dy: float) -> None:
        if not self.selection:
            return
        by_fig: dict[int, list] = {}
        for f, s, p in self.selection:
            by_fig.setdefault(id(f), [f, []])[1].append((s, p, (p.x, p.y), (p.x + dx, p.y + dy)))
        for f, moves in by_fig.values():
            key = ("nudge", tuple(id(m[1]) for m in moves))
            self.editor.move_points(f, moves, merge_key=key)

    def suggest_value(self, pos: QPointF, axis: str) -> str:
        """The tick label printed next to `pos`, if the PDF has it as text."""
        if self.document is None:
            return ""
        x, y = pos.x(), pos.y()
        try:
            words = self.document.words_in(self.page, (x - 70, y - 20, x + 20, y + 40))
        except Exception:
            return ""
        return suggest_tick_value(words, x, y, axis)

    def _ask_value(self, name: str, suggestion: str) -> float | None:
        axis = "x" if name.startswith("x") else "y"
        text = suggestion
        error = ""
        while True:
            prompt = (f"{error}Value of {name.upper()} (the number at this tick on the {axis}-axis).\n"
                      "Examples: 0.5   1e-3   10^3   0,1")
            text, ok = QInputDialog.getText(self, f"{name.upper()} value", prompt, text=text)
            if not ok:
                return None
            try:
                return parse_value(text)
            except ValueError as exc:
                error = f"{exc}\n\n"

    # ------------------------------------------------------------------ selection of points
    def is_selected(self, point: Point) -> bool:
        return any(p is point for _f, _s, p in self.selection)

    def set_selection(self, entries: list[tuple[Figure, Series, Point]]) -> None:
        self.selection = list(entries)
        self._paint_selection()

    def toggle_selection(self, fig, series, point) -> None:
        if self.is_selected(point):
            self.selection = [e for e in self.selection if e[2] is not point]
        else:
            self.selection.append((fig, series, point))
        self._paint_selection()

    def clear_selection(self) -> None:
        if self.selection:
            self.selection = []
            self._paint_selection()

    def select_points_in(self, rect: Rect) -> None:
        found = []
        for fig in self.editor.project.figures_on(self.page):
            for s in fig.series:
                found += [(fig, s, p) for p in s.points if rect.contains(p.x, p.y)]
        self.set_selection(found)
        if found:
            self.editor.select_figure(found[0][0])

    def _paint_selection(self):
        chosen = {id(p) for _f, _s, p in self.selection}
        for items in self._items.values():
            for pid, item in items.points.items():
                sel = pid in chosen
                if item.selected != sel:
                    item.selected = sel
                    item.update()

    # ------------------------------------------------------------------ hit testing
    def _scene_dist_px(self, a: QPointF, x: float, y: float) -> float:
        return math.hypot(a.x() - x, a.y() - y) * self.zoom

    def point_at(self, pos: QPointF, fig: Figure | None = None, series: Series | None = None):
        """(figure, series, point) nearest to `pos` within HIT_PX on screen, or None."""
        figs = [fig] if fig is not None else self.editor.project.figures_on(self.page)
        cur = self.editor.current_figure
        best, best_d = None, HIT_PX + 1e-9
        for f in figs:
            for s in ([series] if series is not None else f.series):
                for p in s.points:
                    d = self._scene_dist_px(pos, p.x, p.y)
                    if f is cur:
                        d -= 0.5  # prefer the selected figure's points when they overlap
                    if d < best_d:
                        best, best_d = (f, s, p), d
        return best

    def cal_point_at(self, pos: QPointF, fig: Figure) -> str | None:
        best, best_d = None, HIT_PX + 3
        for name in CAL_POINTS:
            cp = getattr(fig.calibration, name)
            if cp is not None:
                d = self._scene_dist_px(pos, cp.x, cp.y)
                if d < best_d:
                    best, best_d = name, d
        return best

    def box_handle_at(self, pos: QPointF, fig: Figure) -> str | None:
        """Handle name ("tl", "t", "tr", "r", "br", "b", "bl", "l") under `pos`, "move" on the box
        edge, else None."""
        r = fig.rect.normalized()
        for name, (hx, hy) in self._handle_positions(r).items():
            if self._scene_dist_px(pos, hx, hy) <= HIT_PX:
                return name
        tol = 4 / self.zoom
        x, y = pos.x(), pos.y()
        inside_outer = r.x0 - tol <= x <= r.x1 + tol and r.y0 - tol <= y <= r.y1 + tol
        inside_inner = r.x0 + tol < x < r.x1 - tol and r.y0 + tol < y < r.y1 - tol
        if inside_outer and not inside_inner:
            return "move"
        return None

    @staticmethod
    def _handle_positions(r: Rect) -> dict[str, tuple[float, float]]:
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        return {"tl": (r.x0, r.y0), "t": (cx, r.y0), "tr": (r.x1, r.y0), "r": (r.x1, cy),
                "br": (r.x1, r.y1), "b": (cx, r.y1), "bl": (r.x0, r.y1), "l": (r.x0, cy)}

    def figure_at(self, pos: QPointF) -> Figure | None:
        """The smallest figure box on this page containing `pos`."""
        hits = [f for f in self.editor.project.figures_on(self.page) if f.rect.contains(pos.x(), pos.y())]
        return min(hits, key=lambda f: f.rect.width * f.rect.height) if hits else None

    # ------------------------------------------------------------------ scene items
    def items_for(self, fig: Figure) -> FigureItems | None:
        return self._items.get(fig.id)

    def rebuild(self) -> None:
        """Recreate the items of every figure on the current page."""
        self.cancel_drag()
        for items in self._items.values():
            for it in items.all():
                if it.scene() is not None:
                    self.scene().removeItem(it)
        self._items.clear()
        figs = self.editor.project.figures_on(self.page) if self.document is not None else []
        live = {id(p) for f in figs for s in f.series for p in s.points}
        self.selection = [e for e in self.selection if id(e[2]) in live]
        for fig in figs:
            self._build(fig)
        self._paint_selection()
        self._build_preview()
        self.refresh_hint()

    def rebuild_figure(self, fig: Figure) -> None:
        old = self._items.pop(fig.id, None)
        if old is not None:
            for it in old.all():
                if it.scene() is not None:
                    self.scene().removeItem(it)
        if self.document is not None and fig.page == self.page and \
                any(f is fig for f in self.editor.project.figures):
            self._build(fig)
            live = {id(p) for s in fig.series for p in s.points}
            self.selection = [e for e in self.selection if e[0] is not fig or id(e[2]) in live]
            self._paint_selection()
        self.refresh_hint()

    def _on_calibration(self, fig: Figure):
        cal_tool = self._tools[Mode.CALIBRATE]
        if isinstance(cal_tool, CalibrateTool):
            cal_tool.forget_start_over(fig)   # undo/redo or an edit elsewhere: the step follows the figure
        self.rebuild_figure(fig)

    def _on_current(self):
        for fig in self.editor.project.figures_on(self.page):
            self.rebuild_figure(fig)
        cal_tool = self._tools[Mode.CALIBRATE]
        fig = self.editor.current_figure
        if isinstance(cal_tool, CalibrateTool) and cal_tool.restart_figure != (fig.id if fig else None):
            cal_tool.forget_start_over()      # a different figure: it continues where it left off
        self.refresh_hint()

    def _build(self, fig: Figure) -> None:
        scene = self.scene()
        selected = fig is self.editor.current_figure
        r = fig.rect.normalized()
        box = QGraphicsRectItem(QRectF(r.x0, r.y0, r.width, r.height))
        color = BOX_SELECTED if selected else BOX_COLOR
        box.setPen(_cosmetic(color, 2.0 if selected else 1.3, Qt.PenStyle.SolidLine if selected
                             else Qt.PenStyle.DashLine))
        box.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        box.setZValue(10)
        scene.addItem(box)
        index = next((i for i, f in enumerate(self.editor.project.figures) if f is fig), 0)
        label = LabelItem(fig.display_name(index), color)
        label.setPos(r.x0, r.y0)
        scene.addItem(label)
        items = FigureItems(box=box, label=label)
        if selected:
            for name, (hx, hy) in self._handle_positions(r).items():
                h = HandleItem(name, QPointF(hx, hy))
                scene.addItem(h)
                items.handles.append(h)
        cal = fig.calibration
        for name in CAL_POINTS:
            cp = getattr(cal, name)
            if cp is not None:
                m = CalMarkerItem(name, cp.value, active=selected)
                m.setPos(cp.x, cp.y)
                scene.addItem(m)
                items.cal[name] = m
        if self.show_overlay and not cal.problem():
            items.overlay = self._overlay_items(fig, selected)
            for it in items.overlay:
                scene.addItem(it)
        for s in fig.series:
            for p in s.points:
                m = MarkerItem(s, p, dim=not selected)
                scene.addItem(m)
                items.points[id(p)] = m
                if p.err:
                    bar = ErrorBarItem(s, p, dim=not selected)
                    scene.addItem(bar)
                    items.bars.append(bar)
        self._items[fig.id] = items

    # ------------------------------------------------------------------ preview of automatic results
    def set_preview(self, preview: Preview | None) -> None:
        """Show candidates / a proposed calibration over a figure (None clears it)."""
        self.preview = preview
        self._build_preview()

    def preview_items(self) -> list[QGraphicsItem]:
        return list(self._preview_items)

    def _build_preview(self) -> None:
        for it in self._preview_items:
            if it.scene() is not None:
                self.scene().removeItem(it)
        self._preview_items = []
        pv = self.preview
        if pv is None or self.document is None or pv.figure.page != self.page or \
                not any(f is pv.figure for f in self.editor.project.figures):
            return
        out: list[QGraphicsItem] = []
        for i, cand in enumerate(pv.candidates):
            state = "normal" if pv.highlight < 0 else ("highlight" if i == pv.highlight else "faded")
            out.append(CandidateItem(cand, self.zoom, state))
        prop = pv.proposal
        cal = getattr(prop, "calibration", None)
        if cal is not None:
            for name in CAL_POINTS:
                cp = getattr(cal, name, None)
                if cp is not None:
                    m = ProposalMarkerItem(name, cp.value)
                    m.setPos(cp.x, cp.y)
                    out.append(m)
        for it in out:
            self.scene().addItem(it)
        self._preview_items = out

    def _overlay_items(self, fig: Figure, selected: bool) -> list[QGraphicsItem]:
        """Light lines showing what the calibration implies: the two axes through the markers, lines
        through each calibration value, and faint gridlines at round values. If they don't sit on the
        figure's own axes and ticks, the calibration is off."""
        cal = fig.calibration
        r = fig.rect.normalized()
        try:
            corners = [cal.to_data(x, y) for x, y in ((r.x0, r.y0), (r.x1, r.y0), (r.x0, r.y1), (r.x1, r.y1))]
        except (ValueError, OverflowError, ZeroDivisionError):
            return []
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]

        def along(axis: str, value: float, other_vals: tuple[float, float]):
            """Page line where `axis` == value."""
            try:
                if axis == "x":
                    a, b = cal.to_page(value, other_vals[0]), cal.to_page(value, other_vals[1])
                else:
                    a, b = cal.to_page(other_vals[0], value), cal.to_page(other_vals[1], value)
            except (ValueError, OverflowError, ZeroDivisionError):
                return None
            return clip_line(a[0], a[1], b[0] - a[0], b[1] - a[1], r)

        y_ref = (cal.y1.value, cal.y2.value)
        x_ref = (cal.x1.value, cal.x2.value)
        alpha = 255 if selected else 120
        grid = QPainterPath()
        for v in nice_ticks(min(xs), max(xs), cal.x_scale):
            seg = along("x", v, y_ref)
            if seg:
                grid.moveTo(seg[0])
                grid.lineTo(seg[1])
        for v in nice_ticks(min(ys), max(ys), cal.y_scale):
            seg = along("y", v, x_ref)
            if seg:
                grid.moveTo(seg[0])
                grid.lineTo(seg[1])
        cal_lines = QPainterPath()
        for name in CAL_POINTS:
            cp = getattr(cal, name)
            seg = along(name[0], cp.value, y_ref if name[0] == "x" else x_ref)
            if seg:
                cal_lines.moveTo(seg[0])
                cal_lines.lineTo(seg[1])
        axes = QPainterPath()
        # x-axis: through X1 along the x direction; y-axis: through Y1 along the y direction
        xa = along("y", cal.to_data(cal.x1.x, cal.x1.y)[1], x_ref)
        ya = along("x", cal.to_data(cal.y1.x, cal.y1.y)[0], y_ref)
        for seg in (xa, ya):
            if seg:
                axes.moveTo(seg[0])
                axes.lineTo(seg[1])
        out = []
        for path, color, width, style, z in (
                (grid, QColor(0, 150, 136, int(alpha * 0.45)), 1.0, Qt.PenStyle.DotLine, 5),
                (cal_lines, QColor(194, 24, 91, int(alpha * 0.55)), 1.0, Qt.PenStyle.DashLine, 6),
                (axes, QColor(0, 150, 136, int(alpha * 0.8)), 1.4, Qt.PenStyle.SolidLine, 7)):
            item = QGraphicsPathItem(path)
            item.setPen(_cosmetic(color, width, style))
            item.setZValue(z)
            out.append(item)
        return out

    # ------------------------------------------------------------------ mouse & keys
    def cancel_drag(self):
        if self._drag is not None:
            drag, self._drag = self._drag, None
            drag.cancel()

    def mousePressEvent(self, ev: QMouseEvent):
        self._press_view_pos = ev.position().toPoint()
        if self._drag is not None:
            ev.accept()
            return
        btn = ev.button()
        if btn == Qt.MouseButton.MiddleButton or (btn == Qt.MouseButton.LeftButton and self._space):
            self._pan = _PanDrag(self, ev.position().toPoint())
            ev.accept()
            return
        if btn != Qt.MouseButton.LeftButton or self.document is None:
            super().mousePressEvent(ev)
            return
        self.setFocus()
        pos = self.mapToScene(ev.position().toPoint())
        result = self.tool.press(pos, ev.modifiers())
        if result == "pan":
            self._pan = _PanDrag(self, ev.position().toPoint())
        elif isinstance(result, _Drag):
            self._drag = result
        ev.accept()

    def mouseMoveEvent(self, ev: QMouseEvent):
        vp = ev.position().toPoint()
        if self._pan is not None:
            self._pan.move_view(vp)
            ev.accept()
            return
        pos = self.mapToScene(vp)
        if self._drag is not None:
            self._drag.move(pos)
        pr = self.page_rect()
        if self.document is not None and pr.contains(pos):
            self.cursorMoved.emit(pos.x(), pos.y())
            if self.tool.loupe and self.loupe_enabled and not self._space:
                self.loupe.show_at(vp, pos)
            else:
                self.loupe.hide()
        else:
            self.cursorMoved.emit(math.nan, math.nan)
            self.loupe.hide()
        ev.accept()

    def mouseReleaseEvent(self, ev: QMouseEvent):
        if self._pan is not None and ev.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.LeftButton):
            pan, self._pan = self._pan, None
            pan.finish(QPointF())
            ev.accept()
            return
        if self._drag is not None and ev.button() == Qt.MouseButton.LeftButton:
            drag, self._drag = self._drag, None
            drag.finish(self.mapToScene(ev.position().toPoint()))
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def leaveEvent(self, ev):
        self.loupe.hide()
        self.cursorMoved.emit(math.nan, math.nan)
        super().leaveEvent(ev)

    def keyPressEvent(self, ev: QKeyEvent):
        key, mods = ev.key(), ev.modifiers()
        if key == Qt.Key.Key_Space and not ev.isAutoRepeat():
            self._space = True
            self.loupe.hide()
            self.update_cursor()
            return
        arrows = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, -1),
                  Qt.Key.Key_Down: (0, 1)}
        if key in arrows and self.selection:
            step = NUDGE_BIG_PT if mods & Qt.KeyboardModifier.ShiftModifier else NUDGE_PT
            dx, dy = arrows[key]
            self.nudge_selection(dx * step, dy * step)
            return
        if key == Qt.Key.Key_Escape:
            if self._drag is not None:
                self.cancel_drag()
            elif self.mode == Mode.TRACE:
                self.set_mode(Mode.SELECT)
            else:
                self.clear_selection()
            return
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.delete_selection():
            return
        if key == Qt.Key.Key_PageDown:
            self.next_page()
            return
        if key == Qt.Key.Key_PageUp:
            self.prev_page()
            return
        super().keyPressEvent(ev)

    def keyReleaseEvent(self, ev: QKeyEvent):
        if ev.key() == Qt.Key.Key_Space and not ev.isAutoRepeat():
            self._space = False
            self.update_cursor()
            return
        super().keyReleaseEvent(ev)

    def focusOutEvent(self, ev):
        self._space = False
        self.update_cursor()
        super().focusOutEvent(ev)
