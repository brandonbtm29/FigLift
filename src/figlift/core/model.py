"""The project data model: a PDF, the figures boxed on its pages, and the series digitized in each.

All positions are PDF page coordinates in points (see ``calibration.py``). Data values are never stored:
they are computed from the page positions and the figure's calibration, so re-calibrating a figure
updates every value at once.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from .calibration import Calibration

# Colour-blind-safe defaults (Okabe-Ito), used in order for new series.
SERIES_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
MARKERS = ["circle", "square", "triangle", "diamond", "x", "plus"]

MANUAL = "manual"  # extraction methods; Phase 2 adds "vector" and "raster"


def new_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass
class Point:
    x: float  # page coordinates, points
    y: float
    filled: bool = False  # True = not seen in the figure: bridged across a crossing or gap (Phase 2)

    def to_list(self) -> list:
        xy = [round(self.x, 4), round(self.y, 4)]
        return [*xy, "filled"] if self.filled else xy

    @classmethod
    def from_list(cls, v) -> Point:
        return cls(float(v[0]), float(v[1]), len(v) > 2 and v[2] == "filled")


@dataclass
class Series:
    name: str = "Series 1"
    color: str = SERIES_COLORS[0]       # "#RRGGBB", ideally the colour used in the original figure
    marker: str = "circle"              # one of MARKERS; mirrors the original's symbol
    points: list[Point] = field(default_factory=list)
    method: str = MANUAL
    notes: str = ""
    id: str = field(default_factory=new_id)
    # True: values are listed and exported sorted by x (a function y(x)). False: points keep their stored
    # order (click or trace order), for curves that loop back such as hysteresis or cyclic tests.
    sort_by_x: bool = True

    def sorted_points(self) -> list[Point]:
        """Points in page order along x (left to right), the natural order for a curve."""
        return sorted(self.points, key=lambda p: p.x)

    def to_dict(self) -> dict:
        d = {"id": self.id, "name": self.name, "color": self.color, "marker": self.marker,
             "method": self.method, "notes": self.notes, "points": [p.to_list() for p in self.points]}
        if not self.sort_by_x:  # only when set, so files without loops stay as v0.2 wrote them
            d["sort_by_x"] = False
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Series:
        return cls(name=d.get("name", "Series"), color=d.get("color", SERIES_COLORS[0]),
                   marker=d.get("marker", "circle"), points=[Point.from_list(p) for p in d.get("points", [])],
                   method=d.get("method", MANUAL), notes=d.get("notes", ""), id=d.get("id") or new_id(),
                   sort_by_x=d.get("sort_by_x", True) is not False)


@dataclass
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float

    def normalized(self) -> Rect:
        return Rect(min(self.x0, self.x1), min(self.y0, self.y1), max(self.x0, self.x1), max(self.y0, self.y1))

    @property
    def width(self) -> float:
        return abs(self.x1 - self.x0)

    @property
    def height(self) -> float:
        return abs(self.y1 - self.y0)

    def contains(self, x: float, y: float) -> bool:
        r = self.normalized()
        return r.x0 <= x <= r.x1 and r.y0 <= y <= r.y1

    def to_list(self) -> list[float]:
        return [round(v, 4) for v in (self.x0, self.y0, self.x1, self.y1)]

    @classmethod
    def from_list(cls, v) -> Rect:
        return cls(*(float(a) for a in v))


@dataclass
class Figure:
    """One boxed figure or panel on one page."""

    page: int                            # 0-based page index
    rect: Rect                           # the box the user drew, page coordinates
    label: str = ""                      # e.g. "Fig. 3b"
    caption: str = ""                    # caption text read from the PDF (editable)
    x_title: str = ""                    # e.g. "Strain"
    x_unit: str = ""                     # e.g. "%"
    y_title: str = ""
    y_unit: str = ""
    calibration: Calibration = field(default_factory=Calibration)
    series: list[Series] = field(default_factory=list)
    notes: str = ""
    id: str = field(default_factory=new_id)

    def display_name(self, index: int | None = None) -> str:
        if self.label:
            return self.label
        return f"Figure {index + 1}" if index is not None else f"Figure on page {self.page + 1}"

    def axis_header(self, axis: str) -> str:
        """"Strain (%)" style header for the x or y axis, or "X" / "Y" when untitled."""
        title, unit = (self.x_title, self.x_unit) if axis == "x" else (self.y_title, self.y_unit)
        title = title.strip() or axis.upper()
        return f"{title} ({unit.strip()})" if unit.strip() else title

    def add_series(self, name: str | None = None) -> Series:
        n = len(self.series)
        s = Series(name=name or f"Series {n + 1}", color=SERIES_COLORS[n % len(SERIES_COLORS)],
                   marker=MARKERS[n % len(MARKERS)])
        self.series.append(s)
        return s

    def data(self, series: Series) -> list[tuple[float, float]]:
        """(x, y) data values for `series`, sorted by x (or in stored order when ``series.sort_by_x`` is
        False). Empty if the figure isn't calibrated."""
        return [(x, y) for x, y, _ in self.data_rows(series)]

    def data_rows(self, series: Series) -> list[tuple[float, float, bool]]:
        """(x, y, filled) for `series`, sorted by x unless ``series.sort_by_x`` is False (then in stored
        order: click or trace order); `filled` marks points bridged across a crossing."""
        if self.calibration.problem():
            return []
        out = [(*self.calibration.to_data(p.x, p.y), p.filled) for p in series.points]
        return sorted(out, key=lambda r: r[0]) if series.sort_by_x else out

    def to_dict(self) -> dict:
        return {"id": self.id, "page": self.page, "rect": self.rect.to_list(), "label": self.label,
                "caption": self.caption, "x_title": self.x_title, "x_unit": self.x_unit,
                "y_title": self.y_title, "y_unit": self.y_unit, "notes": self.notes,
                "calibration": self.calibration.to_dict(), "series": [s.to_dict() for s in self.series]}

    @classmethod
    def from_dict(cls, d: dict) -> Figure:
        return cls(page=int(d["page"]), rect=Rect.from_list(d["rect"]), label=d.get("label", ""),
                   caption=d.get("caption", ""), x_title=d.get("x_title", ""), x_unit=d.get("x_unit", ""),
                   y_title=d.get("y_title", ""), y_unit=d.get("y_unit", ""), notes=d.get("notes", ""),
                   calibration=Calibration.from_dict(d.get("calibration") or {}),
                   series=[Series.from_dict(s) for s in d.get("series", [])], id=d.get("id") or new_id())


@dataclass
class Project:
    """A PDF and everything digitized from it. Saved as a ``.figlift`` JSON file (see project_io)."""

    pdf_path: str = ""                   # absolute path when loaded; saved also relative to the project file
    pdf_sha256: str = ""                 # to recognise the same paper after it moves
    doi: str = ""
    title: str = ""
    figures: list[Figure] = field(default_factory=list)
    notes: str = ""

    def figures_on(self, page: int) -> list[Figure]:
        return [f for f in self.figures if f.page == page]

    def figure(self, fig_id: str) -> Figure | None:
        return next((f for f in self.figures if f.id == fig_id), None)
