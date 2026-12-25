"""What automatic extractors return, and how a result becomes a series in the project.

Extractors never change the project. They return :class:`Candidate` series (page coordinates, like every
position in FigLift) that the user reviews on the figure and accepts or discards. Numbers come from
geometry only: vector paths in the PDF, or pixels of the rendered figure.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..core.calibration import Calibration
from ..core.model import ErrorBars, Figure, Point, Series

VECTOR = "vector"
RASTER = "raster"

LINE = "line"         # a continuous curve: points sampled along it
MARKERS = "markers"   # separate symbols: one point per symbol (its centre)


@dataclass
class Candidate:
    """A series found automatically, not yet part of the project."""

    name: str                                  # proposed name ("Red line", or legend text when found)
    color: str                                 # "#RRGGBB" as drawn in the figure
    kind: str                                  # LINE or MARKERS
    points: list[tuple[float, float]]          # page coordinates (points), ordered left to right
    method: str                                # VECTOR or RASTER
    marker: str = "circle"                     # one of core.model.MARKERS (closest to the drawn symbol)
    filled: list[bool] = field(default_factory=list)  # per point: True = bridged, not seen (same length)
    confidence: float = 1.0                    # 0..1, how sure the extractor is this is one data series
    notes: str = ""                            # plain-words remarks shown to the user
    style: dict = field(default_factory=dict)  # raw drawing style (stroke width, dashes, fill, ...)
    # per point: the ends of its error bars in page coordinates, or None (same length as points)
    errors: list[ErrorBars | None] = field(default_factory=list)

    def __post_init__(self):
        if not self.filled:
            self.filled = [False] * len(self.points)
        if len(self.filled) != len(self.points):
            raise ValueError("filled must have one flag per point")
        if not self.errors:
            self.errors = [None] * len(self.points)
        if len(self.errors) != len(self.points):
            raise ValueError("errors must have one entry per point")

    @property
    def n_errors(self) -> int:
        """How many points carry an error bar."""
        return sum(1 for e in self.errors if e)

    @property
    def n_filled(self) -> int:
        return sum(self.filled)


@dataclass
class TickLabel:
    """A numeric tick label read from the figure and the page position of its tick on the axis."""

    value: float
    x: float          # page position of the tick mark (on the axis line), points
    y: float
    text: str = ""    # the label as printed ("10^3", "1E+8", "0,1")


@dataclass
class AxisProposal:
    """A calibration proposed from the figure itself (tick labels + tick marks); the user confirms it."""

    calibration: Calibration
    x_ticks: list[TickLabel] = field(default_factory=list)
    y_ticks: list[TickLabel] = field(default_factory=list)
    confidence: float = 1.0
    notes: str = ""


def accept(candidate: Candidate, figure: Figure, name: str | None = None) -> Series:
    """Turn a candidate into a new Series of `figure` (appended) and return it."""
    s = figure.add_series(name or candidate.name)
    s.color = candidate.color
    s.marker = candidate.marker
    s.method = candidate.method
    s.notes = candidate.notes
    errors = candidate.errors if len(candidate.errors) == len(candidate.points) else [None] * len(candidate.points)
    s.points = [Point(x, y, f, ErrorBars(list(e.y), list(e.x)) if e else None)
                for (x, y), f, e in zip(candidate.points, candidate.filled, errors)]
    return s
