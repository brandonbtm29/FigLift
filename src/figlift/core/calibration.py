"""Axis calibration: map PDF page coordinates to data values and back.

Coordinates
-----------
Every position FigLift stores is in **PDF page coordinates**: points (1/72 inch), origin at the top-left
corner of the page, y growing downward (PyMuPDF's convention). They don't depend on zoom or screen
resolution, and vector paths read from the PDF later (Phase 2) use the same space.

Model
-----
The user marks two reference positions on the x-axis (X1, X2) and two on the y-axis (Y1, Y2) and types
their values. X1 and X2 share one y value (they sit on the x-axis or one horizontal grid line); Y1 and Y2
share one x value. That is enough to fix an affine map, so slightly rotated or skewed scans calibrate
correctly too::

    page = origin + x' * ax + y' * ay

where ``x'`` is the x value (or log10 of it on a log axis), ``ax = (X2 - X1) / (x2' - x1')`` is the page
displacement per unit of ``x'``, and likewise for y.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

LINEAR = "linear"
LOG = "log"
SCALES = (LINEAR, LOG)


class CalibrationError(ValueError):
    """The calibration points can't define a mapping (explained in plain words)."""


@dataclass
class AxisPoint:
    """A reference position on the page and the axis value the user says it has."""

    x: float  # page coordinates, points
    y: float
    value: float

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "value": self.value}

    @classmethod
    def from_dict(cls, d: dict) -> AxisPoint:
        return cls(float(d["x"]), float(d["y"]), float(d["value"]))


@dataclass
class Calibration:
    """Two reference points per axis plus the scale of each axis ("linear" or "log")."""

    x1: AxisPoint | None = None
    x2: AxisPoint | None = None
    y1: AxisPoint | None = None
    y2: AxisPoint | None = None
    x_scale: str = LINEAR
    y_scale: str = LINEAR
    _cache: tuple | None = field(default=None, init=False, repr=False, compare=False)

    # ------------------------------------------------------------------ state
    @property
    def is_complete(self) -> bool:
        return None not in (self.x1, self.x2, self.y1, self.y2)

    def problem(self) -> str:
        """Empty string if the calibration is usable, otherwise what's wrong, in plain words."""
        if not self.is_complete:
            missing = [n.upper() for n in ("x1", "x2", "y1", "y2") if getattr(self, n) is None]
            return "Place the axis points: " + ", ".join(missing) + "."
        try:
            self._solve()
        except CalibrationError as exc:
            return str(exc)
        return ""

    def invalidate(self) -> None:
        """Call after changing a point or scale in place (setting attributes does this automatically)."""
        object.__setattr__(self, "_cache", None)

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name != "_cache":
            super().__setattr__("_cache", None)

    # ------------------------------------------------------------------ transforms
    @staticmethod
    def _t(value: float, scale: str, axis: str) -> float:
        if scale not in SCALES:
            raise CalibrationError(f"Unknown {axis} scale '{scale}'.")
        if scale == LOG:
            if not value > 0:
                raise CalibrationError(f"Log-scale {axis} values must be greater than zero (got {value:g}).")
            return math.log10(value)
        return float(value)

    @staticmethod
    def _untransform(t: float, scale: str) -> float:
        return 10.0 ** t if scale == LOG else t

    def _solve(self):
        if self._cache is not None:
            return self._cache
        if not self.is_complete:
            raise CalibrationError(self.problem())
        x1, x2, y1, y2 = self.x1, self.x2, self.y1, self.y2
        tx1, tx2 = self._t(x1.value, self.x_scale, "x"), self._t(x2.value, self.x_scale, "x")
        ty1, ty2 = self._t(y1.value, self.y_scale, "y"), self._t(y2.value, self.y_scale, "y")
        if tx1 == tx2:
            raise CalibrationError("X1 and X2 need different values.")
        if ty1 == ty2:
            raise CalibrationError("Y1 and Y2 need different values.")
        ax = ((x2.x - x1.x) / (tx2 - tx1), (x2.y - x1.y) / (tx2 - tx1))
        ay = ((y2.x - y1.x) / (ty2 - ty1), (y2.y - y1.y) / (ty2 - ty1))
        if math.hypot(*ax) < 1e-9:
            raise CalibrationError("X1 and X2 are at the same spot. Place them further apart.")
        if math.hypot(*ay) < 1e-9:
            raise CalibrationError("Y1 and Y2 are at the same spot. Place them further apart.")
        det = ax[0] * ay[1] - ax[1] * ay[0]
        # sine of the angle between the axes; tiny means the axes are (nearly) parallel
        if abs(det) / (math.hypot(*ax) * math.hypot(*ay)) < 0.05:
            raise CalibrationError("The x-axis and y-axis points line up in the same direction. "
                                   "Put X1/X2 along the horizontal axis and Y1/Y2 along the vertical one.")
        inv = (ay[1] / det, -ay[0] / det, -ax[1] / det, ax[0] / det)  # row-major inverse of [ax ay]

        def solve(px: float, py: float) -> tuple[float, float]:
            return (inv[0] * px + inv[1] * py, inv[2] * px + inv[3] * py)

        # y' of X1 follows from Y1: both share the frame; anchor everything at X1
        _, dy = solve(y1.x - x1.x, y1.y - x1.y)
        c = ty1 - dy  # transformed y value at X1
        cache = (ax, ay, solve, (x1.x, x1.y), (tx1, c))
        object.__setattr__(self, "_cache", cache)
        return cache

    def to_data(self, px: float, py: float) -> tuple[float, float]:
        """Page position (points) -> (x, y) data values."""
        _, _, solve, (ox, oy), (t0x, t0y) = self._solve()
        dx, dy = solve(px - ox, py - oy)
        return (self._untransform(t0x + dx, self.x_scale), self._untransform(t0y + dy, self.y_scale))

    def to_page(self, x: float, y: float) -> tuple[float, float]:
        """(x, y) data values -> page position (points)."""
        ax, ay, _, (ox, oy), (t0x, t0y) = self._solve()
        tx = self._t(x, self.x_scale, "x") - t0x
        ty = self._t(y, self.y_scale, "y") - t0y
        return (ox + tx * ax[0] + ty * ay[0], oy + tx * ax[1] + ty * ay[1])

    def resolution(self, px: float | None = None, py: float | None = None, step: float = 1.0) -> tuple[float, float]:
        """How much a `step`-point move on the page changes x and y near (px, py).

        Linear axes: data units. Log axes: the relative change (0.01 = 1 %). Defaults to the midpoint of
        the calibration points. Used as the per-figure error estimate in exports.
        """
        if px is None or py is None:
            pts = [self.x1, self.x2, self.y1, self.y2]
            px = sum(p.x for p in pts) / 4
            py = sum(p.y for p in pts) / 4
        ax, ay, solve, _, _ = self._solve()
        # change in transformed units for a `step` move along each page direction, worst case
        sx = max(abs(solve(step, 0)[0]), abs(solve(0, step)[0]))
        sy = max(abs(solve(step, 0)[1]), abs(solve(0, step)[1]))
        rx = (10 ** sx - 1) if self.x_scale == LOG else sx
        ry = (10 ** sy - 1) if self.y_scale == LOG else sy
        return rx, ry

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict:
        return {
            "x1": self.x1.to_dict() if self.x1 else None,
            "x2": self.x2.to_dict() if self.x2 else None,
            "y1": self.y1.to_dict() if self.y1 else None,
            "y2": self.y2.to_dict() if self.y2 else None,
            "x_scale": self.x_scale,
            "y_scale": self.y_scale,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Calibration:
        def pt(k):
            return AxisPoint.from_dict(d[k]) if d.get(k) else None

        return cls(pt("x1"), pt("x2"), pt("y1"), pt("y2"),
                   d.get("x_scale", LINEAR), d.get("y_scale", LINEAR))
