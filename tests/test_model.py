"""The data model: figures, series and boxes."""

from __future__ import annotations

import pytest

from figlift.core.calibration import AxisPoint, Calibration
from figlift.core.model import MARKERS, SERIES_COLORS, Figure, Point, Project, Rect, Series


def calibrated() -> Calibration:
    # x: 0 at page x=100, 10 at page x=200; y: 0 at page y=300, 5 at page y=200
    return Calibration(AxisPoint(100, 300, 0), AxisPoint(200, 300, 10),
                       AxisPoint(100, 300, 0), AxisPoint(100, 200, 5))


def test_add_series_cycles_colors_and_markers():
    fig = Figure(page=0, rect=Rect(0, 0, 10, 10))
    added = [fig.add_series() for _ in range(len(SERIES_COLORS) + 1)]
    assert [s.name for s in added[:3]] == ["Series 1", "Series 2", "Series 3"]
    assert [s.color for s in added] == SERIES_COLORS + SERIES_COLORS[:1]
    assert [s.marker for s in added] == [MARKERS[i % len(MARKERS)] for i in range(len(added))]
    assert fig.add_series("PEG 4k").name == "PEG 4k"
    assert len({s.id for s in fig.series}) == len(fig.series)


def test_axis_header():
    fig = Figure(page=0, rect=Rect(0, 0, 1, 1), x_title="Strain", x_unit="%", y_title=" Stress ", y_unit=" ")
    assert fig.axis_header("x") == "Strain (%)"
    assert fig.axis_header("y") == "Stress"
    fig = Figure(page=0, rect=Rect(0, 0, 1, 1), y_unit="MPa")
    assert fig.axis_header("x") == "X"
    assert fig.axis_header("y") == "Y (MPa)"


def test_data_sorted_and_computed():
    fig = Figure(page=0, rect=Rect(0, 0, 300, 300), calibration=calibrated())
    s = fig.add_series()
    s.points = [Point(150, 250), Point(110, 280), Point(190, 220)]
    assert fig.data(s) == [pytest.approx((1.0, 1.0)), pytest.approx((5.0, 2.5)), pytest.approx((9.0, 4.0))]
    assert [p.x for p in s.sorted_points()] == [110, 150, 190]


def test_data_empty_when_uncalibrated():
    fig = Figure(page=0, rect=Rect(0, 0, 1, 1))
    s = fig.add_series()
    s.points = [Point(1, 2)]
    assert fig.data(s) == []


def test_rect_normalized_and_contains():
    r = Rect(50, 80, 10, 20)
    n = r.normalized()
    assert (n.x0, n.y0, n.x1, n.y1) == (10, 20, 50, 80)
    assert r.width == 40 and r.height == 60
    assert r.contains(30, 50) and r.contains(10, 20) and r.contains(50, 80)
    assert not r.contains(5, 50) and not r.contains(30, 81)


def test_dict_round_trip_and_lookup():
    fig = Figure(page=2, rect=Rect(1, 2, 3, 4), label="Fig. 2", calibration=calibrated())
    s = fig.add_series("A")
    s.points = [Point(1.5, 2.5)]
    s.notes = "open symbols"
    again = Figure.from_dict(fig.to_dict())
    assert again == fig
    assert Series.from_dict({}).name == "Series"
    proj = Project(figures=[fig])
    assert proj.figure(fig.id) is fig and proj.figure("nope") is None
    assert proj.figures_on(2) == [fig] and proj.figures_on(0) == []
    assert fig.display_name() == "Fig. 2"
    assert Figure(page=4, rect=Rect(0, 0, 1, 1)).display_name() == "Figure on page 5"
    assert Figure(page=4, rect=Rect(0, 0, 1, 1)).display_name(2) == "Figure 3"
