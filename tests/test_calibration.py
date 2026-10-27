"""Calibration: page coordinates <-> data values for linear, log, rotated and skewed axes."""

from __future__ import annotations

import math

import pytest

from figlift.core.calibration import LINEAR, LOG, AxisPoint, Calibration


def make_cal(x_scale=LINEAR, y_scale=LINEAR, angle_deg=0.0, skew_deg=0.0,
             xv=(0.0, 100.0), yv=(0.0, 50.0)) -> Calibration:
    """A calibration built from a known forward map (rotation + skew), so expected values are exact."""
    def t(v, s):
        return math.log10(v) if s == LOG else v

    a, k = math.radians(angle_deg), math.radians(skew_deg)
    # page displacement per transformed unit along x and y (y is up in data, down on the page)
    ax = (3.0 * math.cos(a), 3.0 * math.sin(a))
    ay = (-2.0 * math.sin(a + k), -2.0 * math.cos(a + k))
    if x_scale == LOG:
        ax = (ax[0] * 40, ax[1] * 40)
    if y_scale == LOG:
        ay = (ay[0] * 40, ay[1] * 40)
    origin = (100.0, 500.0)

    def page(x, y):
        tx, ty = t(x, x_scale), t(y, y_scale)
        return (origin[0] + tx * ax[0] + ty * ay[0], origin[1] + tx * ax[1] + ty * ay[1])

    y0 = yv[0] if y_scale == LINEAR else 1.0
    x0 = xv[0] if x_scale == LINEAR else 1.0
    cal = Calibration(x_scale=x_scale, y_scale=y_scale)
    cal.x1 = AxisPoint(*page(xv[0], y0), xv[0])
    cal.x2 = AxisPoint(*page(xv[1], y0), xv[1])
    cal.y1 = AxisPoint(*page(x0, yv[0]), yv[0])
    cal.y2 = AxisPoint(*page(x0, yv[1]), yv[1])
    cal._truth = page  # for the tests below
    return cal


CASES = [
    dict(),
    dict(x_scale=LOG, xv=(1.0, 1000.0)),
    dict(y_scale=LOG, yv=(0.01, 100.0)),
    dict(x_scale=LOG, y_scale=LOG, xv=(10.0, 1e4), yv=(1e-3, 1.0)),
    dict(angle_deg=3.0),
    dict(angle_deg=-2.0, skew_deg=4.0),
    dict(x_scale=LOG, y_scale=LOG, xv=(1.0, 100.0), yv=(1.0, 1e3), angle_deg=1.5, skew_deg=-3.0),
]


@pytest.mark.parametrize("kw", CASES)
def test_round_trip(kw):
    cal = make_cal(**kw)
    assert cal.problem() == ""
    x_log, y_log = cal.x_scale == LOG, cal.y_scale == LOG
    for x in ([2.0, 37.5, 400.0] if x_log else [-5.0, 0.0, 12.25, 99.0]):
        for y in ([0.05, 1.0, 30.0] if y_log else [-1.0, 0.0, 7.5, 48.0]):
            px, py = cal.to_page(x, y)
            assert (px, py) == pytest.approx(cal._truth(x, y), abs=1e-9)
            dx, dy = cal.to_data(px, py)
            assert dx == pytest.approx(x, rel=1e-9, abs=1e-9)
            assert dy == pytest.approx(y, rel=1e-9, abs=1e-9)


def test_calibration_points_map_to_their_values():
    cal = make_cal(angle_deg=2.0, skew_deg=1.0)
    assert cal.to_data(cal.x1.x, cal.x1.y)[0] == pytest.approx(cal.x1.value, abs=1e-9)
    assert cal.to_data(cal.x2.x, cal.x2.y)[0] == pytest.approx(cal.x2.value, abs=1e-9)
    assert cal.to_data(cal.y1.x, cal.y1.y)[1] == pytest.approx(cal.y1.value, abs=1e-9)
    assert cal.to_data(cal.y2.x, cal.y2.y)[1] == pytest.approx(cal.y2.value, abs=1e-9)


def test_problem_missing_points():
    cal = Calibration(x1=AxisPoint(0, 0, 0))
    msg = cal.problem()
    assert "X2" in msg and "Y1" in msg and "Y2" in msg and "X1" not in msg


def test_problem_equal_values():
    cal = make_cal()
    cal.x2 = AxisPoint(cal.x2.x, cal.x2.y, cal.x1.value)
    assert "X1 and X2 need different values" in cal.problem()
    cal = make_cal()
    cal.y2 = AxisPoint(cal.y2.x, cal.y2.y, cal.y1.value)
    assert "Y1 and Y2 need different values" in cal.problem()


def test_problem_coincident_points():
    cal = make_cal()
    cal.x2 = AxisPoint(cal.x1.x, cal.x1.y, 100.0)
    assert "same spot" in cal.problem()
    cal = make_cal()
    cal.y2 = AxisPoint(cal.y1.x, cal.y1.y, 50.0)
    assert "same spot" in cal.problem()


def test_problem_parallel_axes():
    cal = make_cal()
    # put the y reference points on the horizontal line through X1/X2
    cal.y1 = AxisPoint(100.0, 500.0, 0.0)
    cal.y2 = AxisPoint(200.0, 500.0, 50.0)
    assert "same direction" in cal.problem()


@pytest.mark.parametrize("bad", [0.0, -3.0])
def test_problem_log_of_non_positive(bad):
    cal = make_cal(x_scale=LOG, xv=(1.0, 1000.0))
    cal.x1 = AxisPoint(cal.x1.x, cal.x1.y, bad)
    assert "greater than zero" in cal.problem()
    cal = make_cal(y_scale=LOG, yv=(0.01, 100.0))
    cal.y1 = AxisPoint(cal.y1.x, cal.y1.y, bad)
    assert "greater than zero" in cal.problem()


def test_to_data_raises_when_unusable():
    with pytest.raises(ValueError):
        Calibration().to_data(1, 2)


def test_resolution_linear_and_log():
    cal = make_cal()  # 3 pt per x unit, 2 pt per y unit
    rx, ry = cal.resolution()
    assert rx == pytest.approx(1 / 3)
    assert ry == pytest.approx(1 / 2)
    rx2, _ = cal.resolution(step=2.0)
    assert rx2 == pytest.approx(2 / 3)
    cal = make_cal(y_scale=LOG, yv=(0.01, 100.0))  # 80 pt per decade on y
    _, ry = cal.resolution()
    assert ry == pytest.approx(10 ** (1 / 80) - 1)
    assert 0 < ry < 0.05


def test_dict_round_trip():
    cal = make_cal(x_scale=LOG, y_scale=LOG, xv=(10.0, 1e4), yv=(1e-3, 1.0), angle_deg=1.0)
    again = Calibration.from_dict(cal.to_dict())
    assert again == cal
    assert again.to_dict() == cal.to_dict()
    assert again.to_data(321.0, 123.0) == pytest.approx(cal.to_data(321.0, 123.0), rel=1e-12)
    assert Calibration.from_dict({}).problem().startswith("Place the axis points")


def test_changing_a_point_or_scale_invalidates_cache():
    cal = make_cal()
    before = cal.to_data(250.0, 400.0)
    cal.x2 = AxisPoint(cal.x2.x, cal.x2.y, 200.0)  # same spot now means twice the value
    after = cal.to_data(250.0, 400.0)
    assert after[0] == pytest.approx(2 * before[0])
    cal.y1 = AxisPoint(cal.y1.x, cal.y1.y, 1.0)
    cal.y2 = AxisPoint(cal.y2.x, cal.y2.y, 100.0)
    cal.y_scale = LOG
    assert cal.problem() == ""
    assert cal.to_data(cal.y2.x, cal.y2.y)[1] == pytest.approx(100.0)
    # in-place edits need invalidate()
    cal.x2.value = 400.0
    cal.invalidate()
    assert cal.to_data(cal.x2.x, cal.x2.y)[0] == pytest.approx(400.0)
