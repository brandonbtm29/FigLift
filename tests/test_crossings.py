"""Crossing lines (Phase 2, extract/crossings.py): bridging hidden stretches with flagged points.

Unit tests drive the tracer on small hand-made masks; the end-to-end tests draw crossing curves with
matplotlib (rasterized into a PDF) and check that filled points appear only at the crossings, that the
right branch is followed after a crossing, and the bench generator.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from figlift.extract import crossings as cx

pytest.importorskip("matplotlib")

from test_extract_raster import dist_to_polyline, full_page, make_figure  # noqa: E402

from figlift.extract import raster  # noqa: E402


# ---------------------------------------------------------------------- unit tests on masks
def _stroke(h, w, f, thick=4):
    """Boolean mask of the curve y = f(x) drawn `thick` pixels tall."""
    m = np.zeros((h, w), bool)
    for x in range(w):
        y = f(x)
        m[int(round(y - thick / 2)):int(round(y + thick / 2)), x] = True
    return m


def _runs(mask, ink=None):
    ink = np.zeros_like(mask) if ink is None else ink
    return cx.column_runs(mask, mask.astype(np.float32), mask | ink, ink)


def test_runs_and_components():
    m = np.zeros((10, 12), bool)
    m[2:4, 1:5] = True
    m[6:8, 6:10] = True
    m[4:6, 5] = True                    # touches both blobs (diagonally: 8-connected)
    comps = cx.pixel_components(m)
    assert comps.n == 1 and comps.area[0] == m.sum()
    m[4:6, 5] = False
    comps = cx.pixel_components(m)
    assert comps.n == 2
    runs = _runs(m)
    assert runs.n == 8 and list(runs.runs_in(1)) == [0]
    assert runs.c[0] == pytest.approx(2.5)


def test_dash_gaps_are_joined_without_filled_points():
    m = _stroke(60, 200, lambda x: 30 + 0.1 * x)
    for x0 in range(20, 200, 30):
        m[:, x0:x0 + 8] = False          # dash gaps of 8 px
    runs = _runs(m)
    tr = cx.CurveTracer(runs)
    res = tr.trace(tr.start_near(100, 40, 10))
    assert min(res.xs) <= 2 and max(res.xs) >= 197
    assert res.n_filled == 0 and res.n_bridges == 0 and res.n_dash_gaps >= 5


def test_hidden_stretch_is_bridged_with_secant():
    m = _stroke(60, 200, lambda x: 20 + 0.15 * x)
    ink = np.zeros_like(m)
    ink[:, 95:107] = True                # another colour drawn over it: a vertical band
    m &= ~ink
    runs = _runs(m, ink)
    tr = cx.CurveTracer(runs)
    res = tr.trace(tr.start_near(50, 27.5, 10))
    xs, ys, fl = np.array(res.xs), np.array(res.ys), np.array(res.filled)
    assert res.n_bridges == 1
    assert fl.any() and xs[fl].min() >= 92 and xs[fl].max() <= 109     # only at the hidden stretch
    assert np.max(np.abs(ys - (20 + 0.15 * xs - 0.5))) < 0.8            # secant on the true line


def test_long_hidden_stretch_is_left_open():
    m = _stroke(60, 200, lambda x: 30.0)
    ink = np.zeros_like(m)
    ink[25:36, 60:120] = True            # 60 px hidden, more than max_fill
    m &= ~ink
    tr = cx.CurveTracer(_runs(m, ink), max_fill=40)
    res = tr.trace(tr.start_near(20, 30, 5))
    assert max(res.xs) >= 195            # found again on the far side ...
    assert res.n_filled == 0 and len(res.long_gaps) == 1               # ... but nothing invented


def test_same_colour_x_crossing_keeps_branch():
    a = _stroke(120, 240, lambda x: 20 + 0.35 * x)
    b = _stroke(120, 240, lambda x: 100 - 0.30 * x)
    m = a | b
    tr = cx.CurveTracer(_runs(m))
    for x0, f in ((30, lambda x: 20 + 0.35 * x), (30, lambda x: 100 - 0.30 * x)):
        res = tr.trace(tr.start_near(x0, f(x0) - 0.5, 4))
        xs, ys = np.array(res.xs), np.array(res.ys)
        assert xs.max() >= 235
        assert np.max(np.abs(ys - (f(xs) - 0.5))) < 1.5   # never jumps to the other line
        fl = np.array(res.filled)
        assert fl.any()                                    # the merged part is bridged
        cross_x = 80 / 0.65
        assert np.all(np.abs(xs[fl] - cross_x) < 25)        # ... and only there


def test_smooth_bridge_option():
    with pytest.raises(ValueError):
        cx.CurveTracer(_runs(_stroke(20, 20, lambda x: 10)), bridge="spline")
    m = _stroke(80, 200, lambda x: 40 + 20 * np.sin(x / 30))
    ink = np.zeros_like(m)
    ink[:, 90:104] = True
    m &= ~ink
    tr = cx.CurveTracer(_runs(m, ink), bridge="smooth")
    res = tr.trace(tr.start_near(30, 40 + 20 * np.sin(1) - 0.5, 6))
    xs, ys, fl = np.array(res.xs), np.array(res.ys), np.array(res.filled)
    assert fl.sum() >= 10
    assert np.max(np.abs(ys[fl] - (40 + 20 * np.sin(xs[fl] / 30) - 0.5))) < 1.0


# ---------------------------------------------------------------------- end to end on figures
def test_two_colour_crossing_filled_only_near_crossing(tmp_path):
    x = np.linspace(0.5, 9.5, 120)
    y1 = 1 + 0.8 * x
    y2 = 9 - 0.7 * x

    def draw(ax):
        ax.plot(x, y1, color="#d62728", linewidth=1.5)
        ax.plot(x, y2, color="#1f77b4", linewidth=2.0)     # drawn on top: hides red at the crossing

    pdf, to_page, _ = make_figure(tmp_path, draw)
    doc, rect = full_page(pdf)
    with doc:
        red = raster.trace(doc, 0, rect, "#d62728")
        blue = raster.trace(doc, 0, rect, "#1f77b4")
    xc = 8 / 1.5
    pc = np.array(to_page(xc, 1 + 0.8 * xc))
    true_red = np.array([to_page(a, b) for a, b in zip(x, y1)])
    assert red.n_filled > 0 and "bridged 1 crossing" in red.notes
    for p, f in zip(red.points, red.filled):
        assert dist_to_polyline(true_red, np.array(p)) < 0.8        # filled or not, on the curve
        if f:
            assert np.hypot(*(np.array(p) - pc)) < 6.0             # filled points only at the crossing
    assert blue.n_filled == 0                                       # the top curve needs no bridge
    xs = [p[0] for p in red.points]
    assert min(xs) < to_page(0.6, 0)[0] and max(xs) > to_page(9.4, 0)[0]


def test_same_colour_crossing_with_seeds(tmp_path):
    x = np.linspace(0.5, 9.5, 150)
    ya = 2 + 0.7 * x
    yb = 5 + 3 * np.sin(x / 1.6)

    def draw(ax):
        ax.plot(x, ya, color="#2ca02c", linewidth=1.5)
        ax.plot(x, yb, color="#2ca02c", linewidth=1.5)

    pdf, to_page, _ = make_figure(tmp_path, draw)
    doc, rect = full_page(pdf)
    true_a = np.array([to_page(a, b) for a, b in zip(x, ya)])
    true_b = np.array([to_page(a, b) for a, b in zip(x, yb)])
    with doc:
        ca = raster.trace(doc, 0, rect, "#2ca02c", seed=to_page(1.0, 2 + 0.7 * 1.0))
        cb = raster.trace(doc, 0, rect, "#2ca02c", seed=to_page(1.0, 5 + 3 * np.sin(1 / 1.6)))
        both = raster.find_series(doc, 0, rect)
    for c, truth in ((ca, true_a), (cb, true_b)):
        assert c.kind == "line"
        assert max(dist_to_polyline(truth, np.array(p)) for p in c.points) < 1.0
        assert c.points[-1][0] > to_page(9.3, 0)[0] and c.points[0][0] < to_page(0.7, 0)[0]
        assert c.n_filled > 0
    assert len([c for c in both if c.kind == "line"]) == 2


def test_crossing_bench_cases(tmp_path):
    from figlift.bench.auto import score_auto
    from figlift.bench.crossings import VARIANTS, generate_crossings
    from figlift.bench.synth import case_dirs

    dirs = generate_crossings(tmp_path, n=2, seed=3)
    assert [d.name for d in dirs] == ["case_cross_000", "case_cross_001"]
    assert case_dirs(tmp_path) == dirs
    truth = json.loads((dirs[0] / "truth.json").read_text())
    assert truth["case_id"] == "cross_000" and truth["hard"] == f"crossing:{VARIANTS[0]}"
    assert all(len(s["points"]) >= 60 and s["marker"] == "none" for s in truth["series"])
    for f in ("figure.pdf", "figure_image.pdf", "figure.png"):
        assert (dirs[0] / f).is_file()
    score = score_auto(dirs[1], "raster")
    assert score.passes(1.0), score


def test_bridge_never_starts_off_the_image():
    """At a sharp turn the walk's history can fit a near-vertical line, predicting a start row far off
    the image; bridging from there put a "filled" point outside the figure (seen on a real paper)."""
    h, w = 40, 120
    m = _stroke(h, w, lambda x: 20.0)
    m[:, 25:35] = False
    runs = _runs(m)
    tr = cx.CurveTracer(runs, 4.0)
    i_end = max(runs.runs_in(24))
    i_re = min(runs.runs_in(35))
    ent = cx._Reentry(i_re, 35, runs.c[i_re], 0.0, 0.0, [(35, runs.c[i_re])])
    ink = np.zeros((w, h + 1), np.int32)
    ink[:, 1:] = np.arange(1, h + 1)          # everything "inked", so the stretch would be bridged
    runs.nonbg_cs = ink
    res = cx.TraceResult()
    pts: list = []
    tr._bridge(pts, res, 24, runs.c[i_end], 0.0, ent, 1)
    assert pts and all(f for *_, f in pts) and res.n_bridges == 1          # a normal bridge ...
    pts, res = [], cx.TraceResult()
    tr._bridge(pts, res, 24, 300.0, -25.0, ent, 1)       # predicted start 260 rows below a 40-row image
    assert pts == [] and res.n_bridges == 0                                  # ... but not from off the image
