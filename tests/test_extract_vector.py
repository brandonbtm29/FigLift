"""Vector extraction (extract/vector.py) on matplotlib figures generated in the test.

Every figure is saved as a vector PDF at 72 dpi, so matplotlib's display coordinates are PDF points and
the true page position of every data point is known exactly.
"""

from __future__ import annotations

import math

import numpy as np
import pymupdf
import pytest

from figlift.core.calibration import AxisPoint, Calibration
from figlift.core.model import Figure, Rect
from figlift.extract.base import LINE, MARKERS, accept
from figlift.extract.vector import find_series, plot_area
from figlift.pdf.document import PdfDocument

mpl = pytest.importorskip("matplotlib")


def make_figure(tmp_path, draw, *, xscale="linear", yscale="linear", xlim=(0, 10), ylim=(0, 10),
                size=(4.5, 3.4), grid=False, legend=False, name="fig.pdf"):
    """Draw with `draw(ax)`, save a vector PDF; return (path, true calibration, axes box, page_of)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    with mpl.rc_context({"pdf.fonttype": 42, "path.simplify": False, "legend.numpoints": 1}):
        fig = Figure(figsize=size, dpi=72)
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0.16, 0.15, 0.8, 0.78))
        draw(ax)
        ax.set_xscale(xscale)
        ax.set_yscale(yscale)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        if grid:
            ax.grid(True, color="0.85", linewidth=0.6)
            ax.set_axisbelow(True)
        if legend:
            ax.legend(loc="upper left", fontsize=7)
        fig.canvas.draw()
        page_h = fig.bbox.height

        def page_of(x, y):
            dx, dy = ax.transData.transform((x, y))
            return float(dx), float(page_h - dy)

        path = tmp_path / name
        fig.savefig(path, format="pdf")
    cal = Calibration(AxisPoint(*page_of(xlim[0], ylim[0]), xlim[0]), AxisPoint(*page_of(xlim[1], ylim[0]), xlim[1]),
                      AxisPoint(*page_of(xlim[0], ylim[0]), ylim[0]), AxisPoint(*page_of(xlim[0], ylim[1]), ylim[1]),
                      xscale, yscale)
    bb = ax.bbox
    box = (bb.x0, page_h - bb.y1, bb.x1, page_h - bb.y0)
    return path, cal, box, page_of


def normalized(values, lim, scale):
    v = np.asarray(values, dtype=float)
    lo, hi = lim
    if scale == "log":
        return (np.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    return (v - lo) / (hi - lo)


def max_error(cand, cal, xs, ys, xlim, ylim, xscale="linear", yscale="linear") -> float:
    """Largest distance (fraction of the axis range, x or y) from a true point to the nearest found one."""
    data = np.array([cal.to_data(*p) for p in cand.points])
    ex = np.column_stack([normalized(data[:, 0], xlim, xscale), normalized(data[:, 1], ylim, yscale)])
    tr = np.column_stack([normalized(xs, xlim, xscale), normalized(ys, ylim, yscale)])
    d = np.abs(ex[None, :, :] - tr[:, None, :]).max(axis=2)
    return float(d.min(axis=1).max())


def run(path, rect=None, cal=None):
    with PdfDocument(path) as doc:
        if rect is None:
            w, h = doc.page_size(0)
            rect = (0, 0, w, h)
        return find_series(doc, 0, rect, calibration=cal)


RNG = np.random.default_rng(3)


def test_marker_shapes_with_legend(tmp_path):
    shapes = {"o": "circle", "s": "square", "^": "triangle", "D": "diamond", "x": "x", "+": "plus"}
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    data = {}
    for k, m in enumerate(shapes):
        xs = np.sort(RNG.uniform(1, 9, 12))
        ys = RNG.uniform(1, 8, 12)
        data[m] = (xs, ys, colors[k], f"S{k} {m}")

    def draw(ax):
        for m, (xs, ys, c, n) in data.items():
            filled = m in "sD"
            ax.plot(xs, ys, linestyle="none", marker=m, color=c, markersize=5,
                    markerfacecolor=c if filled else "none", label=n)

    path, cal, box, _ = make_figure(tmp_path, draw, legend=True, xlim=(0, 10), ylim=(0, 10))
    cands = run(path)
    assert len(cands) == len(shapes)
    by_name = {c.name: c for c in cands}
    for m, (xs, ys, c, n) in data.items():
        cand = by_name[n]                       # named from the legend text
        assert cand.kind == MARKERS
        assert cand.marker == shapes[m]
        assert cand.color.lower() == c
        assert len(cand.points) == len(xs)      # legend symbols are not data
        assert max_error(cand, cal, xs, ys, (0, 10), (0, 10)) < 0.001


def test_lines_on_log_log_with_grid_and_legend(tmp_path):
    x = np.logspace(-1, 2, 40)
    y1 = 10 * x ** 1.2
    y2 = 50 * x ** 0.5

    def draw(ax):
        ax.plot(x, y1, "-", color="black", label="G'")
        ax.plot(x, y2, "--", color="black", label="G''")       # same colour, dashed

    xlim, ylim = (0.05, 200), (0.5, 1e4)
    path, cal, _, _ = make_figure(tmp_path, draw, xscale="log", yscale="log", xlim=xlim, ylim=ylim,
                                  grid=True, legend=True)
    cands = run(path)
    assert sorted(c.name for c in cands) == ["G'", "G''"]   # no gridlines, frame or legend samples
    for c in cands:
        assert c.kind == LINE
        ys = y1 if c.name == "G'" else y2
        assert max_error(c, cal, x, ys, xlim, ylim, "log", "log") < 0.001
        assert [p[0] for p in c.points] == sorted(p[0] for p in c.points)  # left to right
    assert "dashed" in next(c for c in cands if c.name == "G''").notes


def test_line_plus_markers_is_one_series(tmp_path):
    x = np.linspace(1, 9, 9)
    ys = [np.sqrt(x) * 3, 9 - x * 0.7]

    def draw(ax):
        ax.plot(x, ys[0], "-o", color="#d62728", label="Run 1")
        ax.plot(x, ys[1], "-s", color="#1f77b4", markerfacecolor="none", label="Run 2")

    path, cal, _, _ = make_figure(tmp_path, draw, legend=True)
    cands = run(path)
    assert sorted(c.name for c in cands) == ["Run 1", "Run 2"]
    for c, y in zip(sorted(cands, key=lambda c: c.name), ys):
        assert c.kind == MARKERS and len(c.points) == len(x)
        assert "joined by a line" in c.notes
        assert max_error(c, cal, x, y, (0, 10), (0, 10)) < 0.001
    run2 = next(c for c in cands if c.name == "Run 2")
    assert "open" in run2.notes and run2.color.lower() == "#1f77b4"


def test_error_bars_are_not_series(tmp_path):
    x = np.arange(1, 9)
    y = 1 + 0.8 * x
    err = 0.3 + 0.05 * x

    def draw(ax):
        ax.errorbar(x, y, yerr=err, fmt="o", color="#2ca02c", capsize=3)

    path, cal, _, _ = make_figure(tmp_path, draw)
    cands = run(path)
    assert len(cands) == 1
    c = cands[0]
    assert len(c.points) == len(x)
    assert "error bars read on 8 points" in c.notes
    assert max_error(c, cal, x, y, (0, 10), (0, 10)) < 0.001
    fig = Figure(page=0, rect=Rect(0, 0, 400, 300), calibration=cal)   # the bars' values, through the model
    for row, e in zip(fig.error_rows(accept(c, fig)), err):
        assert row[:2] == (None, None) and row[2:] == pytest.approx((e, e), abs=1e-4)


def test_scatter_call_and_points_outside_axes(tmp_path):
    x = np.linspace(-2, 12, 15)             # some points lie outside the view (clipped)
    y = 0.5 * x + 2

    def draw(ax):
        ax.scatter(x, y, s=25, marker="^", color="#9467bd")

    path, cal, _, _ = make_figure(tmp_path, draw)
    cands = run(path)
    assert len(cands) == 1
    inside = (x >= 0) & (x <= 10)
    assert len(cands[0].points) == int(inside.sum())
    assert cands[0].marker == "triangle"
    assert max_error(cands[0], cal, x[inside], y[inside], (0, 10), (0, 10)) < 0.001
    # converted to a project series unchanged
    from figlift.core.model import Figure, Rect
    fig = Figure(page=0, rect=Rect(0, 0, 1, 1))
    s = accept(cands[0], fig)
    assert s.method == "vector" and len(s.points) == len(cands[0].points)


def test_plot_area_and_box(tmp_path):
    def draw(ax):
        ax.plot([1, 5, 9], [2, 8, 3], color="red")

    path, cal, box, _ = make_figure(tmp_path, draw)
    with PdfDocument(path) as doc:
        w, h = doc.page_size(0)
        area = plot_area(doc, 0, (0, 0, w, h))
        assert area is not None
        assert np.allclose(area, box, atol=0.05)
        # a box around empty page space has no series
        assert find_series(doc, 0, (0, 0, 5, 5)) == []


def _pdf_with_markers(path, rotate=0):
    """A hand-made PDF: axes frame plus all symbols in ONE path (many subpaths), as some programs do."""
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(40, 20, 280, 170))
    shape.finish(color=(0, 0, 0), width=0.8)
    centers = [(60 + 20 * k, 150 - 9 * k) for k in range(10)]
    for cx, cy in centers:
        shape.draw_rect(pymupdf.Rect(cx - 2, cy - 2, cx + 2, cy + 2))
    shape.finish(color=(0, 0, 1), fill=(0, 0, 1), width=0.5)
    # a "+" marker series drawn as separate strokes
    plus = [(70 + 20 * k, 40 + 5 * k) for k in range(6)]
    for cx, cy in plus:
        shape.draw_line((cx - 3, cy), (cx + 3, cy))
        shape.draw_line((cx, cy - 3), (cx, cy + 3))
    shape.finish(color=(1, 0, 0), width=0.6)
    shape.commit()
    if rotate:
        page.set_rotation(rotate)
    doc.save(str(path))
    doc.close()
    return centers, plus


def test_markers_in_one_path_and_plus_strokes(tmp_path):
    centers, plus = _pdf_with_markers(tmp_path / "one.pdf")
    cands = run(tmp_path / "one.pdf")
    by_color = {c.color: c for c in cands}
    sq, pl = by_color["#0000FF"], by_color["#FF0000"]
    assert sq.marker == "square" and len(sq.points) == len(centers)
    assert np.allclose(sorted(sq.points), sorted(centers), atol=1e-3)
    assert pl.marker == "plus" and len(pl.points) == len(plus)
    assert np.allclose(sorted(pl.points), sorted(plus), atol=1e-3)


def test_rotated_page_uses_displayed_coordinates(tmp_path):
    centers, _ = _pdf_with_markers(tmp_path / "rot.pdf", rotate=90)
    with PdfDocument(tmp_path / "rot.pdf") as doc:
        w, h = doc.page_size(0)
        cands = find_series(doc, 0, (0, 0, w, h))
        m = doc._doc[0].rotation_matrix
    expected = sorted((pymupdf.Point(c) * m).x for c in centers)
    sq = next(c for c in cands if c.color == "#0000FF")
    assert np.allclose(sorted(p[0] for p in sq.points), expected, atol=1e-3)


def test_box_across_a_plot_keeps_results_inside_the_box(tmp_path):
    """A box that cuts through a plot (or reaches into the next panel) used to return whole paths that
    only touched it, with points far outside the box, and a plot area bigger than the box."""
    x = np.linspace(0, 10, 41)

    def draw(ax):
        ax.plot(x, 0.8 * x + 1, color="#1f77b4")
        ax.plot(x[::4], 9 - 0.7 * x[::4], "s", color="#d62728")

    path, cal, box, page_of = make_figure(tmp_path, draw)
    # the left half of the plot only (with the y labels)
    x_mid = page_of(5.2, 0)[0]
    rect = (box[0] - 30, box[1] - 5, x_mid, box[3] + 20)
    with PdfDocument(path) as doc:
        cands = find_series(doc, 0, rect)
        area = plot_area(doc, 0, rect)
    assert cands
    for c in cands:
        pts = np.asarray(c.points)
        assert (pts[:, 0] >= rect[0] - 1.0).all() and (pts[:, 0] <= rect[2] + 1.0).all(), c.name
        assert (pts[:, 1] >= rect[1] - 1.0).all() and (pts[:, 1] <= rect[3] + 1.0).all(), c.name
        assert len(c.filled) == len(c.points)
    line = next(c for c in cands if c.kind == LINE)
    assert max(p[0] for p in line.points) == pytest.approx(x_mid, abs=1.01)   # cut at the box edge ...
    assert "outside the figure box" in line.notes
    data = [cal.to_data(*p) for p in line.points]
    assert max(abs(vy - (0.8 * vx + 1)) for vx, vy in data) < 0.01             # ... still on the curve
    marks = next(c for c in cands if c.kind == MARKERS)
    assert len(marks.points) == 6                                                # x = 0, 1, ..., 5 only
    assert area is not None and area[2] <= rect[2] and area[0] == pytest.approx(box[0], abs=0.05)
