"""Image figures (Phase 2, extract/raster.py): colours, markers, lines, log axes, legends.

Every figure is drawn here with matplotlib, rasterized to a PNG and placed on a PDF page of the same
size (like bench/synth.py), so the page position of every true point is known exactly.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from figlift.core.calibration import AxisPoint, Calibration  # noqa: E402
from figlift.extract import raster  # noqa: E402
from figlift.extract.base import LINE, MARKERS  # noqa: E402
from figlift.pdf.document import PdfDocument  # noqa: E402

DPI = 150
SNAP_PT = 0.75  # Agg snaps marker positions to its 150 dpi pixel grid (up to ~0.5 pt off)


def make_figure(tmp_path, draw, size=(3.4, 2.6), name="fig", xscale="linear", yscale="linear",
                xlim=(0, 10), ylim=(0, 10), legend=False):
    """Draw with ``draw(ax)``, save as an image-only PDF; return (pdf path, to_page, calibration)."""
    import pymupdf
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    w_in, h_in = size
    fig = Figure(figsize=size, dpi=72)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.8 / w_in, 0.5 / h_in, 1 - 1.0 / w_in, 1 - 0.8 / h_in))
    draw(ax)
    ax.set_xscale(xscale)
    ax.set_yscale(yscale)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if legend:
        ax.legend(loc="upper left", fontsize=7)
    fig.canvas.draw()
    page_w, page_h = fig.bbox.width, fig.bbox.height

    def to_page(x, y):
        dx, dy = ax.transData.transform((x, y))
        return float(dx), float(page_h - dy)

    png = tmp_path / f"{name}.png"
    fig.savefig(png, dpi=DPI)
    pdf = tmp_path / f"{name}.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=page_w, height=page_h)
    page.insert_image(page.rect, filename=str(png))
    doc.save(str(pdf))
    doc.close()

    def ap(x, y, v):
        px, py = to_page(x, y)
        return AxisPoint(px, py, v)

    cal = Calibration(ap(xlim[0], ylim[0], xlim[0]), ap(xlim[1], ylim[0], xlim[1]),
                      ap(xlim[0], ylim[0], ylim[0]), ap(xlim[0], ylim[1], ylim[1]), xscale, yscale)
    return pdf, to_page, cal


def nearest(points, p):
    pts = np.asarray(points)
    return float(np.min(np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1])))


def dist_to_polyline(points, p):
    pts = np.asarray(points)
    a, b = pts[:-1], pts[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    d = a + t[:, None] * ab - p
    return float(np.min(np.hypot(d[:, 0], d[:, 1])))


def full_page(pdf):
    doc = PdfDocument(pdf)
    w, h = doc.page_size(0)
    return doc, (0.0, 0.0, w, h)


# ---------------------------------------------------------------------- basics
def test_region_image_coordinates_round_trip(tmp_path):
    pdf, to_page, _ = make_figure(tmp_path, lambda ax: ax.plot([5], [5], "o", color="red", markersize=8))
    doc, rect = full_page(pdf)
    with doc:
        img = raster.render_region(doc, 0, (10, 20, 110, 90), scale=4.0)
        big = raster.render_region(doc, 0, rect, scale=4.0)
    assert img.rgb.dtype == np.uint8 and img.rgb.shape[2] == 3
    assert img.width == pytest.approx(400, abs=4) and img.height == pytest.approx(280, abs=4)
    for x, y in [(10.0, 20.0), (57.3, 61.9)]:
        px, py = img.to_px(x, y)
        assert img.to_page(px, py) == pytest.approx((x, y))
    # the red marker's pixel centre lands where matplotlib put it (Agg snaps markers to its pixel
    # grid, up to half a 150-dpi pixel = 0.24 pt in each direction)
    red = (big.rgb[..., 0] > 200) & (big.rgb[..., 1] < 80)
    ys, xs = np.nonzero(red)
    cx, cy = big.to_page(0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max()))
    tx, ty = to_page(5, 5)
    assert math.hypot(cx - tx, cy - ty) < 0.5


def test_dominant_colors_and_color_at(tmp_path):
    def draw(ax):
        ax.plot([1, 3, 5, 7, 9], [2, 4, 3, 6, 8], "o", color="#d62728", markersize=7)
        ax.plot([1, 3, 5, 7, 9], [8, 6, 7, 3, 2], "s", color="#1f77b4", markersize=7)

    pdf, to_page, _ = make_figure(tmp_path, draw)
    doc, rect = full_page(pdf)
    with doc:
        cols = raster.dominant_colors(doc, 0, rect)
        names = [raster.color_name(c) for c, _ in cols]
        assert "red" in names and "blue" in names
        for c in cols:
            if c.is_neutral:
                assert c.is_dark or c.fraction < 0.05
        picked = raster.color_at(doc, 0, *to_page(3, 4), radius_pt=1.0)
        assert picked is not None and raster.color_name(picked) == "red"
        assert raster.color_at(doc, 0, *to_page(5, 9.5), radius_pt=0.5) is None   # blank paper


# ---------------------------------------------------------------------- markers
def test_scatter_markers_one_point_each(tmp_path):
    rng = np.random.default_rng(1)
    xa = np.arange(1.0, 9.5, 0.75)
    ya = 1.5 + 0.35 * xa + rng.normal(0, 0.3, xa.size)
    xb = np.arange(1.3, 9.5, 0.9)
    yb = 6.0 + 0.3 * xb + rng.normal(0, 0.3, xb.size)

    def draw(ax):
        ax.plot(xa, ya, "o", color="#ff7f0e", markersize=6, linestyle="none")
        ax.plot(xb, yb, "^", color="#2ca02c", markersize=6, linestyle="none")

    pdf, to_page, _ = make_figure(tmp_path, draw)
    doc, rect = full_page(pdf)
    with doc:
        cands = raster.find_series(doc, 0, rect)
    by_color = {raster.color_name(c.color): c for c in cands}
    assert set(by_color) == {"orange", "green"}
    # triangles: the mitred apex sticks out further than the flat base, which moves the outline's
    # centre ~0.3 pt off the data point
    for key, xs, ys, tol in (("orange", xa, ya, SNAP_PT), ("green", xb, yb, 1.0)):
        c = by_color[key]
        assert c.kind == MARKERS and c.name.endswith("markers")
        found = [nearest(c.points, to_page(x, y)) for x, y in zip(xs, ys)]
        assert max(found) < tol                         # every symbol found ...
        assert len(c.points) == len(xs)                 # ... once
    assert by_color["orange"].marker == "circle"


def test_hollow_markers_give_one_centre(tmp_path):
    xs = np.array([1.5, 3.0, 4.5, 6.0, 7.5, 9.0])
    ys = np.array([2.0, 7.0, 3.0, 8.0, 4.0, 6.0])

    def draw(ax):
        ax.plot(xs, ys, "o", markerfacecolor="none", markeredgecolor="#9467bd", markersize=9, linestyle="none")

    pdf, to_page, _ = make_figure(tmp_path, draw)
    doc, rect = full_page(pdf)
    with doc:
        c = raster.trace(doc, 0, rect, "#9467bd", kind="auto")
    assert c is not None and c.kind == MARKERS
    assert len(c.points) == len(xs)
    assert c.style["hollow"] is True
    for x, y in zip(xs, ys):
        assert nearest(c.points, to_page(x, y)) < SNAP_PT


# ---------------------------------------------------------------------- lines
def test_line_on_log_axis_values(tmp_path):
    x = np.linspace(0.5, 9.5, 60)
    y = 10 ** (0.3 * x - 0.5)

    def draw(ax):
        ax.plot(x, y, color="#1f77b4", linewidth=1.5)

    pdf, to_page, cal = make_figure(tmp_path, draw, yscale="log", ylim=(0.1, 1000))
    doc, rect = full_page(pdf)
    with doc:
        c = raster.trace(doc, 0, rect, "#1f77b4")
    assert c is not None and c.kind == LINE
    assert c.n_filled == 0
    # data values from the calibration: within 0.8 % of the axis (decades on the log axis)
    data = np.array([cal.to_data(px, py) for px, py in c.points])
    err_dec = np.abs(np.log10(data[:, 1]) - (0.3 * data[:, 0] - 0.5)) / 4.0
    assert np.max(err_dec) < 0.008
    assert data[0, 0] == pytest.approx(0.5, abs=0.15) and data[-1, 0] == pytest.approx(9.5, abs=0.15)
    # and the curve passes every true vertex
    for xi, yi in zip(x[::5], y[::5]):
        assert dist_to_polyline(c.points, np.array(to_page(xi, yi))) < 0.6


def test_auto_kind_and_line_with_markers(tmp_path):
    x = np.linspace(1, 9, 7)

    def draw(ax):
        ax.plot(x, 0.8 * x + 1, "-s", color="#d62728", markersize=6, linewidth=1.0)
        ax.plot(x, 9 - 0.7 * x, "-", color="#17becf", linewidth=1.5)

    pdf, to_page, _ = make_figure(tmp_path, draw)
    doc, rect = full_page(pdf)
    with doc:
        red = raster.trace(doc, 0, rect, "#d62728")
        cyan = raster.trace(doc, 0, rect, "#17becf")
    assert red.kind == MARKERS and len(red.points) == len(x)      # symbols on a line: the symbols
    for xi in x:
        assert nearest(red.points, to_page(xi, 0.8 * xi + 1)) < SNAP_PT
    assert cyan.kind == LINE


def test_legend_samples_are_not_series(tmp_path):
    x = np.linspace(1, 9, 30)

    def draw(ax):
        ax.plot(x, 6 + 2 * np.sin(x), color="#2ca02c", label="PES", linewidth=1.5)
        ax.plot(x[::3], 0.5 * x[::3] + 1, "o", color="#ff7f0e", label="Gel A", markersize=5)

    pdf, to_page, _ = make_figure(tmp_path, draw, legend=True, size=(3.6, 2.8), ylim=(0, 12))
    doc, rect = full_page(pdf)
    with doc:
        cands = raster.find_series(doc, 0, rect)
    assert sorted(c.kind for c in cands) == [LINE, MARKERS]
    markers = next(c for c in cands if c.kind == MARKERS)
    assert len(markers.points) == len(x[::3])                      # not the legend's sample marker
    line = next(c for c in cands if c.kind == LINE)
    xs = [p[0] for p in line.points]
    assert min(xs) > to_page(0.8, 0)[0]                            # not the legend's line sample
    assert any("legend" in c.notes for c in cands)


def test_black_series_with_text_inside_plot(tmp_path):
    x = np.linspace(1, 9, 25)

    def draw(ax):
        ax.plot(x, 2 + 0.6 * x, color="black", linewidth=1.2)
        ax.text(5.5, 1.5, "Sample 7b", fontsize=8)

    pdf, to_page, _ = make_figure(tmp_path, draw)
    doc, rect = full_page(pdf)
    with doc:
        cands = raster.find_series(doc, 0, rect)
    lines = [c for c in cands if c.kind == LINE]
    assert len(lines) == 1 and raster.color_name(lines[0].color) == "black"
    assert lines[0].confidence < 0.9                               # black: could be frame or text
    assert not [c for c in cands if c.kind == MARKERS]             # the text is not read as markers
    for xi in x[::4]:
        assert dist_to_polyline(lines[0].points, np.array(to_page(xi, 2 + 0.6 * xi))) < 0.6


def test_plot_area_detected_and_given(tmp_path):
    pdf, to_page, _ = make_figure(tmp_path, lambda ax: ax.plot([1, 9], [1, 9], color="#e377c2"))
    doc, rect = full_page(pdf)
    with doc:
        sc = raster._scene(doc, 0, rect, 4.0)
        x0, y0 = sc.img.to_page(sc.box[0], sc.box[1])
        x1, y1 = sc.img.to_page(sc.box[2], sc.box[3])
        fx0, fy1 = to_page(0, 0)
        fx1, fy0 = to_page(10, 10)
        assert (x0, y0, x1, y1) == pytest.approx((fx0, fy0, fx1, fy1), abs=1.5)
        c = raster.trace(doc, 0, rect, "#e377c2", plot_area=(fx0, fy0, fx1, fy1))
    assert c is not None and c.kind == LINE


def test_same_colour_markers_split_by_seed(tmp_path):
    xa = np.arange(1, 9.5, 1.0)
    xb = xa + 0.5

    def draw(ax):
        ax.plot(xa, 2 + 0.5 * xa, "o", color="#1f77b4", markersize=7, linestyle="none")
        ax.plot(xb, 8 - 0.5 * xb, "s", markerfacecolor="none", markeredgecolor="#1f77b4", markersize=7,
                linestyle="none")

    pdf, to_page, _ = make_figure(tmp_path, draw)
    doc, rect = full_page(pdf)
    with doc:
        filled = raster.trace(doc, 0, rect, "#1f77b4", seed=to_page(xa[2], 2 + 0.5 * xa[2]))
        hollow = raster.trace(doc, 0, rect, "#1f77b4", seed=to_page(xb[2], 8 - 0.5 * xb[2]))
        both = raster.trace(doc, 0, rect, "#1f77b4")
    assert len(both.points) == len(xa) + len(xb)
    assert len(filled.points) == len(xa) and filled.marker == "circle"
    assert len(hollow.points) == len(xb) and hollow.marker == "square" and hollow.style["hollow"]
    for xi in xa:
        assert nearest(filled.points, to_page(xi, 2 + 0.5 * xi)) < SNAP_PT


def test_text_heavy_box_is_fast_and_text_is_found(tmp_path):
    """A box with a lot of text (a whole page, a figure with a long caption) used to take 10-20 s: text
    and legend detection compared every glyph with every other one in Python. Regression: well under 3 s."""
    import time

    import pymupdf

    words = ("Adsorption of perfluorinated acids onto crosslinked hydrogel beads was measured at 25 C "
             "in phosphate buffer").split()
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    y, k = 60, 0
    while y < 740:
        page.insert_text((50, y), " ".join(words[(k + i) % len(words)] for i in range(12)), fontsize=9)
        y, k = y + 12, k + 5
    page.draw_polyline([(100, 400), (300, 300), (500, 350)], color=(0.1, 0.4, 0.8), width=1.5)
    pdf = tmp_path / "text.pdf"
    doc.save(str(pdf))
    doc.close()
    with PdfDocument(pdf) as d:
        sc = raster._scene(d, 0, (0, 0, 612, 792), raster.DEFAULT_SCALE)
        comps = raster.cx.pixel_components(raster._dist(sc.rgb - sc.bg) > raster.INK_DIST)
        t0 = time.perf_counter()
        text_mask, lines = sc.text
        flags = raster._legend_flags(sc, comps)
        seconds = time.perf_counter() - t0
        assert seconds < 3.0
        assert len(lines) >= 40                     # the text lines were found ...
        assert text_mask.sum() > 0.25 * comps.area.sum()
        assert 0 < flags.sum() < comps.n            # ... and the glyphs before a word count as legend samples
        found = raster.find_series(d, 0, (0, 0, 612, 792))
    assert any(c.kind == LINE and len(c.points) > 50 for c in found)   # the blue curve is still traced


def test_empty_or_off_page_box_gives_no_result_not_a_crash(tmp_path):
    """A zero-size box or one entirely off the page renders no pixels; the image extractors used to fail
    with "attempt to get argmax of an empty sequence"."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=200, height=150)
    page.draw_line((20, 100), (180, 30), color=(1, 0, 0), width=1.5)
    pdf = tmp_path / "p.pdf"
    doc.save(str(pdf))
    doc.close()
    with PdfDocument(pdf) as d:
        for box in [(50, 50, 50, 50), (60, 40, 60, 90), (210, 160, 260, 200), (-40, -30, -1, -1)]:
            assert raster.find_series(d, 0, box) == []
            assert raster.dominant_colors(d, 0, box) == []
            assert raster.trace(d, 0, box, "#ff0000", seed=(box[0], box[1])) is None
        # a box only partly on the page still works on the part that is
        assert raster.trace(d, 0, (-20, -20, 190, 140), "#ff0000") is not None
