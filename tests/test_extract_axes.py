"""Tick-label parsing and automatic calibration (extract/axes.py) on matplotlib figures made in the test."""

from __future__ import annotations

import math

import numpy as np
import pytest

from figlift.extract.axes import parse_number, propose_calibration
from figlift.pdf.document import PdfDocument

mpl = pytest.importorskip("matplotlib")


@pytest.mark.parametrize("text, value", [
    ("12", 12.0), ("-0.5", -0.5), ("−5", -5.0), (" 3.25 ", 3.25), ("+7", 7.0), (".5", 0.5),
    ("1E+8", 1e8), ("1e-3", 1e-3), ("2.5E3", 2500.0), ("10^3", 1000.0), ("10^-2", 0.01), ("10^{-3}", 1e-3),
    ("10³", 1000.0), ("10⁻²", 0.01), ("10^−1", 0.1), ("2×10^3", 2000.0),
    ("2x10^3", 2000.0), ("5·10⁴", 5e4), ("-10^2", -100.0), ("0,1", 0.1), ("0,001", 0.001),
    ("2,5", 2.5), ("1,000", 1000.0), ("12,500", 12500.0), ("1,000,000", 1e6), ("1,234.5", 1234.5),
    ("1.234,5", 1234.5), ("50%", 50.0), ("10 000", 10000.0), ("$\\mathdefault{10^{2}}$", 100.0),
])
def test_parse_number(text, value):
    assert parse_number(text) == pytest.approx(value, rel=1e-12)


@pytest.mark.parametrize("text", ["", "abc", "Run 2", "-", "10^", "1,2,3", "e5", "2023a", "x"])
def test_parse_number_rejects(text):
    assert parse_number(text) is None


def test_parse_number_decimal_comma_context():
    assert parse_number("1,000", decimal_comma=True) == pytest.approx(1.0)
    assert parse_number("1,000", decimal_comma=False) == pytest.approx(1000.0)


def make_figure(tmp_path, *, xscale="linear", yscale="linear", xlim=(0, 50), ylim=(0, 10), fmt=None,
                sci_y=False, ticks=True, name="fig.pdf", size=(4.2, 3.2)):
    """A plot with only axes and labels; returns (path, page_of(x, y))."""
    from matplotlib import ticker
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    with mpl.rc_context({"pdf.fonttype": 42, "axes.unicode_minus": True}):
        fig = Figure(figsize=size, dpi=72)
        FigureCanvasAgg(fig)
        ax = fig.add_axes((0.18, 0.16, 0.76, 0.74))
        ax.plot([1, 2], [1, 2], alpha=0)
        ax.set_xscale(xscale)
        ax.set_yscale(yscale)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        if fmt is not None:
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(fmt))
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(fmt))
        if sci_y:
            f = ticker.ScalarFormatter(useMathText=True)
            f.set_powerlimits((0, 0))
            ax.yaxis.set_major_formatter(f)
        if not ticks:
            ax.set_xticks([])
            ax.set_yticks([])
        ax.set_xlabel("Strain (%)")
        ax.set_ylabel("Stress (MPa)")
        fig.canvas.draw()
        page_h = fig.bbox.height

        def page_of(x, y):
            dx, dy = ax.transData.transform((x, y))
            return float(dx), float(page_h - dy)

        path = tmp_path / name
        fig.savefig(path, format="pdf")
    return path, page_of


def check(prop, page_of, xlim, ylim, xscale, yscale):
    """The proposed calibration maps true positions to true values within 0.1% of each axis range."""
    assert prop is not None
    assert prop.calibration.problem() == ""
    assert (prop.calibration.x_scale, prop.calibration.y_scale) == (xscale, yscale)

    def norm(v, lim, scale):
        if scale == "log":
            return (math.log10(v) - math.log10(lim[0])) / (math.log10(lim[1]) - math.log10(lim[0]))
        return (v - lim[0]) / (lim[1] - lim[0])

    for fx in np.linspace(0.05, 0.95, 5):
        for fy in np.linspace(0.05, 0.95, 5):
            x = lim_value(xlim, xscale, fx)
            y = lim_value(ylim, yscale, fy)
            gx, gy = prop.calibration.to_data(*page_of(x, y))
            assert abs(norm(gx, xlim, xscale) - fx) < 0.001
            assert abs(norm(gy, ylim, yscale) - fy) < 0.001


def lim_value(lim, scale, f):
    if scale == "log":
        return 10 ** (math.log10(lim[0]) + f * (math.log10(lim[1]) - math.log10(lim[0])))
    return lim[0] + f * (lim[1] - lim[0])


def propose(path):
    with PdfDocument(path) as doc:
        w, h = doc.page_size(0)
        return propose_calibration(doc, 0, (0, 0, w, h))


def test_linear_axes(tmp_path):
    path, page_of = make_figure(tmp_path, xlim=(-10, 50), ylim=(0, 10))
    prop = propose(path)
    check(prop, page_of, (-10, 50), (0, 10), "linear", "linear")
    assert prop.confidence > 0.9
    assert "x:" in prop.notes and "linear" in prop.notes
    # tick positions are the true tick marks
    for t in prop.x_ticks:
        assert t.x == pytest.approx(page_of(t.value, 0)[0], abs=0.01)
    for t in prop.y_ticks:
        assert t.y == pytest.approx(page_of(-10, t.value)[1], abs=0.01)


def test_log_y_with_power_labels(tmp_path):
    path, page_of = make_figure(tmp_path, xlim=(0, 100), yscale="log", ylim=(1, 1e4))
    prop = propose(path)
    check(prop, page_of, (0, 100), (1, 1e4), "linear", "log")
    assert any("^" in t.text for t in prop.y_ticks)


def test_log_log_plain_labels(tmp_path):
    path, page_of = make_figure(tmp_path, xscale="log", yscale="log", xlim=(0.01, 100), ylim=(0.1, 1000),
                                fmt=lambda v, _p: f"{v:g}")
    check(propose(path), page_of, (0.01, 100), (0.1, 1000), "log", "log")


def test_scientific_offset_text(tmp_path):
    path, page_of = make_figure(tmp_path, xlim=(0, 5), ylim=(0, 4000), sci_y=True)
    prop = propose(path)
    check(prop, page_of, (0, 5), (0, 4000), "linear", "linear")
    assert "×1000" in prop.notes


def test_decimal_commas(tmp_path):
    path, page_of = make_figure(tmp_path, xscale="log", xlim=(0.001, 10), ylim=(0, 2.5),
                                fmt=lambda v, _p: f"{v:g}".replace(".", ","))
    check(propose(path), page_of, (0.001, 10), (0, 2.5), "log", "linear")


def test_no_labels_returns_none(tmp_path):
    path, _ = make_figure(tmp_path, ticks=False)
    assert propose(path) is None


def test_two_panels_in_one_box(tmp_path):
    """A box around two side-by-side panels: the panel with the most consistent labels is calibrated."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    with mpl.rc_context({"pdf.fonttype": 42}):
        fig = Figure(figsize=(7, 3), dpi=72)
        FigureCanvasAgg(fig)
        big = fig.add_axes((0.08, 0.15, 0.5, 0.75))
        small = fig.add_axes((0.7, 0.15, 0.25, 0.75))
        big.set_xlim(0, 100)
        big.set_ylim(0, 1)
        small.set_xlim(0, 2)
        small.set_ylim(0, 3)
        small.set_xticks([0, 1, 2])
        small.set_yticks([0, 1.5, 3])
        fig.canvas.draw()
        page_h = fig.bbox.height
        path = tmp_path / "two.pdf"
        fig.savefig(path, format="pdf")

    def page_of(x, y):
        dx, dy = big.transData.transform((x, y))
        return float(dx), float(page_h - dy)

    check(propose(path), page_of, (0, 100), (0, 1), "linear", "linear")
