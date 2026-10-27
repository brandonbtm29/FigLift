"""Smoke test of the Auto tab with the real extractors on a matplotlib figure (skipped when one isn't
installed yet). The fakes in ``test_gui_auto.py`` cover the user interface; this checks the two fit."""

from __future__ import annotations

import pytest
from test_gui_auto import open_figure, paper, pdf_dir, win  # noqa: F401 - fixtures

from figlift.core.model import Rect


def _image_only_copy(src, dst, page_index: int) -> None:
    """The same page as a picture (no text, no vector paths): what scanned or pasted figures look like."""
    import pymupdf

    with pymupdf.open(str(src)) as doc:
        page = doc[page_index]
        pix = page.get_pixmap(matrix=pymupdf.Matrix(4, 4), alpha=False)
        out = pymupdf.open()
        for i in range(doc.page_count):
            r = doc[i].rect
            p = out.new_page(width=r.width, height=r.height)
            if i == page_index:
                p.insert_image(r, pixmap=pix)
        out.save(str(dst))
        out.close()


def test_real_read_axes(win, paper):  # noqa: F811
    pytest.importorskip("figlift.extract.axes")
    fig, truth = open_figure(win, paper)
    auto = win.panel.auto
    auto.read_axes_btn.click()
    assert auto.wait(30)
    prop = auto.proposal
    assert prop is not None, auto.msg_label.text()
    auto.apply_axes_btn.click()
    cal = fig.calibration
    assert not cal.problem()
    for x, _y, px, py in truth["series"]["A"]:
        vx, vy = cal.to_data(px, py)
        assert vx == pytest.approx(x, abs=0.5)


def test_real_find_series_vector(win, paper):  # noqa: F811
    pytest.importorskip("figlift.extract.vector")
    fig, truth = open_figure(win, paper)
    auto = win.panel.auto
    auto.find_btn.click()
    assert auto.wait(30)
    assert "Something went wrong" not in auto.msg_label.text()
    assert len(auto.candidates) >= 2, auto.msg_label.text()
    assert {c.method for c in auto.candidates} == {"vector"}
    added = auto.accept_selected()
    assert added and all(s.method == "vector" for s in added)


def test_real_raster_on_image_figure(win, paper, tmp_path):  # noqa: F811
    pytest.importorskip("figlift.extract.raster")
    path, truth = paper
    image_pdf = tmp_path / "scan.pdf"
    _image_only_copy(path, image_pdf, truth["page"])
    assert win.open_pdf(image_pdf)
    win.view.show_page(truth["page"])
    fig = win.view.add_figure_box(Rect(*truth["figure_box"]))
    auto = win.panel.auto
    auto.find_btn.click()
    assert auto.wait(60)
    assert "Something went wrong" not in auto.msg_label.text()
    assert auto.candidates, auto.msg_label.text()
    assert {c.method for c in auto.candidates} == {"raster"}
    assert auto.method_label.text().startswith("Traced from the image")

    auto.discard_selected()
    auto.kind_combo.setCurrentIndex(2)               # Markers
    px, py = truth["series"]["A"][2][2:]
    win.view.traceClicked.emit(fig, px, py)
    assert auto.wait(60)
    assert "Something went wrong" not in auto.msg_label.text()
    assert len(auto.candidates) == 1, auto.msg_label.text()
    c = auto.candidates[0]
    assert len(c.points) >= 4


def _crossing_lines_image_pdf(tmp_path):
    """An image-only page with two crossing lines (blue rising, orange falling); returns (pdf, box, truth)."""
    import matplotlib

    matplotlib.use("Agg")
    import numpy as np
    import pymupdf
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure as MplFigure

    w_in, h_in = 6.0, 4.5
    fig = MplFigure(figsize=(w_in, h_in), dpi=72)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.14, 0.18, 0.8, 0.75))
    x = np.linspace(0, 10, 101)
    ax.plot(x, 10 * x, color="#1f77b4", lw=1.5)
    ax.plot(x, 100 - 8 * x, color="#ff7f0e", lw=1.5)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 100)
    fig.canvas.draw()
    H = h_in * 72

    def page(xv, yv):
        dx, dy = ax.transData.transform((xv, yv))
        return float(dx), float(H - dy)

    png = tmp_path / "cross.png"
    fig.savefig(png, dpi=288)
    pdf = tmp_path / "cross.pdf"
    doc = pymupdf.open()
    p = doc.new_page(width=w_in * 72, height=H)
    p.insert_image(p.rect, filename=str(png))
    doc.save(str(pdf))
    doc.close()
    (x0, y1), (x1, y0) = page(0, 0), page(10, 100)
    return pdf, Rect(x0 - 40, y0 - 10, x1 + 10, y1 + 35), page


def test_real_trace_across_a_crossing_flow(win, tmp_path):  # noqa: F811
    """Trace curve on crossing lines in an image PDF: filled points appear, are drawn hollow, exported in
    grey italics, noted in a CSV, and come back as "filled" after save and reopen (real extractors)."""
    pytest.importorskip("figlift.extract.raster")
    import json

    import openpyxl

    from figlift.core.calibration import AxisPoint, Calibration
    from figlift.gui.page_view import MarkerItem

    pdf, box, page = _crossing_lines_image_pdf(tmp_path)
    assert win.open_pdf(pdf)
    fig = win.view.add_figure_box(box)
    win.editor.set_calibration(fig, Calibration(AxisPoint(*page(0, 0), 0), AxisPoint(*page(10, 0), 10),
                                                AxisPoint(*page(0, 0), 0), AxisPoint(*page(0, 100), 100)))
    auto = win.panel.auto
    auto.kind_combo.setCurrentIndex(1)                           # Line
    win.view.traceClicked.emit(fig, *page(2.0, 20.0))            # on the blue line, left of the crossing
    assert auto.wait(60)
    assert len(auto.candidates) == 1, auto.msg_label.text()
    cand = auto.candidates[0]
    k = cand.n_filled
    assert k > 0
    x_cross = page(100 / 18, 0)[0]
    assert all(abs(x - x_cross) < 8 for (x, _y), f in zip(cand.points, cand.filled) if f)
    (series,) = auto.accept_selected()
    assert sum(p.filled for p in series.points) == k
    hollow = [it for it in win.view.scene().items() if isinstance(it, MarkerItem) and it.hollow]
    assert len(hollow) == k

    xlsx = win.export_excel(tmp_path / "out.xlsx", open_after=False)
    ws = openpyxl.load_workbook(xlsx).worksheets[0]
    grey = [c for row in ws.iter_rows() for c in row if isinstance(c.value, float) and c.font.italic
            and str(c.font.color.rgb).upper().endswith("808080")]
    assert len(grey) == 2 * k                                    # x and y of each filled point
    csv_text = win.export_csv(tmp_path / "out.csv").read_text(encoding="utf-8-sig")
    assert f"# filled in, not read ({series.name}): {k} of" in csv_text

    proj = tmp_path / "p.figlift"
    assert win.save_project_as(proj)
    raw = json.loads(proj.read_text())
    assert sum(len(p) == 3 and p[2] == "filled" for f in raw["figures"] for s in f["series"] for p in s["points"]) == k
    assert win.open_project(proj)
    s2 = win.editor.project.figures[0].series[0]
    assert sum(p.filled for p in s2.points) == k
    win.view.show_page(win.editor.project.figures[0].page)
    assert sum(it.hollow for it in win.view.scene().items() if isinstance(it, MarkerItem)) == k
