"""Regressions fixed in v0.2.1: calibrate step after undo, typed cell text on save, point order for loops,
formula injection in CSV, filled points on the secant and forward-only traces, axis proposals on text,
and the Examples menu."""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
import zipfile

import numpy as np
import pymupdf
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractItemView, QLineEdit, QMessageBox
from test_gui_support import DialogRecorder, make_figure_pdf

from figlift import updater
from figlift.core import project_io
from figlift.core.calibration import AxisPoint, Calibration
from figlift.core.export_xlsx import csv_safe, export_csv, export_xlsx
from figlift.core.model import Figure, Point, Project, Rect, Series
from figlift.extract import axes, raster
from figlift.extract.base import Candidate
from figlift.gui.figure_panel import data_tsv
from figlift.gui.page_view import Mode, insert_index
from figlift.pdf.document import PdfDocument


# ---------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def pdf_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("pdf")
    truth = make_figure_pdf(d / "paper.pdf")
    return d, truth


@pytest.fixture
def paper(pdf_dir, tmp_path):
    src, truth = pdf_dir
    path = tmp_path / "paper.pdf"
    shutil.copy(src / "paper.pdf", path)
    return path, truth


@pytest.fixture
def dialogs(monkeypatch):
    return DialogRecorder().install(monkeypatch)


@pytest.fixture
def win(qapp, dialogs, monkeypatch):
    monkeypatch.setattr(updater, "check", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    from figlift.gui.main_window import MainWindow

    w = MainWindow(check_updates=False)
    w.resize(1300, 850)
    w.show()
    qapp.processEvents()
    yield w
    w.panel.auto.wait(5)
    w.editor.mark_saved()
    w.close()
    w.deleteLater()
    qapp.processEvents()


def _vp(view, x, y) -> QPoint:
    p = view.mapFromScene(x, y)
    return QPoint(p.x(), p.y())


def _click(view, x, y, mods=Qt.KeyboardModifier.NoModifier):
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, mods, _vp(view, x, y))


def _figure(win, truth, calibrated=True):
    view = win.view
    view.show_page(truth["page"])
    view.fit_page()
    fig = view.add_figure_box(Rect(*truth["figure_box"]))
    if calibrated:
        for name, key, v in (("x1", "x_ticks", 0), ("x2", "x_ticks", 50), ("y1", "y_ticks", 0),
                             ("y2", "y_ticks", 120)):
            view.place_calibration_point(name, truth[key][v], v, fig)
    return fig


def _open_cell_editor(qapp, table, row, col) -> QLineEdit:
    item = table.item(row, col)
    table.setCurrentItem(item)
    table.editItem(item)
    qapp.processEvents()
    editor = table.indexWidget(table.currentIndex())
    assert isinstance(editor, QLineEdit) and table.state() == QAbstractItemView.State.EditingState
    return editor


# ====================================================================== 1. calibrate step after undo
def test_calibrate_tool_step_follows_undo_and_redo(win, paper, qapp):
    path, truth = paper
    win.open_pdf(path)
    fig = _figure(win, truth, calibrated=False)
    view = win.view
    qapp.processEvents()
    view.set_mode(Mode.CALIBRATE)
    values = {"x1": 10, "x2": 50, "y1": 20, "y2": 120}
    view.value_prompt = lambda name, suggestion: values[name]
    at = {"x1": truth["x_ticks"][10], "x2": truth["x_ticks"][50], "y1": truth["y_ticks"][20],
          "y2": truth["y_ticks"][120]}
    tool = view.tool
    assert tool.step == 0
    _click(view, *at["x1"])
    _click(view, *at["x2"])
    assert tool.step == 2 and "(Y1)" in win.hint_label.text()
    win.act_undo.trigger()                       # X2 removed: the tool is back at X2
    assert fig.calibration.x2 is None and tool.step == 1 and "(X2)" in win.hint_label.text()
    win.act_undo.trigger()
    assert fig.calibration.x1 is None and tool.step == 0 and "(X1)" in win.hint_label.text()
    win.act_redo.trigger()
    assert tool.step == 1
    win.act_redo.trigger()
    assert tool.step == 2
    _click(view, *at["y1"])
    assert tool.step == 3
    win.act_undo.trigger()
    assert tool.step == 2
    win.act_redo.trigger()
    _click(view, *at["y2"])
    assert fig.calibration.problem() == "" and fig.calibration.y2.value == 120
    assert view.mode == Mode.POINTS              # done: on to adding points

    # another figure without calibration, then back: each figure continues where it is
    view.set_mode(Mode.CALIBRATE)
    other = view.add_figure_box(Rect(10, 10, 120, 80))
    assert tool.step == 0
    win.editor.select_figure(fig)
    assert tool.step is None and "Axes calibrated" in win.hint_label.text()
    win.editor.select_figure(other)
    win.act_undo.trigger()                       # undoes adding `other`
    assert win.editor.current_figure is fig and tool.step is None


def test_calibrate_again_from_x1_is_one_undo_step(win, paper, qapp):
    path, truth = paper
    win.open_pdf(path)
    fig = _figure(win, truth)
    view = win.view
    qapp.processEvents()
    old = fig.calibration.to_dict()
    win.panel.recal_btn.click()                  # "Calibrate again from X1"
    tool = view.tool
    assert view.mode == Mode.CALIBRATE and tool.step == 0 and "Starting over" in win.hint_label.text()
    view.value_prompt = lambda name, suggestion: {"x1": 10, "x2": 40}[name]
    _click(view, *truth["x_ticks"][10])
    cal = fig.calibration
    assert cal.x1.value == 10 and cal.x2 is None and cal.y1 is None and cal.y2 is None
    assert tool.step == 1
    _click(view, *truth["x_ticks"][40])
    assert tool.step == 2
    win.act_undo.trigger()
    win.act_undo.trigger()                       # the start-over itself: the old calibration is back
    assert fig.calibration.to_dict() == old and tool.step is None

    # with all four placed, a click starts over at X1, but a cancelled value changes nothing
    view.value_prompt = lambda name, suggestion: None
    x0, y0, x1, y1 = truth["axes_box"]
    _click(view, (x0 + x1) / 2, (y0 + y1) / 2)
    assert fig.calibration.to_dict() == old and tool.step is None
    assert "Axes calibrated" in win.hint_label.text()
    view.value_prompt = lambda name, suggestion: 5          # ... and a typed one starts over
    _click(view, *truth["x_ticks"][10])
    assert fig.calibration.x1.value == 5 and fig.calibration.x2 is None and tool.step == 1
    assert fig.calibration.x1.x == pytest.approx(truth["x_ticks"][10][0], abs=1.5)


# ====================================================================== 2. text still in a cell editor
def test_series_name_in_open_cell_is_saved(win, paper, tmp_path, qapp):
    path, truth = paper
    win.open_pdf(path)
    fig = _figure(win, truth)
    win.panel.show_tab("data")
    editor = _open_cell_editor(qapp, win.panel.series_table, 0, 1)
    editor.setText("Gel A (wet)")
    assert fig.series[0].name != "Gel A (wet)"   # still being typed
    assert win.save_project_as(tmp_path / "p.figlift")
    saved = json.loads((tmp_path / "p.figlift").read_text(encoding="utf-8"))
    assert saved["figures"][0]["series"][0]["name"] == "Gel A (wet)"
    assert win.panel.series_table.state() != QAbstractItemView.State.EditingState
    assert not win.editor.is_dirty


def test_calibration_value_in_open_cell_is_used_for_export(win, paper, tmp_path, qapp):
    path, truth = paper
    win.open_pdf(path)
    fig = _figure(win, truth)
    win.panel.show_tab("axes")
    editor = _open_cell_editor(qapp, win.panel.cal_table, 3, 2)
    editor.setText("130")
    out = win.export_csv(tmp_path / "fig.csv")
    assert out is not None and fig.calibration.y2.value == 130
    assert "= 130" in out.read_text(encoding="utf-8-sig")


def test_typed_name_is_not_lost_when_closing(win, paper, tmp_path, dialogs, qapp):
    path, truth = paper
    win.open_pdf(path)
    fig = _figure(win, truth)
    assert win.save_project_as(tmp_path / "p.figlift")
    assert not win.editor.is_dirty
    win.panel.show_tab("data")
    editor = _open_cell_editor(qapp, win.panel.series_table, 0, 1)
    editor.setText("Renamed")
    dialogs.answer = QMessageBox.StandardButton.Cancel
    win.close()                                  # asks to save (the typed name is a change) ...
    assert dialogs.kinds()[-1] == "question" and win.isVisible()   # ... and Cancel keeps the window
    assert fig.series[0].name == "Renamed" and win.editor.is_dirty


def test_candidate_name_in_open_cell_is_committed(win, paper, tmp_path, qapp):
    path, truth = paper
    win.open_pdf(path)
    fig = _figure(win, truth)
    auto = win.panel.auto
    win.panel.show_tab("auto")
    st = auto.state(fig)
    from figlift.gui.auto_panel import Found

    cand = Candidate("Red line", "#d62728", "line", [(200.0, 150.0), (250.0, 120.0)], "raster")
    st.found = [Found(cand)]
    auto._refresh_table()
    editor = _open_cell_editor(qapp, auto.table, 0, 0)
    editor.setText("Gel C")
    assert win.save_project_as(tmp_path / "p.figlift")   # any save commits it
    assert cand.name == "Gel C"
    editor = _open_cell_editor(qapp, auto.table, 0, 0)
    editor.setText("Gel D")
    added = auto.accept_selected()                       # and so does adding it
    assert [s.name for s in added] == ["Gel D"]


# ====================================================================== 3. point order for loops
def _cal() -> Calibration:
    return Calibration(AxisPoint(0, 100, 0), AxisPoint(100, 100, 10), AxisPoint(0, 100, 0), AxisPoint(0, 0, 10))


def _loop_figure() -> tuple[Figure, Series, Series]:
    fig = Figure(page=0, rect=Rect(0, 0, 100, 100), calibration=_cal(), label="Fig. 1")
    curve = fig.add_series("Curve")
    curve.points = [Point(30, 50), Point(10, 60), Point(20, 40)]
    loop = fig.add_series("Loop")
    loop.points = [Point(10, 90), Point(50, 50), Point(90, 10), Point(50, 30, True), Point(10, 80)]
    loop.sort_by_x = False
    return fig, curve, loop


def test_sort_by_x_model_and_file_format(tmp_path):
    fig, curve, loop = _loop_figure()
    assert Series().sort_by_x is True
    assert [x for x, _ in fig.data(curve)] == pytest.approx([1, 2, 3])          # sorted by x
    assert [x for x, _ in fig.data(loop)] == pytest.approx([1, 5, 9, 5, 1])     # stored order
    assert [f for *_, f in fig.data_rows(loop)] == [False, False, False, True, False]
    assert "sort_by_x" not in curve.to_dict() and loop.to_dict()["sort_by_x"] is False
    assert Series.from_dict({"points": [[1, 2]]}).sort_by_x is True             # v0.2 files
    out = project_io.save(Project(figures=[fig]), tmp_path / "loop.figlift")
    back = project_io.load(out).figures[0]
    assert back.series[0].sort_by_x and not back.series[1].sort_by_x
    assert [(p.x, p.y) for p in back.series[1].points] == [(p.x, p.y) for p in loop.points]
    # a project without loops is written exactly as before: no new key anywhere
    plain = Figure(page=0, rect=Rect(0, 0, 1, 1))
    plain.add_series().points = [Point(1, 2)]
    text = project_io.save(Project(figures=[plain]), tmp_path / "plain.figlift").read_text(encoding="utf-8")
    assert "sort_by_x" not in text


def test_loop_order_in_copy_csv_and_excel(tmp_path):
    fig, _curve, loop = _loop_figure()
    rows = data_tsv(fig, loop).splitlines()[1:]
    assert [float(r.split("\t")[0]) for r in rows] == pytest.approx([1, 5, 9, 5, 1])
    out = export_csv(Project(figures=[fig]), fig, tmp_path / "f.csv")
    lines = [ln for ln in out.read_text(encoding="utf-8-sig").splitlines() if not ln.startswith("#")]
    table = list(csv.reader(lines))
    assert [float(r[2]) for r in table[1:6]] == pytest.approx([1, 5, 9, 5, 1])       # Loop x column
    assert [float(r[0]) for r in table[1:4]] == pytest.approx([1, 2, 3])             # Curve, sorted
    book = export_xlsx(Project(figures=[fig]), tmp_path / "f.xlsx")
    import openpyxl

    ws = openpyxl.load_workbook(book)["Fig. 1"]
    assert [ws.cell(row=r, column=3).value for r in range(4, 9)] == pytest.approx([1, 5, 9, 5, 1])
    chart = zipfile.ZipFile(book).read("xl/charts/chart1.xml").decode()
    sers = re.findall(r"<ser>.*?</ser>", chart, re.S)
    assert len(sers) == 2
    line_of = [re.search(r"<tx>.*?</tx><spPr><a:ln[^>]*>(.*?)</a:ln>", s, re.S).group(1) for s in sers]
    assert "<a:noFill" in line_of[0]                       # sorted series: markers only
    assert "<a:noFill" not in line_of[1] and "solidFill" in line_of[1]   # the loop is drawn as a line
    assert all('<smooth val="0"' in s for s in sers)


def test_keep_order_toggle_is_undoable_and_ctrl_click_inserts(win, paper, qapp):
    path, truth = paper
    win.open_pdf(path)
    fig = _figure(win, truth)
    view, panel = win.view, win.panel
    s = fig.series[0]
    for x, y in ((10, 20), (30, 60), (45, 90), (30, 100), (10, 70)):        # a loop, clicked in order
        view.add_point(_page(truth, x, y))
    panel.show_tab("data")
    xs = [float(panel.data_table.item(r, 0).text()) for r in range(5)]
    assert xs == sorted(xs)                                                  # default: sorted by x
    assert not panel.keep_order.isChecked()
    panel.keep_order.setChecked(True)
    assert s.sort_by_x is False
    xs = [round(float(panel.data_table.item(r, 0).text())) for r in range(5)]
    assert xs == [10, 30, 45, 30, 10]
    assert "point order" in panel.data_note.text()
    win.act_undo.trigger()
    assert s.sort_by_x is True and not panel.keep_order.isChecked()
    win.act_redo.trigger()
    assert s.sort_by_x is False and panel.keep_order.isChecked()

    # Ctrl+click between the 2nd and 3rd point (nearest to the 3rd) goes in between, not at the end
    view.set_mode(Mode.POINTS)
    qapp.processEvents()
    px, py = _page(truth, 40, 82)
    _click(view, px, py, Qt.KeyboardModifier.ControlModifier)
    assert len(s.points) == 6 and (s.points[2].x, s.points[2].y) == pytest.approx((px, py), abs=1.5)
    # a plain click appends (click order)
    qx, qy = _page(truth, 5, 40)
    _click(view, qx, qy)
    assert s.points[-1].x == pytest.approx(qx, abs=1.5)
    # with sorting on, Ctrl+click just appends: the order doesn't matter
    win.editor.set_series_props(fig, s, sort_by_x=True)
    rx, ry = _page(truth, 30, 62)
    _click(view, rx, ry, Qt.KeyboardModifier.ControlModifier)
    assert s.points[-1].x == pytest.approx(rx, abs=1.5)


def _page(truth, x, y):
    (ax0, _ay), (ax1, _) = truth["x_ticks"][0], truth["x_ticks"][50]
    (_, by0), (_, by1) = truth["y_ticks"][0], truth["y_ticks"][120]
    return ax0 + (ax1 - ax0) * x / 50, by0 + (by1 - by0) * y / 120


def test_insert_index_next_to_nearest_point():
    pts = [Point(0, 0), Point(10, 0), Point(10, 10), Point(0, 10)]
    assert insert_index([], 1, 1) is None
    assert insert_index(pts, 9, 4) == 2        # along the segment 10,0 -> 10,10: between them
    assert insert_index(pts, 10.5, 1) == 2     # nearest is (10, 0), on the way to (10, 10)
    assert insert_index(pts, 3, 0.5) == 1      # between (0, 0) and (10, 0)
    assert insert_index(pts, -2, 11) == 4      # past the end: after the last point
    assert insert_index(pts, -1, -1) == 1      # before the start: after the nearest (first) point


def test_series_menu_toggles_keep_order(win, paper):
    path, truth = paper
    win.open_pdf(path)
    fig = _figure(win, truth)
    win.panel.show_tab("data")
    assert win.panel.series_menu(5) is None
    menu = win.panel.series_menu(0)
    acts = {a.text(): a for a in menu.actions()}
    assert {"Keep point order (loops)", "Rename", "Delete series"} <= set(acts)
    acts["Keep point order (loops)"].trigger()
    assert fig.series[0].sort_by_x is False and win.panel.keep_order.isChecked()
    win.act_undo.trigger()
    assert fig.series[0].sort_by_x is True


# ====================================================================== 4. formula injection
def test_csv_cells_never_become_formulas(tmp_path):
    assert csv_safe("=1+2") == "'=1+2" and csv_safe("-dry") == "'-dry" and csv_safe("@x") == "'@x"
    assert csv_safe("+cmd") == "'+cmd" and csv_safe("\t=x") == "'\t=x"
    assert csv_safe("-5") == "-5" and csv_safe("+0.5") == "+0.5" and csv_safe("-1e-3") == "-1e-3"
    assert csv_safe("Stress") == "Stress"
    fig = Figure(page=0, rect=Rect(0, 0, 100, 100), calibration=_cal(), label='=HYPERLINK("http://x","y")',
                 caption="Results, =cmd|' /C calc'!A0 and more", x_title="@SUM(1)", y_title="-Stress")
    for name in ("=1+2", "-5", "+dry"):
        fig.add_series(name).points = [Point(10, 50)]
    project = Project(title="A study, -2+3, =cmd|' /C calc'!A0", doi="10.1/x", figures=[fig])
    out = export_csv(project, fig, tmp_path / "f.csv")
    text = out.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    for ln in lines:                               # every cell a spreadsheet would see
        for cell in next(csv.reader([ln])) if not ln.startswith("#") else re.split(r"[,;\t]", ln):
            c = cell.lstrip()
            assert not c or c[0] not in "=+-@" or re.fullmatch(r"[+-]?[\d.]+(e[+-]?\d+)?", c, re.I), (ln, cell)
    header = next(csv.reader([ln for ln in lines if not ln.startswith("#")]))
    assert header[0].startswith("'=1+2")
    assert header[2].startswith("'-5 – ")              # "-5 – X" is text, not the number -5
    assert any(ln.startswith("# figure: =HYPERLINK") for ln in lines)   # a "#" line starts with "#": text
    assert "'=cmd" in text and "'-2+3" in text


def test_xlsx_text_cells_are_strings_not_formulas(tmp_path):
    import openpyxl

    fig = Figure(page=0, rect=Rect(0, 0, 100, 100), calibration=_cal(), label="=1+1", caption="=2+2",
                 x_title="=A1", notes="@SUM(A1)")
    fig.add_series("=HYPERLINK(\"http://x\")").points = [Point(10, 50)]
    out = export_xlsx(Project(title="=3+3", notes="-cmd", figures=[fig]), tmp_path / "f.xlsx")
    wb = openpyxl.load_workbook(out)
    cells = [c for ws in wb.worksheets for row in ws.iter_rows() for c in row if isinstance(c.value, str)]
    risky = [c for c in cells if c.value[:1] in "=+-@"]
    assert len(risky) >= 6
    assert all(c.data_type == "s" for c in risky)
    with zipfile.ZipFile(out) as z:
        for name in z.namelist():
            if name.startswith("xl/worksheets/"):
                assert "<f>" not in z.read(name).decode()   # no formula anywhere in the cells


# ====================================================================== 5. filled points, forward x
def test_fill_on_secant_flat_and_steep():
    xs = [0.0, 1.0, 2.0, 3.0, 4.0]
    ys = [0.0, 0.7, 1.9, 3.4, 4.0]
    fl = [False, True, True, True, False]
    ox, oy = raster._fill_on_secant(xs, ys, fl)
    assert ox == xs and oy == pytest.approx([0, 1, 2, 3, 4])            # flat: same x, y on the line
    xs = [0.0, 0.3, 0.1, 0.4, 1.0]                                        # steep and wobbly in x
    ys = [0.0, 2.0, 5.0, 8.0, 10.0]
    ox, oy = raster._fill_on_secant(xs, ys, fl)
    for x, y in zip(ox[1:4], oy[1:4]):
        assert abs(10.0 * x - 1.0 * y) / math.hypot(10, 1) < 1e-9           # on the chord
    assert oy[1] < oy[2] < oy[3]
    # a filled stretch without a clean point on one side is left alone
    ox, oy = raster._fill_on_secant([0, 1, 2], [0, 5, 1], [False, True, True])
    assert oy == [0, 5, 1]


def test_forward_x_removes_small_steps_and_hooks_keeps_loops():
    # small steps back (row/column switching on a steep stretch)
    xs = [0, 1, 2, 2.3, 2.2, 2.5, 2.45, 3, 4]
    ys = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    ox, oy, of = raster._forward_x(xs, ys, [False] * 9, near=1.2)
    assert all(b >= a for a, b in zip(ox, ox[1:])) and len(ox) >= 7
    assert ox[0] == 0 and ox[-1] == 4
    # a hook at the start: the trace ran past the end of the line and came back along it
    xs = [20, 25, 30, 10, 15, 20, 25, 30, 35, 40]
    ys = [5.6, 5.6, 5.6, 5, 5, 5, 5, 5, 5, 5]
    ox, oy, of = raster._forward_x(xs, ys, [False] * 10, near=1.2)
    assert ox == [10, 15, 20, 25, 30, 35, 40] and set(oy) == {5}
    # ... and at the end
    ox, oy, of = raster._forward_x([0, 10, 20, 30, 40, 22, 26, 30], [5, 5, 5, 5, 5, 5.5, 5.5, 5.5],
                                   [False] * 8, near=1.2)
    assert ox == [0, 10, 20, 30, 40]
    # a jump back at the end (a bridge into another curve) goes; a filled point never ends a trace
    ox, oy, of = raster._forward_x([0, 10, 20, 30, 40, 25, 18, 17], [5, 5, 5, 5, 5, 9, 9.5, 9.6],
                                   [False] * 5 + [True, False, True], near=1.2)
    assert ox == [0, 10, 20, 30, 40] and not any(of)
    # a real loop (hysteresis), traced from its right end: back along the top, out along the bottom
    t = np.linspace(0, 2 * np.pi, 60)
    xs, ys = list(50 + 40 * np.cos(t)), list(50 + 20 * np.sin(t))
    ox, oy, of = raster._forward_x(xs, ys, [False] * 60, near=1.2)
    assert len(ox) == 60 and ox == pytest.approx(xs)


def test_traced_crossing_points_on_secant_and_forward(tmp_path):
    from test_extract_raster import full_page, make_figure

    x = np.linspace(0.3, 9.7, 200)
    y1 = 5 + 4.2 * np.tanh((x - 5) * 3)          # a steep step, traced partly by rows
    y2 = 9 - 0.8 * x

    def draw(ax):
        ax.plot(x, y1, color="#d62728", linewidth=1.5)
        ax.plot(x, y2, color="#1f77b4", linewidth=2.2)     # on top: hides red where they cross

    pdf, to_page, _ = make_figure(tmp_path, draw)
    doc, rect = full_page(pdf)
    with doc:
        red = raster.trace(doc, 0, rect, "#d62728")
        blue = raster.trace(doc, 0, rect, "#1f77b4")
    for c in (red, blue):
        xs = [p[0] for p in c.points]
        assert all(b >= a - 1e-9 for a, b in zip(xs, xs[1:])), c.name         # never steps back in x
    assert red.n_filled > 0
    pts, fl = np.array(red.points), red.filled
    i = 0
    while i < len(fl):
        if not fl[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(fl) and fl[j + 1]:
            j += 1
        assert 0 < i and j + 1 < len(fl)
        p, q = pts[i - 1], pts[j + 1]
        v = q - p
        for k in range(i, j + 1):
            r = pts[k] - p
            assert abs(v[0] * r[1] - v[1] * r[0]) / math.hypot(*v) < 1e-6   # exactly on the secant
        i = j + 1


# ====================================================================== 6. axes on a page of text
def _text_page(path, extra=None):
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    y = 80
    for k in range(1, 7):                      # a numbered list down the left margin
        page.insert_text((40, y), f"{k}", fontsize=10)
        page.insert_text((60, y), "Samples were washed and dried before the measurement.", fontsize=10)
        y += 14
    page.insert_text((60, 300), "The results are discussed below in more detail.", fontsize=10)
    page.insert_text((60, 800), "15", fontsize=9)       # page number ...
    page.insert_text((500, 800), "2016", fontsize=9)    # ... and year in the footer
    if extra:
        extra(page)
    doc.save(str(path))
    doc.close()
    return path


def _propose(path):
    with PdfDocument(path) as doc:
        w, h = doc.page_size(0)
        return axes.propose_calibration(doc, 0, (0, 0, w, h))


def test_no_axes_proposed_on_a_page_of_text(tmp_path, monkeypatch):
    path = _text_page(tmp_path / "text.pdf")
    assert _propose(path) is None
    monkeypatch.setattr(axes, "_plausible", lambda xa, ya: True)    # what v0.2.0 did: "15 -> 2016"
    old = _propose(path)
    assert old is not None and {old.calibration.x1.value, old.calibration.x2.value} == {15, 2016}


def test_numbers_in_sentences_are_not_tick_labels(tmp_path):
    def sentence(page):
        page.insert_text((60, 500), "measured in", fontsize=10)
        page.insert_text((130, 500), "2014,", fontsize=10)
        page.insert_text((300, 500), "2015,", fontsize=10)
        page.insert_text((470, 500), "2016,", fontsize=10)

    with PdfDocument(_text_page(tmp_path / "t.pdf", sentence)) as doc:
        nums, _ = axes._numeric_tokens(axes._tokens(doc, 0, (0, 0, 595, 842)))
    assert not any(t.text.endswith(",") for t in nums)


def _labels_only(path, y_col_x=90.0, x_row_y=300.0):
    """Tick labels as text, no lines at all (an image plot with a text layer, or a table)."""
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    for k, v in enumerate((0, 10, 20, 30)):
        page.insert_text((96 + 50 * k, x_row_y), str(v), fontsize=9)
    for k, v in enumerate((0, 5, 10, 15)):
        s = str(v)
        page.insert_text((y_col_x - 5.0 * len(s), 288 - 50 * k), s, fontsize=9)
    doc.save(str(path))
    doc.close()
    return path


def test_labels_without_drawing_need_to_meet_like_axes(tmp_path):
    prop = _propose(_labels_only(tmp_path / "plot.pdf"))
    assert prop is not None and prop.calibration.problem() == ""
    assert (prop.calibration.x1.value, prop.calibration.x2.value) == (0, 30)
    assert _propose(_labels_only(tmp_path / "table.pdf", y_col_x=380.0, x_row_y=390.0)) is None


def test_two_labels_with_ticks_still_work(tmp_path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure as MplFigure

    fig = MplFigure(figsize=(4, 3), dpi=72)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.18, 0.16, 0.76, 0.74))
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 10)
    ax.set_xticks([0, 50])
    ax.set_yticks([0, 10])
    path = tmp_path / "two.pdf"
    fig.savefig(path, format="pdf")
    prop = _propose(path)
    assert prop is not None
    assert (prop.calibration.x1.value, prop.calibration.x2.value) == (0, 50)
    assert (prop.calibration.y1.value, prop.calibration.y2.value) == (0, 10)


# ====================================================================== 7. examples
def _example(folder, name, pdf, notes=""):
    fig = Figure(page=1, rect=Rect(10, 10, 300, 200), label="Fig. 3")
    project = Project(pdf_path=str(pdf), notes=notes, figures=[fig])
    return project_io.save(project, folder / f"{name}.figlift")


def test_examples_menu_and_welcome_page(win, paper, tmp_path, qapp):
    from figlift.gui.main_window import list_examples

    path, _truth = paper
    folder = tmp_path / "Examples"
    folder.mkdir()
    win.settings.examples_dir = str(folder)
    win._fill_examples_menu()
    acts = win.examples_menu.actions()
    assert [a.text() for a in acts] == ["(no examples)"] and not acts[0].isEnabled()
    win.welcome.refresh()
    assert win.welcome.examples.isHidden()

    b = _example(folder, "b tensile test", path, "Stress-strain curves read by hand.\nSecond line.")
    a = _example(folder, "A hysteresis loop", path)
    (folder / "notes.txt").write_text("not a project")
    (folder / "broken.figlift").write_text("{not json")
    assert [(p.name, n) for p, n in list_examples(folder)] == [
        ("A hysteresis loop.figlift", ""), ("b tensile test.figlift", "Stress-strain curves read by hand."),
        ("broken.figlift", "")]

    win._fill_examples_menu()                     # read again each time the menu opens
    acts = win.examples_menu.actions()
    assert [a.text() for a in acts] == ["A hysteresis loop", "b tensile test", "broken"]
    assert acts[1].toolTip() == "Stress-strain curves read by hand." and acts[0].toolTip() == str(a)
    win.welcome.refresh()
    text = win.welcome.examples.text()
    assert not win.welcome.examples.isHidden() and "Examples" in text and "b tensile test" in text
    assert "Stress-strain curves read by hand." in text

    acts[1].trigger()                             # opens like any project
    assert win.project_path == b.resolve() and win.editor.project.figures[0].label == "Fig. 3"
    win.open_pdf(path)
    win.welcome._open_example("0")
    assert win.project_path == a.resolve()


def test_example_with_moved_pdf_is_found_again(win, paper, tmp_path):
    path, _truth = paper
    folder = tmp_path / "Examples"
    folder.mkdir()
    ex = _example(folder, "moved", path)
    moved = folder / "paper copy.pdf"
    shutil.copy(path, moved)
    data = json.loads(ex.read_text(encoding="utf-8"))
    data["pdf"]["path"] = str(tmp_path / "gone" / "paper.pdf")      # as on another computer
    data["pdf"]["relative"] = "../gone/paper.pdf"
    ex.write_text(json.dumps(data), encoding="utf-8")
    win.settings.examples_dir = str(folder)
    win._fill_examples_menu()
    win.examples_menu.actions()[0].trigger()
    assert win.project_path == ex.resolve() and win.editor.project.pdf_path == str(moved.resolve())


def test_settings_dialog_examples_folder(win, tmp_path):
    from figlift import settings
    from figlift.gui.settings_dialog import SettingsDialog

    dlg = SettingsDialog(win.settings, win)
    assert dlg.examples.edit.placeholderText() == str(settings.Settings().examples_path())
    dlg.examples.edit.setText(str(tmp_path / "MyExamples"))
    dlg.accept()
    assert settings.load().examples_path() == tmp_path / "MyExamples"
