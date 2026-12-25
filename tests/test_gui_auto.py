"""The Auto tab (Phase 2 user interface) with stand-in extractors.

The real extractors (``figlift.extract.axes/vector/raster``) are replaced by small fake modules put in
``sys.modules``, so these tests only check the user interface: what is called with what, what is shown,
what one Ctrl+Z undoes, and that stale results and errors never reach the project.
"""

from __future__ import annotations

import shutil
import sys
import threading
import types
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest
from test_gui_support import DialogRecorder, make_figure_pdf

from figlift import updater
from figlift.core.calibration import AxisPoint, Calibration
from figlift.core.model import Point, Rect, Series
from figlift.extract.base import AxisProposal, Candidate, TickLabel
from figlift.gui.figure_panel import data_tsv
from figlift.gui.page_view import CandidateItem, Mode, ProposalMarkerItem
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
def win(qapp, monkeypatch):
    DialogRecorder().install(monkeypatch)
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


@pytest.fixture
def fakes(monkeypatch):
    """fakes("vector", find_series=fn): put a stand-in extractor module in place; fakes("vector", None)
    makes importing it fail, as if it weren't installed."""

    def install(name, funcs=(), **kw):
        key = f"figlift.extract.{name}"
        if funcs is None:
            monkeypatch.setitem(sys.modules, key, None)
            return None
        mod = types.ModuleType(key)
        for k, v in {**dict(funcs), **kw}.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, key, mod)
        return mod

    return install


def open_figure(win, paper):
    path, truth = paper
    assert win.open_pdf(path)
    win.view.show_page(truth["page"])
    fig = win.view.add_figure_box(Rect(*truth["figure_box"]))
    win.view.fit_figure(fig)
    return fig, truth


def true_calibration(truth) -> Calibration:
    return Calibration(x1=AxisPoint(*truth["x_ticks"][0], 0), x2=AxisPoint(*truth["x_ticks"][50], 50),
                       y1=AxisPoint(*truth["y_ticks"][0], 0), y2=AxisPoint(*truth["y_ticks"][120], 120))


def cand(name, color, pts, method="vector", kind="markers", filled=None, **kw) -> Candidate:
    return Candidate(name=name, color=color, kind=kind, points=list(pts), method=method,
                     filled=list(filled or []), **kw)


def truth_candidates(truth, method="vector"):
    a = [(px, py) for _x, _y, px, py in truth["series"]["A"]]
    b = [(px, py) for _x, _y, px, py in truth["series"]["B"]]
    return [cand("Blue circles", "#1F77B4", a, method, marker="circle", notes="5 symbols"),
            cand("Orange squares", "#FF7F0E", b, method, marker="square", filled=[False, True, True, False],
                 confidence=0.9)]


def preview_of(win, cls):
    return [it for it in win.view.preview_items() if isinstance(it, cls)]


# ---------------------------------------------------------------------- read axes
def test_read_axes_apply_discard_undo(win, paper, fakes):
    fig, truth = open_figure(win, paper)
    auto = win.panel.auto
    cal = true_calibration(truth)
    seen = {}

    def propose(doc, page, rect):
        seen.update(page=page, rect=rect)
        return AxisProposal(cal, x_ticks=[TickLabel(0, *truth["x_ticks"][0], "0")], confidence=0.93,
                            notes="Picked the outermost labels.")

    fakes("axes", propose_calibration=propose)
    auto.read_axes_btn.click()
    assert auto.busy and not auto.busy_row.isHidden()
    assert auto.wait()
    assert seen == {"page": truth["page"], "rect": tuple(fig.rect.normalized().to_list())}
    assert auto.proposal is not None and not auto.proposal_box.isHidden()
    assert "93 % sure" in auto.proposal_text.text() and "outermost" in auto.proposal_text.text()
    assert sorted(m.name for m in preview_of(win, ProposalMarkerItem)) == ["x1", "x2", "y1", "y2"]
    assert fig.calibration.problem()          # nothing applied yet
    assert auto.busy_row.isHidden()

    stack = win.editor.undo_stack
    n = stack.count()
    auto.apply_axes_btn.click()
    assert not fig.calibration.problem()
    assert fig.calibration.x2.value == 50 and fig.calibration.y2.value == 120
    assert stack.count() == n + 1 and stack.undoText() == "Read axes from the PDF"
    assert auto.proposal is None and not preview_of(win, ProposalMarkerItem)
    assert win.panel.cal_table.item(1, 2).text() == "50"
    stack.undo()
    assert fig.calibration.problem() and fig.calibration.x1 is None
    stack.redo()
    assert not fig.calibration.problem()
    stack.undo()

    auto.read_axes_btn.click()
    assert auto.wait()
    auto.discard_axes_btn.click()
    assert auto.proposal is None and auto.proposal_box.isHidden()
    assert not preview_of(win, ProposalMarkerItem)
    assert fig.calibration.problem() and stack.count() == n + 1   # discarding changes nothing

    fakes("axes", propose_calibration=lambda doc, page, rect: None)
    auto.read_axes_btn.click()
    assert auto.wait()
    assert "This figure is an image; set the axes with Calibrate" in auto.msg_label.text()
    assert auto.proposal is None


# ---------------------------------------------------------------------- find series
def test_find_series_vector_then_raster_fallback(win, paper, fakes):
    fig, truth = open_figure(win, paper)
    auto = win.panel.auto
    calls = []

    def vector_find(doc, page, rect, calibration=None):
        calls.append(("vector", calibration))
        return truth_candidates(truth)

    fakes("vector", find_series=vector_find)
    fakes("raster", find_series=lambda *a, **k: calls.append(("raster",)) or [])
    auto.find_btn.click()
    assert auto.wait()
    assert calls == [("vector", None)]           # not calibrated: no calibration passed
    assert auto.table.rowCount() == 2
    assert auto.method_label.text().startswith("Read from the PDF's drawing")
    assert auto.table.item(1, 2).text() == "4 · 2 filled"
    assert auto.table.item(0, 1).text() == "Markers"
    assert "5 symbols" in auto.table.item(0, 0).toolTip()
    items = preview_of(win, CandidateItem)
    assert len(items) == 2 and {i.state for i in items} == {"normal"}

    auto.set_highlight(1)
    states = [i.state for i in preview_of(win, CandidateItem)]
    assert states == ["faded", "highlight"]
    auto.set_highlight(-1)

    # an image figure: the drawing has no series, so the image is traced
    calls.clear()
    win.editor.set_calibration(fig, true_calibration(truth))
    raster_cands = [cand("Red line", "#D62728", [(100, 100), (120, 90), (140, 80)], "raster", "line",
                         filled=[False, True, False])]
    fakes("vector", find_series=lambda doc, page, rect, calibration=None: calls.append(("vector",)) or [])
    fakes("raster", find_series=lambda doc, page, rect, calibration=None:
          calls.append(("raster", calibration is not None)) or raster_cands)
    auto.find_btn.click()
    assert auto.wait()
    assert calls == [("vector",), ("raster", True)]
    assert auto.method_label.text().startswith("Traced from the image")
    assert [c.name for c in auto.candidates] == ["Red line"]      # replaces the earlier list

    # no vector module at all: straight to the image
    fakes("vector", None)
    auto.find_btn.click()
    assert auto.wait()
    assert [c.name for c in auto.candidates] == ["Red line"]


def test_find_series_traces_the_image_too_when_the_drawing_may_not_be_all(win, paper, fakes):
    """Real papers: a picture with a few vector annotations on top, or symbols pasted in as pictures.
    The drawing's result used to win alone; now the image is traced too and both groups are listed."""
    _fig, truth = open_figure(win, paper)
    auto = win.panel.auto
    calls = []
    junk = cand("Black line", "#000000", [(100, 100), (101, 100)], "vector", "line", confidence=0.35)
    traced = [cand("Red line", "#D62728", [(100, 100), (120, 90), (140, 80)], "raster", "line")]
    fakes("vector", find_series=lambda *a, **k: calls.append("vector") or truth_candidates(truth) + [junk],
          image_check=lambda doc, page, rect, found: calls.append("check") or "some symbols are pictures")
    fakes("raster", find_series=lambda *a, **k: calls.append("raster") or traced)
    auto.find_btn.click()
    assert auto.wait()
    assert calls == ["vector", "check", "raster"]
    assert [c.method for c in auto.candidates] == ["vector", "vector", "vector", "raster"]
    assert auto.method_label.text() == "From the PDF drawing: 3 series · Traced from the image: 1 series"
    assert not auto.table.isColumnHidden(3)
    assert [auto.table.item(r, 3).text() for r in range(4)] == ["PDF drawing"] * 3 + ["Image"]
    # the drawing has good series, so the traced ones wait to be ticked (and the junk isn't ticked)
    ticked = [auto.table.item(r, 0).checkState() == Qt.CheckState.Checked for r in range(4)]
    assert ticked == [True, True, False, False]
    assert "some symbols are pictures" in auto.msg_label.text()
    assert not auto.image_btn.isVisible()

    # nothing usable in the drawing: the traced series are ticked
    calls.clear()
    fakes("vector", find_series=lambda *a, **k: [junk],
          image_check=lambda *a: "the drawing has nothing that looks like a data series")
    auto.find_btn.click()
    assert auto.wait()
    assert [auto.table.item(r, 0).checkState() == Qt.CheckState.Checked for r in range(2)] == [False, True]


def test_trace_from_the_image_instead(win, paper, fakes):
    _fig, truth = open_figure(win, paper)
    auto = win.panel.auto
    calls = []
    fakes("vector", find_series=lambda *a, **k: calls.append("vector") or truth_candidates(truth),
          image_check=lambda *a: calls.append("check") or "")
    fakes("raster", find_series=lambda doc, page, rect, calibration=None: calls.append("raster") or
          [cand("Red line", "#D62728", [(100, 100), (120, 90), (140, 80)], "raster", "line")])
    auto.find_btn.click()
    assert auto.wait()
    assert calls == ["vector", "check"]                      # a clean vector result stands alone
    assert auto.method_label.text().startswith("Read from the PDF's drawing")
    assert auto.table.isColumnHidden(3)
    assert not auto.image_btn.isHidden()
    auto.image_btn.click()
    assert auto.wait()
    assert calls == ["vector", "check", "raster"]
    assert [c.name for c in auto.candidates] == ["Red line"]   # replaces the drawing's list
    assert auto.method_label.text().startswith("Traced from the image")
    assert auto.image_btn.isHidden()


# ---------------------------------------------------------------------- trace tool
def test_trace_tool_click_traces_clicked_colour(win, paper, fakes):
    fig, truth = open_figure(win, paper)
    auto = win.panel.auto
    got = {}

    def color_at(doc, page, x, y, radius_pt=1.0):
        got["color_at"] = (page, x, y)
        return "#FF7F0E"

    def trace(doc, page, rect, color, kind="auto", seed=None, tolerance=None, x_step_pt=None, plot_area=None,
              calibration=None):
        got["trace"] = dict(color=color, kind=kind, seed=seed, tolerance=tolerance, x_step_pt=x_step_pt,
                            plot_area=plot_area)
        return cand("Orange markers", color, [(seed[0], seed[1]), (seed[0] + 20, seed[1] - 5)], "raster",
                    kind if kind != "auto" else "markers")

    fakes("raster", color_at=color_at, trace=trace)
    fakes("vector", plot_area=lambda doc, page, rect: (1.0, 2.0, 3.0, 4.0))

    auto.trace_btn.click()                       # the panel's button switches the page mode
    assert win.view.mode == Mode.TRACE and win.mode_actions[Mode.TRACE].isChecked()
    assert win.panel.tabs.currentWidget() is auto
    assert "Click right on a curve" in win.hint_label.text()
    auto.kind_combo.setCurrentIndex(2)           # Markers
    auto.tol_slider.setValue(40)
    assert not auto.step_spin.isEnabled()        # spacing only applies to lines

    px, py = truth["series"]["B"][1][2:]
    vp = win.view.mapFromScene(px, py)
    QTest.mouseClick(win.view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, vp)
    assert auto.wait()
    tol_pt = 1.5 / win.view.zoom                 # one screen pixel of rounding
    page, cx, cy = got["color_at"]
    assert page == truth["page"] and cx == pytest.approx(px, abs=tol_pt) and cy == pytest.approx(py, abs=tol_pt)
    t = got["trace"]
    assert t["color"] == "#FF7F0E" and t["kind"] == "markers" and t["tolerance"] == 40.0
    assert t["x_step_pt"] is None and t["plot_area"] == (1.0, 2.0, 3.0, 4.0)
    assert t["seed"] == pytest.approx((cx, cy))
    assert [c.name for c in auto.candidates] == ["Orange markers"]
    assert "Traced “Orange markers”: 2 points" in auto.msg_label.text()

    # Line with a point spacing; a second click adds a second candidate
    auto.kind_combo.setCurrentIndex(1)
    auto.step_spin.setValue(2.5)
    auto.tol_slider.setValue(0)
    win.view.traceClicked.emit(fig, px + 1, py + 1)
    assert auto.wait()
    assert got["trace"]["kind"] == "line" and got["trace"]["x_step_pt"] == 2.5
    assert got["trace"]["tolerance"] is None
    assert len(auto.candidates) == 2

    # a click on the white background traces nothing
    fakes("raster", color_at=lambda *a, **k: "#FFFFFF", trace=trace)
    got.clear()
    win.view.traceClicked.emit(fig, px + 5, py + 30)
    assert auto.wait()
    assert "trace" not in got and "background" in auto.msg_label.text()

    # a click outside the box only says so
    r = fig.rect.normalized()
    vp = win.view.mapFromScene(r.x1 + 30, r.y0 - 30)
    QTest.mouseClick(win.view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, vp)
    assert not auto.busy

    QTest.keyClick(win.view, Qt.Key.Key_Escape)
    assert win.view.mode == Mode.SELECT and not auto.trace_btn.isChecked()


def test_palette_swatch_traces_that_colour(win, paper, fakes):
    _fig, _truth = open_figure(win, paper)
    auto = win.panel.auto
    got = {}
    fakes("raster", dominant_colors=lambda doc, page, rect, n=8: [("#FFFFFF", 0.8), ("#1F77B4", 0.05),
                                                                 ("#FF7F0E", 0.04)],
          trace=lambda doc, page, rect, color, **kw: got.update(color=color, **kw) or None)
    fakes("vector", None)
    auto.colors_btn.click()
    assert auto.wait()
    assert len(auto._swatches) == 2                 # white is the background, not offered
    auto._swatches[1].click()
    assert auto.wait()
    assert got["color"] == "#FF7F0E" and got["seed"] is None and got["plot_area"] is None
    assert "Nothing could be traced" in auto.msg_label.text()


# ---------------------------------------------------------------------- accept
def test_accept_selected_adds_series_in_one_undo_step(win, paper, fakes):
    fig, truth = open_figure(win, paper)
    win.editor.set_calibration(fig, true_calibration(truth))
    auto = win.panel.auto
    extra = cand("Grid line", "#CCCCCC", [(10, 10), (20, 10)], kind="line", confidence=0.2)
    fakes("vector", find_series=lambda *a, **k: truth_candidates(truth) + [extra])
    auto.find_btn.click()
    assert auto.wait()
    assert [auto.table.item(r, 0).checkState() == Qt.CheckState.Checked for r in range(3)] == [True, True, False]
    assert auto.accept_btn.text() == "Add 2 series to figure"
    auto.set_name(1, "Gel B")
    assert auto.candidates[1].name == "Gel B"
    assert [s.name for s in fig.series] == ["Series 1"]       # the empty series of a new box

    stack = win.editor.undo_stack
    n = stack.count()
    added = auto.accept_selected()
    assert stack.count() == n + 1
    assert [s.name for s in fig.series] == ["Blue circles", "Gel B"]   # empty Series 1 replaced
    a, b = fig.series
    assert (a.method, b.method) == ("vector", "vector") and added == [a, b]
    assert a.marker == "circle" and b.marker == "square" and b.color == "#FF7F0E"
    assert [p.filled for p in b.points] == [False, True, True, False]
    assert [c.name for c in auto.candidates] == ["Grid line"]          # unticked one stays
    assert win.editor.active_series(fig) is b
    tags = [win.panel.series_table.item(r, 4).text() for r in range(2)]
    assert tags == ["PDF", "PDF"]
    assert "Read from the PDF's drawing" in win.panel.series_table.item(0, 1).toolTip()
    assert "2 of them filled" in win.panel.series_table.item(1, 3).toolTip()
    assert len(preview_of(win, CandidateItem)) == 1
    assert len(win.view.items_for(fig).points) == 9

    stack.undo()
    assert [s.name for s in fig.series] == ["Series 1"] and not fig.series[0].points
    stack.redo()
    assert [s.name for s in fig.series] == ["Blue circles", "Gel B"]

    auto.discard_selected()                      # nothing ticked: discards all
    assert auto.candidates == [] and not preview_of(win, CandidateItem)

    # a name that's taken gets a number
    fakes("vector", find_series=lambda *a, **k: truth_candidates(truth)[:1])
    auto.find_btn.click()
    assert auto.wait()
    auto.accept_btn.click()
    assert [s.name for s in fig.series] == ["Blue circles", "Gel B", "Blue circles (2)"]


# ---------------------------------------------------------------------- stale results
def test_stale_results_are_ignored(win, paper, fakes):
    fig, truth = open_figure(win, paper)
    auto = win.panel.auto
    release = threading.Event()
    started = threading.Event()

    def slow(doc, page, rect, calibration=None):
        started.set()
        release.wait(5)
        return truth_candidates(truth)

    fakes("vector", find_series=slow)
    auto.find_btn.click()
    assert started.wait(5)
    assert auto.busy and not auto.find_btn.isEnabled()
    QGuiApplication.processEvents()              # the window stays responsive meanwhile
    other = win.view.add_figure_box(Rect(20, 20, 120, 100))   # selects another figure
    assert win.editor.current_figure is other and not auto.busy
    release.set()
    assert auto.wait()
    assert auto.candidates == [] and auto.state(fig).found == [] and not preview_of(win, CandidateItem)

    # going to another page drops a running job too
    win.editor.select_figure(fig)
    release.clear()
    started.clear()
    auto.find_btn.click()
    assert started.wait(5)
    win.view.show_page(0)
    assert "another page" in auto.msg_label.text()
    release.set()
    assert auto.wait()
    assert auto.state(fig).found == []

    # moving the figure box while it runs
    win.view.show_page(truth["page"])
    release.clear()
    started.clear()
    auto.find_btn.click()
    assert started.wait(5)
    r = fig.rect.normalized()
    win.editor.set_figure_rect(fig, Rect(r.x0 + 5, r.y0, r.x1 + 5, r.y1))
    release.set()
    assert auto.wait()
    assert auto.state(fig).found == []

    # and a normal run still works afterwards
    auto.find_btn.click()
    assert auto.wait()
    assert len(auto.candidates) == 2


# ---------------------------------------------------------------------- filled points
def test_filled_points_drawn_hollow_marked_and_cleared_on_move(win, paper, qapp):
    fig, truth = open_figure(win, paper)
    win.editor.set_calibration(fig, true_calibration(truth))
    pts = [Point(px, py, filled=(i in (1, 2))) for i, (_x, _y, px, py) in enumerate(truth["series"]["A"])]
    s = win.editor.add_built_series(fig, Series(name="Traced", points=pts, method="raster"))
    items = win.view.items_for(fig).points
    hollow = [items[id(p)].hollow for p in pts]
    assert hollow == [False, True, True, False, False]
    assert "crossing" in items[id(pts[1])].toolTip() and items[id(pts[0])].toolTip() == ""
    win.view.viewport().grab()                   # paints both kinds without errors

    panel = win.panel
    panel.show_tab("data")
    assert panel.data_title.text() == "Traced: 5 points (2 filled)"
    italic = [panel.data_table.item(r, 0).font().italic() for r in range(5)]
    assert italic == [False, True, True, False, False]
    assert "not read from the figure" in panel.data_table.item(1, 1).toolTip()
    assert "grey italics" in panel.data_note.text()
    tsv = data_tsv(fig, s).splitlines()
    assert tsv[0].endswith("\tfilled") and tsv[2].endswith("\tyes") and tsv[1].endswith("\t")
    assert panel.series_table.item(1, 4).text() == "image"
    first = win.editor.add_series(fig, "Hand")
    win.view.add_point(truth["series"]["B"][0][2:], fig, first)
    assert data_tsv(fig, first).splitlines()[0].count("\t") == 1    # no "filled" column when none are

    # moving a filled point by hand makes it a normal point; undo makes it filled again
    stack = win.editor.undo_stack
    p = pts[1]
    win.editor.set_active_series(fig, s)
    win.view.set_selection([(fig, s, p)])
    win.view.nudge_selection(0.5, 0)
    assert not p.filled and not win.view.items_for(fig).points[id(p)].hollow
    stack.undo()
    assert p.filled and win.view.items_for(fig).points[id(p)].hollow
    # dragging with the mouse
    win.view.set_mode(Mode.SELECT)
    vp = win.view.mapFromScene(p.x, p.y)
    QTest.mousePress(win.view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, vp)
    QTest.mouseMove(win.view.viewport(), vp + QPoint(8, 4))
    QTest.mouseRelease(win.view.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       vp + QPoint(8, 4))
    assert not p.filled and stack.undoText() == "Move point"
    stack.undo()
    assert p.filled


# ---------------------------------------------------------------------- errors
def test_extractor_errors_become_messages(win, paper, fakes):
    fig, truth = open_figure(win, paper)
    auto = win.panel.auto

    def boom(*a, **k):
        raise RuntimeError("the drawing has 4 million paths")

    fakes("vector", find_series=boom)
    auto.find_btn.click()
    assert auto.wait()
    text = auto.msg_label.text()
    assert "Something went wrong while finding series" in text and "4 million paths" in text
    assert not auto.busy and auto.find_btn.isEnabled() and auto.candidates == []
    assert len(fig.series) == 1

    fakes("axes", None)
    auto.read_axes_btn.click()
    assert auto.wait()
    assert "isn't available in this version" in auto.msg_label.text()

    fakes("vector", None)
    fakes("raster", None)
    auto.find_btn.click()
    assert auto.wait()
    assert "isn't available" in auto.msg_label.text()

    # a malformed result is reported, not raised
    fakes("vector", find_series=lambda *a, **k: [object()])
    auto.find_btn.click()
    assert auto.wait()
    assert "Something went wrong" in auto.msg_label.text()
    assert auto.candidates == []


# ---------------------------------------------------------------------- threading
def test_worker_opens_its_own_pdf(win, paper, fakes):
    _fig, truth = open_figure(win, paper)
    auto = win.panel.auto
    seen = {}

    def find(doc, page, rect, calibration=None):
        seen.update(doc=doc, thread=threading.current_thread(), pages=doc.page_count)
        return []

    fakes("vector", find_series=find)
    fakes("raster", find_series=lambda *a, **k: [])
    auto.find_btn.click()
    assert auto.wait()
    doc = seen["doc"]
    assert isinstance(doc, PdfDocument) and doc is not win.doc
    assert Path(doc.path) == Path(win.doc.path) and seen["pages"] == 2
    assert doc._doc.is_closed                       # closed again after the job
    assert seen["thread"] is not threading.main_thread()
    assert "No series found" in auto.msg_label.text()


# ---------------------------------------------------------------------- error bars
def test_error_bars_are_drawn_on_candidates_and_series(win, paper, qapp):
    """The bar ends that give the error values are shown over the figure: on a found series before it is
    accepted, and on the points afterwards. The picture is checked by its pixels."""
    from figlift.core.model import ErrorBars
    from figlift.extract.base import MARKERS, VECTOR, accept
    from figlift.gui.page_view import ErrorBarItem, Preview

    fig, truth = open_figure(win, paper)
    win.editor.set_calibration(fig, true_calibration(truth))
    xy = [(px, py) for _x, _y, px, py in truth["series"]["A"]]
    errors = [ErrorBars(y=[(px, py - 14), (px, py + 9)]) for px, py in xy]
    errors[-1] = None
    cand = Candidate("Bars", "#D55E00", MARKERS, xy, VECTOR, errors=errors)

    def orange_at(px, py) -> bool:
        """Is there orange within two pixels of this page position on screen?"""
        img = win.view.viewport().grab().toImage()
        v = win.view.mapFromScene(px, py)
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                c = img.pixelColor(v.x() + dx, v.y() + dy)
                if c.red() > 180 and c.red() - c.blue() > 70 and c.green() < 200:   # orange, also thinned
                    return True
        return False

    px, py = xy[0]
    assert not orange_at(px, py - 14)
    win.view.set_preview(Preview(fig, [cand], 0))
    qapp.processEvents()
    assert len(preview_of(win, CandidateItem)) == 1
    assert orange_at(px, py - 14) and orange_at(px, py + 9) and orange_at(px, py - 11)  # ends and the bar
    assert not orange_at(xy[-1][0], xy[-1][1] - 14)                                      # a point without bars

    win.view.set_preview(None)
    s = accept(cand, fig)
    s.color = "#D55E00"
    win.view.rebuild_figure(fig)
    qapp.processEvents()
    bars = [it for it in win.view.items_for(fig).bars if isinstance(it, ErrorBarItem)]
    assert len(bars) == len(xy) - 1
    assert orange_at(px, py - 14) and orange_at(px, py + 9)
    assert fig.error_rows(s)[0][2] is not None and fig.error_rows(s)[-1] == (None, None, None, None)
