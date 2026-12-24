"""The main window end to end: open a PDF, draw a box, calibrate, digitize, undo, save, reopen, export."""

from __future__ import annotations

import shutil

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from test_gui_support import CAPTION, SERIES, DialogRecorder, make_figure_pdf

from figlift import __version__, updater
from figlift.core.model import Rect
from figlift.gui.page_view import Mode


@pytest.fixture(scope="module")
def pdf_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("pdf")
    truth = make_figure_pdf(d / "paper.pdf")
    return d, truth


@pytest.fixture
def paper(pdf_dir, tmp_path):
    """A fresh copy of the test paper for each test, and its known page positions."""
    src, truth = pdf_dir
    path = tmp_path / "paper.pdf"
    shutil.copy(src / "paper.pdf", path)
    return path, truth


@pytest.fixture
def dialogs(monkeypatch):
    return DialogRecorder().install(monkeypatch)


@pytest.fixture
def win(qapp, dialogs, monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("tests must not check for updates")

    monkeypatch.setattr(updater, "check", no_network)
    from figlift.gui.main_window import MainWindow

    w = MainWindow(check_updates=False)
    w.resize(1300, 850)
    w.show()
    qapp.processEvents()
    yield w
    w.editor.mark_saved()
    w.close()
    w.deleteLater()
    qapp.processEvents()


def calibrate(view, truth, fig=None):
    for name, key, v in (("x1", "x_ticks", 0), ("x2", "x_ticks", 50), ("y1", "y_ticks", 0),
                         ("y2", "y_ticks", 120)):
        view.place_calibration_point(name, truth[key][v], v, fig)


def digitize(win, truth):
    """Open the paper's figure page, box it, calibrate, add series A and B. Returns the figure."""
    view = win.view
    view.show_page(truth["page"])
    fig = view.add_figure_box(Rect(*truth["figure_box"]))
    calibrate(view, truth)
    a = fig.series[0]
    win.editor.set_series_props(fig, a, name="Gel A")
    for _x, _y, px, py in truth["series"]["A"]:
        assert view.add_point((px, py)) is not None
    b = win.editor.add_series(fig, "Gel B")
    for _x, _y, px, py in truth["series"]["B"]:
        view.add_point((px, py))
    assert win.editor.active_series(fig) is b
    return fig


# ---------------------------------------------------------------------- basics
def test_window_constructs_without_network(win, qapp):
    assert win._update_worker is None
    assert win.windowTitle() == f"FigLift – v{__version__}[*]"
    assert win.stack.currentWidget() is win.welcome
    assert not win.act_export.isEnabled()
    assert win.version_label.text().count(f"v{__version__}") == 1


def test_startup_check_is_off_in_tests(qapp, monkeypatch):
    from figlift.gui import app

    assert app.should_check_updates() is False  # FIGLIFT_NO_UPDATE_CHECK is set by conftest
    monkeypatch.delenv("FIGLIFT_NO_UPDATE_CHECK")
    assert app.should_check_updates() is True
    from figlift import settings

    s = settings.load()
    s.check_updates = False
    settings.save(s)
    assert app.should_check_updates() is False
    assert [p.name for p in app.files_to_open(["a.pdf", "-x", "b.FIGLIFT", "c.txt"])] == ["a.pdf", "b.FIGLIFT"]


def test_open_pdf_and_navigate(win, paper):
    path, _truth = paper
    assert win.open_pdf(path)
    assert win.stack.currentWidget() is win.view
    assert win.view.page_count == 2 and win.view.page == 0
    assert win.windowTitle() == f"FigLift – paper.pdf[*] – v{__version__}"
    assert win.page_total.text().strip() == "/ 2"
    win.act_next.trigger()
    assert win.view.page == 1 and win.page_spin.value() == 2
    win.page_spin.setValue(1)
    assert win.view.page == 0
    win.view.next_page()
    win.view.next_page()  # past the end: stays on the last page
    assert win.view.page == 1
    z = win.view.zoom
    win.act_zoom_in.trigger()
    assert win.view.zoom == pytest.approx(z * 1.25)
    win.act_fit_page.trigger()
    assert win.view._base is not None
    assert win.settings.recent_pdfs and win.settings.recent_pdfs[0].endswith("paper.pdf")


def test_zoom_renders_crisp_detail(win, paper):
    path, truth = paper
    win.open_pdf(path)
    win.view.show_page(1)
    win.view.set_zoom(10)
    win.view._update_detail()
    img, rect, scale = win.view._detail
    assert scale == pytest.approx(min(10 * win.view.devicePixelRatioF(), 8))
    assert not rect.isEmpty() and img.width() > 0


# ---------------------------------------------------------------------- digitizing
def test_box_calibrate_and_values(win, paper, qapp):
    path, truth = paper
    win.open_pdf(path)
    fig = digitize(win, truth)
    assert fig.label == "Fig. 3"
    assert fig.caption == CAPTION
    assert fig.calibration.problem() == ""
    a, b = fig.series
    for (x, y), (dx, dy) in zip(SERIES["A"], fig.data(a)):
        assert dx == pytest.approx(x, abs=1e-6) and dy == pytest.approx(y, abs=1e-6)
    assert [round(v[0], 6) for v in fig.data(b)] == [10, 20, 30, 40]
    # the panel shows the active series (B) live, sorted by x
    panel = win.panel
    assert panel.data_table.rowCount() == 4
    assert panel.data_table.item(0, 0).text() == "10" and panel.data_table.item(0, 1).text() == "70"
    win.editor.set_figure_text(fig, "x_title", "Strain")
    win.editor.set_figure_text(fig, "x_unit", "%")
    assert panel.data_table.horizontalHeaderItem(0).text() == "Strain (%)"
    text = panel.copy_data()
    assert text.splitlines()[0] == "Strain (%)\tY" and text.splitlines()[1] == "10\t70"
    assert qapp.clipboard().text() == text
    assert "✓" in panel.status.text() or "calibrated" in panel.status.text()
    # the tree lists the figure under its page
    assert panel.tree.topLevelItem(0).text(0) == "Page 2"
    assert "9 points" in panel.tree.topLevelItem(0).child(0).text(0)
    # overlay lines exist for a calibrated figure
    assert win.view.items_for(fig).overlay
    assert win.editor.is_dirty and win.isWindowModified()


def test_value_suggested_from_tick_label(win, paper):
    path, truth = paper
    win.open_pdf(path)
    win.view.show_page(1)
    from PySide6.QtCore import QPointF

    assert win.view.suggest_value(QPointF(*truth["x_ticks"][20]), "x") == "20"
    assert win.view.suggest_value(QPointF(*truth["y_ticks"][80]), "y") == "80"


def test_log_scale_from_panel(win, paper):
    path, truth = paper
    win.open_pdf(path)
    view = win.view
    view.show_page(1)
    fig = view.add_figure_box(Rect(*truth["figure_box"]))
    view.place_calibration_point("x1", truth["x_ticks"][0], 0)
    view.place_calibration_point("x2", truth["x_ticks"][50], 50)
    view.place_calibration_point("y1", truth["y_ticks"][0], 1)
    view.place_calibration_point("y2", truth["y_ticks"][120], 1000)
    view.add_point(truth["y_ticks"][60])
    win.panel.log_y.setChecked(True)
    assert fig.calibration.y_scale == "log"
    assert fig.data(fig.series[0])[0][1] == pytest.approx(10 ** 1.5)
    # editing a calibration value in the table
    item = win.panel.cal_table.item(3, 2)
    item.setText("10^4")
    assert fig.calibration.y2.value == 10000
    item.setText("not a number")
    assert fig.calibration.y2.value == 10000 and "isn't a number" in win.panel.cal_status.text()


def test_undo_redo_via_actions(win, paper):
    path, truth = paper
    win.open_pdf(path)
    fig = digitize(win, truth)
    b = fig.series[1]
    assert len(b.points) == 4
    win.act_undo.trigger()
    assert len(b.points) == 3
    win.act_redo.trigger()
    assert len(b.points) == 4
    # delete selected points (Edit menu), then undo
    win.view.set_selection([(fig, b, b.points[0]), (fig, b, b.points[1])])
    win.act_delete.trigger()
    assert len(b.points) == 2
    win.act_undo.trigger()
    assert len(b.points) == 4
    # arrow-key nudge of the selection is one undo step
    p = b.points[0]
    x0 = p.x
    win.view.set_selection([(fig, b, p)])
    win.view.setFocus()
    for _ in range(3):
        QTest.keyClick(win.view, Qt.Key.Key_Right)
    QTest.keyClick(win.view, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    assert p.x == pytest.approx(x0 + 1.3)
    win.act_undo.trigger()
    assert p.x == pytest.approx(x0)
    # delete-points mode
    assert win.view.delete_point_at((b.points[0].x + 0.5, b.points[0].y))
    assert len(b.points) == 3
    # deleting the figure is undoable too
    win.act_delete_figure.trigger()
    assert win.editor.project.figures == []
    win.act_undo.trigger()
    assert win.editor.project.figures == [fig]


def test_point_outside_figure_is_refused(win, paper):
    path, truth = paper
    win.open_pdf(path)
    win.view.show_page(1)
    win.view.add_figure_box(Rect(*truth["figure_box"]))
    assert win.view.add_point((431, 323)) is None


# ---------------------------------------------------------------------- real mouse events
def _vp(view, x, y) -> QPoint:
    p = view.mapFromScene(x, y)
    return QPoint(p.x(), p.y())


def test_mouse_workflow_through_viewport(win, paper, qapp):
    """Draw the box, calibrate and add points with QTest mouse events, like a user."""
    path, truth = paper
    win.open_pdf(path)
    view = win.view
    view.show_page(1)
    view.fit_page()
    qapp.processEvents()
    vp = view.viewport()

    win.mode_actions[Mode.BOX].trigger()
    x0, y0, x1, y1 = truth["figure_box"]
    QTest.mousePress(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, _vp(view, x0, y0))
    QTest.mouseMove(vp, _vp(view, (x0 + x1) / 2, (y0 + y1) / 2))
    QTest.mouseMove(vp, _vp(view, x1, y1))
    QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, _vp(view, x1, y1))
    figs = win.editor.project.figures
    assert len(figs) == 1
    fig = figs[0]
    assert fig.rect.x0 == pytest.approx(x0, abs=2) and fig.rect.y1 == pytest.approx(y1, abs=2)
    assert view.mode == Mode.CALIBRATE          # moves on to calibration by itself

    asked = []
    values = {"x1": 0, "x2": 50, "y1": 0, "y2": 120}

    def prompt(name, suggestion):
        asked.append((name, suggestion))
        return values[name]

    view.value_prompt = prompt
    for key, v in (("x_ticks", 0), ("x_ticks", 50), ("y_ticks", 0), ("y_ticks", 120)):
        QTest.mouseClick(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, _vp(view, *truth[key][v]))
    assert [a[0] for a in asked] == ["x1", "x2", "y1", "y2"]
    assert asked[1][1] == "50"                  # tick label read from the PDF
    assert fig.calibration.problem() == ""
    assert view.mode == Mode.POINTS

    for _x, _y, px, py in truth["series"]["A"]:
        QTest.mouseClick(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, _vp(view, px, py))
    data = fig.data(fig.series[0])
    assert len(data) == 5
    tol = 1.5 / view.zoom  # a click lands on a whole screen pixel
    for (x, y), (dx, dy) in zip(SERIES["A"], data):
        assert dx == pytest.approx(x, abs=tol * 50 / 350 * 3) and dy == pytest.approx(y, abs=tol * 120 / 220 * 3)

    # drag a point to a new place
    p = fig.series[0].points[0]
    start = _vp(view, p.x, p.y)
    end = start + QPoint(0, -20)
    QTest.mousePress(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    QTest.mouseMove(vp, start + QPoint(0, -10))
    QTest.mouseMove(vp, end)
    QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end)
    assert len(fig.series[0].points) == 5
    assert p.y == pytest.approx(view.mapToScene(end).y(), abs=0.01)
    assert view.loupe.isVisible()

    # delete mode: click on a point
    win.mode_actions[Mode.DELETE].trigger()
    q = fig.series[0].points[-1]
    QTest.mouseClick(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, _vp(view, q.x, q.y))
    assert len(fig.series[0].points) == 4


# ---------------------------------------------------------------------- files
def test_save_and_reopen_identical(win, paper, tmp_path, dialogs):
    path, truth = paper
    win.open_pdf(path)
    fig = digitize(win, truth)
    win.editor.set_figure_text(fig, "y_title", "Stress")
    target = tmp_path / "projects" / "gels"
    assert win.save_project_as(target)
    saved = target.with_suffix(".figlift")
    assert saved.is_file() and win.project_path == saved
    assert not win.editor.is_dirty and not win.isWindowModified()
    before = [f.to_dict() for f in win.editor.project.figures]

    assert win.open_pdf(path)          # a different "document" (same paper; offers the project)
    assert dialogs.kinds()[-1] == "question"
    assert win.project_path == saved   # answered Yes (default) -> project opened
    after = [f.to_dict() for f in win.editor.project.figures]
    assert after == before
    assert win.editor.current_figure.id == fig.id
    assert not win.editor.is_dirty


def test_reopen_finds_moved_pdf(win, paper, tmp_path):
    path, truth = paper
    win.open_pdf(path)
    digitize(win, truth)
    proj_dir = tmp_path / "elsewhere"
    proj_dir.mkdir()
    win.save_project_as(proj_dir / "p.figlift")
    win.editor.mark_saved()
    moved = proj_dir / "renamed paper.pdf"
    # Windows can't move a file another program has open, so let go of the PDF first (as after a restart)
    win.view.set_document(None)
    win.doc.close()
    win.doc = None
    shutil.move(str(path), moved)
    win.settings.recent_pdfs = []
    assert win.open_project(proj_dir / "p.figlift")
    assert win.editor.project.pdf_path == str(moved.resolve())
    assert win.editor.is_dirty          # new location not saved yet
    assert len(win.editor.project.figures) == 1


def test_open_other_file_asks_to_save(win, paper, dialogs):
    from PySide6.QtWidgets import QMessageBox

    path, truth = paper
    win.open_pdf(path)
    digitize(win, truth)
    dialogs.answer = QMessageBox.StandardButton.Cancel
    assert not win.open_pdf(path)
    assert win.editor.project.figures   # nothing lost
    dialogs.answer = QMessageBox.StandardButton.Discard
    assert win.open_pdf(path)
    assert win.editor.project.figures == []


def test_export_excel(win, paper, tmp_path, dialogs):
    openpyxl = pytest.importorskip("openpyxl")
    try:
        from figlift.core import export_xlsx  # noqa: F401
    except ImportError:
        pytest.skip("export_xlsx not available yet")
    path, truth = paper
    win.open_pdf(path)
    digitize(win, truth)
    # a second figure without calibration is skipped
    win.view.add_figure_box(Rect(10, 10, 100, 60))
    out = win.export_excel(tmp_path / "out", open_after=False)
    assert out is not None and out.suffix == ".xlsx" and out.is_file()
    wb = openpyxl.load_workbook(out)
    assert len(wb.sheetnames) == 2 and "Metadata" in wb.sheetnames
    csv = win.export_csv(tmp_path / "fig.csv")
    assert csv is None  # the selected (second) figure isn't calibrated
    assert dialogs.kinds()[-1] == "warning"
    win.editor.select_figure(win.editor.project.figures[0])
    csv = win.export_csv(tmp_path / "fig.csv")
    assert csv is not None and csv.is_file()


def test_export_without_calibration_warns(win, paper, dialogs):
    path, truth = paper
    win.open_pdf(path)
    win.view.show_page(1)
    win.view.add_figure_box(Rect(*truth["figure_box"]))
    assert win.export_excel("unused.xlsx", open_after=False) is None
    assert dialogs.kinds() == ["warning"]


# ---------------------------------------------------------------------- misc window features
def test_settings_dialog_saves(win, tmp_path, qapp):
    from figlift import settings
    from figlift.gui.settings_dialog import SettingsDialog

    dlg = SettingsDialog(win.settings, win)
    dlg.projects.edit.setText(str(tmp_path / "MyProjects"))
    dlg.check_updates.setChecked(False)
    dlg.accept()
    assert dlg.result_settings is not None
    loaded = settings.load()
    assert loaded.check_updates is False
    assert settings.Settings(projects_dir=loaded.projects_dir).projects_path() == tmp_path / "MyProjects"


def test_restart_args_and_drop_filter(win, paper):
    from PySide6.QtCore import QMimeData, QUrl

    path, _truth = paper
    assert win.restart_args() == ["-m", "figlift"]
    win.open_pdf(path)
    assert win.restart_args() == ["-m", "figlift", str(path.resolve())]

    class Ev:
        def __init__(self, urls):
            self.md = QMimeData()
            self.md.setUrls([QUrl.fromLocalFile(u) for u in urls])

        def mimeData(self):
            return self.md

    assert win._dropped_file(Ev([str(path)])) == path
    assert win._dropped_file(Ev([str(path.with_suffix(".txt"))])) is None


def test_help_and_about(win, dialogs, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)
    win.show_help()
    win.show_about()
    about = [t for k, t in dialogs.calls if k == "about"][0]
    assert "AGPL" in about and "github.com/brandonbtm29/FigLift" in about


# ---------------------------------------------------------------------- app entry, updates, restart
def test_main_opens_file_from_command_line(qapp, paper, monkeypatch, dialogs):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from figlift import crash_log
    from figlift.gui import app as app_mod
    from figlift.gui.main_window import MainWindow

    path, _truth = paper
    monkeypatch.setattr(crash_log, "setup", lambda *a, **k: None)  # keep tests out of the real log folder
    seen = {}

    def close_all():
        for w in QApplication.topLevelWidgets():
            if isinstance(w, MainWindow):
                seen["title"] = w.windowTitle()
                w.close()
        qapp.quit()

    QTimer.singleShot(300, close_all)
    assert app_mod.main([str(path)]) == 0
    assert seen["title"].startswith("FigLift – paper.pdf")


def test_startup_update_check_shows_link(win, qapp, monkeypatch):
    calls = []

    def fake_check(*a, **k):
        calls.append(k)
        return updater.UpdateInfo(__version__, latest="9.9.9", notes="## 9.9.9\n- new")

    monkeypatch.setattr(updater, "check", fake_check)
    win.start_update_check()
    worker = win._update_worker
    assert worker is not None
    worker.join(5)
    assert not worker.is_alive()
    for _ in range(20):
        qapp.processEvents()
        if win._update_worker is None:
            break
    assert calls and win._update_info.latest == "9.9.9"
    assert not win.update_link.isHidden() and "9.9.9" in win.update_link.text()
    assert win.act_update.text() == "Update to v9.9.9"


def test_restart_after_update(win, paper, monkeypatch):
    import sys

    from PySide6.QtCore import QProcess

    path, _truth = paper
    win.open_pdf(path)
    started = []
    monkeypatch.setattr(QProcess, "startDetached", staticmethod(lambda *a: started.append(a) or (True, 1)))
    monkeypatch.setattr("PySide6.QtWidgets.QApplication.quit", staticmethod(lambda: None))
    win.restart_app()
    assert started and started[0][0] == sys.executable
    assert started[0][1] == ["-m", "figlift", str(path.resolve())]


def test_restart_opens_the_mac_app_again(win, paper, tmp_path, monkeypatch):
    import sys

    from PySide6.QtCore import QProcess

    path, _truth = paper
    win.open_pdf(path)
    started = []
    monkeypatch.setattr(QProcess, "startDetached", staticmethod(lambda *a: started.append(a) or (True, 1)))
    monkeypatch.setattr("PySide6.QtWidgets.QApplication.quit", staticmethod(lambda: None))
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("APP_BUNDLE_PATH", str(tmp_path))
    win.restart_app()
    assert started == [("/usr/bin/open", ["-n", str(tmp_path), "--args", str(path.resolve())])]


# ---------------------------------------------------------------------- box editing, panel edits
def test_resize_box_with_handle(win, paper, qapp):
    path, truth = paper
    win.open_pdf(path)
    view = win.view
    view.show_page(1)
    view.fit_page()
    fig = view.add_figure_box(Rect(*truth["figure_box"]))
    win.mode_actions[Mode.SELECT].trigger()
    qapp.processEvents()
    vp = view.viewport()
    r = fig.rect
    start = _vp(view, r.x1, r.y1)
    end = start + QPoint(30, 20)
    QTest.mousePress(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    QTest.mouseMove(vp, start + QPoint(10, 10))
    QTest.mouseMove(vp, end)
    QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end)
    moved = view.mapToScene(end).x() - view.mapToScene(start).x()
    assert fig.rect.x1 == pytest.approx(truth["figure_box"][2] + moved, abs=0.01)
    assert fig.rect.x0 == pytest.approx(truth["figure_box"][0])
    win.act_undo.trigger()
    assert fig.rect.x1 == pytest.approx(truth["figure_box"][2])


def test_panel_edits_series_and_fields(win, paper):
    path, truth = paper
    win.open_pdf(path)
    fig = digitize(win, truth)
    panel = win.panel
    panel.show_tab("data")
    # rename the active (second) series in the table
    panel.series_table.item(1, 1).setText("Gel B (dry)")
    assert fig.series[1].name == "Gel B (dry)"
    # pick the first series: it becomes active and the data table follows
    panel.series_table.selectRow(0)
    assert win.editor.active_series(fig) is fig.series[0]
    assert panel.data_table.rowCount() == 5
    # marker combo
    combo = panel.series_table.cellWidget(0, 2)
    combo.setCurrentText("diamond")
    assert fig.series[0].marker == "diamond"
    # text fields commit on editing finished
    panel.label_edit.setText("Fig. 3a")
    panel.label_edit.editingFinished.emit()
    assert fig.label == "Fig. 3a"
    win.act_undo.trigger()
    assert fig.label == "Fig. 3"
    # add / delete series buttons
    panel.add_series_btn.click()
    assert len(fig.series) == 3 and win.editor.active_series(fig) is fig.series[2]
    panel.remove_series_btn.click()
    assert len(fig.series) == 2
