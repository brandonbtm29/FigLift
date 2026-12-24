"""FigLift's main window: menus, toolbar, page canvas, figure panel, status bar, files and updates.

Workflow: Open PDF -> go to the page -> Draw figure box -> Calibrate (X1, X2, Y1, Y2) -> Add points
(one or more series) -> check the overlay -> name axes and series -> Export to Excel. Projects are saved
as ``.figlift`` files (see ``core/project_io.py``).

Every dialog that asks the user something lives in a small method here, and the file operations take
an optional path (``open_pdf(path)``, ``save_project_as(path)``, ``export_excel(path)``) so tests and
scripts can run them without dialogs.
"""

from __future__ import annotations

import html
import json
import logging
import math
import os
import re
import sys
import threading
from pathlib import Path

from PySide6.QtCore import (
    QByteArray,
    QObject,
    QPointF,
    QProcess,
    QRectF,
    QSettings,
    QSize,
    Qt,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QDesktopServices,
    QIcon,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import __version__, settings, updater
from ..core.model import Project
from ..pdf.document import PdfDocument, sha256
from .editor import Editor
from .figure_panel import FigurePanel
from .page_view import Mode, PageView
from .settings_dialog import SettingsDialog, log_folder, open_folder

log = logging.getLogger(__name__)

RESOURCES = Path(__file__).parent / "resources"
GITHUB_URL = "https://github.com/brandonbtm29/FigLift"
PDF_FILTER = "PDF files (*.pdf)"
PROJECT_EXT = ".figlift"
PROJECT_FILTER = "FigLift projects (*.figlift)"
ICON_INK = QColor("#37474f")

MODE_ACTIONS = [  # mode, text, shortcut, tooltip
    (Mode.SELECT, "Select", "V", "Select and move figure boxes, points and markers; drag to pan"),
    (Mode.BOX, "Draw figure box", "B", "Drag a box around a plot to start digitizing it"),
    (Mode.CALIBRATE, "Calibrate", "C", "Click two labeled ticks on each axis and type their values"),
    (Mode.POINTS, "Add points", "A", "Click on the data to add points to the active series"),
    (Mode.TRACE, "Trace curve", "T", "Click on a curve or marker to trace it automatically (Auto tab)"),
    (Mode.DELETE, "Delete points", "D", "Click a point to delete it"),
]

HOW_TO = """
<h3>Digitizing a figure</h3>
<ol>
<li><b>Open PDF…</b> and go to the page with the figure (Page Up / Page Down, or the page box).</li>
<li><b>Draw figure box</b>: drag a box around one plot, including its axis numbers.
    The caption is read from the PDF.</li>
<li><b>Calibrate</b>: click a labeled tick on the x-axis and type its value (X1), then a second x tick
    far from the first (X2). Do the same on the y-axis (Y1, Y2). Tick Log x-axis / Log y-axis in the
    <i>Axes</i> tab for log scales. Values like <code>1e-3</code>, <code>10^3</code> or <code>0,1</code> work.</li>
<li><b>Add points</b>: click on the data. The magnifier helps you hit the exact spot. Drag a point to
    move it, use the arrow keys to nudge it (Shift for bigger steps).</li>
<li>For another curve, click <b>Add series</b> in the <i>Series &amp; data</i> tab; the highlighted series
    gets the new points.</li>
<li>Check the overlay: the light lines must sit on the figure's own axes and ticks.</li>
<li>Name the axes (and units) in the <i>Details</i> tab and the series in <i>Series &amp; data</i>.</li>
<li><b>Export to Excel…</b> writes one sheet per figure with a chart, plus a metadata sheet.
    <b>Save project</b> keeps your work to continue later.</li>
</ol>
<h3>Automatic extraction (Auto tab)</h3>
<ul>
<li><b>Read axes from the PDF</b> reads the numbers printed on the axes (figures drawn in the PDF, not
    pasted in as images). The proposed X1..Y2 appear as dashed markers: <b>Apply</b> or <b>Discard</b>.</li>
<li><b>Find series</b> reads every curve and set of markers from the PDF's drawing; for an image figure
    it traces the picture instead. <b>Trace curve</b> (T): click on one curve to trace just that colour.
    Kind, colour tolerance and point spacing are in the Auto tab.</li>
<li>What is found is shown dashed on the page; hover a row to pick it out. Untick what isn't data,
    rename the rest, then <b>Add selected to figure</b> (one Ctrl+Z undoes it). Check the result and fix
    any point by hand, as with clicked points.</li>
</ul>
<p><b>Filled points</b> are drawn hollow and shown in grey italics: where two curves cross, the hidden
stretch can't be read, so it is bridged with a straight line between the nearest clear points. They are
an interpolation, not a reading; the export marks them. Drag one to place it yourself.</p>
<p><b>Navigating:</b> Ctrl + mouse wheel zooms, middle-drag or Space + drag pans.
Ctrl+Z undoes any change.</p>
"""


# ====================================================================== icons
def app_icon() -> QIcon:
    icon = QIcon()
    for name in ("figlift_256.png", "figlift_1024.png"):
        p = RESOURCES / name
        if p.is_file():
            icon.addFile(str(p))
    return icon


def _draw_icon(name: str, p: QPainter) -> None:
    """Simple line icons on a 24x24 grid."""
    pen = QPen(ICON_INK, 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    accent = QColor("#1565C0")
    if name == "open":
        path = QPainterPath()
        path.moveTo(3, 19)
        path.lineTo(3, 6)
        path.lineTo(9, 6)
        path.lineTo(11, 8)
        path.lineTo(19, 8)
        path.lineTo(19, 11)
        p.drawPath(path)
        path = QPainterPath()
        path.moveTo(3, 19)
        path.lineTo(6.5, 11)
        path.lineTo(22, 11)
        path.lineTo(18.5, 19)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "save":
        p.drawRoundedRect(QRectF(4, 4, 16, 16), 2, 2)
        p.drawRect(QRectF(8, 4, 8, 5))
        p.drawRect(QRectF(7.5, 13, 9, 7))
    elif name in ("prev", "next"):
        path = QPainterPath()
        if name == "prev":
            path.moveTo(14.5, 6)
            path.lineTo(8.5, 12)
            path.lineTo(14.5, 18)
        else:
            path.moveTo(9.5, 6)
            path.lineTo(15.5, 12)
            path.lineTo(9.5, 18)
        p.setPen(QPen(ICON_INK, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(path)
    elif name in ("zoom_in", "zoom_out"):
        p.drawEllipse(QPointF(10, 10), 6, 6)
        p.drawLine(QPointF(14.5, 14.5), QPointF(20, 20))
        p.drawLine(QPointF(7, 10), QPointF(13, 10))
        if name == "zoom_in":
            p.drawLine(QPointF(10, 7), QPointF(10, 13))
    elif name == "fit_page":
        p.drawRect(QRectF(7, 4, 10, 16))
        for x0, y0, dx, dy in ((3, 3, 1, 1), (21, 3, -1, 1), (3, 21, 1, -1), (21, 21, -1, -1)):
            p.drawLine(QPointF(x0, y0), QPointF(x0 + 3 * dx, y0))
            p.drawLine(QPointF(x0, y0), QPointF(x0, y0 + 3 * dy))
    elif name == "fit_figure":
        p.drawLine(QPointF(6, 5), QPointF(6, 18))
        p.drawLine(QPointF(6, 18), QPointF(19, 18))
        p.setBrush(ICON_INK)
        for x, y in ((9.5, 14), (12.5, 11), (16, 8)):
            p.drawEllipse(QPointF(x, y), 1.3, 1.3)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(accent, 1.4, Qt.PenStyle.DashLine))
        p.drawRect(QRectF(2.5, 2.5, 19, 19))
    elif name == "select":
        path = QPainterPath()
        path.moveTo(6, 3)
        path.lineTo(6, 19)
        path.lineTo(10, 15)
        path.lineTo(13, 21)
        path.lineTo(15.5, 20)
        path.lineTo(12.5, 14)
        path.lineTo(18, 14)
        path.closeSubpath()
        p.setBrush(QColor("white"))
        p.drawPath(path)
    elif name == "box":
        p.setPen(QPen(accent, 1.8, Qt.PenStyle.DashLine))
        p.drawRect(QRectF(4, 5, 16, 14))
        p.setPen(pen)
        p.drawLine(QPointF(8, 8), QPointF(8, 16))
        p.drawLine(QPointF(8, 16), QPointF(17, 16))
    elif name == "calibrate":
        p.setPen(QPen(QColor("#C2185B"), 1.8))
        p.drawEllipse(QPointF(12, 12), 5, 5)
        for a, b in (((12, 2), (12, 8)), ((12, 16), (12, 22)), ((2, 12), (8, 12)), ((16, 12), (22, 12))):
            p.drawLine(QPointF(*a), QPointF(*b))
    elif name == "points":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#0072B2"))
        for x, y in ((5, 18), (9, 14), (13, 12)):
            p.drawEllipse(QPointF(x, y), 2.3, 2.3)
        p.setPen(QPen(accent, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(18, 3), QPointF(18, 11))
        p.drawLine(QPointF(14, 7), QPointF(22, 7))
    elif name == "trace":
        # magic wand: a stick with a sparkle at its tip
        p.setPen(QPen(ICON_INK, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(4, 20), QPointF(13.5, 10.5))
        p.setPen(QPen(accent, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for a, b in (((17, 3), (17, 8)), ((14.5, 5.5), (19.5, 5.5)), ((21, 10), (21, 13)),
                     ((19.5, 11.5), (22.5, 11.5)), ((11, 3), (11, 5)), ((10, 4), (12, 4))):
            p.drawLine(QPointF(*a), QPointF(*b))
        p.setPen(QPen(QColor("#D55E00"), 1.4, Qt.PenStyle.DashLine))
        path = QPainterPath()
        path.moveTo(15, 21)
        path.cubicTo(17, 16, 19, 18, 22, 15)
        p.drawPath(path)
    elif name == "delete":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#0072B2"))
        p.drawEllipse(QPointF(8, 15), 3, 3)
        p.setPen(QPen(QColor("#c62828"), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(14, 4), QPointF(21, 11))
        p.drawLine(QPointF(21, 4), QPointF(14, 11))
    elif name == "export":
        p.setPen(QPen(QColor("#2e7d32"), 1.8))
        p.drawRoundedRect(QRectF(3, 4, 13, 16), 1.5, 1.5)
        p.drawLine(QPointF(3, 9), QPointF(16, 9))
        p.drawLine(QPointF(3, 14), QPointF(16, 14))
        p.drawLine(QPointF(9, 4), QPointF(9, 20))
        p.setPen(QPen(ICON_INK, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawLine(QPointF(13, 16), QPointF(21, 16))
        path = QPainterPath()
        path.moveTo(18, 13)
        path.lineTo(21, 16)
        path.lineTo(18, 19)
        p.drawPath(path)
    elif name == "update":
        p.setPen(QPen(accent, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawArc(QRectF(4, 4, 16, 16), 30 * 16, 280 * 16)
        path = QPainterPath()
        path.moveTo(19.5, 3.5)
        path.lineTo(19.5, 8.5)
        path.lineTo(14.5, 8.5)
        p.drawPath(path)


def make_icon(name: str) -> QIcon:
    icon = QIcon()
    for size in (24, 48):
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.scale(size / 24, size / 24)
        _draw_icon(name, p)
        p.end()
        icon.addPixmap(pm)
    return icon


def _window_state() -> QSettings:
    """Window geometry and splitter positions. Normally Qt's per-user store; next to settings.json when
    FIGLIFT_SETTINGS_DIR is set (tests, portable setups), so tests never touch the real store."""
    if os.environ.get(settings.ENV_SETTINGS_DIR, "").strip():
        folder = settings.settings_dir()
        folder.mkdir(parents=True, exist_ok=True)
        return QSettings(str(folder / "window.ini"), QSettings.Format.IniFormat)
    return QSettings("FigLift", "FigLift")


def _safe_filename(text: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "_", text).strip(" .") or "figure"


# ====================================================================== examples
EXAMPLE_NOTE_MAX_BYTES = 2_000_000   # read a project's notes for its tooltip only if the file is this small


def list_examples(folder: Path) -> list[tuple[Path, str]]:
    """The ``.figlift`` projects in the examples folder (not its subfolders), sorted by name, each with a
    short description: the first line of the project's notes, or "" when it has none or can't be read."""
    try:
        files = [p for p in Path(folder).expanduser().iterdir()
                 if p.suffix.lower() == PROJECT_EXT and p.is_file() and not p.name.startswith(".")]
    except OSError:
        return []
    out = []
    for p in sorted(files, key=lambda p: p.stem.casefold()):
        note = ""
        try:
            if p.stat().st_size <= EXAMPLE_NOTE_MAX_BYTES:
                data = json.loads(p.read_text(encoding="utf-8"))
                notes = data.get("notes", "") if isinstance(data, dict) else ""
                note = next((ln.strip() for ln in str(notes or "").splitlines() if ln.strip()), "")
        except (OSError, ValueError):
            note = ""
        out.append((p, note))
    return out


# ====================================================================== welcome screen
class WelcomePage(QWidget):
    """Shown while no PDF is open: what to do, the recent files and the example projects."""

    def __init__(self, window: MainWindow):
        super().__init__()
        self.window_ = window
        outer = QVBoxLayout(self)
        outer.addStretch(2)
        box = QVBoxLayout()
        box.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(app_icon().pixmap(96, 96))
        logo.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        box.addWidget(logo)
        title = QLabel("<span style='font-size:22pt; font-weight:600'>FigLift</span>")
        title.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        box.addWidget(title)
        sub = QLabel("Lift data out of figures in research PDFs. Everything stays on this computer.")
        sub.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        sub.setStyleSheet("color:#5f6368")
        box.addWidget(sub)
        row = QHBoxLayout()
        row.addStretch(1)
        b1 = QPushButton("Open PDF…")
        b1.setDefault(True)
        b1.setMinimumWidth(140)
        b1.clicked.connect(lambda: window.open_pdf())
        b2 = QPushButton("Open project…")
        b2.setMinimumWidth(140)
        b2.clicked.connect(lambda: window.open_project())
        row.addWidget(b1)
        row.addWidget(b2)
        row.addStretch(1)
        box.addLayout(row)
        drop = QLabel("or drop a PDF or .figlift file here")
        drop.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        drop.setStyleSheet("color:#80868b")
        box.addWidget(drop)
        self.recent = QLabel()
        self.recent.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.recent.setTextFormat(Qt.TextFormat.RichText)
        self.recent.linkActivated.connect(self._open_recent)
        self._recent_paths: list[Path] = []
        box.addSpacing(14)
        box.addWidget(self.recent)
        self.examples = QLabel()
        self.examples.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.examples.setTextFormat(Qt.TextFormat.RichText)
        self.examples.setWordWrap(True)
        self.examples.linkActivated.connect(self._open_example)
        self._example_paths: list[Path] = []
        box.addSpacing(6)
        box.addWidget(self.examples)
        outer.addLayout(box)
        outer.addStretch(3)
        self.refresh()

    def showEvent(self, ev):
        self.refresh()  # examples may have arrived meanwhile (synced folder)
        super().showEvent(ev)

    def refresh(self):
        s = self.window_.settings
        entries = []
        self._recent_paths = []
        for p in (s.recent_projects[:4] + s.recent_pdfs[:4]):
            full = Path(os.path.expanduser(p))
            if full.is_file():
                # the link carries an index, not the path: Qt doesn't decode entities in href, so a name
                # like "O'Brien 2020.pdf" would break the link
                entries.append(f"<a href='{len(self._recent_paths)}'>{html.escape(full.name)}</a>")
                self._recent_paths.append(full)
        self.recent.setText("<b>Recent</b><br>" + "<br>".join(entries) if entries else "")
        self._example_paths = []
        lines = []
        for p, note in list_examples(s.examples_path()):
            text = f"<a href='{len(self._example_paths)}'>{html.escape(p.stem)}</a>"
            if note:
                short = note if len(note) <= 70 else note[:69].rstrip() + "…"
                text += f" <span style='color:#80868b'>– {html.escape(short)}</span>"
            lines.append(text)
            self._example_paths.append(p)
        self.examples.setText("<b>Examples</b><br>" + "<br>".join(lines) if lines else "")
        self.examples.setVisible(bool(lines))

    def _open_recent(self, href: str) -> None:
        try:
            path = self._recent_paths[int(href)]
        except (ValueError, IndexError):
            return
        self.window_.open_path(path)

    def _open_example(self, href: str) -> None:
        try:
            path = self._example_paths[int(href)]
        except (ValueError, IndexError):
            return
        self.window_.open_project(path)


# ====================================================================== main window
class _UpdateBridge(QObject):
    """Carries the background update-check result to the GUI thread."""

    done = Signal(object)


class MainWindow(QMainWindow):
    def __init__(self, check_updates: bool = False):
        super().__init__()
        self.settings = settings.load()
        self.editor = Editor(self)
        self.doc: PdfDocument | None = None
        self.project_path: Path | None = None
        self._update_info: updater.UpdateInfo | None = None
        self._update_worker = None
        self._restarting = False

        self.setWindowIcon(app_icon())
        self.resize(1400, 900)
        self.setAcceptDrops(True)

        self.view = PageView(self.editor, base_scale=self.settings.render_scale)
        self.welcome = WelcomePage(self)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.welcome)
        self.stack.addWidget(self.view)
        self.setCentralWidget(self.stack)

        self.panel = FigurePanel(self.editor)
        self.dock = QDockWidget("Figures", self)
        self.dock.setObjectName("figureDock")
        self.dock.setWidget(self.panel)
        self.dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable
                              | QDockWidget.DockWidgetFeature.DockWidgetClosable)
        self.dock.setTitleBarWidget(QWidget())  # the panel has its own headings; View menu shows/hides it
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.resizeDocks([self.dock], [400], Qt.Orientation.Horizontal)

        self._make_actions()
        self._make_menus()
        self._make_toolbar()
        self._make_statusbar()

        self.view.pageChanged.connect(self._page_changed)
        self.view.zoomChanged.connect(self._zoom_changed)
        self.view.modeChanged.connect(self._mode_changed)
        self.view.hintChanged.connect(self.hint_label.setText)
        self.view.message.connect(lambda m: self.statusBar().showMessage(m, 5000))
        self.view.cursorMoved.connect(self._cursor_moved)
        self.panel.figureActivated.connect(self.show_figure)
        self.panel.recalibrateRequested.connect(self.recalibrate)
        auto = self.panel.auto
        auto.document_path = lambda: str(self.doc.path) if self.doc is not None else None
        auto.labels.set_ai(self.settings.ai)
        auto.previewChanged.connect(self.view.set_preview)
        auto.traceModeRequested.connect(self._trace_requested)
        auto.message.connect(lambda m: self.statusBar().showMessage(m, 5000))
        self.view.traceClicked.connect(auto.trace_at)
        self.editor.dirtyChanged.connect(lambda _d: self._update_title())
        self.editor.currentChanged.connect(self._update_actions)
        self.editor.figuresChanged.connect(self._update_actions)

        self._restore_window_state()
        self.dock.setVisible(False)  # shown once a PDF is open
        self._update_title()
        self._update_actions()
        self.view.set_mode(Mode.SELECT)

        if check_updates:
            QTimer.singleShot(1500, self.start_update_check)

    # ================================================================== actions & menus
    def _act(self, text: str, slot=None, shortcut=None, icon: str | None = None, tip: str = "",
             checkable: bool = False) -> QAction:
        a = QAction(text, self)
        if icon:
            a.setIcon(make_icon(icon))
        if shortcut:
            if isinstance(shortcut, (list, tuple)):
                a.setShortcuts([QKeySequence(s) for s in shortcut])
            else:
                a.setShortcut(QKeySequence(shortcut))
        if tip:
            a.setToolTip(tip)
            a.setStatusTip(tip)
        a.setCheckable(checkable)
        if slot is not None:
            a.triggered.connect(lambda checked=False, f=slot: f())
        return a

    def _make_actions(self):
        A = self._act
        self.act_open_pdf = A("Open PDF…", self.open_pdf, QKeySequence.StandardKey.Open, "open",
                              "Open a research paper (PDF)")
        self.act_open_project = A("Open project…", self.open_project, "Ctrl+Shift+O", None,
                                  "Open a saved FigLift project")
        self.act_save = A("Save project", self.save_project, QKeySequence.StandardKey.Save, "save",
                          "Save your figures, calibration and points as a .figlift project")
        self.act_save_as = A("Save project as…", self.save_project_as, QKeySequence.StandardKey.SaveAs)
        self.act_export = A("Export to Excel…", self.export_excel, "Ctrl+E", "export",
                            "Export all calibrated figures to an Excel workbook")
        self.act_export_csv = A("Export current figure as CSV…", self.export_csv)
        self.act_settings = A("Settings…", self.open_settings, QKeySequence.StandardKey.Preferences)
        self.act_quit = A("Quit", self.close, QKeySequence.StandardKey.Quit)

        self.act_undo = self.editor.undo_stack.createUndoAction(self, "Undo")
        self.act_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.act_redo = self.editor.undo_stack.createRedoAction(self, "Redo")
        self.act_redo.setShortcuts([QKeySequence.StandardKey.Redo, QKeySequence("Ctrl+Y")])
        self.act_delete = A("Delete selected point(s)", self.delete_selected, QKeySequence.StandardKey.Delete)
        self.act_delete_figure = A("Delete figure", self.delete_figure)
        self.act_add_series = A("Add series", self.add_series, "Ctrl+Shift+N")

        self.act_prev = A("Previous page", self.view.prev_page, None, "prev", "Previous page (Page Up)")
        self.act_next = A("Next page", self.view.next_page, None, "next", "Next page (Page Down)")
        self.act_zoom_in = A("Zoom in", self.view.zoom_in, ["Ctrl++", "Ctrl+="], "zoom_in", "Zoom in (Ctrl+wheel)")
        self.act_zoom_out = A("Zoom out", self.view.zoom_out, "Ctrl+-", "zoom_out", "Zoom out (Ctrl+wheel)")
        self.act_fit_page = A("Fit page", self.view.fit_page, "Ctrl+0", "fit_page", "Show the whole page")
        self.act_fit_figure = A("Fit figure", lambda: self.view.fit_figure(), "F", "fit_figure",
                                "Zoom to the selected figure")
        self.act_overlay = A("Show calibration lines", self._toggle_overlay, "L", None,
                             "Light lines through the calibration, to check it against the figure's axes",
                             checkable=True)
        self.act_overlay.setChecked(True)
        self.act_loupe = A("Magnifier", self._toggle_loupe, "M", None,
                           "Magnified view next to the cursor while calibrating and adding points", checkable=True)
        self.act_loupe.setChecked(True)

        self.mode_group = QActionGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_actions: dict[str, QAction] = {}
        icons = {Mode.SELECT: "select", Mode.BOX: "box", Mode.CALIBRATE: "calibrate", Mode.POINTS: "points",
                 Mode.TRACE: "trace", Mode.DELETE: "delete"}
        for mode, text, key, tip in MODE_ACTIONS:
            a = A(text, lambda m=mode: self.view.set_mode(m), key, icons[mode], f"{tip} ({key})", checkable=True)
            self.mode_group.addAction(a)
            self.mode_actions[mode] = a

        self.act_help = A("How to use FigLift", self.show_help, QKeySequence.StandardKey.HelpContents)
        self.act_check_updates = A("Check for updates…", self.open_update_dialog)
        self.act_update = A("Update", self.open_update_dialog, None, "update",
                            "Check GitHub for a newer FigLift and update")
        self.act_logs = A("Open log folder", lambda: open_folder(log_folder()))
        self.act_about = A("About FigLift", self.show_about)

    def _make_menus(self):
        mb = self.menuBar()
        m = mb.addMenu("&File")
        m.addAction(self.act_open_pdf)
        m.addAction(self.act_open_project)
        self.recent_menu = m.addMenu("Recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        self.examples_menu = m.addMenu("Examples")
        self.examples_menu.setToolTipsVisible(True)
        self.examples_menu.aboutToShow.connect(self._fill_examples_menu)
        m.addSeparator()
        m.addAction(self.act_save)
        m.addAction(self.act_save_as)
        m.addSeparator()
        m.addAction(self.act_export)
        m.addAction(self.act_export_csv)
        m.addSeparator()
        m.addAction(self.act_settings)
        m.addSeparator()
        m.addAction(self.act_quit)

        m = mb.addMenu("&Edit")
        m.addAction(self.act_undo)
        m.addAction(self.act_redo)
        m.addSeparator()
        m.addAction(self.act_delete)
        m.addAction(self.act_delete_figure)
        m.addAction(self.act_add_series)
        m.addSeparator()
        for a in self.mode_actions.values():
            m.addAction(a)

        m = mb.addMenu("&View")
        for a in (self.act_zoom_in, self.act_zoom_out, self.act_fit_page, self.act_fit_figure):
            m.addAction(a)
        m.addSeparator()
        m.addAction(self.act_prev)
        m.addAction(self.act_next)
        m.addSeparator()
        m.addAction(self.act_overlay)
        m.addAction(self.act_loupe)
        m.addAction(self.dock.toggleViewAction())

        m = mb.addMenu("&Help")
        m.addAction(self.act_help)
        m.addSeparator()
        m.addAction(self.act_check_updates)
        m.addAction(self.act_logs)
        m.addSeparator()
        m.addAction(self.act_about)

    def _make_toolbar(self):
        tb = QToolBar("Main toolbar")
        tb.setObjectName("mainToolbar")
        tb.setMovable(False)
        tb.setIconSize(QSize(20, 20))
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)
        self.toolbar = tb

        tb.addAction(self.act_open_pdf)
        tb.addAction(self.act_save)
        tb.addSeparator()
        tb.addAction(self.act_prev)
        self.page_spin = QSpinBox()
        self.page_spin.setRange(1, 1)
        self.page_spin.setKeyboardTracking(False)
        self.page_spin.setToolTip("Page")
        self.page_spin.setMinimumWidth(56)
        self.page_spin.valueChanged.connect(lambda v: self.view.show_page(v - 1))
        tb.addWidget(self.page_spin)
        self.page_total = QLabel(" / 0 ")
        tb.addWidget(self.page_total)
        tb.addAction(self.act_next)
        tb.addSeparator()
        tb.addAction(self.act_zoom_out)
        self.zoom_label = QLabel("100 %")
        self.zoom_label.setMinimumWidth(48)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tb.addWidget(self.zoom_label)
        tb.addAction(self.act_zoom_in)
        tb.addAction(self.act_fit_page)
        tb.addAction(self.act_fit_figure)
        tb.addSeparator()
        for a in self.mode_actions.values():
            tb.addAction(a)
            w = tb.widgetForAction(a)
            if isinstance(w, QToolButton):
                w.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        tb.addSeparator()
        tb.addAction(self.act_export)
        w = tb.widgetForAction(self.act_export)
        if isinstance(w, QToolButton):
            w.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tb.addWidget(spacer)
        tb.addAction(self.act_update)
        w = tb.widgetForAction(self.act_update)
        if isinstance(w, QToolButton):
            w.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

    def _make_statusbar(self):
        sb = self.statusBar()
        self.hint_label = QLabel()
        self.hint_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        sb.addWidget(self.hint_label, 1)
        self.cursor_label = QLabel()
        self.cursor_label.setStyleSheet("color:#5f6368; padding-right:8px")
        sb.addPermanentWidget(self.cursor_label)
        self.update_link = QLabel()
        self.update_link.setTextFormat(Qt.TextFormat.RichText)
        self.update_link.linkActivated.connect(lambda _h: self.open_update_dialog())
        self.update_link.setVisible(False)
        sb.addPermanentWidget(self.update_link)
        self.version_label = QLabel(f"<a href='#' style='color:#5f6368; text-decoration:none'>v{__version__}</a>")
        self.version_label.setTextFormat(Qt.TextFormat.RichText)
        self.version_label.setToolTip("FigLift version. Click to check for updates.")
        self.version_label.linkActivated.connect(lambda _h: self.open_update_dialog())
        sb.addPermanentWidget(self.version_label)

    # ================================================================== state display
    def _update_title(self):
        name = Path(self.doc.path).name if self.doc is not None else ""
        self.setWindowTitle(f"FigLift – {name}[*] – v{__version__}" if name else f"FigLift – v{__version__}[*]")
        self.setWindowModified(self.editor.is_dirty)
        self.setWindowFilePath(str(self.project_path or (self.doc.path if self.doc is not None else "")))

    def _update_actions(self):
        has_doc = self.doc is not None
        fig = self.editor.current_figure
        for a in (self.act_save, self.act_save_as, self.act_export, self.act_prev, self.act_next,
                  self.act_zoom_in, self.act_zoom_out, self.act_fit_page, *self.mode_actions.values()):
            a.setEnabled(has_doc)
        self.page_spin.setEnabled(has_doc)
        self.act_fit_figure.setEnabled(has_doc and fig is not None)
        self.act_export_csv.setEnabled(has_doc and fig is not None)
        self.act_delete_figure.setEnabled(fig is not None)
        self.act_add_series.setEnabled(fig is not None)
        if (self.stack.currentWidget() is self.view) != has_doc:   # opened or closed a PDF
            self.stack.setCurrentWidget(self.view if has_doc else self.welcome)
            self.dock.setVisible(has_doc)

    def _page_changed(self, page: int):
        self.panel.auto.page_shown(page)
        self.page_spin.blockSignals(True)
        self.page_spin.setValue(page + 1)
        self.page_spin.blockSignals(False)
        self.act_prev.setEnabled(self.doc is not None and page > 0)
        self.act_next.setEnabled(self.doc is not None and page < self.view.page_count - 1)

    def _zoom_changed(self, z: float):
        dpi = self.logicalDpiX() or 96
        self.zoom_label.setText(f"{z * 72 / dpi * 100:.0f} %")

    def _mode_changed(self, mode: str):
        a = self.mode_actions.get(mode)
        if a is not None and not a.isChecked():
            a.setChecked(True)
        if mode == Mode.CALIBRATE:
            self.panel.show_tab("axes")
        elif mode == Mode.POINTS:
            self.panel.show_tab("data")
        elif mode == Mode.TRACE:
            self.panel.show_tab("auto")
        self.panel.auto.set_trace_active(mode == Mode.TRACE)

    def _trace_requested(self, on: bool):
        if self.doc is None:
            self.panel.auto.set_trace_active(False)
            return
        fig = self.editor.current_figure
        if on and fig is not None and fig.page != self.view.page:
            self.view.fit_figure(fig)
        self.view.set_mode(Mode.TRACE if on else Mode.SELECT)

    def _cursor_moved(self, x: float, y: float):
        fig = self.view.current_figure_on_page()
        if math.isnan(x) or fig is None or fig.calibration.problem():
            self.cursor_label.setText("")
            return
        r = fig.rect.normalized()
        if not (r.x0 - 20 <= x <= r.x1 + 20 and r.y0 - 20 <= y <= r.y1 + 20):
            self.cursor_label.setText("")
            return
        try:
            vx, vy = fig.calibration.to_data(x, y)
        except (ValueError, OverflowError):
            self.cursor_label.setText("")
            return
        self.cursor_label.setText(f"x = {vx:.4g}    y = {vy:.4g}")

    def _toggle_overlay(self):
        self.view.show_overlay = self.act_overlay.isChecked()
        self.view.rebuild()

    def _toggle_loupe(self):
        self.view.loupe_enabled = self.act_loupe.isChecked()
        if not self.view.loupe_enabled:
            self.view.loupe.hide()

    # ================================================================== figures
    def show_figure(self, fig):
        """Go to a figure's page, select it and zoom to it."""
        self.editor.select_figure(fig)
        if self.doc is not None:
            self.view.fit_figure(fig)

    def recalibrate(self):
        fig = self.editor.current_figure
        if fig is None:
            return
        if fig.page != self.view.page:
            self.view.fit_figure(fig)
        self.view.set_mode(Mode.CALIBRATE)
        self.view.tool.start_over()  # type: ignore[attr-defined]
        self.view.refresh_hint()

    def delete_selected(self):
        if self.view.delete_selection():
            return
        if self.view.mode == Mode.SELECT and self.editor.current_figure is not None and self.view.hasFocus():
            self.delete_figure()
        else:
            self.statusBar().showMessage("Select points first (click them in Select or Add points mode).", 4000)

    def delete_figure(self):
        fig = self.editor.current_figure
        if fig is not None:
            self.editor.remove_figure(fig)
            self.statusBar().showMessage("Figure deleted. Ctrl+Z brings it back.", 5000)

    def add_series(self):
        fig = self.editor.current_figure
        if fig is not None:
            self.editor.add_series(fig)
            self.panel.show_tab("data")

    # ================================================================== files
    def open_path(self, path: str | Path) -> bool:
        p = Path(os.path.expanduser(str(path)))
        if p.suffix.lower() == PROJECT_EXT:
            return self.open_project(p)
        if p.suffix.lower() == ".pdf":
            return self.open_pdf(p)
        QMessageBox.warning(self, "Open", f"FigLift opens PDF files and .figlift projects, not {p.name}.")
        return False

    def _last_pdf_dir(self) -> Path:
        for p in self.settings.recent_pdfs:
            d = Path(os.path.expanduser(p)).parent
            if d.is_dir():
                return d
        return Path.home()

    def open_pdf(self, path: str | Path | None = None) -> bool:
        if path is None:
            if not self.maybe_save():
                return False
            chosen, _ = QFileDialog.getOpenFileName(self, "Open PDF", str(self._last_pdf_dir()), PDF_FILTER)
            if not chosen:
                return False
            path = chosen
        elif not self.maybe_save():
            return False
        path = Path(path).expanduser().resolve()
        try:
            doc = PdfDocument(path)
        except Exception as exc:
            log.exception("Opening %s failed", path)
            QMessageBox.warning(self, "Open PDF", f"Couldn't open {path.name}:\n{exc}")
            return False
        try:
            digest = sha256(path)
            doi, title = doc.doi(), doc.title()
        except Exception:
            log.exception("Reading details of %s failed", path)
            digest, doi, title = "", "", ""
        project = Project(pdf_path=str(path), pdf_sha256=digest, doi=doi, title=title)
        self._show(doc, project, None)
        self.settings.add_recent("pdf", path)
        self._save_settings()
        self.statusBar().showMessage(f"Opened {path.name} ({doc.page_count} pages).", 5000)
        earlier = self._project_for_pdf(digest)
        if earlier is not None:
            answer = QMessageBox.question(
                self, "Open PDF",
                f"You worked on this paper before in the project {earlier.name}.\nOpen that project instead?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes)
            if answer == QMessageBox.StandardButton.Yes:
                return self.open_project(earlier)
        return True

    def _project_for_pdf(self, digest: str) -> Path | None:
        """A recent project made from the same PDF (by fingerprint), if there is one."""
        if not digest:
            return None
        from ..core import project_io

        for p in self.settings.recent_projects:
            path = Path(os.path.expanduser(p))
            if not path.is_file():
                continue
            try:
                if project_io.load(path).pdf_sha256 == digest:
                    return path
            except Exception:  # noqa: S112 - an unreadable recent file just isn't offered
                continue
        return None

    def open_project(self, path: str | Path | None = None) -> bool:
        from ..core import project_io

        if not self.maybe_save():
            return False
        if path is None:
            start = self.settings.projects_path()
            chosen, _ = QFileDialog.getOpenFileName(self, "Open project", str(start if start.is_dir() else
                                                                              Path.home()), PROJECT_FILTER)
            if not chosen:
                return False
            path = chosen
        path = Path(path).expanduser().resolve()
        try:
            project = project_io.load(path)
        except project_io.ProjectFormatError as exc:
            QMessageBox.warning(self, "Open project", str(exc))
            return False
        except OSError as exc:
            QMessageBox.warning(self, "Open project", f"Couldn't read {path.name}:\n{exc}")
            return False

        relocated = False
        if not (project.pdf_path and Path(project.pdf_path).is_file()):
            found = self._locate_pdf(project, path)
            if found is None:
                return False
            project.pdf_path = str(found)
            relocated = True
        try:
            doc = PdfDocument(project.pdf_path)
        except Exception as exc:
            log.exception("Opening %s failed", project.pdf_path)
            QMessageBox.warning(self, "Open project", f"Couldn't open the PDF {project.pdf_path}:\n{exc}")
            return False
        self._show(doc, project, path)
        if relocated:
            self.editor.mark_dirty()
            self.statusBar().showMessage(f"The PDF was found at {project.pdf_path}. Save to remember it.", 8000)
        self.settings.add_recent("project", path)
        self.settings.add_recent("pdf", project.pdf_path)
        self._save_settings()
        if project.figures:
            self.show_figure(project.figures[0])
        return True

    def _locate_pdf(self, project: Project, project_file: Path) -> Path | None:
        """Find a project's PDF after it moved: by fingerprint near the project and the last PDF folder,
        else ask the user."""
        from ..core import project_io

        found = project_io.find_moved_pdf(project, [project_file.parent, self._last_pdf_dir()])
        if found is not None:
            return found
        missing = Path(project.pdf_path).name if project.pdf_path else "the PDF"
        answer = QMessageBox.question(
            self, "Find the PDF",
            f"The paper for this project ({missing}) isn't where it used to be:\n{project.pdf_path}\n\n"
            "Do you want to find it yourself?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Yes)
        if answer != QMessageBox.StandardButton.Yes:
            return None
        chosen, _ = QFileDialog.getOpenFileName(self, f"Where is {missing}?", str(project_file.parent), PDF_FILTER)
        if not chosen:
            return None
        chosen_path = Path(chosen).resolve()
        if project.pdf_sha256:
            try:
                same = sha256(chosen_path) == project.pdf_sha256
            except OSError:
                same = False
            if not same:
                answer = QMessageBox.question(
                    self, "Find the PDF",
                    f"{chosen_path.name} is not the same file the project was made with (a different version "
                    "of the paper?). The boxes and points may not line up.\n\nUse it anyway?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel)
                if answer != QMessageBox.StandardButton.Yes:
                    return None
                project.pdf_sha256 = sha256(chosen_path)
        return chosen_path

    def _show(self, doc: PdfDocument, project: Project, project_path: Path | None) -> None:
        old = self.doc
        self.doc = doc
        self.project_path = project_path
        self.editor.reset(project)
        self.view.set_document(doc)
        if old is not None:
            old.close()
        self.page_spin.blockSignals(True)
        self.page_spin.setRange(1, max(1, doc.page_count))
        self.page_spin.blockSignals(False)
        self.page_total.setText(f" / {doc.page_count} ")
        self._page_changed(self.view.page)
        self.view.set_mode(Mode.SELECT)
        self.view.refresh_hint()
        self._update_title()
        self._update_actions()

    def _default_project_path(self) -> Path:
        folder = self.settings.projects_path()
        stem = Path(self.editor.project.pdf_path).stem if self.editor.project.pdf_path else "project"
        return folder / f"{stem}{PROJECT_EXT}"

    def save_project(self) -> bool:
        if self.doc is None:
            return False
        if self.project_path is None:
            return self.save_project_as()
        return self._save_to(self.project_path)

    def save_project_as(self, path: str | Path | None = None) -> bool:
        if self.doc is None:
            return False
        if path is None:
            default = self.project_path or self._default_project_path()
            try:
                default.parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            chosen, _ = QFileDialog.getSaveFileName(self, "Save project", str(default), PROJECT_FILTER)
            if not chosen:
                return False
            path = chosen
        return self._save_to(Path(path))

    def _save_to(self, path: Path) -> bool:
        from ..core import project_io

        self.panel.commit_pending_edits()
        try:
            saved = project_io.save(self.editor.project, path)
        except OSError as exc:
            log.exception("Saving %s failed", path)
            QMessageBox.warning(self, "Save project", f"Couldn't save the project:\n{exc}")
            return False
        self.project_path = saved
        self.editor.mark_saved()
        self.settings.add_recent("project", saved)
        self._save_settings()
        self._update_title()
        self.statusBar().showMessage(f"Saved {saved}", 5000)
        return True

    def maybe_save(self) -> bool:
        """Ask to save unsaved changes. False if the user cancelled."""
        self.panel.commit_pending_edits()
        if self.doc is None or not self.editor.is_dirty:
            return True
        answer = QMessageBox.question(
            self, "Unsaved changes", "Save your changes to this project first?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save)
        if answer == QMessageBox.StandardButton.Save:
            return self.save_project()
        return answer == QMessageBox.StandardButton.Discard

    # ================================================================== export
    def _pdf_stem(self) -> str:
        return Path(self.editor.project.pdf_path).stem if self.editor.project.pdf_path else "figlift"

    def export_excel(self, path: str | Path | None = None, open_after: bool | None = None) -> Path | None:
        """Export every calibrated figure to one workbook. Returns the file written, or None."""
        self.panel.commit_pending_edits()
        project = self.editor.project
        if self.doc is None or not project.figures:
            QMessageBox.information(self, "Export to Excel", "There's nothing to export yet. Draw a box around a "
                                    "figure, calibrate its axes and add points first.")
            return None
        ready = [f for f in project.figures if not f.calibration.problem()]
        skipped = [f for f in project.figures if f.calibration.problem()]
        if not ready:
            QMessageBox.warning(self, "Export to Excel", "None of the figures has calibrated axes yet, so there "
                                "are no values to export. Calibrate a figure first.")
            return None
        if skipped and path is None:
            names = ", ".join(f.display_name(project.figures.index(f)) for f in skipped)
            answer = QMessageBox.question(
                self, "Export to Excel",
                f"{len(skipped)} figure(s) aren't calibrated and will be left out: {names}.\n\nExport the others?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Yes)
            if answer != QMessageBox.StandardButton.Yes:
                return None
        if path is None:
            folder = self.settings.exports_path()
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            chosen, _ = QFileDialog.getSaveFileName(self, "Export to Excel", str(folder / f"{self._pdf_stem()}.xlsx"),
                                                    "Excel workbooks (*.xlsx)")
            if not chosen:
                return None
            path = chosen
        path = Path(path)
        if path.suffix.lower() != ".xlsx":
            path = path.with_name(path.name + ".xlsx")
        from ..core.export_xlsx import export_xlsx

        try:
            out = Path(export_xlsx(project, path, figures=ready))
        except Exception as exc:
            log.exception("Export to %s failed", path)
            QMessageBox.warning(self, "Export to Excel", f"The export failed:\n{exc}")
            return None
        self.statusBar().showMessage(f"Exported {len(ready)} figure(s) to {out}", 8000)
        if open_after is None:
            open_after = QMessageBox.question(
                self, "Export to Excel", f"Saved {out.name}.\n\nOpen it now?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes) == QMessageBox.StandardButton.Yes
        if open_after:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out)))
        return out

    def export_csv(self, path: str | Path | None = None) -> Path | None:
        self.panel.commit_pending_edits()
        fig = self.editor.current_figure
        if fig is None:
            return None
        if fig.calibration.problem():
            QMessageBox.warning(self, "Export CSV", f"Calibrate the axes of this figure first.\n\n"
                                f"{fig.calibration.problem()}")
            return None
        if path is None:
            folder = self.settings.exports_path()
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            index = self.editor.project.figures.index(fig)
            name = _safe_filename(f"{self._pdf_stem()} - {fig.display_name(index)}") + ".csv"
            chosen, _ = QFileDialog.getSaveFileName(self, "Export CSV", str(folder / name), "CSV files (*.csv)")
            if not chosen:
                return None
            path = chosen
        from ..core.export_xlsx import export_csv

        try:
            out = Path(export_csv(self.editor.project, fig, path))
        except Exception as exc:
            log.exception("CSV export to %s failed", path)
            QMessageBox.warning(self, "Export CSV", f"The export failed:\n{exc}")
            return None
        self.statusBar().showMessage(f"Exported {out}", 6000)
        return out

    # ================================================================== recent files
    def _fill_recent_menu(self):
        m = self.recent_menu
        m.clear()
        groups = (("Projects", self.settings.recent_projects), ("PDFs", self.settings.recent_pdfs))
        any_item = False
        for title, items in groups:
            if not items:
                continue
            m.addSection(title)
            for p in items:
                full = Path(os.path.expanduser(p))
                a = m.addAction(full.name)
                a.setToolTip(str(full))
                a.setStatusTip(str(full))
                a.setEnabled(full.is_file())
                a.triggered.connect(lambda _c=False, f=full: self.open_path(f))
                any_item = True
        if not any_item:
            a = m.addAction("No recent files")
            a.setEnabled(False)
            return
        m.addSeparator()
        m.addAction("Clear recent files", self._clear_recent)

    def _fill_examples_menu(self):
        """The example projects in the examples folder (Settings), read again each time the menu opens."""
        m = self.examples_menu
        m.clear()
        folder = self.settings.examples_path()
        found = list_examples(folder)
        for p, note in found:
            a = m.addAction(p.stem)
            a.setToolTip(note or str(p))
            a.setStatusTip(str(p))
            a.triggered.connect(lambda _c=False, f=p: self.open_project(f))
        if not found:
            a = m.addAction("(no examples)")
            a.setEnabled(False)
            a.setToolTip(f"Put example .figlift projects in {folder} (Settings > Examples folder).")

    def _clear_recent(self):
        self.settings.recent_projects = []
        self.settings.recent_pdfs = []
        self._save_settings()

    def _save_settings(self):
        try:
            settings.save(self.settings)
        except OSError:
            log.exception("Saving settings failed")
        self.welcome.refresh()

    # ================================================================== settings & help
    def open_settings(self):
        dlg = SettingsDialog(self.settings, self)
        if dlg.exec() and dlg.result_settings is not None:
            self.settings = dlg.result_settings
            self.panel.auto.labels.set_ai(self.settings.ai)
            self.welcome.refresh()

    def show_help(self):
        box = QMessageBox(self)
        box.setWindowTitle("How to use FigLift")
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(HOW_TO)
        box.setIcon(QMessageBox.Icon.NoIcon)
        box.exec()

    def show_about(self):
        QMessageBox.about(
            self, "About FigLift",
            f"<h3>FigLift {__version__}</h3>"
            "<p>Lift data out of figures in research PDFs: draw a box around a plot, calibrate its axes, "
            "click the data and export a labeled Excel workbook. Everything runs on this computer.</p>"
            f"<p><a href='{GITHUB_URL}'>{GITHUB_URL}</a></p>"
            "<p>© Brandon T. McReynolds. Free software under the GNU Affero General Public License v3.0 "
            "(AGPL-3.0-or-later): you may use, share and change it; if you share a changed version, share "
            "its source too.</p>"
            "<p>Built with PySide6 (Qt, LGPL) and PyMuPDF (AGPL).</p>")

    # ================================================================== updates
    def start_update_check(self):
        """Look for a newer version in the background; shows a link in the status bar if there is one.

        Runs on a daemon thread (not a QThread), so closing the window never waits for a slow network
        or git call: the thread is simply dropped when the app exits.
        """
        if self._update_worker is not None:
            return
        bridge = _UpdateBridge(self)
        bridge.done.connect(self._update_checked)
        self._update_bridge = bridge

        def run():
            try:
                result = updater.check(timeout=6)
            except Exception as exc:  # reported in the log, never shown as an error
                result = exc
            try:
                bridge.done.emit(result)  # queued to the GUI thread
            except RuntimeError:
                pass  # the window was closed meanwhile

        self._update_worker = threading.Thread(target=run, name="update-check", daemon=True)
        self._update_worker.start()

    def _update_checked(self, result):
        self._update_worker = None
        self._update_bridge = None
        if isinstance(result, updater.UpdateInfo) and not result.error:
            self._update_info = result
            if result.available:
                self.update_link.setText(f"<a href='#' style='color:#1565C0'>Update available: v{result.latest}</a>")
                self.update_link.setVisible(True)
                self.act_update.setText(f"Update to v{result.latest}")
        elif isinstance(result, updater.UpdateInfo):
            log.info("Update check: %s", result.error)
        else:
            log.info("Update check failed: %s", result)

    def open_update_dialog(self):
        from .update_dialog import UpdateDialog

        info = self._update_info if self._update_info is not None and not self._update_info.error else None
        dlg = UpdateDialog(info, self.settings.check_updates, self)
        dlg.exec()
        if dlg.auto.isChecked() != self.settings.check_updates:
            self.settings.check_updates = dlg.auto.isChecked()
            self._save_settings()
        if dlg.info is not None and not dlg.info.error:
            self._update_info = dlg.info
            self.update_link.setVisible(dlg.info.available and not dlg.restart)
        if dlg.restart:
            self.restart_app()

    def restart_args(self) -> list[str]:
        args = ["-m", "figlift"]
        if self.project_path is not None:
            args.append(str(self.project_path))
        elif self.doc is not None:
            args.append(str(self.doc.path))
        return args

    def restart_app(self):
        """After an update: save, start a fresh copy of the app with the same file, and quit."""
        if not self.maybe_save():
            QMessageBox.information(self, "Restart", "FigLift was updated. Restart it when you're ready to "
                                    "use the new version.")
            return
        self._save_window_state()
        self._save_settings()
        bundle = os.environ.get("APP_BUNDLE_PATH", "")       # set by the compiled launcher in FigLift.app
        if sys.platform == "darwin" and bundle and Path(bundle).is_dir():
            files = self.restart_args()[2:]                  # starting python itself would come back as "Python"
            ok = QProcess.startDetached("/usr/bin/open", ["-n", bundle, *(["--args", *files] if files else [])])
        else:
            ok = QProcess.startDetached(sys.executable, self.restart_args(), str(Path.cwd()))
        ok = ok[0] if isinstance(ok, tuple) else ok
        if not ok:
            QMessageBox.warning(self, "Restart", "FigLift was updated but couldn't restart itself. Please start "
                                "it again.")
        self._restarting = True
        self.close()
        QApplication.quit()

    def _stop_update_worker(self):
        """Forget a running update check; its daemon thread ends on its own or with the app."""
        bridge, self._update_bridge = getattr(self, "_update_bridge", None), None
        self._update_worker = None
        if bridge is not None:
            try:
                bridge.done.disconnect()
            except (RuntimeError, TypeError):
                pass

    # ================================================================== window state
    def _restore_window_state(self):
        st = _window_state()
        geo = st.value("geometry")
        if isinstance(geo, (QByteArray, bytes)):
            self.restoreGeometry(geo)
        state = st.value("state")
        if isinstance(state, (QByteArray, bytes)):
            self.restoreState(state)
        split = st.value("panelSplitter")
        if isinstance(split, (QByteArray, bytes)):
            self.panel.splitter.restoreState(split)

    def _save_window_state(self):
        st = _window_state()
        st.setValue("geometry", self.saveGeometry())
        st.setValue("state", self.saveState())
        st.setValue("panelSplitter", self.panel.splitter.saveState())
        st.sync()

    def closeEvent(self, ev):
        if not self._restarting and not self.maybe_save():
            ev.ignore()
            return
        self._save_window_state()
        self._save_settings()
        self.hide()
        self._stop_update_worker()
        self.panel.auto.shutdown()
        if self.doc is not None:
            self.view.set_document(None)
            self.doc.close()
            self.doc = None
        super().closeEvent(ev)

    # ================================================================== drag & drop
    @staticmethod
    def _dropped_file(ev) -> Path | None:
        md = ev.mimeData()
        if not md.hasUrls():
            return None
        for url in md.urls():
            if url.isLocalFile():
                p = Path(url.toLocalFile())
                if p.suffix.lower() in (".pdf", PROJECT_EXT):
                    return p
        return None

    def dragEnterEvent(self, ev):
        if self._dropped_file(ev) is not None:
            ev.acceptProposedAction()
        else:
            ev.ignore()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, ev):
        p = self._dropped_file(ev)
        if p is not None:
            ev.acceptProposedAction()
            QTimer.singleShot(0, lambda: self.open_path(p))
