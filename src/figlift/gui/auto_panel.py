"""The "Auto" tab of the figure panel: automatic extraction (Phase 2), always reviewed by the user.

- **Read axes from the PDF**: tick labels of vector figures become a proposed calibration, shown on the
  page as dashed X1..Y2 markers until the user applies (one undo step) or discards it.
- **Find series**: the PDF's drawing is read first (vector figures); if that finds nothing (an image
  figure) the rendered image is traced instead. When the drawing's result may not be all there is (the
  plot is partly a picture, its symbols are pictures, or nothing found looks like data: see
  ``extract.vector.image_check``) the image is traced too and both groups are listed, marked "From the
  PDF drawing" / "Traced from the image". "Trace from the image instead" replaces a drawing-only list
  with the image tracer's result.
- **Trace a curve**: a page mode; a click on a curve picks up its colour and traces that one series.
  Kind, colour tolerance and point spacing are set here; "Find colours" offers the figure's main colours
  as swatches to trace directly.

Everything found becomes a *candidate*, drawn translucent and dashed on the page (the row under the mouse
is highlighted) until the user adds the ticked ones to the figure (one undo step for all) or discards
them. Extractors run off the GUI thread on their own copy of the PDF (see ``workers.py``); results that
arrive after the user switched figure, moved its box or went to another page are dropped.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core.calibration import LOG, Calibration
from ..core.model import MANUAL, Figure
from .editor import Editor, commit_open_editor, format_value
from .labels_box import LabelsBox
from .page_view import Preview
from .workers import ExtractionRunner, Job, load_extractor

log = logging.getLogger(__name__)

OK_COLOR = "#2e7d32"
BAD_COLOR = "#c62828"
GREY = "#5f6368"
VECTOR, RASTER = "vector", "raster"     # same strings as extract.base (not imported: it's optional)
METHOD_TEXT = {VECTOR: "Read from the PDF's drawing", RASTER: "Traced from the image", MANUAL: "Clicked by hand"}
GROUP_TEXT = {VECTOR: "From the PDF drawing", RASTER: "Traced from the image"}
FROM_TEXT = {VECTOR: "PDF drawing", RASTER: "Image"}
KINDS = [("Auto", "auto"), ("Line", "line"), ("Markers", "markers")]
IMAGE_AXES = ("This figure is an image; set the axes with Calibrate (automatic reading of image axes "
              "comes later).")
JOB_WHAT = {"axes": "reading the axes", "series": "finding series", "trace": "tracing the curve",
            "colors": "finding the colours"}
JOB_BUSY = {"axes": "Reading the axes…", "series": "Looking for series…", "trace": "Tracing the curve…",
            "colors": "Finding the colours…"}


def swatch_icon(color: str, size: int = 14, ring: bool = False) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QColor(0, 0, 0, 70))
    p.setBrush(QColor(color))
    if ring:
        p.drawEllipse(1, 1, size - 2, size - 2)
    else:
        p.drawRoundedRect(1, 1, size - 2, size - 2, 2, 2)
    p.end()
    return QIcon(pm)


def is_background(color: str | None) -> bool:
    """White or near-white: what a click between the curves picks up."""
    c = QColor(color or "")
    return not c.isValid() or min(c.red(), c.green(), c.blue()) >= 238


@dataclass
class Found:
    candidate: object        # extract.base.Candidate
    checked: bool = True


@dataclass
class FigureState:
    """What the Auto tab holds for one figure (kept while the user looks at other figures)."""

    found: list[Found] = field(default_factory=list)
    proposal: object = None          # extract.base.AxisProposal
    method_text: str = ""
    message: str = ""
    message_color: str = GREY
    colors: list[tuple[str, float]] = field(default_factory=list)


class AutoPanel(QWidget):
    previewChanged = Signal(object)        # page_view.Preview, or None
    traceModeRequested = Signal(bool)      # the "Trace a curve" button was toggled
    message = Signal(str)                  # short status-bar message

    def __init__(self, editor: Editor, parent=None):
        super().__init__(parent)
        self.editor = editor
        # the open PDF's path; set by the main window (None while no PDF is open)
        self.document_path: Callable[[], str | None] = lambda: None
        self.runner = ExtractionRunner(self)
        self.runner.finished.connect(self._job_done)
        self._states: dict[str, FigureState] = {}
        self._jobs: list[Job] = []
        self._generation = 0
        self._highlight = -1
        self._updating = False
        self._fig_id: str | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        lay = QVBoxLayout(body)

        intro = QLabel("FigLift can read many figures by itself. Everything it finds is shown dashed on the "
                       "page first: check it, then add it to the figure.")
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color:{GREY}")
        lay.addWidget(intro)

        # ---------------- axes
        lay.addWidget(self._heading("Axes"))
        row = QHBoxLayout()
        self.read_axes_btn = QPushButton("Read axes from the PDF")
        self.read_axes_btn.setToolTip("Read the numbers on the axes (works when the figure is drawn in the PDF, "
                                      "not pasted in as an image)")
        self.read_axes_btn.clicked.connect(self.read_axes)
        row.addWidget(self.read_axes_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self.proposal_box = QFrame()
        self.proposal_box.setObjectName("proposalBox")
        self.proposal_box.setStyleSheet("#proposalBox { border: 1px dashed #C2185B; border-radius: 4px; "
                                        "background: #fdf6f9; }")
        pl = QVBoxLayout(self.proposal_box)
        pl.setContentsMargins(8, 6, 8, 6)
        self.proposal_text = QLabel()
        self.proposal_text.setWordWrap(True)
        self.proposal_text.setTextFormat(Qt.TextFormat.RichText)
        pl.addWidget(self.proposal_text)
        prow = QHBoxLayout()
        self.apply_axes_btn = QPushButton("Apply")
        self.apply_axes_btn.setToolTip("Use these axis values as the figure's calibration (Ctrl+Z undoes it)")
        self.apply_axes_btn.clicked.connect(self.apply_proposal)
        self.discard_axes_btn = QPushButton("Discard")
        self.discard_axes_btn.clicked.connect(self.discard_proposal)
        prow.addWidget(self.apply_axes_btn)
        prow.addWidget(self.discard_axes_btn)
        prow.addStretch(1)
        pl.addLayout(prow)
        lay.addWidget(self.proposal_box)

        # ---------------- names and units (optional AI labels)
        lay.addWidget(self._heading("Names and units"))
        self.labels = LabelsBox(editor, self)
        self.labels.document_path = lambda: self.document_path()
        self.labels.message.connect(self.message)
        lay.addWidget(self.labels)

        # ---------------- series
        lay.addWidget(self._heading("Series"))
        row = QHBoxLayout()
        self.find_btn = QPushButton("Find series")
        self.find_btn.setToolTip("Find every curve and set of markers in the figure")
        self.find_btn.clicked.connect(self.find_series)
        self.trace_btn = QPushButton("Trace a curve")
        self.trace_btn.setCheckable(True)
        self.trace_btn.setToolTip("Then click on a curve or a marker on the page to trace it (T)")
        self.trace_btn.toggled.connect(self._trace_toggled)
        row.addWidget(self.find_btn)
        row.addWidget(self.trace_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self.image_btn = QPushButton("Trace from the image instead")
        self.image_btn.setToolTip("Trace the figure's colours in the rendered image instead of reading the "
                                  "PDF's drawing (when the drawing gave only tick marks, annotations or "
                                  "broken pieces)")
        self.image_btn.clicked.connect(self.find_series_in_image)
        self.image_btn.setVisible(False)
        lay.addWidget(self.image_btn, 0, Qt.AlignmentFlag.AlignLeft)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setContentsMargins(0, 2, 0, 0)
        self.kind_combo = QComboBox()
        for text, value in KINDS:
            self.kind_combo.addItem(text, value)
        self.kind_combo.setToolTip("Line: a continuous curve. Markers: separate symbols. Auto decides.")
        self.kind_combo.currentIndexChanged.connect(self._kind_changed)
        form.addRow("Kind", self.kind_combo)
        tol = QHBoxLayout()
        self.tol_slider = QSlider(Qt.Orientation.Horizontal)
        self.tol_slider.setRange(0, 100)
        self.tol_slider.setValue(0)
        self.tol_slider.setToolTip("How different a pixel's colour may be from the clicked colour and still "
                                   "count as the curve (colour distance 1-100). Far left = automatic, usually 22-60.")
        self.tol_label = QLabel()
        self.tol_label.setMinimumWidth(56)
        self.tol_label.setStyleSheet(f"color:{GREY}")
        self.tol_slider.valueChanged.connect(self._tol_changed)
        tol.addWidget(self.tol_slider, 1)
        tol.addWidget(self.tol_label)
        form.addRow("Colour tolerance", tol)
        self.step_spin = QDoubleSpinBox()
        self.step_spin.setRange(0.0, 50.0)
        self.step_spin.setSingleStep(0.5)
        self.step_spin.setDecimals(1)
        self.step_spin.setSuffix(" pt")
        self.step_spin.setSpecialValueText("Auto")
        self.step_spin.setToolTip("Distance between points taken along a line, in page points (1/72 inch). "
                                  "Auto follows the curve's detail.")
        form.addRow("Point spacing", self.step_spin)
        lay.addLayout(form)
        self._tol_changed(0)

        crow = QHBoxLayout()
        self.colors_btn = QToolButton()
        self.colors_btn.setText("Find colours")
        self.colors_btn.setToolTip("Show the main colours of the figure; click one to trace everything in it")
        self.colors_btn.clicked.connect(self.find_colors)
        crow.addWidget(self.colors_btn)
        self.swatch_row = QHBoxLayout()
        self.swatch_row.setSpacing(2)
        crow.addLayout(self.swatch_row)
        crow.addStretch(1)
        lay.addLayout(crow)
        self._swatches: list[QToolButton] = []

        # ---------------- busy + messages
        busy = QHBoxLayout()
        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setFixedHeight(8)
        self.busy_bar.setMaximumWidth(90)
        self.busy_label = QLabel()
        self.busy_label.setStyleSheet(f"color:{GREY}")
        self.stop_btn = QToolButton()
        self.stop_btn.setText("Stop")
        self.stop_btn.setAutoRaise(True)
        self.stop_btn.clicked.connect(self.cancel_jobs)
        busy.addWidget(self.busy_bar)
        busy.addWidget(self.busy_label, 1)
        busy.addWidget(self.stop_btn)
        self.busy_row = QWidget()
        self.busy_row.setLayout(busy)
        busy.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.busy_row)
        self.msg_label = QLabel()
        self.msg_label.setWordWrap(True)
        self.msg_label.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.msg_label)

        # ---------------- candidates
        self.method_label = QLabel()
        self.method_label.setStyleSheet("font-weight:600")
        lay.addWidget(self.method_label)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Found (tick to add)", "Kind", "Points", "From"])
        self.table.verticalHeader().setVisible(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setColumnHidden(3, True)
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked
                                   | QAbstractItemView.EditTrigger.EditKeyPressed)
        self.table.setMouseTracking(True)
        self.table.setMinimumHeight(120)
        self.table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.table.cellEntered.connect(lambda r, _c: self.set_highlight(r))
        self.table.viewport().installEventFilter(self)
        self.table.itemChanged.connect(self._item_changed)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        lay.addWidget(self.table, 1)
        brow = QHBoxLayout()
        self.accept_btn = QPushButton("Add selected to figure")
        self.accept_btn.setToolTip("Each ticked row becomes a series of this figure (one Ctrl+Z undoes it)")
        self.accept_btn.clicked.connect(self.accept_selected)
        self.discard_btn = QPushButton("Discard")
        self.discard_btn.setToolTip("Remove the ticked rows from the list (all of them if none is ticked)")
        self.discard_btn.clicked.connect(self.discard_selected)
        brow.addWidget(self.accept_btn)
        brow.addWidget(self.discard_btn)
        brow.addStretch(1)
        lay.addLayout(brow)

        editor.currentChanged.connect(self._on_current)
        editor.projectReset.connect(self._on_reset)
        editor.figuresChanged.connect(self._on_figures)
        editor.figureChanged.connect(self._on_figure_changed)
        editor.calibrationChanged.connect(lambda f: self._refresh_proposal() if f is self.figure else None)
        self._on_current()

    @staticmethod
    def _heading(text: str) -> QLabel:
        lab = QLabel(f"<b>{text}</b>")
        lab.setContentsMargins(0, 6, 0, 0)
        return lab

    # ================================================================== state
    @property
    def figure(self) -> Figure | None:
        return self.editor.current_figure

    def state(self, fig: Figure | None = None) -> FigureState | None:
        fig = fig or self.figure
        if fig is None:
            return None
        return self._states.setdefault(fig.id, FigureState())

    @property
    def candidates(self) -> list:
        """The current figure's candidates (extract.base.Candidate), in list order."""
        st = self.state()
        return [f.candidate for f in st.found] if st else []

    @property
    def proposal(self):
        st = self.state()
        return st.proposal if st else None

    @property
    def busy(self) -> bool:
        return bool(self._jobs)

    def _owner(self, fig: Figure) -> tuple:
        return (self._generation, fig.id, fig.page, tuple(fig.rect.normalized().to_list()))

    def _invalidate(self, why: str = "") -> None:
        """Forget running jobs: their results will be ignored."""
        self._generation += 1
        if self._jobs:
            for job in self._jobs:
                job.cancel()
            self._jobs = []
            if why:
                self._say(why)
        self._refresh_busy()

    # ================================================================== editor signals
    def _on_current(self) -> None:
        fig = self.figure
        fid = fig.id if fig else None
        if fid != self._fig_id:
            self._fig_id = fid
            self._highlight = -1
            self._invalidate()
        self.setEnabled(fig is not None)
        self._refresh_all()

    def _on_reset(self) -> None:
        self._states.clear()
        self._fig_id = None
        self._invalidate()
        self._on_current()

    def _on_figures(self) -> None:
        live = {f.id for f in self.editor.project.figures}
        for fid in list(self._states):
            if fid not in live:
                del self._states[fid]
        self._emit_preview()

    def _on_figure_changed(self, fig: Figure) -> None:
        if fig is self.figure and self._jobs:
            owner_rect = self._owner(fig)[3]
            if any(j.owner[3] != owner_rect for j in self._jobs):
                self._invalidate("Stopped: the figure box changed. Run it again.")

    def page_shown(self, page: int) -> None:
        """The page view moved to `page`: jobs for a figure on another page are dropped."""
        if any(j.owner[2] != page for j in self._jobs):
            self._invalidate("Stopped because you moved to another page.")

    # ================================================================== refresh
    def _refresh_all(self) -> None:
        self._refresh_proposal()
        self._refresh_table()
        self._refresh_swatches()
        self._refresh_busy()
        st = self.state()
        self.msg_label.setText(f"<span style='color:{st.message_color}'>{st.message}</span>" if st and st.message
                               else "")
        self._emit_preview()

    def _say(self, text: str, color: str = GREY, fig: Figure | None = None) -> None:
        st = self.state(fig)
        if st is not None:
            st.message, st.message_color = text, color
        if fig is None or fig is self.figure:
            self.msg_label.setText(f"<span style='color:{color}'>{text}</span>" if text else "")

    def _refresh_busy(self) -> None:
        busy = bool(self._jobs)
        self.busy_row.setVisible(busy)
        if busy:
            self.busy_label.setText(JOB_BUSY.get(self._jobs[-1].kind, "Working…"))
        has_doc = self.figure is not None
        for b in (self.read_axes_btn, self.find_btn, self.colors_btn, self.image_btn):
            b.setEnabled(has_doc and not busy)

    def _refresh_proposal(self) -> None:
        prop = self.proposal
        self.proposal_box.setVisible(prop is not None)
        if prop is None:
            return
        cal = prop.calibration
        fig = self.figure

        def axis(a: str) -> str:
            p1, p2 = getattr(cal, f"{a}1"), getattr(cal, f"{a}2")
            scale = getattr(cal, f"{a}_scale")
            if p1 is None or p2 is None:
                return f"<b>{a.upper()} axis</b>: not found"
            log_txt = ", log scale" if scale == LOG else ""
            return (f"<b>{a.upper()}1</b> = {format_value(p1.value)}, <b>{a.upper()}2</b> = "
                    f"{format_value(p2.value)}{log_txt}")

        nx, ny = len(getattr(prop, "x_ticks", []) or []), len(getattr(prop, "y_ticks", []) or [])
        conf = float(getattr(prop, "confidence", 1.0) or 0.0)
        lines = [f"<b>Read from the PDF</b> <span style='color:{GREY}'>({conf * 100:.0f} % sure; "
                 f"{nx} numbers on the x-axis, {ny} on the y-axis)</span>", axis("x"), axis("y")]
        notes = (getattr(prop, "notes", "") or "").strip()
        if notes:
            lines.append(f"<span style='color:{GREY}'>{_esc(notes)}</span>")
        problem = cal.problem()
        if not problem and conf < 0.6:
            lines.append(f"<span style='color:{BAD_COLOR}'>Not sure about this one: check that the dashed "
                         "markers sit on the axis ticks before applying.</span>")
        if problem:
            lines.append(f"<span style='color:{BAD_COLOR}'>Can't be used: {_esc(problem)}</span>")
        elif fig is not None and not fig.calibration.problem():
            lines.append(f"<span style='color:{GREY}'>Apply replaces the current calibration "
                         "(Ctrl+Z brings it back).</span>")
        else:
            lines.append(f"<span style='color:{GREY}'>Dashed markers on the page show where they are.</span>")
        self.proposal_text.setText("<br>".join(lines))
        self.apply_axes_btn.setEnabled(not problem)

    def _refresh_table(self) -> None:
        st = self.state()
        found = st.found if st else []
        self._updating = True
        try:
            t = self.table
            t.setRowCount(len(found))
            for row, f in enumerate(found):
                c = f.candidate
                name = QTableWidgetItem(c.name)
                name.setIcon(swatch_icon(c.color, 14, ring=getattr(c, "kind", "") == "markers"))
                name.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                              | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEditable)
                name.setCheckState(Qt.CheckState.Checked if f.checked else Qt.CheckState.Unchecked)
                kind = QTableWidgetItem("Markers" if c.kind == "markers" else "Line")
                n, k = len(c.points), int(getattr(c, "n_filled", 0) or 0)
                pts = QTableWidgetItem(f"{n} · {k} filled" if k else str(n))
                pts.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                src = QTableWidgetItem(FROM_TEXT.get(getattr(c, "method", ""), ""))
                tip = self._tooltip(c)
                for col, item in enumerate((name, kind, pts, src)):
                    if col:
                        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                        item.setForeground(QBrush(QColor("#3c4043")))
                    item.setToolTip(tip)
                    t.setItem(row, col, item)
        finally:
            self._updating = False
        methods = {getattr(f.candidate, "method", "") for f in found}
        self.table.setColumnHidden(3, len(methods) < 2)
        if st is None or not found:
            self.method_label.setText("")
        else:
            self.method_label.setText(st.method_text or f"Found {len(found)} series")
        self._refresh_buttons()

    @staticmethod
    def _tooltip(c) -> str:
        parts = [METHOD_TEXT.get(getattr(c, "method", ""), "") + "."]
        conf = getattr(c, "confidence", None)
        if conf is not None:
            parts.append(f"{float(conf) * 100:.0f} % sure it's one data series.")
        k = int(getattr(c, "n_filled", 0) or 0)
        if k:
            parts.append(f"{k} point{'s' if k != 1 else ''} filled in across a crossing (not read from the "
                         "figure; drawn hollow).")
        notes = (getattr(c, "notes", "") or "").strip()
        if notes:
            parts.append(notes)
        parts.append("Double-click the name to change it.")
        return "\n".join(p for p in parts if p.strip(". "))

    def _refresh_buttons(self) -> None:
        self.labels.refresh()
        st = self.state()
        found = st.found if st else []
        drawing_only = all(getattr(f.candidate, "method", "") == VECTOR for f in found)
        self.image_btn.setVisible(bool(found) and drawing_only)
        self.accept_btn.setEnabled(any(f.checked for f in found))
        self.discard_btn.setEnabled(bool(found))
        n = sum(f.checked for f in found)
        self.accept_btn.setText("Add selected to figure" if n != 1 else "Add 1 series to figure")
        if n > 1:
            self.accept_btn.setText(f"Add {n} series to figure")

    def _refresh_swatches(self) -> None:
        for b in self._swatches:
            self.swatch_row.removeWidget(b)
            b.deleteLater()
        self._swatches = []
        st = self.state()
        for color, share in (st.colors if st else []):
            b = QToolButton()
            b.setIcon(swatch_icon(color, 16))
            b.setIconSize(QSize(16, 16))
            b.setAutoRaise(True)
            b.setToolTip(f"Trace this colour: {color} ({float(share) * 100:.0f} % of the figure)")
            b.clicked.connect(lambda _=False, c=color: self.trace_color(c))
            self.swatch_row.addWidget(b)
            self._swatches.append(b)

    def _emit_preview(self) -> None:
        fig = self.figure
        st = self._states.get(fig.id) if fig else None
        if fig is None or st is None or (not st.found and st.proposal is None):
            self.previewChanged.emit(None)
            return
        self.previewChanged.emit(Preview(fig, [f.candidate for f in st.found],
                                         self._highlight if self._highlight < len(st.found) else -1,
                                         st.proposal))

    # ================================================================== list interaction
    def set_highlight(self, row: int) -> None:
        if row != self._highlight:
            self._highlight = row
            self._emit_preview()

    def eventFilter(self, obj, ev):
        if obj is self.table.viewport() and ev.type() == QEvent.Type.Leave:
            rows = self.table.selectionModel().selectedRows()
            self.set_highlight(rows[0].row() if rows else -1)
        return super().eventFilter(obj, ev)

    def _selection_changed(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        self.set_highlight(rows[0].row() if rows else -1)

    def _item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating or item.column() != 0:
            return
        st = self.state()
        if st is None or item.row() >= len(st.found):
            return
        f = st.found[item.row()]
        f.checked = item.checkState() == Qt.CheckState.Checked
        name = item.text().strip()
        if name and name != f.candidate.name:
            f.candidate.name = name
        elif not name:
            self._updating = True
            item.setText(f.candidate.name)
            self._updating = False
        self._refresh_buttons()

    def commit_pending_edits(self) -> None:
        """Keep a candidate name still being typed in the list (see FigurePanel.commit_pending_edits)."""
        commit_open_editor(self.table)

    def set_checked(self, row: int, checked: bool) -> None:
        item = self.table.item(row, 0)
        if item is not None:
            item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)

    def set_name(self, row: int, name: str) -> None:
        item = self.table.item(row, 0)
        if item is not None:
            item.setText(name)

    # ================================================================== trace options
    def _trace_toggled(self, on: bool) -> None:
        if not self._updating:
            self.traceModeRequested.emit(on)

    def set_trace_active(self, on: bool) -> None:
        """The page view entered or left Trace mode."""
        self._updating = True
        self.trace_btn.setChecked(on)
        self._updating = False

    def _kind_changed(self, _i: int) -> None:
        self.step_spin.setEnabled(self.kind != "markers")

    def _tol_changed(self, v: int) -> None:
        self.tol_label.setText("Auto" if v == 0 else f"{v}")

    @property
    def kind(self) -> str:
        return self.kind_combo.currentData() or "auto"

    @property
    def tolerance(self) -> float | None:
        v = self.tol_slider.value()
        return float(v) if v > 0 else None

    @property
    def x_step(self) -> float | None:
        v = self.step_spin.value()
        return float(v) if v > 0 and self.kind != "markers" else None

    # ================================================================== jobs
    def _start(self, kind: str, fn: Callable, **info) -> Job | None:
        fig = self.figure
        path = self.document_path()
        if fig is None:
            self._say("Select a figure first.")
            return None
        if not path:
            self._say("Open the PDF first.")
            return None
        job = self.runner.submit(kind, path, fn, owner=self._owner(fig), **info)
        self._jobs.append(job)
        self._say("")
        self._refresh_busy()
        return job

    def cancel_jobs(self) -> None:
        self._invalidate("Stopped.")

    def wait(self, timeout: float = 10.0) -> bool:
        """Wait for running jobs and handle their results (tests and scripts)."""
        return self.runner.wait(timeout)

    @staticmethod
    def _calibration(fig: Figure) -> Calibration | None:
        if fig.calibration.problem():
            return None
        return Calibration.from_dict(fig.calibration.to_dict())  # a copy: the worker must not share it

    def read_axes(self) -> None:
        fig = self.figure
        if fig is None:
            return
        page, rect = fig.page, tuple(fig.rect.normalized().to_list())

        def run(doc):
            return load_extractor("axes").propose_calibration(doc, page, rect)

        self._start("axes", run)

    def find_series(self) -> None:
        fig = self.figure
        if fig is None:
            return
        page, rect, cal = fig.page, tuple(fig.rect.normalized().to_list()), self._calibration(fig)

        def run(doc):
            # -> ([(method, candidates), ...], why the image was traced too or "")
            try:
                vector = load_extractor("vector")
            except ImportError:
                vector = None
            found, reason = [], ""
            if vector is not None:
                found = list(vector.find_series(doc, page, rect, calibration=cal) or [])
                check = getattr(vector, "image_check", None)
                if found and check is not None:
                    reason = check(doc, page, rect, found) or ""
                if found and not reason:
                    return [(VECTOR, found)], ""
            raster = load_extractor("raster")
            traced = list(raster.find_series(doc, page, rect, calibration=cal) or [])
            if not found:
                return [(RASTER, traced)], ""
            return [(VECTOR, found), (RASTER, traced)], reason

        self._start("series", run)

    def find_series_in_image(self) -> None:
        """Trace the rendered image instead of reading the drawing (replaces the list)."""
        fig = self.figure
        if fig is None:
            return
        page, rect, cal = fig.page, tuple(fig.rect.normalized().to_list()), self._calibration(fig)

        def run(doc):
            raster = load_extractor("raster")
            return [(RASTER, list(raster.find_series(doc, page, rect, calibration=cal) or []))], ""

        self._start("series", run)

    def trace_at(self, fig: Figure, x: float, y: float) -> None:
        """Trace the curve under page position (x, y) of `fig` (a click in Trace mode)."""
        if fig is not self.figure:
            self.editor.select_figure(fig)
        self._trace(fig, None, (float(x), float(y)))

    def trace_color(self, color: str) -> None:
        """Trace everything drawn in `color` in the current figure (a palette swatch)."""
        fig = self.figure
        if fig is not None:
            self._trace(fig, color, None)

    def _trace(self, fig: Figure, color: str | None, seed: tuple[float, float] | None) -> None:
        page, rect, cal = fig.page, tuple(fig.rect.normalized().to_list()), self._calibration(fig)
        kind, tol, step = self.kind, self.tolerance, self.x_step

        def run(doc):
            raster = load_extractor("raster")
            c = color
            if c is None:
                c = raster.color_at(doc, page, seed[0], seed[1])
                if c is None or is_background(c):
                    return c, None
            try:
                area = load_extractor("vector").plot_area(doc, page, rect)
            except Exception:  # noqa: BLE001 - the plot area is only a hint for the tracer
                area = None
            cand = raster.trace(doc, page, rect, c, kind=kind, seed=seed, tolerance=tol, x_step_pt=step,
                                plot_area=area, calibration=cal)
            return c, cand

        self._start("trace", run, seed=seed, color=color)

    def find_colors(self) -> None:
        fig = self.figure
        if fig is None:
            return
        page, rect = fig.page, tuple(fig.rect.normalized().to_list())

        def run(doc):
            return list(load_extractor("raster").dominant_colors(doc, page, rect, n=8) or [])

        self._start("colors", run)

    # ================================================================== results
    def _job_done(self, job: Job) -> None:
        if job in self._jobs:
            self._jobs.remove(job)
        self._refresh_busy()
        fig = self.figure
        if job.cancelled or fig is None or job.owner != self._owner(fig):
            log.info("Ignored a stale %s result (figure, box or page changed)", job.kind)
            return
        if job.error is not None:
            self._show_error(job)
            return
        try:
            {"axes": self._axes_done, "series": self._series_done, "trace": self._trace_done,
             "colors": self._colors_done}[job.kind](fig, job)
        except Exception as exc:  # a malformed result must not take the app down
            log.exception("Handling the %s result failed", job.kind)
            self._say(f"Something went wrong while {JOB_WHAT.get(job.kind, 'working')}: {_esc(str(exc))}. "
                      "Nothing was changed.", BAD_COLOR)
        self._emit_preview()

    def _show_error(self, job: Job) -> None:
        exc = job.error
        log.error("Automatic %s failed:\n%s", job.kind, job.traceback or repr(exc))
        what = JOB_WHAT.get(job.kind, "working")
        if isinstance(exc, ImportError):
            text = ("Automatic extraction isn't available in this version of FigLift "
                    f"({_esc(getattr(exc, 'name', None) or str(exc))} is missing).")
        else:
            detail = str(exc).strip() or type(exc).__name__
            text = (f"Something went wrong while {what}: {_esc(detail)}. Nothing was changed. "
                    "The details are in the log (Help > Open log folder).")
        self._say(text, BAD_COLOR)
        self.message.emit(f"Automatic extraction failed while {what}.")

    def _axes_done(self, fig: Figure, job: Job) -> None:
        st = self.state(fig)
        prop = job.result
        if prop is None:
            st.proposal = None
            self._say(IMAGE_AXES, GREY)
        else:
            st.proposal = prop
            self._say("Check the dashed markers on the page, then Apply or Discard.")
        self._refresh_proposal()

    def _series_done(self, fig: Figure, job: Job) -> None:
        st = self.state(fig)
        groups, reason = job.result
        groups = [(method, list(cands)) for method, cands in groups]
        for _method, cands in groups:
            for c in cands:
                _check_candidate(c)

        def good(c) -> bool:
            return float(getattr(c, "confidence", 1.0) or 0.0) >= 0.5

        found = [c for _m, cands in groups for c in cands]
        both = len(groups) > 1 and all(cands for _m, cands in groups)
        # with both groups, the image's candidates are ticked only when the drawing gave nothing good
        drawing_good = both and any(good(c) for c in groups[0][1])
        st.found = [Found(c, checked=good(c) and not (both and method == RASTER and drawing_good))
                    for method, cands in groups for c in cands]
        self._highlight = -1
        if both:
            st.method_text = " · ".join(f"{GROUP_TEXT.get(m, m)}: {len(cands)} series"
                                        for m, cands in groups)
        elif found:
            method = next(m for m, cands in groups if cands)
            st.method_text = f"{METHOD_TEXT.get(method, '')}: {len(found)} series"
        else:
            st.method_text = ""
        if both:
            self._say(f"The image was traced too ({_esc(reason)}): the list holds both, marked in the "
                      "<i>From</i> column. Tick what you need from either group, then add it.")
            self.message.emit(f"Found {len(found)} series (from the PDF drawing and traced from the image).")
        elif found:
            method = next(m for m, cands in groups if cands)
            self._say("Hover over a row to see it on the page. Untick what isn't data, then add the rest.")
            self.message.emit(f"Found {len(found)} series ({METHOD_TEXT.get(method, method).lower()}).")
        else:
            self._say("No series found. Try <b>Trace a curve</b> and click on one.")
        self._refresh_table()

    def _trace_done(self, fig: Figure, job: Job) -> None:
        st = self.state(fig)
        color, cand = job.result
        if cand is None:
            if color is None or is_background(color):
                self._say("That spot is background, not a curve. Click right on the line or marker "
                          "(zoom in if it's thin).")
            else:
                self._say(f"Nothing could be traced in the colour {color} there. Try another kind or a "
                          "looser colour tolerance.")
            return
        _check_candidate(cand)
        st.found.append(Found(cand, True))
        st.method_text = f"{METHOD_TEXT[RASTER]}: {len(st.found)} series" if all(
            getattr(f.candidate, "method", RASTER) == RASTER for f in st.found) else f"Found {len(st.found)} series"
        k = int(getattr(cand, "n_filled", 0) or 0)
        extra = f", {k} filled in across a crossing" if k else ""
        self._say(f"Traced “{_esc(cand.name)}”: {len(cand.points)} points{extra}. Click another curve, or add it "
                  "to the figure below.")
        self.message.emit(f"Traced {cand.name}: {len(cand.points)} points.")
        self._refresh_table()

    def _colors_done(self, fig: Figure, job: Job) -> None:
        st = self.state(fig)
        st.colors = [(str(c), float(s)) for c, s in job.result if not is_background(str(c))]
        self._refresh_swatches()
        if not st.colors:
            self._say("No colours other than the background were found.")

    # ================================================================== apply / accept
    def apply_proposal(self) -> None:
        fig, st = self.figure, self.state()
        if fig is None or st is None or st.proposal is None:
            return
        cal = st.proposal.calibration
        if cal.problem():
            return
        self.editor.set_calibration(fig, cal, "Read axes from the PDF")
        st.proposal = None
        self._refresh_proposal()
        self._say("Axes set from the PDF. Check that the light lines sit on the figure's ticks.", OK_COLOR)
        self._emit_preview()

    def discard_proposal(self) -> None:
        st = self.state()
        if st is not None and st.proposal is not None:
            st.proposal = None
            self._say("")
            self._refresh_proposal()
            self._emit_preview()

    def accept_selected(self) -> list:
        """Add the ticked candidates to the figure as series (one undo step). Returns the new series."""
        self.commit_pending_edits()
        fig, st = self.figure, self.state()
        if fig is None or st is None:
            return []
        chosen = [f for f in st.found if f.checked]
        if not chosen:
            self._say("Tick the rows to add first.")
            return []
        from ..extract.base import accept

        stack = self.editor.undo_stack
        # the empty "Series 1" every new figure box starts with is replaced, not kept beside the found ones
        lone = fig.series[0] if (len(fig.series) == 1 and not fig.series[0].points
                                 and fig.series[0].method == MANUAL) else None
        taken = {s.name for s in fig.series if s is not lone}
        added = []
        stack.beginMacro(f"Add {chosen[0].candidate.name}" if len(chosen) == 1
                         else f"Add {len(chosen)} series found automatically")
        try:
            for f in chosen:
                probe = Figure(page=fig.page, rect=fig.rect)
                series = accept(f.candidate, probe, _unique(f.candidate.name, taken))
                taken.add(series.name)
                added.append(self.editor.add_built_series(fig, series))
            if lone is not None:
                self.editor.remove_series(fig, lone)
        finally:
            stack.endMacro()
        st.found = [f for f in st.found if not f.checked]
        self._highlight = -1
        if not st.found:
            st.method_text = ""
        self._refresh_table()
        n = len(added)
        self._say(f"Added {n} series to the figure. Their values are in <i>Series &amp; data</i> "
                  "(Ctrl+Z undoes it).", OK_COLOR)
        self.message.emit(f"Added {n} series.")
        self._emit_preview()
        return added

    def discard_selected(self) -> None:
        st = self.state()
        if st is None or not st.found:
            return
        keep = [f for f in st.found if not f.checked] if any(f.checked for f in st.found) else []
        st.found = keep
        self._highlight = -1
        if not keep:
            st.method_text = ""
        self._say("")
        self._refresh_table()
        self._emit_preview()

    def shutdown(self) -> None:
        self._invalidate()
        self.runner.stop()
        self.labels.shutdown()


def _check_candidate(c) -> None:
    """Refuse a result that isn't a usable candidate before anything is shown or stored."""
    for attr in ("name", "color", "kind", "points", "method", "filled"):
        if not hasattr(c, attr):
            raise TypeError(f"the extractor returned {type(c).__name__}, not a series candidate")
    if len(c.filled) != len(c.points):
        raise ValueError("the extractor returned a series whose 'filled' flags don't match its points")


def _unique(name: str, taken: set[str]) -> str:
    name = (name or "").strip() or "Series"
    if name not in taken:
        return name
    n = 2
    while f"{name} ({n})" in taken:
        n += 1
    return f"{name} ({n})"


def _esc(text: str) -> str:
    import html

    return html.escape(str(text), quote=False)
