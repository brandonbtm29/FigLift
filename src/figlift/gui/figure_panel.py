"""The right-hand panel: the project's figures, and details of the selected one.

Top: every figure in the project, grouped by page (click to jump to it).
Below, for the selected figure, four tabs:

- **Details**: label, caption, axis titles and units.
- **Axes**: the calibration points X1..Y2 (position and editable value), log/linear scales, and a status
  line that says in plain words what's wrong if the calibration can't be used.
- **Series && data**: the series (name, colour, marker; the selected row is the one new points go to)
  and a live table of the active series' values with a "Copy data" button. Points that were *filled* in
  across a crossing by an extractor are shown in grey italics.
- **Auto**: automatic extraction (read axes, find or trace series), see ``auto_panel.py``.

The panel only edits through the `Editor` and refreshes from its signals, updating only the parts that
changed.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QGuiApplication, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.calibration import LINEAR, LOG
from ..core.model import MANUAL, MARKERS, Figure, Series
from .auto_panel import AutoPanel
from .editor import CAL_POINTS, Editor, commit_open_editor, format_value, parse_value
from .page_view import FILLED_TIP, marker_path

OK_COLOR = "#2e7d32"
BAD_COLOR = "#c62828"
CAL_NAMES = {"x1": "X1", "x2": "X2", "y1": "Y1", "y2": "Y2"}
METHOD_TAGS = {  # series.method -> (short tag, tooltip)
    MANUAL: ("hand", "Points clicked by hand"),
    "vector": ("PDF", "Read from the PDF's drawing (vector paths)"),
    "raster": ("image", "Traced from the figure's image (pixels)"),
}
TABS = {"details": 0, "axes": 1, "data": 2, "auto": 3}
KEEP_ORDER = "Keep point order (loops)"
KEEP_ORDER_TIP = ("List and export this series' points in the order they were clicked or traced, instead of "
                  "sorted by x: for curves that loop back, such as hysteresis or cyclic tests. Ctrl+click "
                  "next to a point then adds the new point right after it.")


def dot_icon(color: str, size: int = 12) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    p.drawEllipse(1, 1, size - 2, size - 2)
    p.end()
    return QIcon(pm)


def marker_icon(marker: str, color: str = "#455a64", size: int = 16) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.translate(size / 2, size / 2)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    p.drawPath(marker_path(marker, size * 0.32))
    p.end()
    return QIcon(pm)


def data_tsv(fig: Figure, series: Series) -> str:
    """The values of `series` as tab-separated text with a header row (pastes cleanly into Excel).

    When some points were filled in across a crossing (not read from the figure), a third column
    "filled" says which ("yes")."""
    data = fig.data_rows(series)
    if any(f for _x, _y, f in data):
        rows = [f"{fig.axis_header('x')}\t{fig.axis_header('y')}\tfilled"]
        rows += [f"{x:.10g}\t{y:.10g}\t{'yes' if f else ''}" for x, y, f in data]
    else:
        rows = [f"{fig.axis_header('x')}\t{fig.axis_header('y')}"]
        rows += [f"{x:.10g}\t{y:.10g}" for x, y, _f in data]
    return "\n".join(rows) + "\n"


class _CaptionEdit(QPlainTextEdit):
    """Multi-line text that reports when the user is done editing (focus leaves)."""

    editingFinished = Signal()

    def focusOutEvent(self, ev):
        super().focusOutEvent(ev)
        self.editingFinished.emit()


class FigurePanel(QWidget):
    figureActivated = Signal(object)        # a figure was clicked in the list: show it
    recalibrateRequested = Signal()

    def __init__(self, editor: Editor, parent=None):
        super().__init__(parent)
        self.editor = editor
        self._updating = False
        self.setMinimumWidth(320)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setChildrenCollapsible(False)
        lay.addWidget(self.splitter)

        # ---------------- figures list
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        head = QHBoxLayout()
        title = QLabel("<b>Figures in this project</b>")
        head.addWidget(title)
        head.addStretch(1)
        self.remove_fig_btn = QToolButton()
        self.remove_fig_btn.setText("Delete figure")
        self.remove_fig_btn.setToolTip("Delete the selected figure and its points (Ctrl+Z brings it back)")
        self.remove_fig_btn.clicked.connect(self._remove_figure)
        head.addWidget(self.remove_fig_btn)
        tl.addLayout(head)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(False)
        self.tree.setIndentation(10)
        self.tree.setUniformRowHeights(True)
        self.tree.itemClicked.connect(self._tree_clicked)
        self.tree.itemActivated.connect(self._tree_clicked)
        tl.addWidget(self.tree)
        self.empty_hint = QLabel("No figures yet. Choose <b>Draw figure box</b> in the toolbar and drag a "
                                 "box around a plot.")
        self.empty_hint.setWordWrap(True)
        self.empty_hint.setStyleSheet("color:#5f6368")
        tl.addWidget(self.empty_hint)
        self.splitter.addWidget(top)

        # ---------------- selected figure
        bottom = QWidget()
        bl = QVBoxLayout(bottom)
        bl.setContentsMargins(0, 4, 0, 0)
        self.fig_title = QLabel()
        f = self.fig_title.font()
        f.setPointSizeF(f.pointSizeF() * 1.15)
        f.setBold(True)
        self.fig_title.setFont(f)
        bl.addWidget(self.fig_title)
        self.status = QLabel()
        self.status.setWordWrap(True)
        bl.addWidget(self.status)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        bl.addWidget(self.tabs, 1)
        self.tabs.addTab(self._details_tab(), "Details")
        self.tabs.addTab(self._axes_tab(), "Axes")
        self.tabs.addTab(self._series_tab(), "Series && data")
        self.auto = AutoPanel(editor)
        self.tabs.addTab(self.auto, "Auto")
        self.tabs.setTabToolTip(3, "Read axes and find series automatically")
        self.splitter.addWidget(bottom)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 3)
        self.splitter.setSizes([140, 560])

        editor.projectReset.connect(self.rebuild_tree)
        editor.figuresChanged.connect(self.rebuild_tree)
        editor.figureChanged.connect(self._on_figure_changed)
        editor.calibrationChanged.connect(self._on_calibration)
        editor.seriesChanged.connect(self._on_series)
        editor.pointsChanged.connect(self._on_points)
        editor.currentChanged.connect(self._on_current)
        self.rebuild_tree()

    # ================================================================== tabs
    def _details_tab(self) -> QWidget:
        w = QWidget()
        outer = QVBoxLayout(w)
        form = QFormLayout()
        outer.addLayout(form)
        outer.addStretch(1)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.label_edit = QLineEdit()
        self.label_edit.setPlaceholderText("e.g. Fig. 3b")
        self.label_edit.editingFinished.connect(lambda: self._commit_text("label", self.label_edit.text()))
        form.addRow("Label", self.label_edit)
        self.caption_edit = _CaptionEdit()
        self.caption_edit.setPlaceholderText("Caption from the PDF (editable)")
        self.caption_edit.setTabChangesFocus(True)
        self.caption_edit.setMinimumHeight(60)
        self.caption_edit.setMaximumHeight(110)
        self.caption_edit.editingFinished.connect(
            lambda: self._commit_text("caption", self.caption_edit.toPlainText().strip()))
        form.addRow("Caption", self.caption_edit)
        self.axis_edits: dict[str, QLineEdit] = {}
        for axis in ("x", "y"):
            row = QHBoxLayout()
            t, u = QLineEdit(), QLineEdit()
            t.setPlaceholderText("Name, e.g. Strain" if axis == "x" else "Name, e.g. Stress")
            u.setPlaceholderText("Unit, e.g. %" if axis == "x" else "Unit, e.g. MPa")
            u.setMaximumWidth(110)
            t.editingFinished.connect(lambda a=axis, e=t: self._commit_text(f"{a}_title", e.text().strip()))
            u.editingFinished.connect(lambda a=axis, e=u: self._commit_text(f"{a}_unit", e.text().strip()))
            row.addWidget(t, 1)
            row.addWidget(u)
            self.axis_edits[f"{axis}_title"], self.axis_edits[f"{axis}_unit"] = t, u
            form.addRow(f"{axis.upper()} axis", row)
        self.page_label = QLabel()
        self.page_label.setStyleSheet("color:#5f6368")
        form.addRow("Page", self.page_label)
        return w

    def _axes_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        intro = QLabel("Choose <b>Calibrate</b> in the toolbar, click two labeled ticks on each axis and type "
                       "their values. Drag a marker on the page to fine-tune it.")
        intro.setWordWrap(True)
        intro.setStyleSheet("color:#5f6368")
        lay.addWidget(intro)
        scales = QHBoxLayout()
        self.log_x = QCheckBox("Log x-axis")
        self.log_y = QCheckBox("Log y-axis")
        self.log_x.toggled.connect(lambda on: self._set_scale("x", on))
        self.log_y.toggled.connect(lambda on: self._set_scale("y", on))
        scales.addWidget(self.log_x)
        scales.addWidget(self.log_y)
        scales.addStretch(1)
        lay.addLayout(scales)
        self.cal_table = QTableWidget(4, 3)
        self.cal_table.setHorizontalHeaderLabels(["Point", "On the page (pt)", "Value"])
        self.cal_table.verticalHeader().setVisible(False)
        hh = self.cal_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.cal_table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked
                                       | QAbstractItemView.EditTrigger.EditKeyPressed
                                       | QAbstractItemView.EditTrigger.AnyKeyPressed)
        self.cal_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        for row, name in enumerate(CAL_POINTS):
            for col in range(3):
                item = QTableWidgetItem()
                flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                if col == 2:
                    flags |= Qt.ItemFlag.ItemIsEditable
                    item.setToolTip("Double-click to change the value")
                item.setFlags(flags)
                self.cal_table.setItem(row, col, item)
            self.cal_table.item(row, 0).setText(CAL_NAMES[name])
        self.cal_table.itemChanged.connect(self._cal_value_edited)
        self.cal_table.verticalHeader().setDefaultSectionSize(26)
        self.cal_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.cal_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.cal_table.setFixedHeight(self.cal_table.horizontalHeader().sizeHint().height() + 4 * 26
                                      + 2 * self.cal_table.frameWidth() + 2)
        lay.addWidget(self.cal_table)
        self.cal_status = QLabel()
        self.cal_status.setWordWrap(True)
        lay.addWidget(self.cal_status)
        self.cal_resolution = QLabel()
        self.cal_resolution.setWordWrap(True)
        self.cal_resolution.setStyleSheet("color:#5f6368")
        lay.addWidget(self.cal_resolution)
        row = QHBoxLayout()
        self.recal_btn = QPushButton("Calibrate again from X1")
        self.recal_btn.setToolTip("Place X1, X2, Y1 and Y2 again. The old calibration stays until you place the "
                                  "new X1 (Ctrl+Z brings it back).")
        self.recal_btn.clicked.connect(self.recalibrateRequested)
        row.addWidget(self.recal_btn)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addStretch(1)
        return w

    def _series_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        hint = QLabel("New points go to the highlighted series. Double-click a name to rename it.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#5f6368")
        lay.addWidget(hint)
        self.series_table = QTableWidget(0, 5)
        self.series_table.setHorizontalHeaderLabels(["Colour", "Name", "Marker", "Points", "From"])
        self.series_table.verticalHeader().setVisible(False)
        hh = self.series_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.series_table.horizontalHeaderItem(4).setToolTip("How the points were made: by hand, read from "
                                                             "the PDF's drawing, or traced from the image")
        self.series_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.series_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.series_table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked
                                          | QAbstractItemView.EditTrigger.EditKeyPressed)
        self.series_table.setMaximumHeight(150)
        self.series_table.itemSelectionChanged.connect(self._series_selected)
        self.series_table.itemChanged.connect(self._series_renamed)
        self.series_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.series_table.customContextMenuRequested.connect(self._series_menu)
        lay.addWidget(self.series_table)
        row = QHBoxLayout()
        self.add_series_btn = QPushButton("Add series")
        self.add_series_btn.setToolTip("Start a new series (e.g. another curve or symbol in the plot)")
        self.add_series_btn.clicked.connect(self._add_series)
        self.remove_series_btn = QPushButton("Delete series")
        self.remove_series_btn.clicked.connect(self._remove_series)
        row.addWidget(self.add_series_btn)
        row.addWidget(self.remove_series_btn)
        row.addStretch(1)
        lay.addLayout(row)

        self.keep_order = QCheckBox(KEEP_ORDER)
        self.keep_order.setToolTip(KEEP_ORDER_TIP)
        self.keep_order.toggled.connect(self._keep_order_toggled)
        lay.addWidget(self.keep_order)

        head = QHBoxLayout()
        self.data_title = QLabel()
        self.data_title.setStyleSheet("font-weight:600")
        head.addWidget(self.data_title, 1)
        self.copy_btn = QPushButton("Copy data")
        self.copy_btn.setToolTip("Copy the values as tab-separated text (paste into Excel)")
        self.copy_btn.clicked.connect(self.copy_data)
        head.addWidget(self.copy_btn)
        lay.addLayout(head)
        self.data_table = QTableWidget(0, 2)
        self.data_table.verticalHeader().setDefaultSectionSize(22)
        self.data_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.data_table.setAlternatingRowColors(True)
        self.data_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.data_table, 1)
        self.data_note = QLabel()
        self.data_note.setWordWrap(True)
        self.data_note.setStyleSheet("color:#5f6368")
        lay.addWidget(self.data_note)
        return w

    # ================================================================== figures list
    def _fig_status(self, fig: Figure) -> tuple[str, str]:
        n = sum(len(s.points) for s in fig.series)
        pts = f"{n} point{'s' if n != 1 else ''}"
        if fig.calibration.problem():
            return f"not calibrated · {pts}", "#ef6c00"
        return f"{len(fig.series)} series · {pts}", OK_COLOR

    def rebuild_tree(self) -> None:
        self._updating = True
        try:
            self.tree.clear()
            self._tree_items: dict[str, QTreeWidgetItem] = {}
            figs = self.editor.project.figures
            pages: dict[int, QTreeWidgetItem] = {}
            bold = QFont()
            bold.setBold(True)
            for i, fig in sorted(enumerate(figs), key=lambda t: (t[1].page, t[1].rect.y0, t[1].rect.x0)):
                if fig.page not in pages:
                    pi = QTreeWidgetItem([f"Page {fig.page + 1}"])
                    pi.setFlags(Qt.ItemFlag.ItemIsEnabled)
                    pi.setForeground(0, QBrush(QColor("#5f6368")))
                    pi.setFont(0, bold)
                    self.tree.addTopLevelItem(pi)
                    pages[fig.page] = pi
                item = QTreeWidgetItem()
                item.setData(0, Qt.ItemDataRole.UserRole, fig.id)
                pages[fig.page].addChild(item)
                self._tree_items[fig.id] = item
                self._update_tree_item(fig, i)
            self.tree.expandAll()
            self.empty_hint.setVisible(not figs)
            self.tree.setVisible(bool(figs))
        finally:
            self._updating = False
        self._on_current()

    def _update_tree_item(self, fig: Figure, index: int | None = None) -> None:
        item = getattr(self, "_tree_items", {}).get(fig.id)
        if item is None:
            return
        if index is None:
            index = next((i for i, f in enumerate(self.editor.project.figures) if f is fig), 0)
        text, color = self._fig_status(fig)
        item.setText(0, f"{fig.display_name(index)}   —   {text}")
        item.setIcon(0, dot_icon(color))
        item.setToolTip(0, fig.caption or fig.display_name(index))

    def _tree_clicked(self, item: QTreeWidgetItem, _col: int = 0) -> None:
        if self._updating:
            return
        fid = item.data(0, Qt.ItemDataRole.UserRole)
        fig = self.editor.project.figure(fid) if fid else None
        if fig is not None:
            self.editor.select_figure(fig)
            self.figureActivated.emit(fig)

    def _remove_figure(self):
        fig = self.editor.current_figure
        if fig is not None:
            self.editor.remove_figure(fig)

    # ================================================================== refresh
    @property
    def figure(self) -> Figure | None:
        return self.editor.current_figure

    def _on_current(self) -> None:
        fig = self.figure
        self._updating = True
        try:
            self.tree.clearSelection()
            if fig is not None and fig.id in getattr(self, "_tree_items", {}):
                self._tree_items[fig.id].setSelected(True)
                self.tree.scrollToItem(self._tree_items[fig.id])
        finally:
            self._updating = False
        self.tabs.setEnabled(fig is not None)
        self.remove_fig_btn.setEnabled(fig is not None)
        self._refresh_details()
        self._refresh_calibration()
        self._refresh_series()
        self._refresh_data()

    def _on_figure_changed(self, fig: Figure) -> None:
        self._update_tree_item(fig)
        if fig is self.figure:
            self._refresh_details()
            self.data_table.setHorizontalHeaderLabels([fig.axis_header("x"), fig.axis_header("y")])

    def _on_calibration(self, fig: Figure) -> None:
        self._update_tree_item(fig)
        if fig is self.figure:
            self._refresh_calibration()
            self._refresh_data()

    def _on_series(self, fig: Figure) -> None:
        self._update_tree_item(fig)
        if fig is self.figure:
            self._refresh_series()
            self._refresh_data()

    def _on_points(self, fig: Figure, series: Series) -> None:
        self._update_tree_item(fig)
        if fig is not self.figure:
            return
        row = next((i for i, s in enumerate(fig.series) if s is series), -1)
        if 0 <= row < self.series_table.rowCount():
            cell = self.series_table.item(row, 3)
            if cell is not None:
                self._set_count(cell, series)
        if series is self.editor.active_series(fig):
            self._refresh_data()

    @staticmethod
    def _set_text(widget, text: str) -> None:
        """Update a field unless the user is typing in it."""
        if widget.hasFocus():
            return
        current = widget.toPlainText() if isinstance(widget, QPlainTextEdit) else widget.text()
        if current != text:
            widget.blockSignals(True)
            if isinstance(widget, QPlainTextEdit):
                widget.setPlainText(text)
            else:
                widget.setText(text)
            widget.blockSignals(False)

    def _refresh_details(self) -> None:
        fig = self.figure
        if fig is None:
            self.fig_title.setText("No figure selected")
            self.status.setText("")
            for w in (self.label_edit, self.caption_edit, *self.axis_edits.values()):
                self._set_text(w, "")
            self.page_label.setText("")
            return
        index = next((i for i, f in enumerate(self.editor.project.figures) if f is fig), 0)
        self.fig_title.setText(fig.display_name(index))
        self._set_text(self.label_edit, fig.label)
        self._set_text(self.caption_edit, fig.caption)
        for k, w in self.axis_edits.items():
            self._set_text(w, getattr(fig, k))
        self.page_label.setText(f"{fig.page + 1}")
        self._refresh_status()

    def _refresh_status(self) -> None:
        fig = self.figure
        if fig is None:
            self.status.setText("")
            return
        problem = fig.calibration.problem()
        if problem:
            self.status.setText(f"<span style='color:{BAD_COLOR}'>Not calibrated yet.</span> {problem}")
        else:
            self.status.setText(f"<span style='color:{OK_COLOR}'>&#10003; Axes calibrated.</span>")

    def _refresh_calibration(self) -> None:
        fig = self.figure
        self._updating = True
        try:
            cal = fig.calibration if fig else None
            for cb, attr in ((self.log_x, "x_scale"), (self.log_y, "y_scale")):
                cb.blockSignals(True)
                cb.setChecked(bool(cal) and getattr(cal, attr) == LOG)
                cb.blockSignals(False)
            for row, name in enumerate(CAL_POINTS):
                cp = getattr(cal, name) if cal else None
                self.cal_table.item(row, 1).setText(f"{cp.x:.2f}, {cp.y:.2f}" if cp else "not placed")
                self.cal_table.item(row, 1).setForeground(QBrush(QColor("#202124" if cp else "#9e9e9e")))
                val = self.cal_table.item(row, 2)
                val.setText(format_value(cp.value) if cp else "")
                flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                if cp:
                    flags |= Qt.ItemFlag.ItemIsEditable
                val.setFlags(flags)
            if cal is None:
                self.cal_status.setText("")
                self.cal_resolution.setText("")
            else:
                problem = cal.problem()
                if problem:
                    self.cal_status.setText(f"<span style='color:{BAD_COLOR}'>{problem}</span>")
                    self.cal_resolution.setText("")
                else:
                    self.cal_status.setText(f"<span style='color:{OK_COLOR}'>&#10003; Calibration OK.</span>")
                    try:
                        rx, ry = cal.resolution()
                        def fmt(v, scale):
                            return f"{v * 100:.2g} %" if scale == LOG else f"{v:.3g}"
                        self.cal_resolution.setText(
                            f"One point on the page (1/72 inch) is about {fmt(rx, cal.x_scale)} in x and "
                            f"{fmt(ry, cal.y_scale)} in y.")
                    except Exception:
                        self.cal_resolution.setText("")
        finally:
            self._updating = False
        self._refresh_status()

    def _refresh_series(self) -> None:
        fig = self.figure
        self._updating = True
        try:
            table = self.series_table
            table.clearSelection()
            table.setRowCount(0)
            if fig is None:
                return
            active = self.editor.active_series(fig)
            table.setRowCount(len(fig.series))
            for row, s in enumerate(fig.series):
                btn = QToolButton()
                btn.setIcon(dot_icon(s.color, 16))
                btn.setIconSize(QSize(16, 16))
                btn.setAutoRaise(True)
                btn.setToolTip("Change colour")
                btn.clicked.connect(lambda _=False, ser=s: self._pick_color(ser))
                table.setCellWidget(row, 0, btn)
                name = QTableWidgetItem(s.name)
                name.setData(Qt.ItemDataRole.UserRole, s.id)
                tag, tip = METHOD_TAGS.get(s.method, (s.method, s.method))
                order = "" if s.sort_by_x else "\nPoints kept in their own order (a loop), not sorted by x."
                name.setToolTip((f"{tip}.\n{s.notes}".strip() if s.notes else f"{tip}.") + order)
                if s is active:
                    f = name.font()
                    f.setBold(True)
                    name.setFont(f)
                table.setItem(row, 1, name)
                combo = QComboBox()
                for m in MARKERS:
                    combo.addItem(marker_icon(m, s.color), m)
                combo.setCurrentText(s.marker)
                combo.currentTextChanged.connect(lambda m, ser=s: self._set_marker(ser, m))
                table.setCellWidget(row, 2, combo)
                count = QTableWidgetItem()
                count.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                count.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self._set_count(count, s)
                table.setItem(row, 3, count)
                method = QTableWidgetItem(tag)
                method.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                method.setToolTip(tip)
                method.setForeground(QBrush(QColor("#5f6368")))
                small = method.font()
                small.setPointSizeF(max(7.0, small.pointSizeF() * 0.9))
                method.setFont(small)
                method.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                table.setItem(row, 4, method)
                if s is active:
                    table.selectRow(row)
            self.remove_series_btn.setEnabled(len(fig.series) > 0)
        finally:
            self._updating = False

    @staticmethod
    def _set_count(cell: QTableWidgetItem, series: Series) -> None:
        cell.setText(str(len(series.points)))
        k = sum(p.filled for p in series.points)
        cell.setToolTip(f"{k} of them filled in across a crossing (not read from the figure)" if k else "")

    def _refresh_data(self) -> None:
        fig = self.figure
        series = self.editor.active_series(fig) if fig else None
        table = self.data_table
        self.keep_order.blockSignals(True)
        self.keep_order.setChecked(series is not None and not series.sort_by_x)
        self.keep_order.setEnabled(series is not None)
        self.keep_order.blockSignals(False)
        if fig is None or series is None:
            table.setRowCount(0)
            self.data_title.setText("Data")
            self.data_note.setText("")
            self.copy_btn.setEnabled(False)
            return
        table.setHorizontalHeaderLabels([fig.axis_header("x"), fig.axis_header("y")])
        n = len(series.points)
        n_filled = sum(p.filled for p in series.points)
        extra = f" ({n_filled} filled)" if n_filled else ""
        self.data_title.setText(f"{series.name}: {n} point{'s' if n != 1 else ''}{extra}")
        values = fig.data_rows(series)
        table.setUpdatesEnabled(False)
        table.setRowCount(len(values))
        grey = QBrush(QColor("#80868b"))
        normal = QBrush(QColor("#202124"))
        for row, (x, y, filled) in enumerate(values):
            for col, v in enumerate((x, y)):
                item = table.item(row, col)
                if item is None:
                    item = QTableWidgetItem()
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    table.setItem(row, col, item)
                item.setText(format_value(v))
                f = item.font()
                if f.italic() != filled:
                    f.setItalic(filled)
                    item.setFont(f)
                item.setForeground(grey if filled else normal)
                item.setToolTip(FILLED_TIP if filled else "")
        table.setUpdatesEnabled(True)
        order = "Sorted by x." if series.sort_by_x else "In point order (clicked or traced), not sorted."
        if n and not values:
            self.data_note.setText("Calibrate the axes to see the values of these points.")
        elif not n:
            self.data_note.setText("Choose Add points in the toolbar and click on the data, or use the Auto tab.")
        elif n_filled:
            self.data_note.setText(f"{order} The {n_filled} value{'s' if n_filled != 1 else ''} in grey "
                                   "italics were filled in across a crossing, not read from the figure "
                                   "(drawn hollow on the page). Move one to place it yourself.")
        else:
            self.data_note.setText(f"{order} Values update when you move points or change the calibration.")
        self.copy_btn.setEnabled(bool(values))

    # ================================================================== edits
    def commit_pending_edits(self) -> None:
        """Commit what the user is still typing: a text field (label, caption, axis titles and units) or a
        table cell (series name, calibration value, a candidate's name in the Auto tab).

        Fields and cells commit on Enter or when focus leaves them, but Ctrl+S, toolbar buttons, menus and
        closing the window don't move the focus: call this before saving, exporting or asking to save."""
        fields = {"label": (self.label_edit, lambda: self.label_edit.text()),
                  "caption": (self.caption_edit, lambda: self.caption_edit.toPlainText().strip())}
        for name, edit in self.axis_edits.items():
            fields[name] = (edit, lambda e=edit: e.text().strip())
        for name, (widget, text) in fields.items():
            if widget.hasFocus():
                self._commit_text(name, text())
        for table in (self.series_table, self.cal_table):
            commit_open_editor(table)
        self.auto.commit_pending_edits()

    def _commit_text(self, field: str, text: str) -> None:
        fig = self.figure
        if fig is not None and not self._updating and getattr(fig, field) != text:
            self.editor.set_figure_text(fig, field, text)

    def _set_scale(self, axis: str, log: bool) -> None:
        fig = self.figure
        if fig is not None and not self._updating:
            self.editor.set_axis_scale(fig, axis, LOG if log else LINEAR)

    def _cal_value_edited(self, item: QTableWidgetItem) -> None:
        if self._updating or item.column() != 2:
            return
        fig = self.figure
        if fig is None:
            return
        name = CAL_POINTS[item.row()]
        cp = getattr(fig.calibration, name)
        if cp is None:
            return
        try:
            value = parse_value(item.text())
        except ValueError as exc:
            self.cal_status.setText(f"<span style='color:{BAD_COLOR}'>{exc}</span>")
            self._updating = True
            item.setText(format_value(cp.value))
            self._updating = False
            return
        self.editor.set_calibration_value(fig, name, value)

    def _series_selected(self) -> None:
        if self._updating:
            return
        fig = self.figure
        rows = self.series_table.selectionModel().selectedRows() if fig else []
        if fig is None or not rows:
            return
        row = rows[0].row()
        if 0 <= row < len(fig.series):
            self.editor.set_active_series(fig, fig.series[row])
            self._bold_active()
            self._refresh_data()

    def _bold_active(self) -> None:
        fig = self.figure
        active = self.editor.active_series(fig) if fig else None
        self._updating = True
        try:
            for row in range(self.series_table.rowCount()):
                item = self.series_table.item(row, 1)
                if item is not None:
                    f = item.font()
                    f.setBold(fig is not None and row < len(fig.series) and fig.series[row] is active)
                    item.setFont(f)
        finally:
            self._updating = False

    def _series_renamed(self, item: QTableWidgetItem) -> None:
        if self._updating or item.column() != 1:
            return
        fig = self.figure
        if fig is None or item.row() >= len(fig.series):
            return
        s = fig.series[item.row()]
        name = item.text().strip()
        if not name:
            self._updating = True
            item.setText(s.name)
            self._updating = False
            return
        if name != s.name:
            self.editor.set_series_props(fig, s, name=name)

    def _keep_order_toggled(self, on: bool) -> None:
        fig = self.figure
        s = self.editor.active_series(fig) if fig else None
        if fig is not None and s is not None and s.sort_by_x == on:
            self.editor.set_series_props(fig, s, sort_by_x=not on)

    def series_menu(self, row: int) -> QMenu | None:
        """The right-click menu of a row in the series list (None if the row has no series)."""
        fig = self.figure
        if fig is None or not 0 <= row < len(fig.series):
            return None
        s = fig.series[row]
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        act = menu.addAction(KEEP_ORDER)
        act.setCheckable(True)
        act.setChecked(not s.sort_by_x)
        act.setToolTip(KEEP_ORDER_TIP)
        act.toggled.connect(lambda on, ser=s: self.editor.set_series_props(fig, ser, sort_by_x=not on))
        menu.addSeparator()
        menu.addAction("Rename", lambda: self.series_table.editItem(self.series_table.item(row, 1)))
        menu.addAction("Delete series", lambda ser=s: self.editor.remove_series(fig, ser))
        return menu

    def _series_menu(self, pos) -> None:
        menu = self.series_menu(self.series_table.rowAt(pos.y()))
        if menu is not None:
            menu.exec(self.series_table.viewport().mapToGlobal(pos))
            menu.deleteLater()

    def _pick_color(self, series: Series) -> None:
        fig = self.figure
        if fig is None:
            return
        c = QColorDialog.getColor(QColor(series.color), self, f"Colour of {series.name}")
        if c.isValid():
            self.editor.set_series_props(fig, series, color=c.name().upper())

    def _set_marker(self, series: Series, marker: str) -> None:
        fig = self.figure
        if fig is not None and not self._updating and marker != series.marker:
            self.editor.set_series_props(fig, series, marker=marker)

    def _add_series(self) -> None:
        fig = self.figure
        if fig is not None:
            self.editor.add_series(fig)

    def _remove_series(self) -> None:
        fig = self.figure
        s = self.editor.active_series(fig) if fig else None
        if fig is not None and s is not None:
            self.editor.remove_series(fig, s)

    def copy_data(self) -> str:
        """Copy the active series' values to the clipboard as TSV; returns the text."""
        fig = self.figure
        s = self.editor.active_series(fig) if fig else None
        if fig is None or s is None:
            return ""
        text = data_tsv(fig, s)
        QGuiApplication.clipboard().setText(text)
        return text

    def show_tab(self, name: str) -> None:
        """Switch to "details", "axes", "data" or "auto"."""
        self.tabs.setCurrentIndex(TABS.get(name, 0))
