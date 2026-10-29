"""The editing layer between the data model and the widgets.

`Editor` owns the open `Project`, the `QUndoStack`, and the current selection (selected figure and the
active series of each figure). Every change to the project goes through one of its methods, which
pushes an undo command and emits a signal saying what changed. The page view and the figure panel only
listen to those signals, so they never need to know about each other.

All positions are PDF page coordinates (points), like the model.

Phase 2 (automatic extraction) adds whole series found automatically with :meth:`Editor.add_built_series`
and replaces a calibration read from the PDF with :meth:`Editor.set_calibration`, each one undo step
(several of them can be grouped with ``undo_stack.beginMacro``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QUndoCommand, QUndoStack
from PySide6.QtWidgets import QAbstractItemDelegate, QAbstractItemView

from ..core.calibration import AxisPoint, Calibration
from ..core.model import Figure, Point, Project, Rect, Series

CAL_POINTS = ("x1", "x2", "y1", "y2")
FIGURE_TEXT_FIELDS = ("label", "caption", "x_title", "x_unit", "y_title", "y_unit", "notes")


# ---------------------------------------------------------------------- typed values
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_POW10 = re.compile(rf"^(?:({_NUM})\s*[x×*·]\s*)?10\s*(?:\^|\*\*)\s*\(?\s*([+-]?\d+(?:\.\d*)?)\s*\)?$")
_SUP_POW10 = re.compile(rf"^(?:({_NUM})\s*[x×*·]\s*)?10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)$")


def parse_value(text: str) -> float:
    """Read a number the way people type axis values: "1e-3", "1E+8", "10^3", "2×10^-4", "10⁻³",
    "0,1" (decimal comma), "1 000", "−5" (typographic minus). Raises ValueError with a plain message."""
    s = str(text).strip()
    for ch in ("−", "–", "‒", "﹣", "－"):  # minus signs and dashes
        s = s.replace(ch, "-")
    s = s.replace(" ", " ").replace(" ", " ").replace(" ", " ")
    if not s:
        raise ValueError("Type a number, e.g. 0.5, 1e-3 or 10^3.")
    m = _SUP_POW10.match(s.replace(" ", ""))
    if m:
        mant = float(m.group(1)) if m.group(1) else 1.0
        return _finite(mant * 10.0 ** float(m.group(2).translate(_SUPERSCRIPTS)), text)
    compact = s.replace(" ", "")
    if "," in compact:
        if "." in compact:          # "1,000.5": comma groups thousands
            compact = compact.replace(",", "")
        elif re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+", compact) and not compact.lstrip("+-").startswith("0"):
            compact = compact.replace(",", "")      # "1,000" -> 1000 (a decimal comma has 1-2 digits mostly)
        else:
            compact = compact.replace(",", ".")      # "0,1" -> 0.1
    m = _POW10.match(compact)
    if m:
        mant = float(m.group(1)) if m.group(1) else 1.0
        return _finite(mant * 10.0 ** float(m.group(2)), text)
    try:
        return _finite(float(compact), text)
    except ValueError:
        raise ValueError(f"'{text}' isn't a number. Try e.g. 0.5, 1e-3 or 10^3.") from None


def _finite(v: float, text: str) -> float:
    if not math.isfinite(v):
        raise ValueError(f"'{text}' is too large.")
    return v


def commit_open_editor(view: QAbstractItemView) -> bool:
    """Commit and close the cell editor still open in a table or list (text being typed in a cell).

    Cells commit on Enter or when the focus leaves them, but Ctrl+S, toolbar buttons, menus and closing
    the window don't move the focus, so the typed text would be lost. Widgets placed in cells
    (``setCellWidget``) are not editors and are left alone. True if something was committed."""
    if view.state() != QAbstractItemView.State.EditingState:
        return False
    index = view.currentIndex()
    editor = view.indexWidget(index) if index.isValid() else None
    if editor is None:
        return False
    view.commitData(editor)  # may rebuild the table (the model changed); the editor then goes with it
    if view.state() == QAbstractItemView.State.EditingState and view.indexWidget(view.currentIndex()) is editor:
        view.closeEditor(editor, QAbstractItemDelegate.EndEditHint.NoHint)
    return True


def format_value(v: float) -> str:
    """Short display form of a data value."""
    if v == 0:
        return "0"
    return f"{v:.6g}"


# ---------------------------------------------------------------------- undo commands
class _Command(QUndoCommand):
    """An undo step made of two functions. `merge_key` lets consecutive steps with the same key
    (e.g. nudging the same points with the arrow keys) collapse into one."""

    MERGE_ID = 4711

    def __init__(self, text: str, do: Callable[[], None], undo: Callable[[], None], merge_key=None):
        super().__init__(text)
        self._do, self._undo, self.merge_key = do, undo, merge_key

    def redo(self):
        self._do()

    def undo(self):
        self._undo()

    def id(self):
        return self.MERGE_ID if self.merge_key is not None else -1

    def mergeWith(self, other):
        if not isinstance(other, _Command) or other.merge_key is None or other.merge_key != self.merge_key:
            return False
        self._do = other._do  # keep our undo (the state before the first step), take their redo
        return True


def _index_of(items: list, obj) -> int:
    """Index by identity: Points and Series compare by value, but we mean this exact object."""
    for i, it in enumerate(items):
        if it is obj:
            return i
    return -1


class Editor(QObject):
    """Project + undo stack + selection, with signals for every kind of change."""

    projectReset = Signal()                 # a different project was loaded
    figuresChanged = Signal()               # a figure was added or removed
    figureChanged = Signal(object)          # label/caption/axis titles/box of a figure
    calibrationChanged = Signal(object)     # calibration points, values or scales of a figure
    seriesChanged = Signal(object)          # series added/removed/renamed/recoloured in a figure
    pointsChanged = Signal(object, object)  # (figure, series): points added/moved/deleted
    currentChanged = Signal()               # selected figure or active series changed
    dirtyChanged = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.project = Project()
        self.undo_stack = QUndoStack(self)
        self.current_figure: Figure | None = None
        self._active: dict[str, str] = {}   # figure id -> active series id
        self._extra_dirty = False           # changes that aren't undo steps (e.g. relocated PDF)
        self.undo_stack.cleanChanged.connect(self._clean_changed)

    def _clean_changed(self, clean: bool) -> None:
        try:
            self.dirtyChanged.emit(self._extra_dirty or not clean)
        except RuntimeError:  # emitted while Qt tears the objects down at exit
            pass

    # ------------------------------------------------------------------ project
    def reset(self, project: Project) -> None:
        self.project = project
        self.undo_stack.clear()
        self.undo_stack.setClean()
        self._extra_dirty = False
        self._active.clear()
        self.current_figure = project.figures[0] if project.figures else None
        self.projectReset.emit()
        self.currentChanged.emit()
        self.dirtyChanged.emit(False)

    @property
    def is_dirty(self) -> bool:
        return self._extra_dirty or not self.undo_stack.isClean()

    def mark_saved(self) -> None:
        self._extra_dirty = False
        self.undo_stack.setClean()
        self.dirtyChanged.emit(False)

    def mark_dirty(self) -> None:
        """A change that can't be undone (e.g. the PDF was found in a new place)."""
        self._extra_dirty = True
        self.dirtyChanged.emit(True)

    def _push(self, text: str, do, undo, merge_key=None) -> None:
        self.undo_stack.push(_Command(text, do, undo, merge_key))

    # ------------------------------------------------------------------ selection (not undoable)
    def select_figure(self, fig: Figure | None) -> None:
        if fig is not self.current_figure:
            self.current_figure = fig
            self.currentChanged.emit()

    def active_series(self, fig: Figure | None = None) -> Series | None:
        fig = fig or self.current_figure
        if fig is None or not fig.series:
            return None
        sid = self._active.get(fig.id)
        found = next((s for s in fig.series if s.id == sid), None)
        return found or fig.series[0]

    def set_active_series(self, fig: Figure, series: Series) -> None:
        if self._active.get(fig.id) != series.id:
            self._active[fig.id] = series.id
            self.currentChanged.emit()

    # ------------------------------------------------------------------ figures
    def add_figure(self, fig: Figure) -> Figure:
        figs = self.project.figures

        def do():
            figs.append(fig)
            self.figuresChanged.emit()
            self.select_figure(fig)

        def undo():
            i = _index_of(figs, fig)
            if i >= 0:
                figs.pop(i)
            self.figuresChanged.emit()
            if self.current_figure is fig:
                self.select_figure(figs[-1] if figs else None)

        self._push(f"Add {fig.display_name()}", do, undo)
        return fig

    def remove_figure(self, fig: Figure) -> None:
        figs = self.project.figures
        index = _index_of(figs, fig)
        if index < 0:
            return

        def do():
            i = _index_of(figs, fig)
            if i >= 0:
                figs.pop(i)
            self.figuresChanged.emit()
            if self.current_figure is fig:
                self.select_figure(figs[min(index, len(figs) - 1)] if figs else None)

        def undo():
            figs.insert(index, fig)
            self.figuresChanged.emit()
            self.select_figure(fig)

        self._push(f"Delete {fig.display_name()}", do, undo)

    def set_figure_rect(self, fig: Figure, rect: Rect) -> None:
        old, new = Rect(*fig.rect.to_list()), rect.normalized()

        def setter(r):
            def f():
                fig.rect = Rect(r.x0, r.y0, r.x1, r.y1)
                self.figureChanged.emit(fig)
            return f

        self._push("Move figure box", setter(new), setter(old))

    def set_figure_text(self, fig: Figure, field: str, value: str) -> None:
        if field not in FIGURE_TEXT_FIELDS:
            raise ValueError(field)
        old = getattr(fig, field)
        if old == value:
            return

        def setter(v):
            def f():
                setattr(fig, field, v)
                self.figureChanged.emit(fig)
            return f

        self._push(f"Edit {field.replace('_', ' ')}", setter(value), setter(old))

    # ------------------------------------------------------------------ calibration
    def _set_calibration(self, fig: Figure, text: str, change: Callable[[Calibration], None],
                         merge_key=None) -> None:
        before = fig.calibration.to_dict()
        probe = Calibration.from_dict(before)
        change(probe)
        after = probe.to_dict()
        if after == before:
            return

        def apply(state):
            def f():
                restored = Calibration.from_dict(state)
                cal = fig.calibration  # keep the same object, so references stay valid
                for k in (*CAL_POINTS, "x_scale", "y_scale"):
                    setattr(cal, k, getattr(restored, k))
                self.calibrationChanged.emit(fig)
            return f

        self._push(text, apply(after), apply(before), merge_key)

    def set_calibration_point(self, fig: Figure, name: str, point: AxisPoint | None) -> None:
        """Place (or with None, remove) X1/X2/Y1/Y2."""
        name = name.lower()
        if name not in CAL_POINTS:
            raise ValueError(name)
        p = AxisPoint(point.x, point.y, point.value) if point else None
        self._set_calibration(fig, f"Set {name.upper()}", lambda c: setattr(c, name, p))

    def move_calibration_point(self, fig: Figure, name: str, x: float, y: float) -> None:
        old = getattr(fig.calibration, name.lower())
        if old is None:
            return
        self._set_calibration(fig, f"Move {name.upper()}",
                              lambda c: setattr(c, name.lower(), AxisPoint(x, y, old.value)))

    def set_calibration_value(self, fig: Figure, name: str, value: float) -> None:
        old = getattr(fig.calibration, name.lower())
        if old is None:
            return
        self._set_calibration(fig, f"Change {name.upper()} value",
                              lambda c: setattr(c, name.lower(), AxisPoint(old.x, old.y, float(value))))

    def set_calibration(self, fig: Figure, calibration: Calibration, text: str = "Set calibration") -> None:
        """Replace all four points and both scales of `fig`'s calibration with `calibration` (one step)."""
        state = calibration.to_dict()

        def change(c: Calibration) -> None:
            new = Calibration.from_dict(state)
            for k in (*CAL_POINTS, "x_scale", "y_scale"):
                setattr(c, k, getattr(new, k))

        self._set_calibration(fig, text, change)

    def set_axis_scale(self, fig: Figure, axis: str, scale: str) -> None:
        attr = "x_scale" if axis == "x" else "y_scale"
        self._set_calibration(fig, f"{axis.upper()} axis {scale}", lambda c: setattr(c, attr, scale))

    # ------------------------------------------------------------------ series
    def add_series(self, fig: Figure, name: str | None = None, points: list[Point] | None = None) -> Series:
        # make the series like Figure.add_series does (name, colour, marker), but undoably
        probe = Figure(page=fig.page, rect=fig.rect, series=list(fig.series))
        series = probe.add_series(name)
        taken = {s.name for s in fig.series}
        if name is None:
            n = len(fig.series) + 1
            while f"Series {n}" in taken:
                n += 1
            series.name = f"Series {n}"
        if points:
            series.points = list(points)
        previous_active = self.active_series(fig)

        def do():
            fig.series.append(series)
            self._active[fig.id] = series.id
            self.seriesChanged.emit(fig)
            self.currentChanged.emit()

        def undo():
            i = _index_of(fig.series, series)
            if i >= 0:
                fig.series.pop(i)
            if previous_active is not None:
                self._active[fig.id] = previous_active.id
            self.seriesChanged.emit(fig)
            self.currentChanged.emit()

        self._push(f"Add {series.name}", do, undo)
        return series

    def add_built_series(self, fig: Figure, series: Series) -> Series:
        """Append a series made elsewhere (e.g. an accepted automatic candidate) and make it active."""
        previous_active = self.active_series(fig)

        def do():
            fig.series.append(series)
            self._active[fig.id] = series.id
            self.seriesChanged.emit(fig)
            self.currentChanged.emit()

        def undo():
            i = _index_of(fig.series, series)
            if i >= 0:
                fig.series.pop(i)
            if previous_active is not None:
                self._active[fig.id] = previous_active.id
            self.seriesChanged.emit(fig)
            self.currentChanged.emit()

        self._push(f"Add {series.name}", do, undo)
        return series

    def remove_series(self, fig: Figure, series: Series) -> None:
        index = _index_of(fig.series, series)
        if index < 0:
            return

        def do():
            i = _index_of(fig.series, series)
            if i >= 0:
                fig.series.pop(i)
            self.seriesChanged.emit(fig)
            self.currentChanged.emit()

        def undo():
            fig.series.insert(index, series)
            self._active[fig.id] = series.id
            self.seriesChanged.emit(fig)
            self.currentChanged.emit()

        self._push(f"Delete {series.name}", do, undo)

    def set_series_props(self, fig: Figure, series: Series, **props) -> None:
        """Change name, color, marker, notes and/or sort_by_x (False keeps the point order, for loops)."""
        allowed = {"name", "color", "marker", "notes", "sort_by_x"}
        if set(props) - allowed:
            raise ValueError(f"Unknown series fields: {set(props) - allowed}")
        if "sort_by_x" in props:
            props["sort_by_x"] = bool(props["sort_by_x"])
        old = {k: getattr(series, k) for k in props}
        if old == props:
            return

        def setter(values):
            def f():
                for k, v in values.items():
                    setattr(series, k, v)
                self.seriesChanged.emit(fig)
            return f

        if set(props) == {"name"}:
            what = "Rename series"
        elif set(props) == {"sort_by_x"}:
            what = "Sort points by x" if props["sort_by_x"] else "Keep point order"
        else:
            what = "Change series style"
        self._push(what, setter(dict(props)), setter(old))

    # ------------------------------------------------------------------ points
    def add_point(self, fig: Figure, series: Series, point: Point, index: int | None = None) -> Point:
        """Append `point` to `series` (or insert it at `index` in the stored order)."""
        def do():
            if index is None:
                series.points.append(point)
            else:
                series.points.insert(max(0, min(index, len(series.points))), point)
            self.pointsChanged.emit(fig, series)

        def undo():
            i = _index_of(series.points, point)
            if i >= 0:
                series.points.pop(i)
            self.pointsChanged.emit(fig, series)

        self._push("Add point", do, undo)
        return point

    def move_points(self, fig: Figure, moves: list[tuple[Series, Point, tuple[float, float], tuple[float, float]]],
                    merge_key=None) -> None:
        """Move points: (series, point, (old_x, old_y), (new_x, new_y)) each. The point objects keep
        their identity. Pass a `merge_key` to fold repeated small moves (arrow keys) into one step.

        A moved point that was *filled* (bridged across a crossing by an extractor) becomes an ordinary
        point: the user has now placed it. Undo makes it filled again."""
        moves = [m for m in moves if m[2] != m[3]]
        if not moves:
            return
        was_filled = [m[1].filled for m in moves]

        def apply(which):
            def f():
                touched = []
                for (series, point, old, new), filled in zip(moves, was_filled):
                    point.x, point.y = new if which == "new" else old
                    point.filled = False if which == "new" else filled
                    if series not in touched:
                        touched.append(series)
                for s in touched:
                    self.pointsChanged.emit(fig, s)
            return f

        text = "Move point" if len(moves) == 1 else f"Move {len(moves)} points"
        self._push(text, apply("new"), apply("old"), merge_key)

    def delete_points(self, fig: Figure, items: list[tuple[Series, Point]]) -> None:
        located = []
        for series, point in items:
            i = _index_of(series.points, point)
            if i >= 0:
                located.append((series, i, point))
        if not located:
            return
        located.sort(key=lambda t: t[1])

        def do():
            for series, _i, point in reversed(located):
                j = _index_of(series.points, point)
                if j >= 0:
                    series.points.pop(j)
            for s in {id(s): s for s, _, _ in located}.values():
                self.pointsChanged.emit(fig, s)

        def undo():
            for series, i, point in located:
                series.points.insert(min(i, len(series.points)), point)
            for s in {id(s): s for s, _, _ in located}.values():
                self.pointsChanged.emit(fig, s)

        self._push("Delete point" if len(located) == 1 else f"Delete {len(located)} points", do, undo)
