"""GUI building blocks without the main window: value parsing, editor undo/redo, view helpers."""

from __future__ import annotations

import math

import pytest

from figlift.core.calibration import LOG, AxisPoint
from figlift.core.model import Figure, Point, Project, Rect
from figlift.gui.editor import Editor, format_value, parse_value
from figlift.gui.page_view import clip_line, label_from_caption, nice_ticks, suggest_tick_value


# ---------------------------------------------------------------------- value parser
@pytest.mark.parametrize("text, expected", [
    ("1E+8", 1e8),
    ("1e-3", 1e-3),
    ("10^3", 1000.0),
    ("10^-2", 0.01),
    ("2×10^-4", 2e-4),
    ("5x10^3", 5000.0),
    ("10**6", 1e6),
    ("10⁻³", 1e-3),
    ("0,1", 0.1),
    ("1,5", 1.5),
    ("−5", -5.0),
    ("–2.5", -2.5),
    (" 42 ", 42.0),
    ("1 000", 1000.0),
    ("1,000", 1000.0),
    ("1,000.5", 1000.5),
    (".5", 0.5),
])
def test_parse_value(text, expected):
    assert parse_value(text) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["", "abc", "1e", "10^", "--5", "1e999"])
def test_parse_value_rejects(text):
    with pytest.raises(ValueError):
        parse_value(text)


def test_format_value():
    assert format_value(0) == "0"
    assert format_value(1234.5678) == "1234.57"
    assert format_value(1e-5) == "1e-05"


# ---------------------------------------------------------------------- helpers in page_view
def test_label_from_caption():
    assert label_from_caption("Figure 3. Stress vs strain") == "Fig. 3"
    assert label_from_caption("Fig. 2b Something") == "Fig. 2b"
    assert label_from_caption("Fig. 3 again", {"Fig. 3"}) == "Fig. 3 (2)"
    assert label_from_caption("Table 1") == ""


def test_suggest_tick_value_picks_label_below_or_left():
    words = [(95, 105, 105, 112, "10"), (140, 105, 150, 112, "20"), (60, 46, 72, 54, "100"),
             (100, 120, 140, 128, "Strain")]
    assert suggest_tick_value(words, 100, 100, "x") == "10"
    assert suggest_tick_value(words, 145, 100, "x") == "20"
    assert suggest_tick_value(words, 80, 50, "y") == "100"
    assert suggest_tick_value(words, 300, 300, "x") == ""


def test_nice_ticks_and_clip_line():
    assert nice_ticks(0, 50, "linear") == [0, 10, 20, 30, 40, 50]
    assert nice_ticks(-0.2, 1.1, "linear") == [-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0]
    assert nice_ticks(1, 1000, LOG) == [1, 10, 100, 1000]
    a, b = clip_line(5, 5, 1, 0, Rect(0, 0, 10, 10))
    assert (a.x(), a.y(), b.x(), b.y()) == (0, 5, 10, 5)
    assert clip_line(5, 20, 1, 0, Rect(0, 0, 10, 10)) is None


# ---------------------------------------------------------------------- editor + undo
@pytest.fixture
def editor(qapp):
    ed = Editor()
    fig = Figure(page=0, rect=Rect(0, 0, 100, 100))
    fig.add_series()
    ed.reset(Project(figures=[fig]))
    return ed


def _calibrate(ed: Editor, fig: Figure):
    for name, (x, y, v) in {"x1": (10, 90, 0), "x2": (90, 90, 8), "y1": (10, 90, 0), "y2": (10, 10, 4)}.items():
        ed.set_calibration_point(fig, name, AxisPoint(x, y, v))


def test_editor_points_undo_redo(editor):
    fig = editor.project.figures[0]
    s = fig.series[0]
    changes = []
    editor.pointsChanged.connect(lambda f, ser: changes.append(ser))
    p = editor.add_point(fig, s, Point(50, 50))
    assert s.points == [p] and changes == [s]
    assert editor.is_dirty
    editor.move_points(fig, [(s, p, (50, 50), (60, 40))])
    assert (p.x, p.y) == (60, 40)
    editor.delete_points(fig, [(s, p)])
    assert s.points == []
    stack = editor.undo_stack
    stack.undo()
    assert s.points[0] is p and (p.x, p.y) == (60, 40)
    stack.undo()
    assert (p.x, p.y) == (50, 50)
    stack.undo()
    assert s.points == []
    assert not editor.is_dirty
    stack.redo()
    stack.redo()
    assert (s.points[0].x, s.points[0].y) == (60, 40)


def test_nudges_merge_into_one_undo_step(editor):
    fig = editor.project.figures[0]
    s = fig.series[0]
    p = editor.add_point(fig, s, Point(50, 50))
    for _ in range(5):
        editor.move_points(fig, [(s, p, (p.x, p.y), (p.x + 0.1, p.y))], merge_key=("nudge", id(p)))
    assert p.x == pytest.approx(50.5)
    assert editor.undo_stack.count() == 2
    editor.undo_stack.undo()
    assert p.x == pytest.approx(50)


def test_editor_calibration_series_and_figures(editor):
    fig = editor.project.figures[0]
    s = fig.series[0]
    _calibrate(editor, fig)
    assert fig.calibration.problem() == ""
    editor.add_point(fig, s, Point(50, 50))
    assert fig.data(s) == [pytest.approx((4.0, 2.0))]
    cal_obj = fig.calibration
    editor.set_calibration_value(fig, "x2", 16)
    assert fig.data(s)[0][0] == pytest.approx(8.0)
    assert fig.calibration is cal_obj           # same object, changed in place
    editor.undo_stack.undo()
    assert fig.data(s)[0][0] == pytest.approx(4.0)
    editor.move_calibration_point(fig, "x2", 50, 90)
    assert fig.data(s)[0][0] == pytest.approx(8.0)
    editor.undo_stack.undo()

    editor.set_axis_scale(fig, "y", LOG)
    assert "greater than zero" in fig.calibration.problem()
    editor.undo_stack.undo()
    assert fig.calibration.y_scale == "linear"

    editor.set_series_props(fig, s, name="Gel A", color="#123456")
    assert (s.name, s.color) == ("Gel A", "#123456")
    editor.undo_stack.undo()
    assert s.name == "Series 1"

    s2 = editor.add_series(fig)
    assert s2.name == "Series 2" and editor.active_series(fig) is s2
    assert s2.color != s.color
    editor.undo_stack.undo()
    assert fig.series == [s] and editor.active_series(fig) is s

    other = Figure(page=1, rect=Rect(0, 0, 10, 10))
    editor.add_figure(other)
    assert editor.current_figure is other
    editor.remove_figure(other)
    assert other not in editor.project.figures
    editor.undo_stack.undo()
    assert editor.project.figures[-1] is other
    editor.undo_stack.undo()
    assert len(editor.project.figures) == 1


def test_figure_text_and_rect(editor):
    fig = editor.project.figures[0]
    seen = []
    editor.figureChanged.connect(seen.append)
    editor.set_figure_text(fig, "x_title", "Strain")
    editor.set_figure_text(fig, "x_title", "Strain")  # no change: no undo step
    assert editor.undo_stack.count() == 1 and seen == [fig]
    editor.set_figure_rect(fig, Rect(50, 50, 5, 5))
    assert fig.rect.to_list() == [5, 5, 50, 50]
    editor.undo_stack.undo()
    assert fig.rect.to_list() == [0, 0, 100, 100]
    with pytest.raises(ValueError):
        editor.set_figure_text(fig, "page", "2")


def test_math_is_finite_guard():
    assert math.isfinite(parse_value("1e300"))
