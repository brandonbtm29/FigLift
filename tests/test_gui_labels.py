"""AI labels in the GUI: the warning when they're off, suggest/apply/undo, errors, and the Settings section."""

from __future__ import annotations

import pytest

from figlift import settings
from figlift.ai.labels import AIError, LabelProposal
from figlift.ai.router import Check, Computer
from figlift.core.model import Figure, Project, Rect
from figlift.gui.editor import Editor
from figlift.gui.labels_box import OFF_TEXT, ON_TEXT, LabelsBox


@pytest.fixture
def editor(qapp):
    ed = Editor()
    ed.reset(Project(pdf_path="paper.pdf", figures=[Figure(page=0, rect=Rect(10, 10, 200, 150), label="Fig. 2",
                                                           x_title="typed by hand")]))
    return ed


def proposal(**kw):
    base = {"chart_type": "scatter", "x_title": "Ce", "x_unit": "μg L⁻¹", "y_title": "qe", "y_unit": "μg g⁻¹",
            "legend_entries": ["Data", "Langmuir fitting"], "model": "gemma4:12b", "computer": "MacBook",
            "seconds": 3.7}
    return LabelProposal(**{**base, **kw})


def make_box(editor, job, enabled=True):
    box = LabelsBox(editor, open_document=lambda path: object(), job=job)
    box.document_path = lambda: "paper.pdf"
    box.set_ai(settings.AISettings(enabled=enabled))
    return box


def test_off_by_default_with_a_warning(editor):
    box = make_box(editor, job=lambda *a: pytest.fail("must not run"), enabled=False)
    assert box.note.text() == OFF_TEXT and "type" in OFF_TEXT
    assert not box.suggest_btn.isVisibleTo(box)
    box.suggest()
    assert not box.busy


def test_suggest_apply_and_undo_in_one_step(editor):
    seen = {}

    def job(doc, fig, ai):
        seen["fig"], seen["ai"] = fig, ai
        return proposal(), [Check(Computer("NOVA", "http://nova:8766"), False, "busy (lmp running)")]

    box = make_box(editor, job)
    assert box.note.text() == ON_TEXT and box.suggest_btn.isEnabled()
    box.suggest()
    assert box.wait(5)
    fig = editor.current_figure
    assert seen["fig"] is fig and seen["ai"].enabled
    assert box.box.isVisibleTo(box)
    shown = box.text.text()
    assert "Ce (μg L⁻¹)" in shown and "Langmuir fitting" in shown and "MacBook" in shown and "NOVA" in shown

    depth = editor.undo_stack.count()
    box.apply()
    assert (fig.x_title, fig.x_unit, fig.y_title, fig.y_unit) == ("Ce", "μg L⁻¹", "qe", "μg g⁻¹")
    assert editor.undo_stack.count() == depth + 1 and not box.box.isVisibleTo(box)
    editor.undo_stack.undo()
    assert (fig.x_title, fig.x_unit, fig.y_title, fig.y_unit) == ("typed by hand", "", "", "")


def test_empty_suggestions_never_erase_typed_text(editor):
    box = make_box(editor, lambda *a: (proposal(x_title="", x_unit=""), []))
    box.suggest()
    assert box.wait(5)
    box.apply()
    fig = editor.current_figure
    assert fig.x_title == "typed by hand" and fig.y_title == "qe"


def test_no_free_computer_is_explained(editor):
    def job(*_a):
        raise AIError("No computer could label this figure:\n- NOVA: busy (lmp running)")

    box = make_box(editor, job)
    box.suggest()
    assert box.wait(5)
    assert "NOVA: busy (lmp running)" in box.status.text() and box.proposal() is None


def test_settings_dialog_ai_section(qapp):
    from figlift.gui.settings_dialog import SettingsDialog

    d = SettingsDialog(settings.Settings())
    assert d.ai_note.text() == d.AI_OFF and not d.ai_details.isVisibleTo(d)
    d.ai_enabled.setChecked(True)
    assert d.ai_note.text() == d.AI_ON and d.ai_details.isVisibleTo(d)
    d.ai_workers.setPlainText("NOVA = http://btm-nova.tailnet.ts.net:8766\nhttp://mac.tailnet.ts.net:8766")
    d.ai_model.setText("gemma4:12b")
    s = d.collect()
    assert s.ai.enabled and s.ai.model == "gemma4:12b"
    assert [w["name"] for w in s.ai.workers] == ["NOVA", "mac"]
    d.ai_workers.setPlainText("NOVA = btm-nova:8766")
    with pytest.raises(ValueError):
        d.collect()


def test_main_window_passes_the_ai_settings(qapp):
    from figlift.gui.main_window import MainWindow

    w = MainWindow(check_updates=False)
    try:
        assert w.panel.auto.labels.ai is w.settings.ai
        assert w.panel.auto.labels.note.text() == OFF_TEXT
    finally:
        w.editor.mark_saved()
        w.close()
        w.deleteLater()
