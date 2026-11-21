"""Auto tab, "Names and units": ask a local AI model for the axis titles, units and legend names (optional).

With AI labels off (the default) this says what that means: FigLift still finds the numbers, but the user
types the axis titles, units and series names. With them on, "Suggest names and units" sends the figure to
the first free computer (``figlift.ai.router``) on a background thread; the answer is shown for review, and
Apply fills the figure's axis titles and units in one undo step. Legend names are listed for naming series
(matching them to the found series comes later in Phase 3).
"""

from __future__ import annotations

import html
from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..ai.labels import LabelProposal
from ..settings import AISettings
from .editor import Editor
from .workers import ExtractionRunner, Job

GREY = "#5f6368"
BAD = "#c62828"

OFF_TEXT = ("AI labels are off. FigLift still reads the numbers (axes and series), but you type each figure's "
            "axis titles, units and series names yourself, in the Figure tab. To have a local AI model suggest "
            "them, turn on AI labels in Settings.")
ON_TEXT = ("A local AI model reads the figure and suggests its axis titles, units and legend names; you check them "
           "before they're used. Numbers never come from the model.")

FIELDS = (("x_title", "X title"), ("x_unit", "X unit"), ("y_title", "Y title"), ("y_unit", "Y unit"))


def label_figure(doc, figure, ai: AISettings):
    """The background job: build the request from the open PDF and send it to the first free computer."""
    from ..ai.labels import figure_request
    from ..ai.router import Router

    return Router(ai).label(figure_request(doc, figure, ai.model))


class LabelsBox(QWidget):
    message = Signal(str)

    def __init__(self, editor: Editor, parent=None, open_document: Callable | None = None,
                 job: Callable = label_figure):
        super().__init__(parent)
        self.editor = editor
        self.document_path: Callable[[], str | None] = lambda: None
        self.ai = AISettings()
        self._job = job
        self._proposals: dict[str, tuple[LabelProposal, list]] = {}   # figure id -> (proposal, skipped)
        self._running: Job | None = None
        self.runner = ExtractionRunner(self, open_document=open_document)
        self.runner.finished.connect(self._done)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet(f"color:{GREY}")
        lay.addWidget(self.note)
        row = QHBoxLayout()
        self.suggest_btn = QPushButton("Suggest names and units")
        self.suggest_btn.setToolTip("Ask a local AI model for this figure's axis titles, units and legend names")
        self.suggest_btn.clicked.connect(self.suggest)
        row.addWidget(self.suggest_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.status)

        self.box = QFrame()
        self.box.setObjectName("labelsBox")
        self.box.setStyleSheet("#labelsBox { border: 1px dashed #C2185B; border-radius: 4px; background: #fdf6f9; }")
        bl = QVBoxLayout(self.box)
        bl.setContentsMargins(8, 6, 8, 6)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.TextFormat.RichText)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bl.addWidget(self.text)
        brow = QHBoxLayout()
        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setToolTip("Fill the figure's axis titles and units with these (Ctrl+Z undoes it)")
        self.apply_btn.clicked.connect(self.apply)
        self.discard_btn = QPushButton("Discard")
        self.discard_btn.clicked.connect(self.discard)
        brow.addWidget(self.apply_btn)
        brow.addWidget(self.discard_btn)
        brow.addStretch(1)
        bl.addLayout(brow)
        lay.addWidget(self.box)

        editor.currentChanged.connect(self.refresh)
        editor.projectReset.connect(self._reset)
        self.refresh()

    # ---------------------------------------------------------------- state
    def set_ai(self, ai: AISettings) -> None:
        self.ai = ai
        self.refresh()

    @property
    def busy(self) -> bool:
        return self._running is not None

    def proposal(self) -> LabelProposal | None:
        fig = self.editor.current_figure
        got = self._proposals.get(fig.id) if fig is not None else None
        return got[0] if got else None

    def _reset(self) -> None:
        self._proposals.clear()
        self.status.setText("")
        self.refresh()

    def refresh(self) -> None:
        on = bool(self.ai.enabled)
        self.note.setText(ON_TEXT if on else OFF_TEXT)
        fig = self.editor.current_figure
        self.suggest_btn.setVisible(on)
        self.suggest_btn.setEnabled(on and fig is not None and not self.busy and bool(self.document_path()))
        p = self.proposal()
        self.box.setVisible(on and p is not None)
        if p is not None:
            self.text.setText(self._describe(p, self._proposals[fig.id][1]))

    @staticmethod
    def _describe(p: LabelProposal, skipped: list) -> str:
        def axis(title: str, unit: str) -> str:
            t = html.escape(title) or "<i>(none)</i>"
            return f"{t} ({html.escape(unit)})" if unit else t

        legend = ", ".join(html.escape(x) for x in p.legend_entries) or "<i>(no legend)</i>"
        where = f"{html.escape(p.model)} on {html.escape(p.computer or 'this computer')}, {p.seconds:.0f} s"
        lines = [f"<b>X:</b> {axis(p.x_title, p.x_unit)}", f"<b>Y:</b> {axis(p.y_title, p.y_unit)}",
                 f"<b>Legend:</b> {legend}", f"<b>Chart:</b> {html.escape(p.chart_type)}",
                 f"<span style='color:{GREY}'>Suggested by {where}"]
        if skipped:
            lines[-1] += "; skipped " + "; ".join(html.escape(c.summary()) for c in skipped)
        lines[-1] += ". Legend names are for naming your series by hand for now.</span>"
        return "<br>".join(lines)

    # ---------------------------------------------------------------- actions
    def suggest(self) -> None:
        fig = self.editor.current_figure
        path = self.document_path()
        if not self.ai.enabled or fig is None or not path or self.busy:
            return
        ai = AISettings(**{**self.ai.__dict__})
        self._running = self.runner.submit("labels", path, lambda doc: self._job(doc, fig, ai), owner=fig.id)
        self.status.setText(f"<span style='color:{GREY}'>Asking a model to read the figure…</span>")
        self.refresh()

    def _done(self, job: Job) -> None:
        if job is not self._running:
            return
        self._running = None
        if job.error is not None:
            self.status.setText(f"<span style='color:{BAD}'>{html.escape(str(job.error))}</span>"
                                .replace("\n", "<br>"))
            self.message.emit("AI labels: no suggestion")
        else:
            proposal, skipped = job.result
            self._proposals[job.owner] = (proposal, skipped)
            self.status.setText("")
            self.message.emit(f"AI labels: suggested by {proposal.model} on {proposal.computer}")
        self.refresh()

    def apply(self) -> None:
        fig = self.editor.current_figure
        p = self.proposal()
        if fig is None or p is None:
            return
        changes = [(f, getattr(p, f)) for f, _ in FIELDS if getattr(p, f) and getattr(p, f) != getattr(fig, f)]
        if changes:
            stack = self.editor.undo_stack
            stack.beginMacro("Apply suggested names and units")
            try:
                for field_name, value in changes:
                    self.editor.set_figure_text(fig, field_name, value)
            finally:
                stack.endMacro()
        self.message.emit("Applied the suggested axis titles and units" if changes else "Nothing new to apply")
        self.discard()

    def discard(self) -> None:
        fig = self.editor.current_figure
        if fig is not None:
            self._proposals.pop(fig.id, None)
        self.refresh()

    def wait(self, timeout: float = 10.0) -> bool:
        return self.runner.wait(timeout)

    def shutdown(self) -> None:
        self._running = None
        self.runner.stop()
