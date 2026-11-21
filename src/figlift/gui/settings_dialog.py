"""Settings: default folders, update checks, AI labels, where settings live, app icon, log folder."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .. import crash_log, settings, shortcuts
from ..ai import router as ai_router

log = logging.getLogger(__name__)


def log_folder() -> Path:
    path = crash_log.log_path()
    return Path(path).parent if path else Path(crash_log.user_log_dir("FigLift"))


def open_folder(folder: Path) -> None:
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


class _FolderField(QWidget):
    """A path box with a Browse… button."""

    def __init__(self, text: str, placeholder: str, title: str, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit(text)
        self.edit.setPlaceholderText(placeholder)
        self.edit.setClearButtonEnabled(True)
        btn = QPushButton("Browse…")
        btn.clicked.connect(lambda: self._browse(title))
        lay.addWidget(self.edit, 1)
        lay.addWidget(btn)

    def _browse(self, title: str):
        start = self.edit.text() or self.edit.placeholderText()
        folder = QFileDialog.getExistingDirectory(self, title, str(Path(start).expanduser()))
        if folder:
            self.edit.setText(folder)

    def text(self) -> str:
        return self.edit.text().strip()


class SettingsDialog(QDialog):
    """Edits a copy of `current`; after `exec()` returns Accepted, `result_settings` holds the new values
    (already saved to settings.json in the folder now in use)."""

    def __init__(self, current: settings.Settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(620)
        self._current = current
        self.result_settings: settings.Settings | None = None
        default = settings.Settings()

        lay = QVBoxLayout(self)

        folders = QGroupBox("Folders")
        form = QFormLayout(folders)
        self.projects = _FolderField(current.projects_dir, str(default.projects_path()),
                                     "Folder for FigLift projects")
        self.exports = _FolderField(current.exports_dir, str(default.exports_path()),
                                    "Folder for Excel exports")
        self.examples = _FolderField(current.examples_dir, str(default.examples_path()),
                                     "Folder with example projects")
        self.examples.setToolTip("Ready-made .figlift projects listed under File > Examples and on the start page")
        form.addRow("Projects (.figlift)", self.projects)
        form.addRow("Excel exports", self.exports)
        form.addRow("Examples folder", self.examples)
        lay.addWidget(folders)

        updates = QGroupBox("Updates")
        ul = QVBoxLayout(updates)
        self.check_updates = QCheckBox("Check GitHub for a newer version when the app starts")
        self.check_updates.setChecked(current.check_updates)
        ul.addWidget(self.check_updates)
        lay.addWidget(updates)

        lay.addWidget(self._ai_group(current.ai))

        where = QGroupBox("Where settings are kept")
        wl = QVBoxLayout(where)
        self._settings_dir = settings.settings_dir()
        self.settings_dir = _FolderField(str(self._settings_dir), str(settings.default_settings_dir()),
                                         "Folder for FigLift settings")
        wl.addWidget(self.settings_dir)
        note = QLabel("Point this at a synced folder (e.g. SyncThing) to share settings and recent files "
                      "between computers. Leave it empty for the default. Nothing is deleted when you change it.")
        if os.environ.get(settings.ENV_SETTINGS_DIR, "").strip():
            self.settings_dir.setEnabled(False)
            note.setText(f"Set by the {settings.ENV_SETTINGS_DIR} environment variable on this computer.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#5f6368")
        wl.addWidget(note)
        lay.addWidget(where)

        tools = QGroupBox("This computer")
        tl = QHBoxLayout(tools)
        icon_btn = QPushButton("Create app icon")
        icon_btn.setToolTip(f"Put a FigLift icon {shortcuts.where()}")
        icon_btn.clicked.connect(self.create_icon)
        logs_btn = QPushButton("Open log folder")
        logs_btn.clicked.connect(lambda: open_folder(log_folder()))
        tl.addWidget(icon_btn)
        tl.addWidget(logs_btn)
        tl.addStretch(1)
        lay.addWidget(tools)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    # ---------------------------------------------------------------- AI labels
    AI_OFF = ("Off: FigLift still reads the numbers (axes and series), but you type each figure's axis titles, "
              "units and series names yourself.")
    AI_ON = ("A local AI model suggests axis titles, units and legend names for you to check. It runs only on "
             "your own computers (the ones below, then this one), never in the cloud, and never supplies numbers.")

    def _ai_group(self, ai: settings.AISettings) -> QGroupBox:
        box = QGroupBox("AI labels (optional)")
        al = QVBoxLayout(box)
        self.ai_enabled = QCheckBox("Suggest axis titles, units and series names with a local AI model")
        self.ai_enabled.setChecked(ai.enabled)
        al.addWidget(self.ai_enabled)
        self.ai_note = QLabel()
        self.ai_note.setWordWrap(True)
        al.addWidget(self.ai_note)
        self.ai_details = QWidget()
        form = QFormLayout(self.ai_details)
        form.setContentsMargins(0, 0, 0, 0)
        self.ai_model = QLineEdit(ai.model)
        self.ai_model.setPlaceholderText("best available (gemma4:12b, qwen3-vl:8b, …)")
        form.addRow("Model", self.ai_model)
        self.ai_workers = QPlainTextEdit(ai_router.format_workers(ai.workers))
        self.ai_workers.setPlaceholderText("One per line, tried in order, e.g.\n"
                                           "NOVA = http://btm-nova.your-tailnet.ts.net:8766\n"
                                           "MacBook = http://your-macbook.your-tailnet.ts.net:8766")
        self.ai_workers.setFixedHeight(64)
        self.ai_workers.setToolTip("Computers running `figlift-cli worker` (docs/WORKER.md). A busy one "
                                   "(e.g. running QuantaBench) passes the figure to the next.")
        form.addRow("Your other computers", self.ai_workers)
        self.ai_local = QCheckBox("Then this computer's own Ollama")
        self.ai_local.setChecked(ai.use_this_computer)
        self.ai_url = QLineEdit(ai.ollama_url)
        local_row = QWidget()
        lr = QHBoxLayout(local_row)
        lr.setContentsMargins(0, 0, 0, 0)
        lr.addWidget(self.ai_local)
        lr.addWidget(self.ai_url, 1)
        form.addRow("", local_row)
        check_row = QWidget()
        cr = QHBoxLayout(check_row)
        cr.setContentsMargins(0, 0, 0, 0)
        self.ai_check_btn = QPushButton("Check computers")
        self.ai_check_btn.clicked.connect(self.check_ai)
        cr.addWidget(self.ai_check_btn)
        token = "set (shared through the synced settings)" if ai.token else \
            "not set yet: starting `figlift-cli worker` once makes one"
        tok = QLabel(f"Worker token: {token}")
        tok.setStyleSheet("color:#5f6368")
        cr.addWidget(tok, 1)
        form.addRow("", check_row)
        self.ai_result = QLabel()
        self.ai_result.setWordWrap(True)
        self.ai_result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow("", self.ai_result)
        al.addWidget(self.ai_details)
        self.ai_enabled.toggled.connect(self._ai_toggled)
        self._ai_toggled(ai.enabled)
        return box

    def _ai_toggled(self, on: bool) -> None:
        self.ai_note.setText(self.AI_ON if on else self.AI_OFF)
        self.ai_note.setStyleSheet("color:#5f6368" if on else "color:#8a5a00")
        self.ai_details.setVisible(on)
        self.adjustSize()

    def _collect_ai(self, s: settings.Settings) -> None:
        s.ai.enabled = self.ai_enabled.isChecked()
        s.ai.model = self.ai_model.text().strip()
        s.ai.workers = ai_router.parse_workers(self.ai_workers.toPlainText())
        s.ai.use_this_computer = self.ai_local.isChecked()
        s.ai.ollama_url = self.ai_url.text().strip() or settings.AISettings().ollama_url

    def check_ai(self) -> None:
        s = settings.Settings.from_dict(self._current.to_dict())
        try:
            self._collect_ai(s)
        except ValueError as exc:
            self.ai_result.setText(str(exc))
            return
        from PySide6.QtWidgets import QApplication

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            checks = ai_router.Router(s.ai).check_all()
        finally:
            QApplication.restoreOverrideCursor()
        self.ai_result.setText("\n".join(c.summary() for c in checks) or "No computers set up.")

    def create_icon(self) -> None:
        try:
            made = shortcuts.create()
        except Exception as exc:
            log.exception("Creating the app icon failed")
            QMessageBox.warning(self, "App icon", f"Couldn't create the app icon:\n{exc}")
            return
        QMessageBox.information(self, "App icon",
                                f"FigLift's icon is now {shortcuts.where()}.\n\n" + "\n".join(str(p) for p in made))

    def collect(self) -> settings.Settings:
        """The edited settings (not saved)."""
        s = settings.Settings.from_dict(self._current.to_dict())
        s.projects_dir = settings.portable(self.projects.text()) if self.projects.text() else ""
        s.exports_dir = settings.portable(self.exports.text()) if self.exports.text() else ""
        s.examples_dir = settings.portable(self.examples.text()) if self.examples.text() else ""
        s.check_updates = self.check_updates.isChecked()
        self._collect_ai(s)
        return s

    def accept(self) -> None:
        try:
            new = self.collect()
        except ValueError as exc:  # a mistyped computer address
            QMessageBox.warning(self, "Settings", f"Check the AI computers list:\n{exc}")
            return
        wanted = self.settings_dir.text() if self.settings_dir.isEnabled() else str(self._settings_dir)
        try:
            changed = (Path(wanted).expanduser().resolve() != self._settings_dir.resolve()) if wanted else \
                (self._settings_dir.resolve() != settings.default_settings_dir().resolve())
            if changed:
                folder = settings.set_settings_dir(wanted or None)
                # the new folder may already hold settings (e.g. synced from another computer): keep its
                # recent lists, apply what was edited here
                there = settings.load()
                new.recent_projects = there.recent_projects or new.recent_projects
                new.recent_pdfs = there.recent_pdfs or new.recent_pdfs
                log.info("Settings folder is now %s", folder)
            settings.save(new)
        except OSError as exc:
            QMessageBox.warning(self, "Settings", f"Couldn't save the settings:\n{exc}")
            return
        self.result_settings = new
        super().accept()
