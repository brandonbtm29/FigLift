"""Start the FigLift desktop app: ``python -m figlift [file.pdf | project.figlift]``."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from .. import __version__, crash_log, settings, shortcuts

log = logging.getLogger(__name__)
OPENABLE = (".pdf", ".figlift")


def _set_windows_app_id() -> None:
    """Group the running window with pinned shortcuts on the Windows taskbar (same ID as shortcuts.py)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(shortcuts.APP_ID)
    except Exception:  # noqa: S110 - cosmetic only
        pass


def should_check_updates() -> bool:
    """Startup update check: off when FIGLIFT_NO_UPDATE_CHECK is set or switched off in Settings."""
    if os.environ.get("FIGLIFT_NO_UPDATE_CHECK", "").strip():
        return False
    return bool(settings.load().check_updates)


def files_to_open(args: list[str]) -> list[Path]:
    """PDFs and .figlift projects among command-line arguments."""
    return [Path(a) for a in args if Path(a).suffix.lower() in OPENABLE]


def make_window(files: list[Path] | None = None, check_updates: bool | None = None):
    """Create and show the main window, opening `files` (the last project/PDF wins)."""
    from .main_window import MainWindow

    window = MainWindow(check_updates=should_check_updates() if check_updates is None else check_updates)
    window.show()
    for f in files or []:
        if f.is_file():
            window.open_path(f)
        else:
            log.warning("File to open not found: %s", f)
    return window


def main(argv: list[str] | None = None) -> int:
    """Run the app. `argv` are the arguments after the program name (default: ``sys.argv[1:]``)."""
    crash_log.setup("figlift", crash_log.user_log_dir("FigLift"), __version__)
    _set_windows_app_id()

    from PySide6.QtWidgets import QApplication

    from .main_window import app_icon

    args = list(sys.argv[1:] if argv is None else argv)
    app = QApplication.instance() or QApplication([sys.argv[0] if sys.argv else "figlift", *args])
    app.setApplicationName("FigLift")
    app.setOrganizationName("FigLift")
    app.setApplicationVersion(__version__)
    app.setWindowIcon(app_icon())
    shortcuts.refresh_in_background()      # macOS, after an update: FigLift.app may need the new launcher

    qt_args = app.arguments()[1:] if argv is None else args  # Qt removes its own options (-style …)
    window = make_window(files_to_open(qt_args))
    code = app.exec()
    del window
    return code


if __name__ == "__main__":
    raise SystemExit(main())
