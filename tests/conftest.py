"""Keep tests away from real settings, logs and the network."""

import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path, monkeypatch):
    """Every test gets its own empty settings folder (never Brandon's SyncThing settings)."""
    monkeypatch.setenv("FIGLIFT_SETTINGS_DIR", str(tmp_path / "settings"))
    monkeypatch.setenv("FIGLIFT_NO_UPDATE_CHECK", "1")
    monkeypatch.setenv("FIGLIFT_NO_ICON_REFRESH", "1")   # never touch the real app icon
    yield


@pytest.fixture(scope="session")
def qapp():
    """One QApplication for all GUI tests (offscreen)."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


_exit_status = {"code": None}


def pytest_sessionfinish(session, exitstatus):
    _exit_status["code"] = int(exitstatus)


def pytest_unconfigure(config):
    """End the test process right after pytest has reported, skipping interpreter clean-up.

    PySide6 on Python 3.11 can abort while Python tears down Qt objects at exit ("bool_dealloc"),
    turning a fully green run into exit code 134 on CI. Nothing is left to do at that point.
    Linux only: on Windows, exiting this way while Qt is loaded crashes instead (access violation).
    """
    if (sys.platform.startswith("linux") and _exit_status["code"] is not None
            and sys.modules.get("PySide6.QtWidgets") is not None):
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(_exit_status["code"])
