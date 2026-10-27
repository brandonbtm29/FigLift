"""Keep tests away from real settings, logs and the network."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path, monkeypatch):
    """Every test gets its own empty settings folder (never Brandon's SyncThing settings)."""
    monkeypatch.setenv("FIGLIFT_SETTINGS_DIR", str(tmp_path / "settings"))
    monkeypatch.setenv("FIGLIFT_NO_UPDATE_CHECK", "1")
    yield


@pytest.fixture(scope="session")
def qapp():
    """One QApplication for all GUI tests (offscreen)."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app
