"""Regressions found in the pre-release review (v0.1.0)."""

from __future__ import annotations

import json
import os
import plistlib
import stat
import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest

from figlift import shortcuts
from figlift.core import project_io
from figlift.core.export_xlsx import sheet_name
from figlift.core.model import Figure, Project, Rect
from figlift.pdf.document import PdfDocument


# ---------------------------------------------------------------------- PDF coordinates
def _rotated_pdf(path: Path) -> Path:
    """A /Rotate 90 page (landscape figure page) with a red square and a tick label inside it."""
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=400)
    page.draw_rect(pymupdf.Rect(200, 100, 210, 110), color=(1, 0, 0), fill=(1, 0, 0))
    page.insert_text((202, 108), "8", fontsize=6)
    page.insert_text((300, 50), "Figure 7. A landscape plot.", fontsize=10, rotate=90)
    page.set_rotation(90)
    doc.save(str(path))
    doc.close()
    return path


def _red_box(img) -> tuple[float, float, float, float]:
    """Page-coordinate bounding box of the red pixels of a RenderedImage."""
    import numpy as np

    a = np.frombuffer(img.samples, dtype=np.uint8).reshape(img.height, img.stride)[:, : img.width * 3]
    a = a.reshape(img.height, img.width, 3)
    ys, xs = np.where((a[:, :, 0] > 200) & (a[:, :, 1] < 60))
    s = img.scale
    return (img.origin[0] + xs.min() / s, img.origin[1] + ys.min() / s,
            img.origin[0] + (xs.max() + 1) / s, img.origin[1] + (ys.max() + 1) / s)


def test_text_positions_match_rendering_on_rotated_page(tmp_path):
    with PdfDocument(_rotated_pdf(tmp_path / "rot.pdf")) as doc:
        x0, y0, x1, y1 = _red_box(doc.render(0, 2.0))  # where the square is drawn on screen
        words = {w[4]: w for w in doc.words_in(0, (0, 0, *doc.page_size(0)))}
        wx0, wy0, wx1, wy1, _ = words["8"]
        assert x0 - 1 <= wx0 < wx1 <= x1 + 1 and y0 - 1 <= wy0 < wy1 <= y1 + 1
        assert doc.text_in(0, (wx0 - 1, wy0 - 1, wx1 + 1, wy1 + 1)) == "8"
        fx0, fy0, *_ = words["Figure"]
        assert doc.caption_for(0, (fx0 - 20, fy0 - 200, fx0 + 250, fy0 - 5)).startswith("Figure 7")


def test_detail_render_is_placed_at_its_true_origin(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=400)
    page.draw_rect(pymupdf.Rect(200, 100, 210, 110), color=(1, 0, 0), fill=(1, 0, 0))
    doc.save(str(tmp_path / "a.pdf"))
    with PdfDocument(tmp_path / "a.pdf") as d:
        full = _red_box(d.render(0, 7.3))
        clip = _red_box(d.render(0, 7.3, (150.37, 60.41, 260.83, 150.1)))  # fractional clip corner
        assert clip == pytest.approx(full, abs=1e-6)  # was off by the clip's fraction of a pixel


# ---------------------------------------------------------------------- files
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_saved_project_is_not_private(tmp_path):
    out = project_io.save(Project(), tmp_path / "p.figlift")
    umask = os.umask(0)
    os.umask(umask)
    assert stat.S_IMODE(out.stat().st_mode) == 0o666 & ~umask
    assert [p.name for p in tmp_path.iterdir()] == ["p.figlift"]  # no temporary file left


def test_sheet_name_never_ends_with_apostrophe():
    label = "a" * 30 + "'s data"  # cut at 31 characters right after the apostrophe
    name = sheet_name(Figure(page=0, rect=Rect(0, 0, 1, 1), label=label), 0, set())
    assert name == "a" * 30 and not name.endswith("'")


# ---------------------------------------------------------------------- app icons
def test_mac_bundle_with_a_script(tmp_path):
    for _ in range(2):  # a second run replaces the first bundle instead of refusing it
        app = shortcuts.mac_bundle(tmp_path, python=Path(sys.executable), workdir=tmp_path, compiled=False)
        assert (app / "Contents" / "Info.plist").is_file()
        assert (app / "Contents" / "MacOS" / "launcher").is_file()
        assert (app / "Contents" / "Resources" / "figlift.icns").read_bytes()[:4] == b"icns"


def test_mac_bundle_falls_back_to_a_script_when_the_build_fails(tmp_path, monkeypatch):
    def fails(**_kw):
        raise subprocess.CalledProcessError(1, "clang", stderr="no such header")
    monkeypatch.setattr(shortcuts.macos_app, "build_app", fails)
    app = shortcuts.mac_bundle(tmp_path, python=Path(sys.executable), workdir=tmp_path, compiled=True)
    assert (app / "Contents" / "MacOS" / "launcher").is_file()


@pytest.mark.skipif(sys.platform != "darwin", reason="builds a real macOS app")
def test_mac_bundle_runs_python_inside_the_app(tmp_path):
    from figlift import macos_app

    if not macos_app.can_build():
        pytest.skip("no Command Line Tools")
    python = Path(sys.executable)
    app = shortcuts.mac_bundle(tmp_path, python=python, workdir=tmp_path, compiled=True)
    assert macos_app.bundle_is_current(app, python) and shortcuts._starts(app, python)
    assert not shortcuts._starts(app, tmp_path / "python")
    assert (app / "Contents" / "Resources" / "AppIcon.icns").is_file()
    info = app / "Contents" / "Info.plist"
    data = plistlib.loads(info.read_bytes())
    assert data["CFBundleIdentifier"] == shortcuts.BUNDLE_ID and data["LauncherArguments"] == ["-m", "figlift"]
    # start it with a harmless script instead of the app: same process, this environment's Python, and arguments
    out = tmp_path / "out.txt"
    script = tmp_path / "probe.py"
    script.write_text("import os, sys\n"
                      f"open({str(out)!r}, 'w').write('\\n'.join([str(os.getpid()), sys.prefix, "
                      "os.environ['APP_BUNDLE_PATH'], *sys.argv[1:]]))\n")
    data["LauncherArguments"] = [str(script)]
    info.write_bytes(plistlib.dumps(data))
    p = subprocess.Popen([str(app / "Contents" / "MacOS" / "FigLift"), "paper.pdf"])
    assert p.wait(60) == 0
    pid, prefix, bundle, arg = out.read_text().splitlines()
    assert int(pid) == p.pid and prefix == sys.prefix and arg == "paper.pdf"
    assert Path(bundle).resolve() == app.resolve()


def test_an_old_mac_bundle_is_rebuilt_but_none_is_made(tmp_path, monkeypatch):
    built = []
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(shortcuts.macos_app, "can_build", lambda: True)
    monkeypatch.setattr(shortcuts.macos_app, "build_app", lambda **kw: built.append(kw) or kw["dest_dir"])
    assert shortcuts.refresh_mac_bundle(tmp_path) is None                       # switched off in the tests
    monkeypatch.delenv(shortcuts.ENV_NO_REFRESH)
    assert shortcuts.refresh_mac_bundle(tmp_path) is None and built == []       # no icon: none is made
    shortcuts.mac_bundle(tmp_path, python=tmp_path / "other-venv" / "python", workdir=tmp_path, compiled=False)
    assert shortcuts.refresh_mac_bundle(tmp_path) is None and built == []       # another copy's icon stays its own
    app = shortcuts.mac_bundle(tmp_path, python=shortcuts._gui_python(), workdir=tmp_path, compiled=False)
    assert shortcuts.refresh_mac_bundle(tmp_path) == tmp_path and len(built) == 1
    assert built[0]["name"] == "FigLift" and built[0]["bundle_id"] == shortcuts.BUNDLE_ID
    monkeypatch.setattr(shortcuts.macos_app, "bundle_is_current", lambda *a: True)
    assert shortcuts.refresh_mac_bundle(tmp_path) is None and len(built) == 1   # nothing to do
    monkeypatch.setattr(shortcuts.macos_app, "bundle_is_current", lambda *a: 1 / 0)
    assert shortcuts.refresh_mac_bundle(tmp_path) is None                       # a problem never stops the app
    (app / "Contents" / "Info.plist").write_bytes(plistlib.dumps({"CFBundleIdentifier": "someone.else"}))
    assert shortcuts.refresh_mac_bundle(tmp_path) is None and len(built) == 1   # not ours


@pytest.mark.skipif(sys.platform != "win32", reason="Windows shortcuts")
def test_windows_shortcut_has_the_taskbar_id(tmp_path):
    made = shortcuts._windows([tmp_path])
    assert made == [tmp_path / "FigLift.lnk"] and made[0].is_file()
    ps = (f"(New-Object -ComObject Shell.Application).Namespace('{tmp_path}').ParseName('FigLift.lnk')"
          ".ExtendedProperty('System.AppUserModel.ID')")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=120)
    assert r.stdout.strip() == shortcuts.APP_ID == "io.github.brandonbtm29.figlift"


def test_powershell_gets_no_empty_arguments(tmp_path):
    cmd = shortcuts._powershell_command(tmp_path / "x.ps1")
    assert "" not in cmd and "-OldNames" not in cmd and "-Dirs" not in cmd
    cmd = shortcuts._powershell_command(tmp_path / "x.ps1", [tmp_path / "a", tmp_path / "b"])
    assert cmd[cmd.index("-Dirs") + 1] == f"{tmp_path / 'a'};{tmp_path / 'b'}"


# ---------------------------------------------------------------------- GUI
@pytest.fixture
def window(qapp, monkeypatch):
    from figlift import updater

    monkeypatch.setattr(updater, "check", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    from figlift.gui.main_window import MainWindow

    w = MainWindow(check_updates=False)
    w.show()
    w.activateWindow()
    qapp.processEvents()
    yield w
    w.editor.mark_saved()
    w._restarting = True
    w.close()
    w.deleteLater()
    qapp.processEvents()


def test_text_being_typed_is_saved_with_ctrl_s(window, qapp, tmp_path):
    from PySide6.QtTest import QTest
    from test_gui_support import make_figure_pdf

    truth = make_figure_pdf(tmp_path / "paper.pdf")
    window.open_pdf(tmp_path / "paper.pdf")
    window.view.show_page(truth["page"])
    fig = window.view.add_figure_box(Rect(*truth["figure_box"]))
    assert window.save_project_as(tmp_path / "p.figlift")
    window.panel.show_tab("details")
    edit = window.panel.axis_edits["x_title"]
    edit.setFocus()
    qapp.processEvents()
    if not edit.hasFocus():
        pytest.skip("no keyboard focus on this platform")
    QTest.keyClicks(edit, "Strain")
    window.act_save.trigger()  # Ctrl+S: the focus stays in the field
    saved = json.loads((tmp_path / "p.figlift").read_text(encoding="utf-8"))
    assert fig.x_title == "Strain" and saved["figures"][0]["x_title"] == "Strain"
    assert not window.editor.is_dirty


def test_recent_link_with_apostrophe_opens_the_file(window, tmp_path, monkeypatch):
    pdf = tmp_path / "O'Brien & Lee 2020.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    window.settings.add_recent("pdf", pdf)
    window.welcome.refresh()
    opened = []
    monkeypatch.setattr(window, "open_path", lambda p: opened.append(Path(p)) or True)
    window.welcome._open_recent("0")
    assert opened == [pdf.resolve()]
    assert "O&#x27;Brien &amp; Lee 2020.pdf" in window.welcome.recent.text()
