"""Saving and opening .figlift project files."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pymupdf
import pytest

from figlift.core import project_io
from figlift.core.calibration import LOG, AxisPoint, Calibration
from figlift.core.model import Figure, Point, Project, Rect
from figlift.core.project_io import ProjectFormatError, find_moved_pdf, load, save


def make_pdf(path: Path, text: str = "Synthetic paper doi:10.1234/figlift.test") -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


def make_project(pdf: Path) -> Project:
    cal = Calibration(AxisPoint(100.5, 400.25, 0.0), AxisPoint(300.125, 401.0, 50.0),
                      AxisPoint(101.0, 400.0, 1.0), AxisPoint(99.5, 200.0, 1000.0), y_scale=LOG)
    fig = Figure(page=0, rect=Rect(90, 150, 320, 420), label="Fig. 3b", caption="Tensile – stress “curves”",
                 x_title="Strain", x_unit="%", y_title="Modulus", y_unit="MPa", calibration=cal, notes="panel b")
    a = fig.add_series("PEG 4k")
    a.points = [Point(120.5, 300.25), Point(150.0, 250.0)]
    a.notes = "filled circles"
    b = fig.add_series("PEG 10k")
    b.color, b.marker, b.method = "#123456", "diamond", "vector"
    b.points = [Point(200.0, 210.0)]
    fig2 = Figure(page=1, rect=Rect(10, 20, 30, 40))  # not calibrated
    return Project(pdf_path=str(pdf), doi="10.1234/figlift.test", title="A test paper",
                   figures=[fig, fig2], notes="from the 2026 review")


def test_round_trip_preserves_everything(tmp_path):
    pdf = make_pdf(tmp_path / "paper.pdf")
    proj = make_project(pdf)
    out = save(proj, tmp_path / "proj")
    assert out == (tmp_path / "proj.figlift").resolve()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["app"] == "FigLift" and data["format"] == 1   # no error bars: the original format
    assert data["pdf"]["relative"] == "paper.pdf"
    assert data["pdf"]["sha256"] == proj.pdf_sha256 != ""
    assert not list(tmp_path.glob("*.tmp"))

    again = load(out)
    assert again == proj
    assert again.figures[0].calibration.y_scale == LOG
    assert again.figures[0].series[1].marker == "diamond"
    flat = [v for xy in again.figures[0].data(again.figures[0].series[0]) for v in xy]
    assert flat == pytest.approx([v for xy in proj.figures[0].data(proj.figures[0].series[0]) for v in xy], rel=1e-12)


def test_relative_pdf_found_after_moving_folder(tmp_path):
    src = tmp_path / "old"
    (src / "papers").mkdir(parents=True)
    (src / "projects").mkdir()
    pdf = make_pdf(src / "papers" / "paper.pdf")
    out = save(make_project(pdf), src / "projects" / "p.figlift")
    assert json.loads(out.read_text(encoding="utf-8"))["pdf"]["relative"] == "../papers/paper.pdf"

    moved = tmp_path / "new"
    shutil.move(src, moved)
    proj = load(moved / "projects" / "p.figlift")
    assert Path(proj.pdf_path) == (moved / "papers" / "paper.pdf").resolve()


def test_missing_pdf_keeps_stored_path_and_find_moved_pdf(tmp_path):
    pdf = make_pdf(tmp_path / "paper.pdf")
    make_pdf(tmp_path / "other.pdf", text="a different paper")
    out = save(make_project(pdf), tmp_path / "proj.figlift")
    elsewhere = tmp_path / "downloads"
    elsewhere.mkdir()
    shutil.move(out, elsewhere / "proj.figlift")
    renamed = shutil.move(pdf, elsewhere / "renamed.pdf")

    proj = load(elsewhere / "proj.figlift")
    assert proj.pdf_path == str(pdf.resolve())  # neither absolute nor relative path exists
    assert find_moved_pdf(proj, [tmp_path / "nope", tmp_path, elsewhere]) == Path(renamed).resolve()
    assert find_moved_pdf(proj, [tmp_path]) is None
    proj.pdf_sha256 = ""
    assert find_moved_pdf(proj, [elsewhere]) is None


def test_newer_format_refused(tmp_path):
    out = save(Project(), tmp_path / "p.figlift")
    data = json.loads(out.read_text(encoding="utf-8"))
    data["format"] = project_io.FORMAT + 1
    out.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ProjectFormatError, match="newer FigLift"):
        load(out)


@pytest.mark.parametrize("content", ['{"figures": []}', '[1, 2, 3]', "not json at all",
                                     '{"app": "SomethingElse", "format": 1}'])
def test_non_figlift_file_refused(tmp_path, content):
    p = tmp_path / "x.figlift"
    p.write_text(content, encoding="utf-8")
    with pytest.raises(ProjectFormatError, match="not a FigLift project"):
        load(p)


def test_damaged_figure_refused(tmp_path):
    p = tmp_path / "x.figlift"
    p.write_text(json.dumps({"app": "FigLift", "format": 1, "figures": [{"page": 0}]}), encoding="utf-8")
    with pytest.raises(ProjectFormatError, match="damaged"):
        load(p)
