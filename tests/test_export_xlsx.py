"""Excel and CSV export."""

from __future__ import annotations

import csv

import openpyxl
import pytest

from figlift.core.calibration import LOG, AxisPoint, Calibration
from figlift.core.export_xlsx import DASH, HEADER_ROW, export_csv, export_xlsx, sheet_name
from figlift.core.model import Figure, Point, Project, Rect


def linear_cal() -> Calibration:
    return Calibration(AxisPoint(100, 400, 0), AxisPoint(300, 400, 100),
                       AxisPoint(100, 400, 0), AxisPoint(100, 200, 50))


def log_y_cal() -> Calibration:
    return Calibration(AxisPoint(100, 400, 0), AxisPoint(300, 400, 10),
                       AxisPoint(100, 400, 1), AxisPoint(100, 200, 1e4), y_scale=LOG)


def make_project() -> Project:
    f1 = Figure(page=0, rect=Rect(90, 190, 310, 410), label="Fig. 3b", caption="Stress–strain curves. " * 30,
                x_title="Strain", x_unit="%", y_title="Stress", y_unit="MPa", calibration=linear_cal())
    a = f1.add_series("PEG 4k")
    a.points = [Point(250, 300), Point(120, 380), Point(180, 330), Point(290, 210)]
    b = f1.add_series("=PEG 10k")  # must stay text, not become a formula
    b.points = [Point(150, 350), Point(110, 390)]
    f2 = Figure(page=2, rect=Rect(50, 60, 250, 260), label="Fig. 4", x_title="Time", x_unit="h",
                y_title="Viscosity", y_unit="Pa·s", calibration=log_y_cal())
    c = f2.add_series("Gel A")
    c.points = [Point(120, 350), Point(200, 300), Point(280, 250)]
    d = f2.add_series("Gel B")
    d.marker = "x"
    d.points = [Point(150, 380)]
    f3 = Figure(page=3, rect=Rect(0, 0, 10, 10), label="Fig. 5")
    f3.add_series().points = [Point(1, 1)]
    return Project(pdf_path="/papers/smith2024.pdf", pdf_sha256="ab" * 32, doi="10.1021/acs.macromol.4b00001",
                   title="Gels for PFAS", figures=[f1, f2, f3])


@pytest.fixture
def workbook(tmp_path):
    proj = make_project()
    out = export_xlsx(proj, tmp_path / "out")
    assert out.name == "out.xlsx" and out.is_file()
    return proj, openpyxl.load_workbook(out)


def test_sheets_headers_and_values(workbook):
    proj, wb = workbook
    assert wb.sheetnames == ["Fig. 3b", "Fig. 4", "Metadata"]
    assert wb.properties.creator == "FigLift"
    assert "Gels for PFAS" in wb.properties.title
    for fig in proj.figures[:2]:
        ws = wb[fig.label]
        assert ws.cell(1, 1).value.startswith(fig.label)
        assert ws.cell(2, 1).value is None
        assert ws.freeze_panes == f"A{HEADER_ROW + 1}"
        for i, s in enumerate(fig.series):
            col = 2 * i + 1
            assert ws.cell(HEADER_ROW, col).value == f"{s.name}{DASH}{fig.axis_header('x')}"
            assert ws.cell(HEADER_ROW, col + 1).value == f"{s.name}{DASH}{fig.axis_header('y')}"
            data = fig.data(s)
            for r, (x, y) in enumerate(data, start=HEADER_ROW + 1):
                assert isinstance(ws.cell(r, col).value, (int, float))  # a number, not text
                assert ws.cell(r, col).value == pytest.approx(x, abs=1e-9)
                assert ws.cell(r, col + 1).value == pytest.approx(y, rel=1e-9, abs=1e-9)
            assert ws.cell(HEADER_ROW + len(data) + 1, col).value is None  # different lengths
    title = wb["Fig. 3b"].cell(1, 1).value
    assert len(title) < 230 and title.endswith("…")
    assert wb["Fig. 3b"].cell(HEADER_ROW, 3).data_type == "s"
    assert "Pa·s" in wb["Fig. 4"].cell(HEADER_ROW, 2).value


def test_charts(workbook):
    _, wb = workbook
    (lin,) = wb["Fig. 3b"]._charts
    (log,) = wb["Fig. 4"]._charts
    assert len(lin.series) == 2 and len(log.series) == 2
    for chart in (lin, log):
        assert chart.x_axis.delete is False and chart.y_axis.delete is False
    assert log.y_axis.scaling.logBase == 10
    assert log.x_axis.scaling.logBase is None and lin.y_axis.scaling.logBase is None
    lo, hi = log.y_axis.scaling.min, log.y_axis.scaling.max
    assert lo > 0 and hi > lo and float(f"{lo:e}".split("e")[0]) == 1.0
    assert lin.x_axis.scaling.min <= 10 and lin.x_axis.scaling.max >= 95
    s = log.series[1]
    assert s.marker.symbol == "x"
    assert s.graphicalProperties.line.noFill


def test_metadata_sheet(workbook):
    proj, wb = workbook
    ws = wb["Metadata"]
    cells = {ws.cell(r, 1).value: ws.cell(r, 2) for r in range(1, 20)}
    doi = cells["DOI"]
    assert doi.value == proj.doi
    assert doi.hyperlink.target == f"https://doi.org/{proj.doi}"
    assert cells["PDF file"].value == "smith2024.pdf"
    assert cells["PDF SHA-256"].value == proj.pdf_sha256
    assert "top-left" in ws.cell(2, 1).value

    header_row = next(r for r in range(1, 30) if ws.cell(r, 1).value == "Sheet")
    header = [c.value for c in ws[header_row]]
    rows = {ws.cell(r, 2).value: [c.value for c in ws[r]] for r in range(header_row + 1, header_row + 4)}
    status = header.index("Status")
    assert rows["Fig. 3b"][status] == "exported"
    assert rows["Fig. 4"][header.index("Page")] == 3
    assert rows["Fig. 4"][header.index("Y scale")] == "log"
    assert "%" in rows["Fig. 4"][[i for i, h in enumerate(header) if h.startswith("Resolution")][0]]
    assert rows["Fig. 5"][status].startswith("skipped: Place the axis points")
    assert rows["Fig. 5"][0] in (None, "")


def test_export_subset(tmp_path):
    proj = make_project()
    wb = openpyxl.load_workbook(export_xlsx(proj, tmp_path / "one.xlsx", figures=[proj.figures[1]]))
    assert wb.sheetnames == ["Fig. 4", "Metadata"]


def test_csv(tmp_path):
    proj = make_project()
    fig = proj.figures[1]
    out = export_csv(proj, fig, tmp_path / "fig4.csv")
    lines = out.read_text(encoding="utf-8-sig").splitlines()
    comments = [ln for ln in lines if ln.startswith("#")]
    assert any("doi: 10.1021" in ln for ln in comments) and any("page: 3" in ln for ln in comments)
    rows = list(csv.reader(ln for ln in lines if not ln.startswith("#")))
    assert rows[0][0] == f"Gel A{DASH}Time (h)"
    data_a = fig.data(fig.series[0])
    assert [float(r[1]) for r in rows[1:]] == pytest.approx([y for _, y in data_a], rel=1e-12)
    assert rows[2][2] == ""  # Gel B has only one point
    with pytest.raises(ValueError, match="calibrated"):
        export_csv(proj, proj.figures[2], tmp_path / "bad.csv")


def test_csv_marks_filled_points(tmp_path):
    """Filled points (bridged across a crossing, grey italics in Excel) must not pass for readings in a CSV."""
    proj = make_project()
    fig = proj.figures[1]
    s = fig.series[0]
    for p in s.points[1:3]:
        p.filled = True
    lines = export_csv(proj, fig, tmp_path / "f.csv").read_text(encoding="utf-8-sig").splitlines()
    note = [ln for ln in lines if ln.startswith(f"# filled in, not read ({s.name})")]
    rows = [i + 1 for i, (_x, _y, f) in enumerate(fig.data_rows(s)) if f]
    assert len(note) == 1 and f"2 of {len(s.points)} points" in note[0]
    assert note[0].endswith(f"data rows {rows[0]}-{rows[1]}" if rows[1] == rows[0] + 1 else f"{rows[0]}, {rows[1]}")
    assert not any(ln.startswith(f"# filled in, not read ({fig.series[1].name})") for ln in lines)


def test_sheet_name_rules():
    def fig(label):
        return Figure(page=0, rect=Rect(0, 0, 1, 1), label=label)

    taken = {"Metadata"}
    assert sheet_name(fig(""), 2, taken) == "Figure 3"
    assert sheet_name(fig("Fig. [3]: a/b*c?d\\e"), 0, taken) == "Fig. 3 a b c d e"
    long = "Figure 12 — temperature dependence of storage modulus"
    first = sheet_name(fig(long), 0, taken)
    assert len(first) == 31 and first == long[:31]
    second = sheet_name(fig(long), 1, taken)
    assert len(second) <= 31 and second.endswith("(2)") and second != first
    assert sheet_name(fig("metadata"), 0, taken) == "metadata (2)"
    assert sheet_name(fig("FIGURE 3"), 0, taken) == "FIGURE 3 (2)"
    assert sheet_name(fig("[]:*?"), 6, taken) == "Figure 7"
    assert len(taken) == 8
