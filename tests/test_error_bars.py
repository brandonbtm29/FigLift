"""Error bars: stored as the page positions of their ends, saved and opened, exported, read from vector
and image figures, and scored on the synthetic error-bar cases."""

from __future__ import annotations

import csv
import json
import math
import zipfile

import numpy as np
import openpyxl
import pytest

from figlift.core import project_io
from figlift.core.calibration import LOG, AxisPoint, Calibration
from figlift.core.export_xlsx import DASH, HEADER_ROW, export_csv, export_xlsx
from figlift.core.model import ErrorBars, Figure, Point, Project, Rect
from figlift.extract.base import MARKERS, VECTOR, Candidate, accept


def linear_cal() -> Calibration:
    """x: 100..300 pt = 0..100; y: 400..200 pt = 0..50 (0.25 per point, upward)."""
    return Calibration(AxisPoint(100, 400, 0), AxisPoint(300, 400, 100),
                       AxisPoint(100, 400, 0), AxisPoint(100, 200, 50))


def log_y_cal() -> Calibration:
    """y: 400..200 pt = 1..1e4 (a decade per 50 points)."""
    return Calibration(AxisPoint(100, 400, 0), AxisPoint(300, 400, 10),
                       AxisPoint(100, 400, 1), AxisPoint(100, 200, 1e4), y_scale=LOG)


def figure_with_bars(cal=None) -> Figure:
    fig = Figure(page=0, rect=Rect(90, 190, 310, 410), label="Fig. 2", x_title="Dose", x_unit="mg",
                 y_title="Uptake", y_unit="mg/g", calibration=cal or linear_cal())
    s = fig.add_series("PES")
    s.points = [Point(200, 300, err=ErrorBars(y=[(200, 320), (200, 280)])),                  # ± 5
                Point(120, 380, err=ErrorBars(y=[(120, 388), (120, 360)], x=[(110, 380), (130, 380)])),
                Point(260, 240)]                                                             # no bars
    return fig


# ---------------------------------------------------------------------- model
def test_point_list_forms_round_trip():
    plain, filled = Point(1.5, 2.25), Point(3, 4, filled=True)
    both = Point(5, 6, filled=True, err=ErrorBars(y=[(5, 9.123456), (5, 2)], x=[(7, 6)]))
    assert plain.to_list() == [1.5, 2.25]                      # as before: files without bars don't change
    assert filled.to_list() == [3, 4, "filled"]
    assert both.to_list() == [5, 6, "filled", {"xerr": [[7, 6]], "yerr": [[5, 9.1235], [5, 2]]}]
    for p in (plain, filled):
        assert Point.from_list(p.to_list()) == p
    again = Point.from_list(both.to_list())
    assert again.filled and again.err.x == [(7.0, 6.0)] and again.err.y == [(5.0, 9.1235), (5.0, 2.0)]
    assert Point.from_list([1, 2, {"yerr": []}]).err is None   # an empty entry is no error bar
    assert Point.from_list([1, 2, {"yerr": [[1, 3]]}]).err.y == [(1.0, 3.0)]   # bars without "filled"


def test_error_rows_follow_the_calibration():
    fig = figure_with_bars()
    s = fig.series[0]
    assert s.has_errors() and s.has_errors("y") and s.has_errors("x")
    rows, errs = fig.data_rows(s), fig.error_rows(s)
    assert [r[0] for r in rows] == pytest.approx([10, 50, 80])            # sorted by x, like the values
    assert errs[0] == pytest.approx((5, 5, 2, 5))                         # x ±5; y −2 / +5 (asymmetric)
    assert errs[1] == (None, None, pytest.approx(5), pytest.approx(5))
    assert errs[2] == (None, None, None, None)
    # re-calibrating changes the error values with the data values: nothing is stored but positions
    fig.calibration = Calibration(AxisPoint(100, 400, 0), AxisPoint(300, 400, 100),
                                  AxisPoint(100, 400, 0), AxisPoint(100, 200, 100))
    assert fig.error_rows(s)[1][2:] == pytest.approx((10, 10))
    s.sort_by_x = False                                                   # stored order: rows stay aligned
    assert [r[0] for r in fig.data_rows(s)] == pytest.approx([50, 10, 80])
    assert fig.error_rows(s)[0][2:] == pytest.approx((10, 10))


def test_error_rows_on_inverted_and_log_axes():
    fig = figure_with_bars(Calibration(AxisPoint(100, 400, 0), AxisPoint(300, 400, 100),
                                       AxisPoint(100, 200, 0), AxisPoint(100, 400, 50)))   # y grows downward
    low_on_page = fig.error_rows(fig.series[0])[0]
    assert low_on_page[2:] == pytest.approx((5, 2))           # the end lower on the page is now the + side

    fig = Figure(page=0, rect=Rect(0, 0, 400, 500), calibration=log_y_cal())
    s = fig.add_series("A")
    y, lo, hi = 100.0, 60.0, 140.0                            # a plain ±40: lopsided on a log axis

    def page_y(v):
        return 400 - 50 * math.log10(v)

    s.points = [Point(200, page_y(y), err=ErrorBars(y=[(200, page_y(lo)), (200, page_y(hi))])),
                Point(250, page_y(y), err=ErrorBars(y=[(250, page_y(hi))]))]     # only the upper half drawn
    assert abs((page_y(lo) - page_y(y)) - (page_y(y) - page_y(hi))) > 3        # not symmetric on the page
    both, upper = fig.error_rows(s)
    assert both[2:] == pytest.approx((40, 40))
    assert upper[2] is None and upper[3] == pytest.approx(40)
    assert Figure(page=0, rect=Rect(0, 0, 1, 1)).error_rows(s) == []           # not calibrated: no values


def test_accept_copies_error_bars():
    err = ErrorBars(y=[(1, 5), (1, -1)])
    c = Candidate("A", "#112233", MARKERS, [(1.0, 2.0), (3.0, 4.0)], VECTOR, errors=[err, None])
    assert c.n_errors == 1
    fig = Figure(page=0, rect=Rect(0, 0, 10, 10))
    s = accept(c, fig)
    assert s.points[0].err == err and s.points[0].err is not err and s.points[1].err is None
    assert Candidate("B", "#000000", MARKERS, [(0.0, 0.0)], VECTOR).errors == [None]
    with pytest.raises(ValueError):
        Candidate("C", "#000000", MARKERS, [(0.0, 0.0)], VECTOR, errors=[None, None])


# ---------------------------------------------------------------------- project files
def test_projects_without_error_bars_stay_format_1(tmp_path):
    fig = figure_with_bars()
    for p in fig.series[0].points:
        p.err = None
    out = project_io.save(Project(figures=[fig]), tmp_path / "plain")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["format"] == 1
    assert all(len(p) == 2 for p in data["figures"][0]["series"][0]["points"])


def test_error_bars_save_and_open(tmp_path):
    proj = Project(figures=[figure_with_bars()], title="A test paper")
    out = project_io.save(proj, tmp_path / "bars")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["format"] == project_io.FORMAT_ERRORS == 2
    assert data["figures"][0]["series"][0]["points"][0] == [200, 300, {"yerr": [[200, 320], [200, 280]]}]
    again = project_io.load(out)
    assert again.figures == proj.figures
    assert again.figures[0].error_rows(again.figures[0].series[0]) == proj.figures[0].error_rows(proj.figures[0].series[0])


def test_older_files_open_and_newer_ones_are_refused(tmp_path):
    old = {"app": "FigLift", "format": 1, "app_version": "0.4.4", "pdf": {}, "notes": "",
           "figures": [{"id": "f1", "page": 0, "rect": [0, 0, 10, 10],
                        "series": [{"name": "A", "points": [[1, 2], [3, 4, "filled"]]}]}]}
    path = tmp_path / "old.figlift"
    path.write_text(json.dumps(old), encoding="utf-8")
    pts = project_io.load(path).figures[0].series[0].points
    assert [(p.x, p.y, p.filled, p.err) for p in pts] == [(1, 2, False, None), (3, 4, True, None)]
    path.write_text(json.dumps(old | {"format": project_io.FORMAT + 1}), encoding="utf-8")
    with pytest.raises(project_io.ProjectFormatError, match="newer FigLift"):
        project_io.load(path)


# ---------------------------------------------------------------------- export
def test_excel_error_columns(tmp_path):
    fig = figure_with_bars()
    plain = fig.add_series("Control")
    plain.points = [Point(150, 350), Point(250, 250)]
    sym = fig.add_series("PVDF")
    sym.points = [Point(140, 300, err=ErrorBars(y=[(140, 310), (140, 290)])), Point(240, 300)]
    out = export_xlsx(Project(figures=[fig]), tmp_path / "bars.xlsx")
    wb = openpyxl.load_workbook(out)
    ws = wb["Fig. 2"]
    headers = [c.value for c in ws[HEADER_ROW] if c.value]
    assert headers == [
        f"PES{DASH}Dose (mg)", f"PES{DASH}Uptake (mg/g)", f"PES{DASH}± Dose (mg)",
        f"PES{DASH}− Uptake (mg/g)", f"PES{DASH}+ Uptake (mg/g)",          # −2 / +5 on one point: two columns
        f"Control{DASH}Dose (mg)", f"Control{DASH}Uptake (mg/g)",          # no bars: two columns, as before
        f"PVDF{DASH}Dose (mg)", f"PVDF{DASH}Uptake (mg/g)", f"PVDF{DASH}± Uptake (mg/g)"]
    rows = [[c.value for c in r] for r in ws.iter_rows(min_row=HEADER_ROW + 1, max_row=HEADER_ROW + 3)]
    assert rows[0][:5] == pytest.approx([10, 5, 5, 2, 5])
    assert rows[1][:5] == [pytest.approx(50), pytest.approx(25), None, pytest.approx(5), pytest.approx(5)]
    assert rows[2][2:5] == [None, None, None]                              # the point without bars
    assert rows[0][7:10] == pytest.approx([20, 25, 2.5]) and rows[1][9] is None
    meta = [[c.value for c in r] for r in wb["Metadata"].iter_rows()]
    assert any("PES: 3 (2 with error bars); Control: 2; PVDF: 2 (1 with error bars)" in str(v)
               for r in meta for v in r)

    # the chart draws the y bars from those columns, plus before minus as the file format requires
    with zipfile.ZipFile(out) as z:
        xml = z.read("xl/charts/chart1.xml").decode("utf-8")
    assert xml.count("<errBars>") == 2
    bars = xml[xml.index("<errBars>"):xml.index("</errBars>")]
    assert bars.index("<plus>") < bars.index("<minus>")
    assert "'Fig. 2'!$E$4:$E$6" in bars[bars.index("<plus>"):bars.index("<minus>")]
    assert "'Fig. 2'!$D$4:$D$6" in bars[bars.index("<minus>"):]
    chart = ws._charts[0]
    assert [s.errBars is not None for s in chart.series] == [True, False, True]
    assert chart.series[2].errBars.plus.numRef.f == chart.series[2].errBars.minus.numRef.f == "'Fig. 2'!$J$4:$J$5"


def test_a_plain_error_on_a_log_axis_is_one_column(tmp_path):
    fig = Figure(page=0, rect=Rect(0, 0, 400, 500), label="Log", calibration=log_y_cal())
    s = fig.add_series("A")
    s.points = [Point(200, 400 - 50 * math.log10(100), err=ErrorBars(y=[(200, 400 - 50 * math.log10(60)),
                                                                        (200, 400 - 50 * math.log10(140))]))]
    ws = openpyxl.load_workbook(export_xlsx(Project(figures=[fig]), tmp_path / "log.xlsx"))["Log"]
    assert ws.cell(HEADER_ROW, 3).value == f"A{DASH}± Y" and ws.cell(HEADER_ROW, 4).value is None
    assert ws.cell(HEADER_ROW + 1, 3).value == pytest.approx(40)


def test_csv_error_columns(tmp_path):
    fig = figure_with_bars()
    out = export_csv(Project(figures=[fig]), fig, tmp_path / "bars.csv")
    lines = out.read_text(encoding="utf-8-sig").splitlines()
    assert any(ln.startswith("# error columns:") for ln in lines)
    rows = list(csv.reader(ln for ln in lines if not ln.startswith("#")))
    assert rows[0] == [f"PES{DASH}Dose (mg)", f"PES{DASH}Uptake (mg/g)", f"PES{DASH}± Dose (mg)",
                       f"PES{DASH}− Uptake (mg/g)", f"PES{DASH}+ Uptake (mg/g)"]
    assert [float(v) for v in rows[1]] == pytest.approx([10, 5, 5, 2, 5])
    assert rows[2][2] == "" and rows[3][2:] == ["", "", ""]


# ---------------------------------------------------------------------- vector extraction
mpl = pytest.importorskip("matplotlib")
from figlift.bench import errorbars as eb  # noqa: E402
from figlift.bench.__main__ import main as bench_main  # noqa: E402
from figlift.bench.score import manual_calibration  # noqa: E402
from figlift.bench.synth import load_truth  # noqa: E402
from figlift.extract.vector import find_series  # noqa: E402
from figlift.pdf.document import PdfDocument  # noqa: E402

N_CASES = len(eb.VARIANTS)


@pytest.fixture(scope="module")
def err_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("errorbars")
    eb.generate_errorbars(out, n=N_CASES, seed=0)
    return out


def test_error_bar_cases_and_answer_key(err_dir):
    dirs = eb.errorbar_case_dirs(err_dir)
    assert [d.name for d in dirs] == [f"case_err_{i:03d}" for i in range(N_CASES)]
    truths = [load_truth(d) for d in dirs]
    assert [t["hard"] for t in truths] == eb.VARIANTS
    assert {t["y_scale"] for t in truths} == {"linear", "log"}
    for d, t in zip(dirs, truths):
        assert all((d / f).is_file() for f in ("figure.pdf", "figure_image.pdf", "figure.png"))
        x0, y0, x1, y1 = t["axes_box"]
        for s in t["series"]:
            for p in s["points"]:
                for axis, k in (("x", 0), ("y", 1)):
                    for side, (value, end) in enumerate(zip(p[f"{axis}err"], p[f"{axis}err_page"])):
                        assert (value is None) == (end is None)
                        if value is None:
                            continue
                        assert value >= 0 and x0 <= end[0] <= x1 and y0 <= end[1] <= y1   # inside the axes
                        assert end[1 - k] == pytest.approx(p["page_y" if axis == "x" else "page_x"])
                        # the lower-value end is left of / below the point on the page, the higher right / above
                        sign = (1 if side else -1) * (1 if axis == "x" else -1)
                        assert sign * (end[k] - p[f"page_{axis}"]) >= -1e-9
    one = next(t for t in truths if t["hard"] == "one_sided")
    assert all(p["yerr"][0] is None and p["yerr"][1] > 0 for s in one["series"] for p in s["points"])
    # deterministic: the same seed gives the same answer key
    again = eb.generate_errorbar_case(err_dir / "again", 1, seed=0)
    assert load_truth(again) == truths[1]


def test_answer_key_ends_are_drawn_in_the_pdf(err_dir):
    """Every bar end in the answer key is the end of a stroked segment in the vector PDF."""
    import pymupdf

    for d in eb.errorbar_case_dirs(err_dir)[:5]:
        t = load_truth(d)
        with pymupdf.open(d / "figure.pdf") as doc:
            ends = np.array([(q.x, q.y) for g in doc[0].get_drawings() for it in g["items"] if it[0] == "l"
                             for q in it[1:]])
        for s in t["series"]:
            for p in s["points"]:
                for end in (*p["xerr_page"], *p["yerr_page"]):
                    if end is not None:
                        assert np.min(np.hypot(*(ends - np.array(end)).T)) < 0.05, (d.name, end)


def test_vector_extraction_reads_every_error_bar(err_dir):
    for d in eb.errorbar_case_dirs(err_dir):
        score = eb.score_auto_errors(d, "vector")
        assert score.passes(eb.VECTOR_GATE_PCT), score
        assert (score.n_true == 0) == (score.variant in eb.NO_BARS)
        assert score.n_found == score.n_true == score.n_extracted


def test_vector_error_values_match_the_figure(err_dir):
    """The values that reach the export, on the asymmetric case: within 0.001 % of the axis range (what
    the PDF's own number precision allows)."""
    d = eb.errorbar_case_dirs(err_dir)[eb.VARIANTS.index("y_asym")]
    truth = load_truth(d)
    cal = manual_calibration(truth)
    with PdfDocument(d / "figure.pdf") as doc:
        w, h = doc.page_size(0)
        cands = find_series(doc, 0, (0, 0, w, h), calibration=cal)
    assert len(cands) == 1 and "error bars read on" in cands[0].notes
    fig = Figure(page=0, rect=Rect(0, 0, w, h), calibration=cal)
    s = accept(cands[0], fig)
    pts = sorted(truth["series"][0]["points"], key=lambda p: p["x"])
    span = truth["axis_limits"]["y"][1] - truth["axis_limits"]["y"][0]
    for (x, y, _), err, p in zip(fig.data_rows(s), fig.error_rows(s), pts):
        assert (x, y) == pytest.approx((p["x"], p["y"]), abs=1e-5 * span)
        assert err[:2] == (None, None)
        assert err[2:] == pytest.approx(p["yerr"], abs=1e-5 * span)
    assert any(abs(p["yerr"][0] - p["yerr"][1]) > 0.01 * span for p in pts)      # really asymmetric


def test_score_errors_counts_missed_wrong_and_spurious(err_dir):
    truth = load_truth(eb.errorbar_case_dirs(err_dir)[eb.VARIANTS.index("y_sym")])
    pts = truth["series"][0]["points"]
    xy = {"A": [(p["x"], p["y"]) for p in pts]}
    exact = {"A": [(None, None, *p["yerr"]) for p in pts]}
    n = 2 * len(pts)
    good = eb.score_errors(truth, xy, exact)
    assert (good.n_true, good.n_found, good.n_spurious) == (n, n, 0) and good.max_err_pct == pytest.approx(0)
    assert good.passes(0.1)

    none = eb.score_errors(truth, xy, {})                                  # values only: every bar missed
    assert (none.n_found, none.n_extracted, none.recall) == (0, 0, 0.0) and not none.passes(1.0)

    span = truth["axis_limits"]["y"][1] - truth["axis_limits"]["y"][0]
    off = {"A": [(None, None, m + 0.005 * span, p) for _, _, m, p in exact["A"]]}   # minus sides 0.5 % long
    wrong = eb.score_errors(truth, xy, off)
    assert wrong.max_err_pct == pytest.approx(0.5) and wrong.n_found == n
    assert wrong.passes(1.0) and not wrong.passes(0.1)

    extra = {"A": [(0.01 * span, None, m, p) for _, _, m, p in exact["A"]]}        # x bars that aren't there
    made_up = eb.score_errors(truth, xy, extra)
    assert made_up.n_spurious == len(pts) and not made_up.passes(1.0)


def test_errorbars_cli_and_reports(err_dir, capsys):
    assert bench_main(["errorbars", "score", str(err_dir)]) == 0
    out = capsys.readouterr().out
    assert f"{N_CASES}/{N_CASES} cases pass" in out and "0 spurious" in out
    report = (err_dir / "report_errorbars_vector.md").read_text(encoding="utf-8")
    assert report.count("| pass |") == N_CASES
    assert (err_dir / "report_errorbars_vector.csv").is_file()
    assert bench_main(["errorbars", "score", str(err_dir / "nothing-here")]) == 2


def test_error_bar_ending_inside_its_symbol_is_not_an_arrow(tmp_path):
    """A bar whose short side stays hidden behind its symbol, and a bar drawn on one side only, end inside
    the symbol like an arrow's shaft ends in its head. The symbols used to be thrown away as arrowheads."""
    from test_extract_vector import make_figure

    x = np.arange(1.0, 9.0)
    y = 2 + 0.7 * x

    def draw(ax):
        ax.errorbar(x, y, yerr=[np.full(8, 0.05), np.full(8, 0.9)], fmt="^", color="#d62728", markersize=6)
        for xi, yi in zip(x, y - 1.5):                       # upper halves only, from the symbol's centre
            ax.plot([xi, xi], [yi, yi + 0.8], color="#1f77b4", linewidth=1.0)
        ax.plot(x, y - 1.5, "s", color="#1f77b4", markersize=5)

    path, cal, _, _ = make_figure(tmp_path, draw)
    with PdfDocument(path) as doc:
        w, h = doc.page_size(0)
        cands = find_series(doc, 0, (0, 0, w, h), calibration=cal)
    assert sorted((c.marker, len(c.points), c.n_errors) for c in cands) == [("square", 8, 8), ("triangle", 8, 8)]
    fig = Figure(page=0, rect=Rect(0, 0, w, h), calibration=cal)
    for c in cands:
        s = accept(c, fig)
        for row in fig.error_rows(s):
            expected = (0.05, 0.9) if c.marker == "triangle" else (None, 0.8)
            assert row[:2] == (None, None)
            assert row[2] == (pytest.approx(expected[0], abs=1e-4) if expected[0] is not None else None)
            assert row[3] == pytest.approx(expected[1], abs=1e-4)


def test_an_arrow_is_still_an_arrow(tmp_path):
    """A shaft that stops at the base of a triangular head, pointing at a peak: still dropped."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=300, height=220)
    sh = page.new_shape()
    sh.draw_line((40, 190), (280, 190))
    sh.draw_line((40, 190), (40, 20))
    sh.finish(color=(0, 0, 0), width=0.8)
    for k in range(8):                                           # a series of circles
        sh.draw_circle((60 + 28 * k, 160 - 12 * k), 2.5)
    sh.finish(color=(0.84, 0.15, 0.16), fill=(0.84, 0.15, 0.16), width=1.0)
    sh.draw_line((200, 40), (200, 70))                           # arrow: shaft down to the head's base
    sh.finish(color=(0.12, 0.47, 0.71), width=1.0)
    sh.draw_polyline([(196, 70), (204, 70), (200, 78), (196, 70)])
    sh.finish(color=(0.12, 0.47, 0.71), fill=(0.12, 0.47, 0.71), width=1.0, closePath=True)
    sh.commit()
    doc.save(str(tmp_path / "arrow.pdf"))
    doc.close()
    with PdfDocument(tmp_path / "arrow.pdf") as d:
        cands = find_series(d, 0, (0, 0, 300, 220))
    assert [(c.kind, len(c.points)) for c in cands] == [(MARKERS, 8)]


# ---------------------------------------------------------------------- image extraction
def raster_series(folder):
    from figlift.extract import raster

    with PdfDocument(folder / "figure_image.pdf") as doc:
        w, h = doc.page_size(0)
        return raster.find_series(doc, 0, (0, 0, w, h))


# variants whose bar ends all stick out of their symbols: every one has to be read
CLEAR = ["y_sym", "y_asym", "line_y", "log_y", "shared_x", "one_sided", "open_symbols", "crossing", "mono",
         "outlined", "outlined_y", "fits_plain"]


@pytest.mark.parametrize("variant", eb.VARIANTS)
def test_image_extraction_reads_error_bars_and_makes_none_up(err_dir, variant):
    score = eb.score_auto_errors(eb.errorbar_case_dirs(err_dir)[eb.VARIANTS.index(variant)], "raster")
    assert score.n_spurious == 0 and score.n_extracted == score.n_found, score     # none made up, none wrong
    if variant in CLEAR:
        assert score.passes(eb.RASTER_GATE_PCT), score
    elif variant == "fits_y":     # four series on top of each other: much is hidden, nothing may be made up
        assert score.recall >= 0.3, score
    elif variant != "small":      # some ends hidden behind the symbol, or under the legend
        assert score.recall >= 0.75, score


@pytest.mark.parametrize("variant", ["outlined", "outlined_y", "fits_y", "fits_plain"])
def test_outlines_and_fit_lines_are_no_error_bars(tmp_path, variant):
    """The black outline of coloured symbols, and the dashes of a line running through the symbols."""
    for seed in (1, 2):
        score = eb.score_auto_errors(eb.generate_errorbar_case(tmp_path, eb.VARIANTS.index(variant), seed), "raster")
        assert score.n_spurious == 0 and score.recall >= (0.25 if variant == "fits_y" else 0.95), (seed, score)


def test_image_note_counts_the_ends_left_empty(err_dir):
    cands = raster_series(eb.errorbar_case_dirs(err_dir)[eb.VARIANTS.index("x_only")])
    assert len(cands) == 1                        # the black bars are no series of their own
    missing = 2 * len(cands[0].points) - sum(len(e.x) for e in cands[0].errors if e)
    assert missing > 0 and f"({missing} bar ends hidden or unclear, left empty)" in cands[0].notes


def test_image_figures_without_error_bars_get_none(tmp_path):
    from figlift.bench.synth import generate_case

    for i in (0, 3, 8):                           # "+", "x", open and solid symbols, crowded scatter plots
        assert not any(c.n_errors for c in raster_series(generate_case(tmp_path, i, seed=0)))


def drawn_figure(path, draw):
    """An image PDF (300 dpi) of a plot frame with whatever `draw(shape)` adds."""
    import pymupdf

    with pymupdf.open() as src, pymupdf.open() as out:
        page = src.new_page(width=300, height=250)
        page.draw_rect((40, 20, 280, 210), color=(0, 0, 0), width=1)
        draw(page)
        pix = page.get_pixmap(dpi=300)
        out.new_page(width=300, height=250).insert_image((0, 0, 300, 250), pixmap=pix)
        out.save(path)


BLUE, RED = (0.12, 0.47, 0.71), (0.84, 0.15, 0.16)


def test_image_bar_end_under_another_symbol_is_left_empty(tmp_path):
    """A bar is followed under another series; when it doesn't come out again its end is unknown."""
    xs = [70, 110, 150, 190, 230]

    def draw(page):
        for x in xs:
            page.draw_line((x, 80), (x, 140), color=BLUE, width=1)
            page.draw_circle((x, 110), 3, color=BLUE, fill=BLUE)
        page.draw_circle((110, 130), 3, color=RED, fill=RED)       # the bar runs on below it
        page.draw_circle((190, 140), 4, color=RED, fill=RED)       # this one covers the bar's end
        for x in (90, 170, 250):
            page.draw_circle((x, 170), 4, color=RED, fill=RED)

    drawn_figure(tmp_path / "figure_image.pdf", draw)
    blue = next(c for c in raster_series(tmp_path) if c.name.startswith("Blue"))
    assert [round(x) for x, _ in blue.points] == xs
    ends = [sorted(y for _, y in e.y) for e in blue.errors]
    for x, e in zip(xs, ends):
        assert e == pytest.approx([80] if x == 190 else [80, 140], abs=0.4), x
    assert "1 bar end hidden or unclear" in blue.notes


def test_image_connecting_lines_are_not_error_bars(tmp_path):
    """Steep and level lines from symbol to symbol are no bars."""
    pts = [(60, 180), (90, 60), (120, 180), (150, 180), (180, 180), (182, 70), (240, 70)]

    def draw(page):
        for a, b in zip(pts, pts[1:]):
            page.draw_line(a, b, color=BLUE, width=1)
        for p in pts:
            page.draw_circle(p, 3.5, color=BLUE, fill=BLUE)

    drawn_figure(tmp_path / "figure_image.pdf", draw)
    cands = raster_series(tmp_path)
    assert cands and not any(c.n_errors for c in cands)
