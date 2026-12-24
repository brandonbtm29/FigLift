"""Excel and CSV export of digitized data, with provenance.

The workbook has one sheet per calibrated figure (its data in two columns per series, error columns
after them for a series with error bars, plus a native Excel scatter chart of it) and a "Metadata" sheet recording where every number came from: the PDF and
its DOI and fingerprint, the page and box of each figure, the calibration points, the method and an
estimate of the resolution. Values are stored at full precision; only the display is rounded.
"""

from __future__ import annotations

import csv
import math
import re
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.chart import Reference, ScatterChart
from openpyxl.chart import Series as ChartSeries
from openpyxl.chart.data_source import NumDataSource, NumRef
from openpyxl.chart.error_bar import ErrorBars
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

from .. import __version__
from .calibration import LOG
from .model import Figure, Project, Series

DASH = " – "  # between series name and axis header in column headers
FILLED_FONT = Font(italic=True, color="808080")  # values bridged across a crossing (Point.filled)
PLUS_MINUS, MINUS, PLUS = "±", "−", "+"   # in front of the axis header in an error column's header
SYMMETRIC_PT = 0.5   # two sides of a bar that differ by less than this on the page count as one ± value
HEADER_ROW = 3  # row 1: title, row 2: blank, row 3: column headers, data from row 4
METADATA = "Metadata"
CAPTION_CHARS = 200
_BAD_SHEET_CHARS = re.compile(r"[\[\]:*?/\\]")
# our marker names -> Excel (DrawingML) marker symbols
MARKER_SYMBOLS = {"circle": "circle", "square": "square", "triangle": "triangle", "diamond": "diamond",
                  "x": "x", "plus": "plus"}


# ---------------------------------------------------------------------------------------------- helpers
def sheet_name(figure: Figure, index: int, taken: set[str]) -> str:
    """An Excel-safe, unique sheet name for `figure` (its label, else "Figure N" with N = index + 1).

    Excel forbids ``[ ] : * ? / \\`` in sheet names, limits them to 31 characters and treats names that
    differ only in upper/lower case as the same. The chosen name is added to `taken`.
    """
    base = " ".join(_BAD_SHEET_CHARS.sub(" ", figure.label or "").split()).strip("'")
    base = base or f"Figure {index + 1}"
    if base.casefold() == "history":  # reserved by Excel
        base += " 1"
    used = {t.casefold() for t in taken}
    name, n = base[:31].rstrip(" '"), 1  # cutting may leave an apostrophe at the end: Excel refuses that
    while name.casefold() in used:
        n += 1
        suffix = f" ({n})"
        name = base[:31 - len(suffix)].rstrip() + suffix
    taken.add(name)
    return name


def _clean(text) -> str:
    """Text safe for an Excel cell (no control characters)."""
    return ILLEGAL_CHARACTERS_RE.sub("", str(text))


# A CSV cell starting with one of these is read as a formula by Excel and LibreOffice ("formula injection")
_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")
_PLAIN_NUMBER = re.compile(r"^[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?$")


def csv_safe(text) -> str:
    """A CSV cell that a spreadsheet shows as text, never runs as a formula.

    Text starting with ``=``, ``+``, ``-`` or ``@`` (a series named "=A1+B1", "-dry", "@25 °C") gets an
    apostrophe in front, the usual way to tell Excel "this is text". Plain numbers ("-5", "+0.5", "-1e-3")
    are left alone."""
    s = str(text)
    if s.startswith(_FORMULA_START) and not _PLAIN_NUMBER.match(s.strip()):
        return "'" + s
    return s


_CELL_START = re.compile(r"(^|[,;\t]\s*)([=+\-@])")


def _csv_safe_line(text: str) -> str:
    """A "# key: value" comment line made safe: a spreadsheet that opens the CSV splits it at commas (or
    semicolons), so every piece that would start with a formula character gets an apostrophe."""
    def fix(m: re.Match) -> str:
        rest = text[m.end(2) - 1:]
        piece = re.split(r"[,;\t]", rest, maxsplit=1)[0]
        return m.group(0) if _PLAIN_NUMBER.match(piece.strip()) else f"{m.group(1)}'{m.group(2)}"

    return _CELL_START.sub(fix, text)


def _put(ws, row: int, col: int, value):
    """Write a value; text is written as text even if it starts with "=" (never as a formula)."""
    cell = ws.cell(row=row, column=col)
    if isinstance(value, str):
        cell.value = _clean(value)
        cell.data_type = "s"
    else:
        cell.value = value
    return cell


def _snippet(text: str, n: int = CAPTION_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n - 1].rstrip() + "…"


def _headers(figure: Figure, series: Series) -> tuple[str, str]:
    return (f"{series.name}{DASH}{figure.axis_header('x')}", f"{series.name}{DASH}{figure.axis_header('y')}")


def _error_columns(figure: Figure, series: Series) -> list[tuple[str, str, str, list[float | None]]]:
    """The error columns of `series`, in sheet order: (axis, side, header, values), one value per data
    row (None = the figure shows no bar there).

    An axis whose bars all have two equal sides gets one ``±`` column; otherwise it gets a ``−`` and a
    ``+`` column. "Equal" allows for what can't be read off the page: 2 % of the bar, or the value of
    half a point (1/144 in) at that position. The ± value is the mean of the two sides.
    """
    if not series.has_errors():
        return []
    rows = figure.data_rows(series)
    errors = figure.error_rows(series)
    cal = figure.calibration
    res = cal.resolution(step=SYMMETRIC_PT)
    out = []
    for k, axis in enumerate("xy"):
        if not series.has_errors(axis):
            continue
        minus = [e[2 * k] for e in errors]
        plus = [e[2 * k + 1] for e in errors]
        log = (cal.x_scale, cal.y_scale)[k] == LOG
        symmetric = True
        for row, m, p in zip(rows, minus, plus):
            if m is None and p is None:
                continue
            floor = res[k] * (abs(row[k]) if log else 1.0)
            if m is None or p is None or abs(p - m) > 0.02 * max(p, m) + floor:
                symmetric = False
                break
        head = f"{series.name}{DASH}{{}} {figure.axis_header(axis)}"
        if symmetric:
            out.append((axis, PLUS_MINUS, head.format(PLUS_MINUS),
                        [None if m is None else (m + p) / 2 for m, p in zip(minus, plus)]))
        else:
            out.append((axis, MINUS, head.format(MINUS), minus))
            out.append((axis, PLUS, head.format(PLUS), plus))
    return out


def _number_format(values: list[float]) -> str:
    """About 6 significant digits for the largest value of a column; scientific for extreme ranges."""
    mags = [abs(v) for v in values if v]
    if not mags:
        return "General"
    big, small = max(mags), min(mags)
    if big >= 1e6 or big < 1e-3 or big / small > 1e5:
        return "0.00000E+00"
    decimals = max(0, 5 - math.floor(math.log10(big)))
    return "0." + "0" * decimals if decimals else "0"


def _axis_limits(values: list[float], log: bool) -> tuple[float, float, float | None]:
    """Axis (min, max, tick step) around the data.

    Log axes: whole decades bounding the data (Excel picks the ticks). Linear axes: at least 2 % padding,
    rounded outward to a round tick step (1, 2 or 5 x 10^n), so the tick labels are round numbers and the
    padding usually ends up around 5 %.
    """
    lo, hi = min(values), max(values)
    if log:
        lo_e, hi_e = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
        if hi_e == lo_e:
            hi_e += 1
        return 10.0 ** lo_e, 10.0 ** hi_e, None
    span = hi - lo or abs(hi) or 1.0
    plo, phi = lo - 0.02 * span, hi + 0.02 * span
    rough = span / 6
    mag = 10.0 ** math.floor(math.log10(rough))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= rough * (1 - 1e-9))
    plo, phi = math.floor(plo / step + 1e-9) * step, math.ceil(phi / step - 1e-9) * step
    if lo >= 0 > plo:  # don't push all-positive data below zero just for padding
        plo = 0.0
    if hi <= 0 < phi:
        phi = 0.0
    return plo, phi, step


def _resolution_text(figure: Figure) -> str:
    """Per-figure error estimate: how much one point (1/72 in) on the page changes x and y."""
    rx, ry = figure.calibration.resolution()
    parts = []
    for axis, r, scale, unit in (("x", rx, figure.calibration.x_scale, figure.x_unit),
                                 ("y", ry, figure.calibration.y_scale, figure.y_unit)):
        if scale == LOG:
            parts.append(f"{axis}: {r * 100:.3g} % per pt (log axis, relative)")
        else:
            parts.append(f"{axis}: {r:.3g}{(' ' + unit.strip()) if unit.strip() else ''} per pt")
    return "; ".join(parts)


def _doi_url(doi: str) -> str:
    doi = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", doi.strip(), flags=re.I)
    return f"https://doi.org/{doi}" if doi else ""


def _cal_point_text(p) -> str:
    return f"page ({p.x:.2f}, {p.y:.2f}) pt = {p.value:.10g}" if p else ""


# ---------------------------------------------------------------------------------------------- sheets
def _write_figure_sheet(ws, figure: Figure) -> None:
    title = figure.label or ws.title
    if figure.caption.strip():
        title += f" — {_snippet(figure.caption)}"
    _put(ws, 1, 1, title).font = Font(bold=True, size=12)

    columns: list[tuple[Series, list[tuple[float, float]], int, dict]] = []
    col = 1
    for s in figure.series:
        rows = figure.data_rows(s)
        data = [(x, y) for x, y, _ in rows]
        error_cols: dict[tuple[str, str], int] = {}   # (axis, side) -> sheet column
        columns.append((s, data, col, error_cols))
        cells = [(header, [xy[k] for xy in data], True) for k, header in enumerate(_headers(figure, s))]
        for axis, side, header, values in _error_columns(figure, s):
            error_cols[(axis, side)] = col + len(cells)
            cells.append((header, values, False))
        for k, (header, values, is_value) in enumerate(cells):
            c = _put(ws, HEADER_ROW, col + k, header)
            c.font = Font(bold=True)
            c.alignment = Alignment(wrap_text=True, vertical="bottom")
            fmt = _number_format([v for v in values if v is not None])
            for r, (v, row) in enumerate(zip(values, rows), start=HEADER_ROW + 1):
                if v is None:   # no bar at this point: the cell stays empty
                    continue
                cell = ws.cell(row=r, column=col + k, value=float(v))
                cell.number_format = fmt
                if is_value and row[2]:  # bridged across a crossing or gap, not seen in the figure
                    cell.font = FILLED_FONT
            ws.column_dimensions[get_column_letter(col + k)].width = min(max(len(header) * 0.9 + 2, 12), 32)
        col += len(cells)
    ws.freeze_panes = ws.cell(row=HEADER_ROW + 1, column=1)

    plotted = [(s, data, c, e) for s, data, c, e in columns if data]
    if not plotted:
        return
    chart = ScatterChart()
    chart.title = _clean(figure.label or ws.title)
    chart.style = 13
    chart.height, chart.width = 11, 17  # cm
    for s, data, c, error_cols in plotted:
        first, last = HEADER_ROW + 1, HEADER_ROW + len(data)
        xs = Reference(ws, min_col=c, min_row=first, max_row=last)
        ys = Reference(ws, min_col=c + 1, min_row=first, max_row=last)
        cs = ChartSeries(ys, xs, title=_clean(s.name))
        color = s.color.lstrip("#").upper() or "000000"
        cs.marker.symbol = MARKER_SYMBOLS.get(s.marker, "circle")
        cs.marker.size = 7
        cs.marker.graphicalProperties.solidFill = color
        cs.marker.graphicalProperties.line.solidFill = color
        if s.sort_by_x:
            cs.graphicalProperties.line.noFill = True  # markers only: these are digitized points
        else:  # points in their own order (a loop): join them, straight, so the loop shows
            cs.graphicalProperties.line.solidFill = color
            cs.graphicalProperties.line.width = 15875  # EMU, 1.25 pt
        cs.smooth = False
        cs.errBars = _chart_error_bars(ws, error_cols, first, last)
        chart.series.append(cs)

    cal = figure.calibration
    chart.x_axis.axPos, chart.x_axis.majorGridlines = "b", None
    for axis, scale, k in ((chart.x_axis, cal.x_scale, 0), (chart.y_axis, cal.y_scale, 1)):
        values = [xy[k] for _, data, _, _ in plotted for xy in data]
        for s, data, _, error_cols in plotted:   # room for the error bars the chart draws
            if any(a == "xy"[k] for a, _side in error_cols) and "xy"[k] == _chart_error_axis(error_cols):
                for xy, e in zip(data, figure.error_rows(s)):
                    values += [v for v in (xy[k] - (e[2 * k] or 0.0), xy[k] + (e[2 * k + 1] or 0.0))
                               if scale != LOG or v > 0]
        axis.title = _clean(figure.axis_header("xy"[k]))
        axis.delete = False  # recent Excel hides axes unless this is explicit
        axis.crosses = "min"  # axes along the bottom/left edges, as in a paper figure
        axis.majorTickMark = "out"
        axis.number_format = "General"
        if scale == LOG:
            axis.scaling.logBase = 10
        axis.scaling.min, axis.scaling.max, axis.majorUnit = _axis_limits(values, scale == LOG)
    ws.add_chart(chart, f"{get_column_letter(col + 1)}{HEADER_ROW}")


def _chart_error_axis(error_cols: dict[tuple[str, str], int]) -> str:
    """The axis whose error bars the chart shows: "y" when the series has y bars, else "x", else ""."""
    axes = {a for a, _side in error_cols}
    return "y" if "y" in axes else ("x" if "x" in axes else "")


# openpyxl writes ``minus`` before ``plus``; the file format's schema has ``plus`` first, and Excel reads
# charts in schema order
_ERROR_BAR_ORDER = ("errDir", "errBarType", "errValType", "noEndCap", "plus", "minus", "val", "spPr")


def _chart_error_bars(ws, error_cols: dict[tuple[str, str], int], first: int, last: int) -> ErrorBars | None:
    """Excel error bars for a chart series, pointing at its error columns (an empty cell counts as 0).
    The y bars when the series has them, otherwise the x bars: a chart series written here holds one set."""
    sheet = ws.title.replace("'", "''")
    for axis in _chart_error_axis(error_cols):
        cols = {side: c for (a, side), c in error_cols.items() if a == axis}
        refs = {}
        for side in (PLUS, MINUS):
            c = get_column_letter(cols.get(PLUS_MINUS) or cols[side])
            refs[side] = NumDataSource(numRef=NumRef(f=f"'{sheet}'!${c}${first}:${c}${last}"))
        bars = ErrorBars(errDir=axis, errBarType="both", errValType="cust", noEndCap=False,
                         plus=refs[PLUS], minus=refs[MINUS])
        bars.__elements__ = _ERROR_BAR_ORDER   # on this object only
        return bars
    return None


def _write_metadata(ws, project: Project, rows: list[tuple[Figure, str, str]]) -> None:
    """`rows`: (figure, sheet name or "", status) for every figure considered for export."""
    _put(ws, 1, 1, "FigLift export").font = Font(bold=True, size=14)
    _put(ws, 2, 1, "Page coordinates are PDF points (1/72 inch) measured from the top-left corner of the page, "
                   "y increasing downward. Page numbers start at 1. Data values are computed from these "
                   "positions and each figure's calibration. Grey italic values were not visible in the "
                   "figure (e.g. where two curves cross) and were filled in along a straight line between the "
                   "nearest clear points on either side. Columns headed ±, − or + hold the error bars drawn in "
                   "the figure, as lengths in the axis's units computed from the positions of the bar ends: one "
                   "± column when both sides of every bar are equal, otherwise a − and a + column. An empty "
                   "cell means the figure shows no bar there.").font = Font(italic=True)
    pdf = Path(project.pdf_path) if project.pdf_path else None
    info = [("FigLift version", __version__),
            ("Export date", datetime.now().astimezone().isoformat(timespec="seconds")),
            ("PDF file", pdf.name if pdf else ""),
            ("PDF path", str(pdf) if pdf else ""),
            ("DOI", project.doi),
            ("PDF title", project.title),
            ("PDF SHA-256", project.pdf_sha256),
            ("Project notes", project.notes)]
    r = 4
    for key, value in info:
        _put(ws, r, 1, key).font = Font(bold=True)
        cell = _put(ws, r, 2, value)
        if key == "DOI" and value:
            cell.hyperlink = _doi_url(value)
            cell.style = "Hyperlink"
        r += 1

    header = ["Sheet", "Label", "Page", "Box x0, y0, x1, y1 (pt)", "Caption", "X axis", "Y axis", "X scale",
              "Y scale", "X1 (page x, y → value)", "X2", "Y1", "Y2", "Method", "Points per series",
              "Resolution (change per 1 pt on the page; data units on linear axes, % on log axes)",
              "Figure notes", "Status"]
    r += 1
    for c, h in enumerate(header, start=1):
        cell = _put(ws, r, c, h)
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="bottom")
    for fig, name, status in rows:
        r += 1
        cal = fig.calibration
        box = ", ".join(f"{v:.2f}" for v in fig.rect.normalized().to_list())
        methods = ", ".join(sorted({s.method for s in fig.series})) or ""
        counts = "; ".join(f"{s.name}: {len(s.points)}" + _count_notes(s) for s in fig.series)
        values = [name, fig.label, fig.page + 1, box, _snippet(fig.caption, 500), fig.axis_header("x"),
                  fig.axis_header("y"), cal.x_scale, cal.y_scale, *(_cal_point_text(p) for p in
                  (cal.x1, cal.x2, cal.y1, cal.y2)), methods, counts,
                  "" if cal.problem() else _resolution_text(fig), fig.notes, status]
        for c, v in enumerate(values, start=1):
            _put(ws, r, c, v)
    widths = [18, 12, 6, 24, 48, 18, 18, 8, 8, 30, 30, 30, 30, 10, 22, 40, 24, 30]
    for c, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(c)].width = w


# ---------------------------------------------------------------------------------------------- public
def export_xlsx(project: Project, path: str | Path, figures: list[Figure] | None = None) -> Path:
    """Write an Excel workbook with the data of `figures` (default: all figures of the project).

    Figures that aren't calibrated yet are skipped and listed on the Metadata sheet with the reason.
    """
    path = Path(path).expanduser()
    if path.suffix.lower() != ".xlsx":
        path = path.with_name(path.name + ".xlsx")
    figures = list(project.figures if figures is None else figures)
    wb = Workbook()
    wb.remove(wb.active)
    taken = {METADATA}
    rows: list[tuple[Figure, str, str]] = []
    for i, fig in enumerate(figures):
        index = next((k for k, f in enumerate(project.figures) if f is fig), i)
        problem = fig.calibration.problem()
        if problem:
            rows.append((fig, "", f"skipped: {problem}"))
            continue
        name = sheet_name(fig, index, taken)
        _write_figure_sheet(wb.create_sheet(name), fig)
        rows.append((fig, name, "exported"))
    _write_metadata(wb.create_sheet(METADATA), project, rows)
    wb.active = 0
    wb.properties.creator = "FigLift"
    source = project.title or (Path(project.pdf_path).name if project.pdf_path else "")
    wb.properties.title = f"FigLift export{DASH}{source}" if source else "FigLift export"
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


def _count_notes(series: Series) -> str:
    """" (3 filled, 8 with error bars)" for the Metadata sheet, or ""."""
    notes = []
    if n := sum(p.filled for p in series.points):
        notes.append(f"{n} filled")
    if n := sum(1 for p in series.points if p.err):
        notes.append(f"{n} with error bars")
    return f" ({', '.join(notes)})" if notes else ""


def _row_ranges(rows: list[int]) -> str:
    """[3, 4, 5, 9] -> "3-5, 9"."""
    out, start = [], rows[0]
    for a, b in zip(rows, rows[1:] + [None]):
        if b != a + 1:
            out.append(f"{start}-{a}" if a != start else f"{a}")
            start = b
    return ", ".join(out)


def export_csv(project: Project, figure: Figure, path: str | Path) -> Path:
    """Write one figure's data as CSV: "# key: value" provenance lines, a header row, then the data.

    Columns are the same as on the Excel sheet (x and y per series, then its error columns if the series
    has error bars; shorter series leave blanks; sorted by
    x unless the series keeps its point order). Text that a spreadsheet would run as a formula ("=...",
    "+...", "-...", "@...") gets an apostrophe in front (see :func:`csv_safe`). The file
    is UTF-8 with a byte-order mark so Excel shows the units correctly; read it in Python with
    ``encoding="utf-8-sig"`` and ``comment="#"`` (pandas) or ``comments="#"`` (numpy). Points filled in
    across a crossing (grey italics in Excel) are listed per series in a "# filled in, not read" line.
    """
    problem = figure.calibration.problem()
    if problem:
        raise ValueError(f"This figure isn't calibrated yet: {problem}")
    path = Path(path).expanduser()
    cal = figure.calibration
    meta = [("FigLift", f"{__version__}, exported {datetime.now().astimezone().isoformat(timespec='seconds')}"),
            ("source", project.pdf_path), ("doi", project.doi), ("title", project.title),
            ("figure", figure.label), ("page", figure.page + 1),
            ("box (pt from top-left)", ", ".join(f"{v:.2f}" for v in figure.rect.normalized().to_list())),
            ("scales", f"x {cal.x_scale}, y {cal.y_scale}"),
            *((f"calibration {n}", _cal_point_text(p)) for n, p in
              (("X1", cal.x1), ("X2", cal.x2), ("Y1", cal.y1), ("Y2", cal.y2))),
            ("resolution", _resolution_text(figure))]
    if any(s.has_errors() for s in figure.series):
        meta.append(("error columns", "lengths of the error bars drawn in the figure, in the axis's units: one "
                                      "± column when both sides are equal, otherwise a − and a + column"))
    for s in figure.series:   # points bridged across a crossing (grey italics in Excel): name the data rows
        rows = [i + 1 for i, (_x, _y, f) in enumerate(figure.data_rows(s)) if f]
        if rows:
            meta.append((f"filled in, not read ({s.name})",
                         f"{len(rows)} of {len(s.points)} points, data rows {_row_ranges(rows)}"))
    header, columns = [], []
    for s in figure.series:
        header += _headers(figure, s)
        data = figure.data(s)
        columns += [[xy[0] for xy in data], [xy[1] for xy in data]]
        for _axis, _side, head, values in _error_columns(figure, s):
            header.append(head)
            columns.append(values)
    n = max((len(c) for c in columns), default=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        for key, value in meta:
            if value not in ("", None):
                f.write(_csv_safe_line(f"# {key}: {' '.join(str(value).split())}") + "\n")
        w = csv.writer(f)
        w.writerow([csv_safe(h) for h in header])
        for r in range(n):
            w.writerow([repr(c[r]) if r < len(c) and c[r] is not None else "" for c in columns])
    return path
