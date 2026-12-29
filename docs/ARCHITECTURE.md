# FigLift architecture

FigLift lifts data out of figures in research PDFs. You open a paper, draw a box around a plot,
calibrate its axes, digitize the series, and export an Excel workbook with real column names, a native
Excel chart and a metadata sheet. Everything runs on your computer: no server, no account, no upload.

Roadmap and reasoning: `~/SyncThing/agent-wiki/projects/figlift/roadmap.md` (Brandon's agent wiki; replaces the claude.ai Doc).

## Principles

- **Local only.** Nothing leaves Brandon's own computers. The optional AI labeler (Phase 3) talks only to
  model servers on them (Ollama): this machine, or another of his computers over Tailscale (decided 2026-11-21).
- **Numbers come from geometry, never from AI.** Values come from clicked positions (Phase 1), PDF
  vector paths or pixel tracing (Phase 2). AI only proposes names, units and labels.
- **One coordinate space.** Every stored position is in **PDF page coordinates**: points (1/72 in),
  origin top-left, y down (PyMuPDF's convention). Zoom, screen DPI and render scale never leak into
  the model. Data values are computed from page positions + calibration, never stored, so
  re-calibrating updates everything.
- **Every result is checkable.** Points are drawn over the original figure before export.
- **Provenance travels with the data.** Exports record PDF, DOI, page, box, calibration, method,
  error estimate, FigLift version and date.

## Layout

| Module | Role |
|---|---|
| `core/calibration.py` | `Calibration` (X1, X2, Y1, Y2 `AxisPoint`s + linear/log per axis): `to_data`, `to_page`, `problem()`, `resolution()`. Affine, so rotated scans work. |
| `core/model.py` | `Project` → `Figure` (page, `Rect`, label, caption, axis titles/units, calibration) → `Series` (name, colour, marker, `Point`s in page coords, each with optional `ErrorBars`). `Figure.data(series)` gives values, `Figure.error_rows(series)` the error-bar values. |
| `core/project_io.py` | `.figlift` JSON save/load (format-versioned: 1, or 2 when a point has error bars; PDF path absolute + relative to the project file; sha256 to find a moved PDF). |
| `core/export_xlsx.py` | Excel workbook: one data sheet per figure with a native chart (error columns and chart error bars for series that have them), plus a Metadata sheet. CSV export too. |
| `pdf/document.py` | `PdfDocument`: page sizes, `render(page, scale, clip)`, `text_in`, `words_in`, `caption_for`, `doi`, `title`; `sha256()`. Read-only. |
| `bench/synth.py` | Phase 0: synthetic matplotlib figures with known true values, saved as a vector PDF and an image-only PDF, with `truth.json` (page coordinates of ticks and points). |
| `bench/score.py` | Phase 0: scores an extraction against `truth.json` (error as % of axis range, or decades on log axes). Phase 1 scores a simulated user who clicks with noise. |
| `cli.py` | `figlift-cli bench generate|score`, `figlift-cli export project.figlift out.xlsx`. |
| `settings.py` | `settings.json` in a folder chosen by `FIGLIFT_SETTINGS_DIR` > `settings_location.json` pointer (repo root, gitignored) > per-user config folder. |
| `updater.py` | Update button logic: newest `vX.Y.Z` tag on GitHub, `git fetch` + fast-forward `main`, `pip install -e .` if `pyproject.toml` changed. |
| `crash_log.py` | Errors to `%LOCALAPPDATA%\FigLift\logs\figlift.log` (macOS `~/Library/Logs/FigLift`), dialog instead of a crash. |
| `shortcuts.py` | Desktop/Start-menu shortcut (Windows), `~/Applications/FigLift.app` (macOS), `.desktop` (Linux). |
| `macos_app.py`, `macos_launcher.c` | Build `FigLift.app` around a small compiled launcher that runs Python inside the bundle's process, so macOS shows "FigLift", not "Python". The same two files as in Florilegium: keep them identical. |
| `gui/` | PySide6 app: `app.py` (entry), `main_window.py`, `page_view.py` (page canvas, box drawing, calibration/point editing, overlay), `figure_panel.py` (figure details, calibration, series, data table), `auto_panel.py` (Auto tab: read axes, find series, trace a curve, candidate review), `workers.py` (background extraction with its own PdfDocument; stale results dropped), `editor.py` (project + undo stack + value parser), `settings_dialog.py` (with the AI labels section), `update_dialog.py`, `labels_box.py` (Auto tab, "Names and units": optional AI suggestions, applied in one undo step). |
| `ai/` | Optional AI labels (Phase 3), standard library only, no Qt: `labels.py` (request/proposal types; Ollama client with JSON schema, falling back to JSON-in-the-prompt on HTTP 501; answer capped at 512 tokens; `PREFERRED_MODELS`), `busy.py` (is this computer busy: process names from `settings.ai.busy_processes`), `worker.py` (`figlift-cli worker`: HTTP service on the Tailscale address, Bearer token, one label at a time, 409 when busy), `router.py` (tries `settings.ai.workers` in order, then this computer; skips busy/unreachable ones with reasons), `cli.py` (`figlift-cli ai status|label`). Setup: docs/WORKER.md. |

## API contracts (shared between modules)

```python
# core/project_io.py
FORMAT = 2                                                       # newest format read; written: 1, or 2 with error bars
EXTENSION = ".figlift"
def save(project: Project, path: str | Path) -> Path            # atomic write (tmp + os.replace)
def load(path: str | Path) -> Project                            # resolves pdf_path: absolute, then relative
class ProjectFormatError(ValueError)                             # newer format / not a FigLift file

# core/export_xlsx.py
def export_xlsx(project: Project, path: str | Path, figures: list[Figure] | None = None) -> Path
def export_csv(project: Project, figure: Figure, path: str | Path) -> Path
def sheet_name(figure: Figure, index: int, taken: set[str]) -> str   # Excel-safe, unique, <= 31 chars

# bench
def generate(out_dir, n: int = 24, seed: int = 0) -> list[Path]  # one folder per figure case
def score_manual(case_dir, click_noise_pt: float = 0.1, seed: int = 0) -> CaseScore
```

## Conventions

- Python >= 3.11, PySide6 (LGPL; QuantaBench uses it too), PyMuPDF (AGPL, which sets FigLift's license).
- Long work (rendering big pages, exports) off the GUI thread when it's slow enough to notice.
- `ruff check .` and `pytest` must pass; GUI tests run headless (`QT_QPA_PLATFORM=offscreen`).
- Tests never touch real settings (`tests/conftest.py` sets `FIGLIFT_SETTINGS_DIR` to a temp folder)
  and never hit the network (`FIGLIFT_NO_UPDATE_CHECK=1`).
- No publisher PDFs in the repo or tests: use synthetic figures (`bench/synth.py`) or PDFs generated
  in the test itself.

## Phase 2: automatic extraction

| Module | Role |
|---|---|
| `extract/base.py` | `Candidate` (a found series in page coords: kind line/markers, colour, marker, `filled` flags, method, confidence, notes), `TickLabel`, `AxisProposal`, `accept(candidate, figure) -> Series`. Extractors never change the project; the user reviews candidates and accepts them. |
| `extract/axes.py` | `propose_calibration(doc, page, rect) -> AxisProposal | None`: reads numeric tick labels from the PDF text layer (vector figures), finds their tick marks, picks the outermost two per axis, detects log axes. `parse_number(text) -> float | None` for "1E+8", "10^3", "10³", "0,1", "−5". |
| `extract/vector.py` | `find_series(doc, page, rect, calibration=None) -> list[Candidate]`: reads drawing paths inside the box, drops axes, ticks, grid, frame, legend and text, groups the rest by style (colour, width, dashes, fill) into line series (path vertices) and marker series (symbol centres). |
| `extract/raster.py` | Image figures: `render_region`, `dominant_colors`, `color_at`, `trace(doc, page, rect, color, kind="auto", seed=None, ...) -> Candidate | None`, `find_series(doc, page, rect, calibration=None) -> list[Candidate]`. Colour masks, axis/grid removal, column-wise line tracing, marker blobs. |
| `extract/crossings.py` | Where curves cross or overlap, the hidden stretch is ambiguous. The tracer follows the curve with continuity (predicts the next y from the recent slope), marks columns where the curve can't be told apart (merged runs, covered by another colour), and fills them with a straight line (secant) between the nearest unambiguous points on each side. Those points get `filled=True`. |
| `bench/crossings.py` | 8 crossing-line cases (`cross_NNN`: different colours, same colour, dashed, thick/thin, shallow and steep angles), same folder format as `synth.py`; `crossing_report` compares errors on filled vs clean points. CLI `figlift-cli bench crossings generate|report OUT`. |
| `bench/errorbars.py` | 18 error-bar cases (`err_NNN`: y, x and both, unequal sides, log axes, caps or none, bars hidden behind the symbol, one-sided, open symbols, bars crossing another series, all black, symbols with a black outline with and without bars, overlapping series with dashed fit lines with and without bars), same folder format as `synth.py` plus each point's error values and bar-end page positions in `truth.json`; `score_errors` compares bar lengths in % of the axis range and counts missed and spurious sides. CLI `figlift-cli bench errorbars generate|score OUT [--method vector|raster]`. Gates as for series: vector 0.1 %, image 1 %. |
| `bench/auto.py` | `score_auto(case_dir, method, calibration)` / `run_auto(...)`, CLI `figlift-cli bench score-auto OUT --method vector|raster [--calibration true|auto]`. Gates: vector 0.1 %, image 1 % of the axis range. |

Notes: `raster.dominant_colors` returns `ColorShare(color, fraction)` with `.is_dark`/`.is_neutral`; `raster.trace` takes `tolerance` as an RGB distance (auto 22–60), `x_step_pt` (default 2 pt, Douglas–Peucker 0.05 pt first) and `bridge="secant"|"smooth"`; steep stretches are traced by rows. Candidate `style` keys: vector `marker_size`; raster `marker_size_pt`, `hollow`, `stroke_pt`, `tolerance`. Vector extraction reads the page through `doc._doc` (characters and drawings).

Filled points (`Point.filled`) are stored in projects as `[x, y, "filled"]`, drawn hollow on the figure,
and exported in grey italics with a count on the Metadata sheet: they are an interpolation, not a reading.

## v0.3.0 additions
- `Series.sort_by_x` (default True; stored only when False): when False, `Figure.data()/data_rows()`, the
  data table, Copy data, CSV and Excel keep stored order (loops, hysteresis); the Excel chart joins points.
- `Settings.examples_dir` / `examples_path()`: File > Examples and the start page list `*.figlift` there.
- Find series (gui/auto_panel.py) also runs the image tracer when the box is partly an embedded image, the
  symbols are images, or the vector result has nothing usable; groups are labelled by origin.
- Vector extraction recognises Excel-style error bars that start at marker centres, filled tick shapes,
  dotted lines drawn dot by dot, and lines drawn as filled outlines (centreline). `caption_for` prefers real
  caption blocks over body text and the caption of the figure that contains a panel box.

## Error bars (unreleased, after v0.4.4)
- **Stored as positions.** `Point.err` is an `ErrorBars` (or None): `y` and `x` each hold the page positions
  of up to two bar ends. In a project file a point is `[x, y]`, then `"filled"` and/or
  `{"yerr": [[x, y], [x, y]], "xerr": [...]}` when they apply. Nothing else changes, so the format number is
  2 only for a project that has error bars (`project_io.FORMAT_ERRORS`); older versions refuse those instead
  of dropping the bars.
- **Values are computed.** `Figure.error_rows(series)` returns `(x_minus, x_plus, y_minus, y_plus)` per row
  of `data_rows` (same order), each the distance from the point to the bar's end along that axis through the
  calibration, None where the figure shows no bar. Which end is "+" follows from the calibration, so
  inverted and log axes need no special case.
- **Candidates carry them.** `Candidate.errors` is a list parallel to `points` (`ErrorBars` or None);
  `accept` copies it. `extract/vector.py`: `_error_bars` finds the bar strokes as before,
  `_assign_error_bars` gives each to one data point (same colour first) and keeps the ends away from the
  point; `_free_bar_crosses` takes short crossing x/y bars apart that had been grouped as a "+" symbol;
  `_bar_on_symbol` keeps `_drop_arrows` from taking a bar that ends inside its symbol for an arrow. The
  image tracer reads them with `extract/raster_errors.py`: from every symbol it follows a thin straight stroke
  outward (in the symbol's colour, or black/grey) to its cap or its end, across other series when the bar
  comes out again. An end that is hidden or unclear stays empty and is counted in the note. Weak evidence
  (a stub, a cap touching the symbol) counts only when other symbols of the series have clear bars. An outline
  in another ink (`outline_width`: ink all round the symbol) is part of the symbol, so a bar has to leave it; a
  stroke followed by another one after a gap is a dash of a line; short uncapped "bars" of one length are the
  symbol's blurred rim (`_is_rim`); an end that two symbols claim is left empty. `_markers_among_dashes`
  (`raster.py`) keeps the dashes, bars and caps of a series from being taken for symbols. The bars
  are then erased and the symbols located again; black or grey bars of a coloured series are no series.
- **Export.** `export_xlsx._error_columns(figure, series)`: per axis one `±` column (both sides of every bar
  equal within 2 % or half a point on the page) or a `−` and a `+` column, after the series' x and y. The
  chart series gets custom error bars pointing at those columns (y, else x; openpyxl holds one set per
  series), written with `plus` before `minus` as the schema orders them.
- **On the figure.** `gui/page_view.py`: `ErrorBarItem` per point with bars, and `CandidateItem` draws a
  candidate's bars, both through `paint_error_bars`. There is no editing of bars yet.
