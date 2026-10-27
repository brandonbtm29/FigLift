# FigLift architecture

FigLift lifts data out of figures in research PDFs. You open a paper, draw a box around a plot,
calibrate its axes, digitize the series, and export an Excel workbook with real column names, a native
Excel chart and a metadata sheet. Everything runs on your computer: no server, no account, no upload.

Roadmap and reasoning: https://claude.ai/artifact/64r7HBXiKrnuquU7FpTxfC

## Principles

- **Local only.** Nothing leaves the computer. The optional AI labeler (Phase 3) talks only to a model
  server on the same machine (Ollama).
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
| `core/model.py` | `Project` → `Figure` (page, `Rect`, label, caption, axis titles/units, calibration) → `Series` (name, colour, marker, `Point`s in page coords). `Figure.data(series)` gives values. |
| `core/project_io.py` | `.figlift` JSON save/load (format-versioned; PDF path absolute + relative to the project file; sha256 to find a moved PDF). |
| `core/export_xlsx.py` | Excel workbook: one data sheet per figure with a native chart, plus a Metadata sheet. CSV export too. |
| `pdf/document.py` | `PdfDocument`: page sizes, `render(page, scale, clip)`, `text_in`, `words_in`, `caption_for`, `doi`, `title`; `sha256()`. Read-only. |
| `bench/synth.py` | Phase 0: synthetic matplotlib figures with known true values, saved as a vector PDF and an image-only PDF, with `truth.json` (page coordinates of ticks and points). |
| `bench/score.py` | Phase 0: scores an extraction against `truth.json` (error as % of axis range, or decades on log axes). Phase 1 scores a simulated user who clicks with noise. |
| `cli.py` | `figlift-cli bench generate|score`, `figlift-cli export project.figlift out.xlsx`. |
| `settings.py` | `settings.json` in a folder chosen by `FIGLIFT_SETTINGS_DIR` > `settings_location.json` pointer (repo root, gitignored) > per-user config folder. |
| `updater.py` | Update button logic: newest `vX.Y.Z` tag on GitHub, `git fetch` + fast-forward `main`, `pip install -e .` if `pyproject.toml` changed. |
| `crash_log.py` | Errors to `%LOCALAPPDATA%\FigLift\logs\figlift.log` (macOS `~/Library/Logs/FigLift`), dialog instead of a crash. |
| `shortcuts.py` | Desktop/Start-menu shortcut (Windows), `~/Applications/FigLift.app` (macOS), `.desktop` (Linux). |
| `gui/` | PySide6 app: `app.py` (entry), `main_window.py`, `page_view.py` (page canvas, box drawing, calibration/point editing, overlay), `figure_panel.py` (figure details, calibration, series, data table), `settings_dialog.py`, `update_dialog.py`. |

## API contracts (shared between modules)

```python
# core/project_io.py
FORMAT = 1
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
