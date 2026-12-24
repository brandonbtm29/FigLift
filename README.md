# FigLift

**Lift data out of figures in research PDFs.** Open a paper, draw a box around a plot, calibrate its axes,
click the data, and export an Excel workbook with real column names, a native Excel chart and a
metadata sheet that records exactly where every number came from.

Everything runs on your computer: no server, no account, no upload.

> Status: **v0.4.0, Phase 3 started**: optional AI labels with workers on your own computers. Next: legend-to-series
> matching and multi-panel figures (see [docs/ROADMAP.md](docs/ROADMAP.md)).

## What it does today

- Opens any PDF and renders pages sharply at any zoom (PyMuPDF).
- **Draw figure box:** box a figure or panel; the caption is read from the PDF and a label ("Fig. 3")
  is suggested.
- **Calibrate:** click two labeled ticks on each axis and type their values (the tick number printed in
  the PDF is pre-filled when the figure is vector). Linear or log axes; slightly rotated scans work too.
  Accepts `1E+8`, `10^3`, `0,1` and `−5`.
- **Add points:** click data points into one or more series (name, colour and marker per series), with a
  magnifier loupe, drag to move, arrow keys to nudge, full undo/redo.
- **Automatic (Auto tab):** read the axes from the PDF's tick numbers; find every series exactly from a
  vector figure's drawing (named from the legend); trace image figures by colour, or click one curve to
  trace just that one. Where curves cross, the hidden stretch is bridged with a straight line and those
  **filled points** are flagged everywhere (hollow on the figure, grey italics in Excel).
- **Check:** points and the calibrated axes are drawn over the original figure; a live table shows the
  values.
- **Export:** an `.xlsx` with one sheet per figure (data + native scatter chart, log axes kept), and a
  *Metadata* sheet: PDF, DOI link, page, box, calibration points, scales, method and an error estimate.
  CSV export for a single figure.
- **Loops:** "Keep point order" keeps click/trace order for hysteresis and cyclic data (table, Excel, CSV).
- **Examples:** *File > Examples* opens ready-made projects from your examples folder.
- **Projects:** save your work as a `.figlift` file and pick it up later; a moved PDF is found again by its
  fingerprint.
- **AI labels (optional, off by default):** *Auto tab > Names and units* asks a local vision model (Ollama) for
  the figure's axis titles, units and legend names; you check them and press Apply. It runs only on your own
  computers: this one, or others running `figlift-cli worker` over Tailscale, skipping any that are busy
  (e.g. running QuantaBench). Without it you type those names yourself; the numbers work the same either way.
  Setup: [docs/WORKER.md](docs/WORKER.md).
- **Update** button: checks GitHub for a newer version and updates in place.

## Install and run

You need Python 3.11+ and git.

```
git clone https://github.com/brandonbtm29/FigLift.git
```

- **Windows:** double-click `FigLift.bat`. The first start sets up a private environment (`.venv`) and
  makes a Desktop + Start-menu shortcut that starts FigLift without a console window.
- **macOS / Linux:** double-click (or run) `FigLift.command`. It makes `~/Applications/FigLift.app`.

Developers: `python -m venv .venv`, then `pip install -e ".[dev]"`, `pytest`, `ruff check .`.

## Where things are saved

| What | Where |
|---|---|
| Settings | `settings.json` in the settings folder (Settings dialog). A gitignored `settings_location.json` in the repo can point it at a synced folder, e.g. `~/SyncThing/FigLift/Settings`. |
| Projects (`.figlift`) | Your projects folder (default `Documents/FigLift/Projects`) |
| Exports (`.xlsx`, `.csv`) | Your exports folder (default `Documents/FigLift/Exports`) |
| Example projects | Your examples folder (default `Documents/FigLift/Examples`) |
| Error log | `%LOCALAPPDATA%\FigLift\logs` (Windows), `~/Library/Logs/FigLift` (macOS) |

PDFs, projects and exports are never committed to this repo.

## Benchmark

`figlift-cli bench generate OUT` writes synthetic figures with known values (each as a vector PDF and an
image-only PDF); `figlift-cli bench score OUT` scores a simulated user clicking with 0.1 pt of noise
against the Phase 1 target (error under 0.5 % of the axis range). CI runs it on every push.
`figlift-cli bench errorbars generate OUT` and `figlift-cli bench errorbars score OUT` do the same for figures with
error bars.

## License

FigLift is free software under the [GNU Affero General Public License v3.0 or later](LICENSE): you can use,
share and change it; if you share a changed version, share its source too. It uses PyMuPDF (AGPL) and
PySide6 (LGPL).
