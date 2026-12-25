# Changelog

Versions follow [semantic versioning](https://semver.org): **MAJOR.MINOR.PATCH**.

- **MINOR** (0.1 → 0.2): new features, or behaviour you'd notice.
- **PATCH** (0.1.0 → 0.1.1): bug fixes only.
- **MAJOR**: 1.0.0 once FigLift is complete and trusted enough for others to use without help.

Each release is tagged `vX.Y.Z` on GitHub; the app's **Update** button only sees those tags.

## Unreleased

Error bars: FigLift now keeps the error bars drawn in a figure and exports their values. Not released yet
(no version number or tag until Brandon says so).

### Added
- **Error bars are read from vector figures.** *Find series* gives every point the error bars drawn on it:
  y bars, x bars or both, equal or unequal sides, with or without caps, bars drawn through the symbol
  (matplotlib, Origin) or as two halves from its centre (Excel), and bars drawn on one side only. The note on
  a found series says "error bars read on N points" where it used to say "not extracted yet".
- **Error bars are read from image figures too.** The same kinds of bars, in the symbol's colour or in black
  or grey, also where they run across another series. An end that can't be seen (behind its symbol, or under
  another series) is left empty, never guessed, and the note on the series says how many: "error bars read
  on 9 points (2 bar ends hidden or unclear, left empty)". The outline of a coloured symbol and a dashed
  line through the symbols are not taken for error bars.
- **You can check them on the figure.** A found series and an accepted one both show their bars over the
  figure, in the series colour, with a small cap at each end that was read.
- **Excel and CSV get error columns**, right after a series' x and y columns: one `±` column when both sides
  of every bar are equal, otherwise a `−` and a `+` column. The values are lengths in the axis's units. A cell
  is empty where the figure shows no bar. The Excel chart draws the y bars from those columns (the x bars for
  a series that has only x bars), and the Metadata sheet counts the points with error bars.
- **Log axes come out right.** A bar is stored by where its ends are on the page, like every point, and its
  value is worked out through the calibration. A plain ±40 on a log axis looks lopsided in the figure and
  still exports as one `±` column of 40. Re-calibrating a figure updates the error values too.
- **Benchmark for error bars:** `figlift-cli bench errorbars generate OUT` writes 18 synthetic figures with
  error bars and their true values (two have none, to catch made-up bars); `figlift-cli bench errorbars score OUT [--method vector|raster]` scores
  the error values an extractor reads.

### Changed
- **Project files:** a project with error bars is saved as file format 2. FigLift 0.4.4 and older refuse to
  open such a file and ask for an update, instead of opening it and losing the bars on the next save. A
  project without error bars is written exactly as before (format 1), and every older project still opens.

### Fixed
- **Symbols with a short error bar were thrown away as arrowheads.** When one side of a bar was shorter than
  its symbol, or a bar was drawn on one side only, the bar ended inside the symbol like an arrow's shaft ends
  in its head, and both were dropped: the series lost those points, or all of them.
- **Short crossing x and y error bars were taken for a "+" symbol**, and that point lost its bars.
- **Error bars longer than half the plot were taken for grid lines** in vector figures and dropped.
- **Image figures: long error bars on small symbols moved or split the symbols**, black error bars came out as
  a series of their own, and a row of black bars could be read as text, which dropped the symbols next to it.
- **Image figures: dashes and caps were taken for symbols.** A series with a dashed fit line in its own colour
  could come out with several times as many points as it has. Now only the symbols count as points.

### How well it works (synthetic benchmark)
- Error bars, vector figures: 18 of 18 cases, all 442 bar sides exact (and 286 of 288 cases made
  with sixteen other random seeds). The 24 standard cases are unchanged: vector 24 of 24, image 14 of 24.
- Error bars, image figures: 365 of 442 bar sides within 1 % of the axis range, none wrong and none made up; 12
  of 18 cases complete. The rest are hidden behind their symbol, another series or the legend, or barely stick
  out. On eight random seeds kept apart from the work (144 figures): 2695 of 3332 read, 3 wrong, 41 made up.
  Hardest are four series on top of each other, where 2 of 5 ends are read. No bars were found in the 32
  standard and crossing-line figures, which have none.

### Still open
- Image figures: a bar shorter than its symbol can't be read. In blurry JPEG figures with coloured symbols
  the series themselves are often found badly, and their error bars with them: check those on the figure.
  Very short bars without caps, all of one length, are left out: they look the same as a symbol's blurred edge.
- Image figures: error bars on a curve without symbols, or on the columns of a bar chart, are not read.
- Error bars can't be added, edited or removed by hand yet, and the data table doesn't list them. Moving a
  point leaves its bar ends where they were read.
- A bar with one end exactly on its point is read as one-sided: the other side stays empty, not 0.
- The Excel chart error bars were written to the file format's rules but not opened in Excel itself yet.

## 0.4.4 - 2026-12-24

FigLift shows its own name and icon.

### Fixed
- **Mac: the Dock, Cmd-Tab and the menu bar said "Python".** `FigLift.app` now runs FigLift inside its own
  process, so they say FigLift. An existing `FigLift.app` is rebuilt the first time this version starts; close
  FigLift and open it again to see it. This needs Apple's Command Line Tools; without them it stays as it was.
- **Mac: `FigLift.app` had a blank icon.** Recent macOS versions refuse to make the icon file the way FigLift
  did, so it now comes with one.
- **Mac: restarting after an update** opens `FigLift.app` again with the same file, and `FigLift.command`
  opens it too.
- **Windows:** the taskbar ID is now `io.github.brandonbtm29.figlift`, as in the Mac app. If FigLift is pinned to
  the taskbar, use *Settings > Create app icon*, then unpin it and pin it again. The desktop shortcut goes in the
  desktop's *Custom User Interfaces* folder if there is one.

## 0.4.3 - 2026-12-23

Another fix for the worker.

### Fixed
- **The worker could still stay off after a restart (Windows).** When Tailscale took longer than 2 minutes to
  start, the worker gave up and stayed off until the next login. It now keeps trying until Tailscale has an
  address, and notes in `worker.log` that it's waiting. It still stops when waiting won't help, such as when
  the port is in use. `--tailscale-wait SECONDS` sets a limit if you want one.

## 0.4.2 - 2026-11-27

Better AI label suggestions, measured on two sets of 23 figures from real papers.

### Changed
- **Units come out in one notation.** After the model answers, FigLift writes exponents as superscripts
  (`g/cm^3`, `cm-1` → `g/cm³`, `cm⁻¹`), turns the bullet some PDFs use as a degree sign into `°` (`◦C` → `°C`),
  and writes a dot between units as `·` (`mg.g-1` → `mg·g⁻¹`; `a.u.` stays as it is).
- **An axis labelled only with a unit** (`ppm`, `%`, `a.u.`) gets it in the unit field, not the title.
- **Clearer rules for the model:** exponents as superscripts; a legend entry has a marker, line or colour
  sample next to its name, so names written beside curves or spectra aren't taken for a legend.
- Result with `gemma4:12b`: names and units fully right on 20 and 21 of 23 test figures (0.4.1: 18 and 18 on
  the MacBook), above Phase 3's 80 % target. The test figures and scripts stay in the private Benchmark folder.

### Known
- `qwen3-vl` keeps thinking although FigLift turns thinking off, uses up the 512-token answer and returns
  nothing, so it doesn't work as the fallback model yet. `gemma4:12b` stays the first choice.

## 0.4.1 - 2026-11-25

A fix for the worker.

### Fixed
- **The worker could stay off after a restart (Windows).** At login, Tailscale can report the computer's
  address a few seconds before Windows has given it to the Tailscale adapter. The worker then stopped with
  "The requested address is not valid in its context" and stayed off until the next login, so the other
  computers found it "not reachable". It now keeps trying for up to 2 minutes (`--tailscale-wait`).

## 0.4.0 - 2026-11-21

Phase 3 begins: optional AI labels, with the work shared between your computers.

### Added
- **AI labels (optional, off by default).** *Auto tab > Names and units > Suggest names and units* asks a local
  vision model to read the figure and suggest its axis titles, units and legend names. You see the suggestion
  first; *Apply* fills the figure's axis titles and units in one step (Ctrl+Z undoes it), and the legend names
  are listed for naming your series. Numbers never come from the model.
- **Off means more typing, nothing less.** With AI labels off, the Auto tab and Settings say so: FigLift still
  reads the numbers, and you type the axis titles, units and series names yourself.
- **Workers on your other computers.** `figlift-cli worker` lets a computer label figures for the others over
  Tailscale. FigLift tries the computers in *Settings > AI labels* in order, then this computer, and skips any
  that are busy (QuantaBench's `lmp`, `crest`, `xtb` or `psi4` running, or another figure in progress), asleep
  or without a vision model, and says which one answered. *Check computers* and `figlift-cli ai status` show
  who is free. Setup, firewall and start-at-login steps: docs/WORKER.md.
- `figlift-cli ai label PROJECT.figlift -f N` labels one figure from the command line.
- Models: the best one installed is used unless you name one; `gemma4:12b` first (18 of 23 real panels fully
  right in the 2026-11-21 test, about 4 s each), then `qwen3-vl:8b` and `qwen3-vl:4b`. Models that Ollama can't
  hold to a JSON format (Gemma 4) are asked for the JSON in the prompt instead.

### Fixed
- Saving settings keeps any setting this version doesn't know. The settings folder can sync between computers
  running different versions, and an older FigLift used to delete a newer one's settings when it saved. (0.3.1
  and older still do: update every computer that shares the settings folder.)

## 0.3.1 - 2026-11-21

A small fix release.

### Fixed
- **First start on a Mac:** `FigLift.command` now looks for Python 3.11 or newer (3.12 first, including Homebrew
  and python.org installs) instead of taking `python3`, which on macOS is Apple's 3.9 and made the first-run setup
  fail. An environment made earlier with too old a Python is rebuilt.
- `FigLift.command` is now marked as executable, so double-clicking it on a Mac runs it instead of showing a
  permissions error. (`FigLift.app` in Applications was never affected.)

### Changed
- The example projects and the real-paper test set now point at your Zotero copies of the papers
  (`~/Zotero/storage/...`) instead of the old OneDrive/EndNote folder (those files live in SyncThing, so you get
  this without updating). The docs say so, Phase 5 of the roadmap opens PDFs from Zotero, and the roadmap and
  architecture notes link to the agent wiki's copy of the roadmap.

## 0.3.0 - 2026-10-29

A cleanup release: the known issues from 0.1 and 0.2, plus problems found by running FigLift on eight papers
picked at random from your EndNote library. It's numbered 0.3.0 rather than 0.2.1 because it also adds a few
small features (by the rule above, new features go up a MINOR number).

### Added
- **Examples:** *File > Examples* and an Examples list on the start page open ready-made projects from the
  examples folder (Settings > Examples folder; yours is `SyncThing/FigLift/Examples`, with eight papers from
  your EndNote library and a README).
- **Keep point order (loops):** a checkbox under the series list (also in its right-click menu). For hysteresis
  or cyclic data, the table, Copy data, CSV and Excel keep the order the points were clicked or traced, and
  the Excel chart joins them with a line. Ctrl+click inserts a new point next to the nearest one.
- **Image fallback in Find series:** when a figure is partly a picture, or the PDF drawing has nothing usable,
  the image tracer runs too; both groups are listed with where they came from. "Trace from the image instead"
  does it on demand.

### Fixed
- **Markers with error bars were thrown away** (Excel figures whose error bars start at the marker centre).
  The markers are kept and the error bars recognised.
- Tick marks drawn as small filled shapes no longer appear as "square markers"; error bars no longer appear
  as lines; dotted lines drawn dot by dot become one dotted line instead of hundreds of "diamond markers".
- Lines drawn as thin filled outlines (common in Nature figures) are read along their centre.
- **Captions** are found correctly in more papers: body text starting "Fig. 1 shows…" is no longer taken for
  the caption, panels get their own figure's caption, and soft hyphens and line breaks are cleaned up.
- Tick positions are found more precisely when tick marks are small filled shapes.
- **Read axes** no longer proposes nonsense from numbers in body text (e.g. a year read as a tick label).
- **Filled points now sit exactly on the straight line** between the nearest clear points, as promised, and
  traced lines no longer step backwards in x by a few points.
- **Undo while calibrating** puts the Calibrate tool back on the right step (X1, X2, Y1, Y2).
- A name or value still being typed in a table cell is now kept when you save, export, close or open another
  file.
- CSV files can't be misread by Excel as formulas (text starting with =, +, - or @ gets an apostrophe).

### Still open
- Image tracing: a data point with a label next to it can be mistaken for a legend sample; two similar blues
  can merge; a plot without a closed frame can be missed.
- Excel charts with an outer chart border can be mistaken for an inset.

## 0.2.0 - 2026-10-27

Phase 2 of the roadmap: FigLift can now find the data by itself. Everything it finds is shown dashed on
the figure first; you tick what's right and add it.

### Added
- **Auto tab** for the selected figure:
  - **Read axes from the PDF**: on vector figures, the tick numbers printed in the PDF are read and the
    axes are calibrated for you (log axes, "1E+8", "10³" and "0,1" included). Check the dashed markers,
    then Apply.
  - **Find series**: on vector figures, every curve and marker series is read exactly from the PDF's own
    drawing, named from the legend when there is one. On image figures, each colour is traced from the
    pixels instead.
  - **Trace a curve** (toolbar, shortcut T): click a curve or a marker and FigLift traces that one series.
    Kind (line or markers), colour tolerance and point spacing can be set; "Find colours" lists the
    figure's colours to trace.
  - A list of what was found (colour, kind, number of points) with hover highlighting; "Add selected"
    turns them into series in one step (Ctrl+Z undoes it).
- **Crossing lines are bridged.** Where two curves cross or overlap, the hidden stretch is filled with a
  straight line between the nearest clear points on either side. These **filled points** are drawn hollow,
  shown in grey italics in the data table and in Excel, counted on the Metadata sheet and listed in CSV
  exports, so a filled value is never mistaken for a reading. Moving one by hand makes it a normal point.
- The series list shows where each series came from (by hand, PDF drawing or image).
- Benchmarks: `figlift-cli bench score-auto` (vector and image extraction) and 8 crossing-line test
  figures (`figlift-cli bench crossings generate`).

### How well it works (synthetic benchmark)
- Vector figures: 24 of 24 exact (error 0.000 %), also with axes read automatically.
- Crossing lines (image): 8 of 8 within 1 % of the axis range; about 3 % of points filled.
- Image figures in general: 14 of 24 pass. The rest have markers hidden under other series or nearly
  identical curves, which can't be recovered from the pixels.

### Known issues
- Axes can only be read from vector figures for now; image figures still need Calibrate (OCR comes later).
  Some publishers draw tick numbers as outlines, which also needs OCR.
- Large multi-panel image boxes can take 5–20 s to search; box one panel at a time for speed.
- Error bars are recognised but not exported yet.

## 0.1.0 - 2026-10-27

First version: Phase 0 (benchmark) and Phase 1 (manual digitizing) of the roadmap.

### Added
- Open a PDF, move between pages, zoom (sharp at any zoom), pan.
- **Draw figure box** around a figure or panel. The caption is read from the PDF and a label is suggested.
- **Calibrate** the axes with two labeled ticks per axis; linear or log; works on slightly rotated scans.
  The tick value printed in the PDF is pre-filled when the figure is vector.
- **Add points** into several series, each with its own name, colour and marker; magnifier loupe,
  drag to move, arrow keys to nudge, undo/redo for every edit.
- Live data table, axis titles and units, "Copy data" to paste into Excel.
- **Export to Excel**: a sheet per figure with the data and a native chart (log axes kept), plus a
  Metadata sheet recording PDF, DOI, page, box, calibration, method and an error estimate. CSV export.
- **Projects** (`.figlift`): save and reopen your work; a moved PDF is found again by its fingerprint.
- **Update** button and update check at start-up; error log; Desktop/Start-menu shortcut that starts
  without a console window.
- Synthetic benchmark (`figlift-cli bench`): 24 figures with known values. A simulated careful user
  stays under 0.4 % of the axis range on all of them.

### Known issues
- Undo while calibrating can leave the Calibrate tool on the wrong step; click *Calibrate again from X1*.
- A name or value still being typed in a table cell is not saved until you press Enter or click away.
- Exported points are sorted by x, so curves that loop back lose their drawing order.
