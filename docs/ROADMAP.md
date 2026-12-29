# Roadmap

Full roadmap with reasoning, chart-type table and risks: the agent wiki's copy, `~/SyncThing/agent-wiki/projects/figlift/roadmap.md`
(the working version since 2026-11-21; it replaces the claude.ai Doc). Phase 3 model plan: `~/SyncThing/agent-wiki/projects/figlift/phase3-labeler.md`.

A sample of 75 papers from Brandon's EndNote library (Oct 2026): 65 % have only image figures, 28 % mostly
vector figures. So image extraction is core, and vector extraction is the exact, cheaper bonus.

| Phase | What | Gate |
|---|---|---|
| 0 · Foundations ✅ | Synthetic figures with known values (vector + image PDFs), scoring, CI | Benchmark runs on every push |
| 1 · Manual MVP ✅ (v0.1.0) | PDF viewer, figure boxes, calibration (linear/log), points in series, overlay, Excel/CSV export, projects, Update button | Simulated user under 0.5 % of axis range |
| 2 · Automatic extraction ✅ (v0.2.0) | Vector: read paths, group into series by colour/style, ticks from the text layer. Image: pick a colour, trace curves, detect markers | Vector within 0.1 % (24/24, exact); image within 1 %: crossings 8/8, standard set 14/24 (failures = hidden or coincident series) |
| 2.5 · Cleanup ✅ (v0.3.0) | Known issues from 0.1/0.2; fixes from 8 random real papers; Examples menu; keep point order (loops); image fallback in Find series | Synthetic gates unchanged; real-paper captions 23/23 |
| 3 · Labels and structure (started: v0.4.0 optional AI labels + workers; v0.4.2 passes the 80 % names-and-units target on both test sets) | Local AI labeler (Ollama), caption-parsing fallback, legend-to-series matching, (a)–(f) panels, insets, fit lines | Names and units right on 80 % of test figures |
| 4 · More chart types | Bars, error bars, histograms, offset spectra, OCR for image ticks, dashed vs solid, watermarks | Every chart type passes the benchmark |
| 5 · Batch, Zotero, v1.0 | Batch queue, open PDFs from Zotero (was EndNote), dual y-axes, installers, docs | — |

## Notes from Phase 2 (for Phase 3/4)
- Crossing lines: Brandon's idea (secant fill between the nearest clear points) is in `extract/crossings.py`; filled points are flagged (`Point.filled`).
- Fixed in v0.3.0: filled points now exactly on the secant; no small backward x steps; Read axes refuses body text.
- Real-paper test sets: `~/SyncThing/FigLift/Benchmark/library_set.json` (set A: 23 panels from the 8 example papers in `~/SyncThing/FigLift/Examples`), with legend entries and axis titles/units as printed: Phase 3's answer key. Set B (2026-11-25): 23 panels from 23 papers picked at random from Zotero, in `Benchmark/label-test/pack-b/` (answer key `answer_key_b.json`). Test scripts and results: `Benchmark/label-test/`, `Benchmark/label-runs/`.
- Open (image tracer): labelled data point dropped as a legend sample; similar blues merge; open-axes plots miss the frame. Vector: Excel outer chart border mistaken for an inset; thin dashed leader lines come out as lines.
- Speed: big multi-panel image boxes take 5–20 s in Find series; Phase 3 panel splitting will help.

## Error bars (step 0 of the parallel plan, after v0.4.4, unreleased)
- Done: error bars stored per point as bar-end positions (project format 2 only when a project has them),
  read from vector figures, shown on the figure, exported as `±` or `−`/`+` columns with chart error bars.
  Benchmark: `figlift-cli bench errorbars generate|score` (18 cases; vector 18/18, 442/442 bar sides exact;
  image 12/18, 365/442 within 1 %, none wrong or made up).
- Done: reading them from image figures (`extract/raster_errors.py`), in the symbol's colour or black/grey.
- Vector figures: large outlined diamonds (8 pt) come out as a line, not as symbols (seen while making the cases).
- Open: blurry JPEG figures (the coloured series themselves are found badly), bars on curves without symbols and
  on bar charts, editing bars by hand, bars in the
  data table, a bar with one end exactly on its point (read as one-sided). FigLift's own reading uncertainty
  per value is a separate thing: today it is one resolution figure per axis on the Metadata sheet.

## Notes for Phase 2 (original)
- Extractors return `{series name: [(x, y), ...]}` in data units; score with
  `bench.score.score_series(load_truth(case_dir), extracted)` on `figure.pdf` (vector) and
  `figure_image.pdf` (image).
- PyMuPDF's `get_drawings()` reports a wrong `rect` for matplotlib's `+` marker; build boxes from the path
  items instead.
- Real-paper test set: pick 10 vector + 10 image figures from the EndNote library, list them in
  `~/SyncThing/FigLift/Benchmark/library_set.json` (never copy publisher PDFs into the repo).
