# Roadmap

Full roadmap with reasoning, chart-type table and risks: https://claude.ai/artifact/64r7HBXiKrnuquU7FpTxfC

A sample of 75 papers from Brandon's EndNote library (Oct 2026): 65 % have only image figures, 28 % mostly
vector figures. So image extraction is core, and vector extraction is the exact, cheaper bonus.

| Phase | What | Gate |
|---|---|---|
| 0 · Foundations ✅ | Synthetic figures with known values (vector + image PDFs), scoring, CI | Benchmark runs on every push |
| 1 · Manual MVP ✅ (v0.1.0) | PDF viewer, figure boxes, calibration (linear/log), points in series, overlay, Excel/CSV export, projects, Update button | Simulated user under 0.5 % of axis range |
| 2 · Automatic extraction | Vector: read paths, group into series by colour/style, ticks from the text layer. Image: pick a colour, trace curves, detect markers | Vector within 0.1 %; single-colour image series within 1 % |
| 3 · Labels and structure | Local AI labeler (Ollama), caption-parsing fallback, legend-to-series matching, (a)–(f) panels, insets, fit lines | Names and units right on 80 % of test figures |
| 4 · More chart types | Bars, error bars, histograms, offset spectra, OCR for image ticks, dashed vs solid, watermarks | Every chart type passes the benchmark |
| 5 · Batch, EndNote, v1.0 | Batch queue, open PDFs from EndNote, dual y-axes, installers, docs | — |

## Notes for Phase 2
- Extractors return `{series name: [(x, y), ...]}` in data units; score with
  `bench.score.score_series(load_truth(case_dir), extracted)` on `figure.pdf` (vector) and
  `figure_image.pdf` (image).
- PyMuPDF's `get_drawings()` reports a wrong `rect` for matplotlib's `+` marker; build boxes from the path
  items instead.
- Real-paper test set: pick 10 vector + 10 image figures from the EndNote library, list them in
  `~/SyncThing/FigLift/Benchmark/library_set.json` (never copy publisher PDFs into the repo).
