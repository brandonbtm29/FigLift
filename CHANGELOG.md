# Changelog

Versions follow [semantic versioning](https://semver.org): **MAJOR.MINOR.PATCH**.

- **MINOR** (0.1 → 0.2): new features, or behaviour you'd notice.
- **PATCH** (0.1.0 → 0.1.1): bug fixes only.
- **MAJOR**: 1.0.0 once FigLift is complete and trusted enough for others to use without help.

Each release is tagged `vX.Y.Z` on GitHub; the app's **Update** button only sees those tags.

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
