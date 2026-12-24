# FigLift (code)

Public repo `brandonbtm29/FigLift` (since 2 Dec 2026; AGPL-3.0-or-later, decided 27 Oct 2026 because PyMuPDF is AGPL):
a local PySide6 app that lifts data out of figures in research PDFs into labeled Excel workbooks.
Start with `docs/ARCHITECTURE.md` (how) and `docs/ROADMAP.md` (what's next).

## Layout rule (same as Brandon's other repos)
- **Code** lives here: `~/GitHub Projects/FigLift`. Syncs between machines through GitHub only.
- **The repo is public:** no secrets, tokens, Tailscale addresses or paths with a user name in it, in docs and tests too.
- **Settings** live in `~/SyncThing/FigLift/Settings/settings.json`. A gitignored
  `settings_location.json` in the repo root points there (Settings dialog > Settings folder).
- **Projects, exports, examples, benchmark data** go to `~/SyncThing/FigLift/Projects`, `Exports`, `Examples`, `Benchmark`.
  `Examples/` holds 8 draft projects from random papers in Brandon's library (seed 20261029, see its README); `Benchmark/library_set.json`
  is the real-paper answer key (23 boxed panels) for Phase 3. They reference the PDFs Zotero links to,
  in `~/SyncThing/Zotero Library` (read-only; on NOVA and the MacBook; moved there on 2026-11-28).
  Never commit PDFs, `.figlift` projects, exports or settings. No publisher PDFs in tests.

## Run / test
```powershell
.venv\Scripts\Activate.ps1      # FigLift.bat creates .venv on first start (Python 3.12 preferred)
pytest                           # GUI tests run headless (QT_QPA_PLATFORM=offscreen, set in conftest)
ruff check .
figlift                          # the app (or FigLift.bat / the Desktop shortcut)
figlift-cli bench generate scratch\bench; figlift-cli bench score scratch\bench
figlift-cli bench errorbars generate scratch\err; figlift-cli bench errorbars score scratch\err   # error-bar cases
```
- `tests/conftest.py` points settings at a temp folder (`FIGLIFT_SETTINGS_DIR`) and disables the update
  check (`FIGLIFT_NO_UPDATE_CHECK`), so tests never touch Brandon's settings or the network.

## Conventions
- Python >= 3.11; PySide6 (not PyQt6). Core (`core/`, `pdf/`, `bench/`, `ai/`) has no Qt imports.
- AI labels are optional and off by default (`settings.ai`); the app must work fully without them. Models only on
  Brandon's own computers: `figlift-cli worker` (port 8766; QuantaBench's worker has 8765) on the Tailscale address
  with the token in the synced settings (never print it). Tests stub `ai.busy.process_names` (NOVA often runs LAMMPS).
  Setup and API: docs/WORKER.md.
- Every stored position is in PDF page points, origin top-left; values are computed from calibration,
  never stored. Numbers come from geometry, never from AI (AI only names things, Phase 3).
- Brandon wants an **Update** button and a launcher that hides the console in every app.
- Commits are SSH-signed (configured globally). Don't disable signing.
- Don't start the GUI in the background without saying so. Keep scratch scripts in `scratch/` (gitignored).

## Versions and releases
- Semantic versioning as in CHANGELOG.md. The version lives only in `src/figlift/__init__.py`.
- For every change Brandon will use: bump `__version__`, add a dated CHANGELOG entry (written for Brandon),
  commit, tag `vX.Y.Z` on `main`, `git push origin main --tags`. The Update button only sees pushed tags
  and fast-forwards `main`: never move a pushed tag or force-push `main`.
