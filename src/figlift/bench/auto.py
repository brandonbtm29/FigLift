"""Score Phase 2 automatic extraction on the benchmark cases.

Each case has the same figure twice: ``figure.pdf`` (vector) and ``figure_image.pdf`` (an image only).
An extractor is run on the whole page (the case figure fills it), its candidate series are converted to
data values with a calibration, and :func:`~figlift.bench.score.score_series` compares them with the
answer key.

Calibration can be ``"true"`` (the exact outermost ticks, so only the extraction is measured) or
``"auto"`` (proposed from the figure's own tick labels by :mod:`figlift.extract.axes`; vector only, falls
back to "true" for images until Phase 4 adds OCR).

Gates (roadmap): vector extraction within 0.1 % of the axis range; image tracing of single-colour series
within 1 %.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.calibration import Calibration
from ..pdf.document import PdfDocument
from .score import CaseScore, manual_calibration, score_series
from .synth import case_dirs, load_truth

VECTOR_GATE_PCT = 0.1
RASTER_GATE_PCT = 1.0
PDF_FOR = {"vector": "figure.pdf", "raster": "figure_image.pdf"}

Extractor = Callable[..., list]  # (doc, page, rect, calibration=None) -> list[Candidate]


def _extractor(method: str) -> Extractor:
    if method == "vector":
        from ..extract.vector import find_series
    elif method == "raster":
        from ..extract.raster import find_series
    else:
        raise ValueError(f"unknown method {method!r} (vector or raster)")
    return find_series


def _calibration(truth: dict, doc: PdfDocument, rect, how: str, method: str) -> tuple[Calibration, str]:
    if how == "auto" and method == "vector":
        from ..extract.axes import propose_calibration

        prop = propose_calibration(doc, 0, rect)
        if prop is not None and not prop.calibration.problem():
            return prop.calibration, "auto"
        return manual_calibration(truth), "auto failed, true used"
    return manual_calibration(truth), "true"


def score_auto(case_dir: str | Path, method: str = "vector", calibration: str = "true",
               extractor: Extractor | None = None) -> CaseScore:
    """Run the `method` extractor ("vector" or "raster") on one case and score it."""
    truth = load_truth(case_dir)
    find = extractor or _extractor(method)
    with PdfDocument(Path(case_dir) / PDF_FOR[method]) as doc:
        w, h = doc.page_size(0)
        rect = (0.0, 0.0, w, h)
        cal, cal_note = _calibration(truth, doc, rect, calibration, method)
        candidates = find(doc, 0, rect, calibration=cal)
    extracted: dict[str, list[tuple[float, float]]] = {}
    for i, c in enumerate(candidates):
        name = c.name if c.name not in extracted else f"{c.name} ({i + 1})"
        extracted[name] = [cal.to_data(x, y) for x, y in c.points]
    score = score_series(truth, extracted)
    filled = sum(c.n_filled for c in candidates)
    score.note = f"{method}, calibration {cal_note}, {len(candidates)} candidates" + (f", {filled} filled" if filled else "")
    return score


@dataclass
class AutoReport:
    method: str
    calibration: str
    gate_pct: float
    scores: list[CaseScore]
    md_path: Path
    csv_path: Path

    @property
    def n_pass(self) -> int:
        return sum(s.passes(self.gate_pct) for s in self.scores)

    @property
    def passed(self) -> bool:
        return self.n_pass == len(self.scores)

    def summary(self) -> str:
        worst = max((s.max_err_pct for s in self.scores if not math.isnan(s.max_err_pct)), default=math.nan)
        recall = float(np.mean([s.recall for s in self.scores])) if self.scores else math.nan
        precision = float(np.mean([s.precision for s in self.scores])) if self.scores else math.nan
        return (f"Phase 2 {self.method} gate (error under {self.gate_pct:g}% of axis range, every point found), "
                f"calibration {self.calibration}: {self.n_pass}/{len(self.scores)} cases pass; worst error "
                f"{worst:.3f}%, mean recall {recall:.3f}, mean precision {precision:.3f}")


def run_auto(out_dir: str | Path, method: str = "vector", calibration: str = "true",
             gate_pct: float | None = None) -> AutoReport:
    """Score `method` on every case in `out_dir`; writes ``report_<method>_<calibration>.md/.csv``."""
    out = Path(out_dir)
    dirs = case_dirs(out)
    if not dirs:
        raise FileNotFoundError(f"No benchmark cases (case_*/truth.json) in {out}")
    gate = gate_pct if gate_pct is not None else (VECTOR_GATE_PCT if method == "vector" else RASTER_GATE_PCT)
    scores = []
    for d in dirs:
        try:
            scores.append(score_auto(d, method, calibration))
        except Exception as exc:  # one broken case must not hide the others
            t = load_truth(d)
            scores.append(CaseScore(t["case_id"], t.get("kind", ""), t["x_scale"], t["y_scale"], t.get("hard", ""),
                                    sum(len(s["points"]) for s in t["series"]), 0, math.nan, math.nan, math.nan,
                                    math.nan, 0.0, 0.0, note=f"error: {exc.__class__.__name__}: {exc}"))
    stem = f"report_{method}_{calibration}"
    md_path, csv_path = out / f"{stem}.md", out / f"{stem}.csv"
    rep = AutoReport(method, calibration, gate, scores, md_path, csv_path)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        rows = [s.row() | {"passes_gate": s.passes(gate)} for s in scores]
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def fmt(v):
        return "n/a" if math.isnan(v) else f"{v:.3f}"

    lines = [f"# FigLift benchmark: Phase 2 {method} extraction", "", rep.summary(), "",
             "| case | kind | hard | scales | true pts | extracted | max err % | recall | precision | gate | note |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---|---|"]
    for s in scores:
        lines.append(f"| {s.case_id} | {s.kind} | {s.hard or ''} | {s.x_scale}/{s.y_scale} | {s.n_true} | "
                     f"{s.n_extracted} | {fmt(s.max_err_pct)} | {s.recall:.3f} | {s.precision:.3f} | "
                     f"{'pass' if s.passes(gate) else 'FAIL'} | {s.note} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rep
