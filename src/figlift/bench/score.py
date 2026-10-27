"""Score an extraction against a benchmark case's answer key (Phase 0).

How errors are measured
-----------------------
Every value is first converted to a *normalized axis position*: 0 at the lower axis limit, 1 at the upper
one. On a linear axis that is ``(v - lo) / (hi - lo)``; on a log axis it is the same in decades,
``(log10 v - log10 lo) / (log10 hi - log10 lo)``. An error of 0.5 % therefore means "half a percent of the
plotted axis length", whichever the scale, and errors on x and y are reported separately.

Two ways to compare a series
----------------------------
``points``
    Marker series (scatter, line + markers): each true point is paired with the nearest extracted point
    of the same series. x and y errors are the two components of that offset.
``curve``
    Line-only series: each true vertex is compared with the extracted curve (the extracted points joined
    left to right), so a tracer that samples the line differently from the original data is not
    penalized for sampling. The default measures the distance to the closest point on that curve; the
    alternative ``line_metric="vertical"`` interpolates the curve at the true x and reports only the y
    difference (the classic definition, but it blows up on steep curves, where a tiny x offset becomes a
    big y difference).

Recall is the fraction of true points found within ``tol_pct`` (default 1 % of each axis range);
precision is the fraction of extracted points that sit within ``tol_pct`` of a true point (or of the true
curve). Points of extracted series that match no true series count against precision.

Phase 1 (manual digitizing) is scored with :func:`score_manual`, which plays a careful user: calibrate
on the outermost two labelled major ticks of each axis and click every true point, each click off by
Gaussian noise. Phase 2 extractors plug into :func:`score_series` with a ``{series name: [(x, y), ...]}``
dictionary of data values.
"""

from __future__ import annotations

import csv
import math
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from figlift.core.calibration import AxisPoint, Calibration

from .synth import case_dirs, load_truth

GATE_PCT = 0.5          # Phase 1 gate: every point within 0.5 % of the axis range
TOL_PCT = 1.0           # a point counts as found within 1 % of the axis range
SENSITIVITY_NOISE_PT = (0.0, 0.5)   # extra click-noise levels reported next to the main one


# ---------------------------------------------------------------------- results
@dataclass
class SeriesScore:
    """How well one true series was recovered. Errors are % of the axis range (nan if not extracted)."""

    truth_name: str
    extracted_name: str | None
    matched_by: str               # "name", "best" or "" (not extracted)
    mode: str                     # "points" or "curve"
    n_true: int
    n_extracted: int
    max_x_err_pct: float
    max_y_err_pct: float
    mean_x_err_pct: float
    mean_y_err_pct: float
    recall: float
    precision: float
    n_found: int = 0              # true points within tolerance
    n_good: int = 0               # extracted points within tolerance


@dataclass
class CaseScore:
    """Score of one benchmark case: per series and overall (worst case over series, pooled recall)."""

    case_id: str
    kind: str
    x_scale: str
    y_scale: str
    hard: str
    n_true: int
    n_extracted: int
    max_x_err_pct: float
    max_y_err_pct: float
    mean_x_err_pct: float
    mean_y_err_pct: float
    recall: float
    precision: float
    tol_pct: float = TOL_PCT
    series: list[SeriesScore] = field(default_factory=list)
    unmatched_extracted: list[str] = field(default_factory=list)
    note: str = ""

    @property
    def max_err_pct(self) -> float:
        """Largest of the x and y maximum errors (nan only if nothing was compared)."""
        vals = [v for v in (self.max_x_err_pct, self.max_y_err_pct) if not math.isnan(v)]
        return max(vals) if vals else math.nan

    def passes(self, gate_pct: float = GATE_PCT) -> bool:
        """True if every true point was found and no error exceeds `gate_pct` % of the axis range."""
        return self.recall >= 1.0 and not math.isnan(self.max_err_pct) and self.max_err_pct < gate_pct

    def row(self) -> dict:
        """Flat dict for CSV output (no per-series detail)."""
        d = asdict(self)
        d.pop("series")
        d["unmatched_extracted"] = ";".join(self.unmatched_extracted)
        d["passes_gate"] = self.passes()
        return d


# ---------------------------------------------------------------------- normalization
def _normalizer(lim, scale: str):
    lo, hi = float(lim[0]), float(lim[1])
    if scale == "log":
        llo, lhi = math.log10(lo), math.log10(hi)

        def f(v):
            v = np.asarray(v, dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                out = (np.log10(v) - llo) / (lhi - llo)
            return np.where(v > 0, out, np.nan)   # a non-positive value on a log axis is simply wrong
        return f

    def g(v):
        return (np.asarray(v, dtype=float) - lo) / (hi - lo)
    return g


def _normalize(truth: dict, pts) -> np.ndarray:
    """(n, 2) array of data values -> normalized axis positions (0..1 inside the plot)."""
    a = np.asarray(pts, dtype=float).reshape(-1, 2)
    fx = _normalizer(truth["axis_limits"]["x"], truth["x_scale"])
    fy = _normalizer(truth["axis_limits"]["y"], truth["y_scale"])
    out = np.column_stack([fx(a[:, 0]), fy(a[:, 1])])
    return out[np.all(np.isfinite(out), axis=1)] if out.size else out.reshape(0, 2)


# ---------------------------------------------------------------------- geometry helpers
def _nearest_offsets(ref: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """For each row of `ref`, the (dx, dy) offset to the nearest row of `cand`. inf if `cand` is empty."""
    if cand.size == 0:
        return np.full_like(ref, np.inf)
    d = cand[None, :, :] - ref[:, None, :]
    k = np.argmin(np.einsum("ijk,ijk->ij", d, d), axis=1)
    return d[np.arange(ref.shape[0]), k]


def _curve_offsets(ref: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """For each row of `ref`, the (dx, dy) offset to the closest point on the polyline `curve`."""
    if curve.shape[0] == 0:
        return np.full_like(ref, np.inf)
    if curve.shape[0] == 1:
        return np.broadcast_to(curve[0] - ref, ref.shape).copy()
    a, b = curve[:-1], curve[1:]
    ab = b - a
    ab2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-300)
    ap = ref[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("ijk,jk->ij", ap, ab) / ab2, 0.0, 1.0)
    closest = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    d = closest - ref[:, None, :]
    k = np.argmin(np.einsum("ijk,ijk->ij", d, d), axis=1)
    return d[np.arange(ref.shape[0]), k]


def _vertical_offsets(ref: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """Interpolate `curve` at each true x; dx = 0, dy = curve - true (inf outside the curve's x range)."""
    out = np.full_like(ref, np.inf)
    if curve.shape[0] < 2:
        return out
    inside = (ref[:, 0] >= curve[0, 0]) & (ref[:, 0] <= curve[-1, 0])
    out[inside, 0] = 0.0
    out[inside, 1] = np.interp(ref[inside, 0], curve[:, 0], curve[:, 1]) - ref[inside, 1]
    return out


def _sorted_curve(pts: np.ndarray) -> np.ndarray:
    return pts[np.argsort(pts[:, 0], kind="stable")] if pts.size else pts


def _series_mode(series: dict) -> str:
    return "curve" if series.get("marker", "none") in ("none", "", None) else "points"


# ---------------------------------------------------------------------- scoring
def _score_one(truth_series: dict, true_n: np.ndarray, ext_n: np.ndarray, mode: str,
               line_metric: str, tol: float) -> tuple[np.ndarray, int]:
    """(per-true-point |dx|, |dy| array, number of extracted points within tolerance)."""
    if mode == "curve":
        curve = _sorted_curve(ext_n)
        off = _vertical_offsets(true_n, curve) if line_metric == "vertical" else _curve_offsets(true_n, curve)
        back = _curve_offsets(ext_n, _sorted_curve(true_n)) if ext_n.size else np.zeros((0, 2))
    else:
        off = _nearest_offsets(true_n, ext_n)
        back = _nearest_offsets(ext_n, true_n) if ext_n.size else np.zeros((0, 2))
    n_good = int(np.sum(np.all(np.abs(back) <= tol, axis=1))) if back.size else 0
    return np.abs(off), n_good


def _match_cost(true_n: np.ndarray, ext_n: np.ndarray) -> float:
    if ext_n.size == 0:
        return math.inf
    off = _nearest_offsets(true_n, ext_n)
    return float(np.mean(np.hypot(off[:, 0], off[:, 1])))


def score_series(truth_case: dict, extracted: dict[str, list[tuple[float, float]]], *,
                 tol_pct: float = TOL_PCT, line_metric: str = "curve",
                 modes: dict[str, str] | None = None) -> CaseScore:
    """Compare extracted series (data values) with the true series of a case.

    Parameters
    ----------
    truth_case
        The case's ``truth.json`` as a dict (see :func:`figlift.bench.synth.load_truth`).
    extracted
        ``{series name: [(x, y), ...]}`` in data units (what FigLift would export). Series are paired with
        true series by exact name first; the rest are paired by best geometric match (smallest mean
        distance), so an extractor that doesn't know the legend names still gets scored.
    tol_pct
        Recall/precision tolerance, % of each axis range.
    line_metric
        ``"curve"`` (closest point on the extracted curve) or ``"vertical"`` (interpolate at true x).
    modes
        Optional ``{true series name: "points" | "curve"}`` override; by default line-only series are
        compared as curves and marker series point by point.
    """
    if line_metric not in ("curve", "vertical"):
        raise ValueError("line_metric must be 'curve' or 'vertical'")
    tol = tol_pct / 100.0
    modes = modes or {}
    truths = truth_case["series"]
    true_norm = [_normalize(truth_case, [(p["x"], p["y"]) for p in s["points"]]) for s in truths]
    ext_norm = {name: _normalize(truth_case, pts) if len(pts) else np.zeros((0, 2))
                for name, pts in extracted.items()}

    # 1) exact names; 2) greedy best geometric match among the rest
    pairing: dict[int, tuple[str, str]] = {}
    free = [n for n in extracted if n not in {s["name"] for s in truths}]
    for i, s in enumerate(truths):
        if s["name"] in extracted:
            pairing[i] = (s["name"], "name")
    costs = sorted((_match_cost(true_norm[i], ext_norm[n]), i, n)
                   for i in range(len(truths)) if i not in pairing for n in free)
    for cost, i, n in costs:
        if i in pairing or n not in free or not math.isfinite(cost):
            continue
        pairing[i] = (n, "best")
        free.remove(n)

    series_scores: list[SeriesScore] = []
    all_dx, all_dy = [], []
    n_true_total = n_found_total = n_ext_total = n_good_total = 0
    for i, s in enumerate(truths):
        mode = modes.get(s["name"], _series_mode(s))
        tn = true_norm[i]
        name, how = pairing.get(i, (None, ""))
        en = ext_norm[name] if name is not None else np.zeros((0, 2))
        n_true_total += tn.shape[0]
        n_ext_total += en.shape[0]
        if name is None or en.size == 0:
            series_scores.append(SeriesScore(s["name"], name, how, mode, tn.shape[0], en.shape[0],
                                             math.nan, math.nan, math.nan, math.nan, 0.0, 0.0))
            continue
        err, n_good = _score_one(s, tn, en, mode, line_metric, tol)
        found = int(np.sum(np.all(err <= tol, axis=1)))
        n_found_total += found
        n_good_total += n_good
        ex, ey = err[:, 0] * 100, err[:, 1] * 100
        all_dx.append(ex)
        all_dy.append(ey)
        series_scores.append(SeriesScore(
            s["name"], name, how, mode, tn.shape[0], en.shape[0],
            float(np.max(ex)), float(np.max(ey)), float(np.mean(ex)), float(np.mean(ey)),
            found / tn.shape[0] if tn.shape[0] else 1.0, n_good / en.shape[0], found, n_good))

    unmatched = [n for n in extracted if n not in {v[0] for v in pairing.values()}]
    n_ext_total += sum(ext_norm[n].shape[0] for n in unmatched)
    dx = np.concatenate(all_dx) if all_dx else np.array([math.nan])
    dy = np.concatenate(all_dy) if all_dy else np.array([math.nan])
    return CaseScore(
        case_id=truth_case.get("case_id", ""), kind=truth_case.get("kind", ""),
        x_scale=truth_case["x_scale"], y_scale=truth_case["y_scale"], hard=truth_case.get("hard", ""),
        n_true=n_true_total, n_extracted=n_ext_total,
        max_x_err_pct=float(np.max(dx)), max_y_err_pct=float(np.max(dy)),
        mean_x_err_pct=float(np.mean(dx)), mean_y_err_pct=float(np.mean(dy)),
        recall=n_found_total / n_true_total if n_true_total else 1.0,
        precision=n_good_total / n_ext_total if n_ext_total else 0.0,
        tol_pct=tol_pct, series=series_scores, unmatched_extracted=unmatched)


# ---------------------------------------------------------------------- Phase 1: simulated user
def manual_calibration(truth_case: dict, rng: np.random.Generator | None = None,
                       click_noise_pt: float = 0.0) -> Calibration:
    """The calibration a careful user would set: the outermost two major ticks on each axis.

    Each reference click lands on the tick's page position plus Gaussian noise (sd `click_noise_pt` points
    in x and in y); the typed values are exact.
    """
    rng = rng or np.random.default_rng(0)

    def click(t: dict) -> AxisPoint:
        nx, ny = rng.normal(0.0, click_noise_pt, 2) if click_noise_pt > 0 else (0.0, 0.0)
        return AxisPoint(t["page_x"] + float(nx), t["page_y"] + float(ny), t["value"])

    ticks = truth_case["ticks"]
    xt = sorted(ticks["x"], key=lambda t: t["page_x"])
    yt = sorted(ticks["y"], key=lambda t: -t["page_y"])
    if len(xt) < 2 or len(yt) < 2:
        raise ValueError(f"{truth_case.get('case_id')}: need two major ticks per axis to calibrate")
    return Calibration(click(xt[0]), click(xt[-1]), click(yt[0]), click(yt[-1]),
                       truth_case["x_scale"], truth_case["y_scale"])


def score_manual(case_dir: str | Path, click_noise_pt: float = 0.1, seed: int = 0) -> CaseScore:
    """Score Phase 1 on one case: a simulated user calibrates and clicks every true point by hand.

    Clicks (calibration and data) are off by Gaussian noise with standard deviation `click_noise_pt`
    points; 0.1 pt is a click good to about a third of a pixel at 3x zoom. Values come from FigLift's own
    :class:`~figlift.core.calibration.Calibration`, so this measures the real calibration code.
    """
    truth = load_truth(case_dir)
    rng = np.random.default_rng([seed, zlib.crc32(truth["case_id"].encode())])
    cal = manual_calibration(truth, rng, click_noise_pt)
    problem = cal.problem()
    if problem:
        raise ValueError(f"{truth['case_id']}: calibration rejected: {problem}")
    extracted: dict[str, list[tuple[float, float]]] = {}
    for s in truth["series"]:
        pts = []
        for p in s["points"]:
            nx, ny = rng.normal(0.0, click_noise_pt, 2) if click_noise_pt > 0 else (0.0, 0.0)
            pts.append(cal.to_data(p["page_x"] + float(nx), p["page_y"] + float(ny)))
        extracted[s["name"]] = pts
    score = score_series(truth, extracted)
    score.note = f"manual, click noise {click_noise_pt:g} pt"
    return score


# ---------------------------------------------------------------------- whole benchmark
@dataclass
class BenchReport:
    """Scores of every case at the main click noise and at the sensitivity noise levels."""

    out_dir: Path
    click_noise_pt: float
    gate_pct: float
    scores: dict[float, list[CaseScore]]
    csv_path: Path
    md_path: Path

    def main_scores(self) -> list[CaseScore]:
        return self.scores[self.click_noise_pt]

    @property
    def passed(self) -> bool:
        """Phase 1 gate at the main click noise: every case passes."""
        return all(s.passes(self.gate_pct) for s in self.main_scores())

    def summary(self, noise: float | None = None) -> str:
        noise = self.click_noise_pt if noise is None else noise
        sc = self.scores[noise]
        worst_x = max(s.max_x_err_pct for s in sc)
        worst_y = max(s.max_y_err_pct for s in sc)
        mean = float(np.mean([(s.mean_x_err_pct + s.mean_y_err_pct) / 2 for s in sc]))
        n_pass = sum(s.passes(self.gate_pct) for s in sc)
        verdict = "PASS" if n_pass == len(sc) else "FAIL"
        return (f"Phase 1 gate (error under {self.gate_pct:g}% of axis range), click noise {noise:g} pt: "
                f"**{verdict}** ({n_pass}/{len(sc)} cases; worst x {worst_x:.3f}%, worst y {worst_y:.3f}%, "
                f"mean {mean:.3f}%)")


def _fmt(v: float, digits: int = 3) -> str:
    return "n/a" if math.isnan(v) else f"{v:.{digits}f}"


def _markdown(rep: BenchReport) -> str:
    lines = ["# FigLift benchmark: Phase 1 (simulated manual digitizing)", "",
             f"Cases: {len(rep.main_scores())} in `{rep.out_dir}`. Errors are % of the axis range "
             "(decades on log axes). A simulated user calibrates on the outermost two major ticks of each "
             f"axis and clicks every true point; each click is off by Gaussian noise (sd {rep.click_noise_pt:g} pt). "
             f"Recall = fraction of true points within {TOL_PCT:g}% of the axis range.", "",
             rep.summary(), "",
             "| case | kind | hard | x scale | y scale | n points | max x err % | max y err % | mean err % | recall | gate |",
             "|---|---|---|---|---|---:|---:|---:|---:|---:|---|"]
    for s in rep.main_scores():
        lines.append(f"| {s.case_id} | {s.kind} | {s.hard or ''} | {s.x_scale} | {s.y_scale} | {s.n_true} | "
                     f"{_fmt(s.max_x_err_pct)} | {_fmt(s.max_y_err_pct)} | "
                     f"{_fmt((s.mean_x_err_pct + s.mean_y_err_pct) / 2)} | {s.recall:.3f} | "
                     f"{'pass' if s.passes(rep.gate_pct) else 'FAIL'} |")
    lines += ["", "## Sensitivity to click accuracy", ""]
    lines += [f"- {rep.summary(noise)}" for noise in sorted(rep.scores)]
    lines += ["", "Line-only series are scored against the clicked curve (closest point on it), marker series "
              "point by point."]
    return "\n".join(lines) + "\n"


def run(out_dir: str | Path, click_noise_pt: float = 0.1, seed: int = 0,
        sensitivity_noise_pt: tuple[float, ...] = SENSITIVITY_NOISE_PT, gate_pct: float = GATE_PCT) -> BenchReport:
    """Score Phase 1 on every case in `out_dir`; write ``report.csv`` and ``report.md`` there.

    The main table uses `click_noise_pt`; the sensitivity section repeats the run at each level in
    `sensitivity_noise_pt` (0 checks the arithmetic, 0.5 pt is a sloppier click).
    """
    out = Path(out_dir)
    dirs = case_dirs(out)
    if not dirs:
        raise FileNotFoundError(f"No benchmark cases (case_*/truth.json) in {out}")
    levels = dict.fromkeys([click_noise_pt, *sensitivity_noise_pt])
    scores = {noise: [score_manual(d, noise, seed) for d in dirs] for noise in levels}

    csv_path, md_path = out / "report.csv", out / "report.md"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        rows = [{"click_noise_pt": noise} | s.row() for noise in scores for s in scores[noise]]
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rep = BenchReport(out, click_noise_pt, gate_pct, scores, csv_path, md_path)
    md_path.write_text(_markdown(rep), encoding="utf-8")
    return rep
