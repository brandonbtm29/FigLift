"""Benchmark cases with error bars, and the scoring of extracted error values.

Each case is a matplotlib plot of marker series with error bars, written in the same format as
:mod:`figlift.bench.synth` (``figure.pdf``, ``figure_image.pdf``, ``figure.png``, ``truth.json``), so the
ordinary scorers still work on them. Folders are named ``case_err_000`` ... and case ids are ``err_000``
..., so they never clash with the standard set (which stays exactly as it was).

The answer key gives every point its error values and where the bars end on the page::

    {"x": 2.0, "y": 5.1, "page_x": ..., "page_y": ...,
     "yerr": [0.4, 0.6],                      # minus, plus in data units; null = no bar on that side
     "yerr_page": [[x, y], [x, y]],           # page position of the lower-value and higher-value end
     "xerr": [null, null], "xerr_page": [null, null]}

The eighteen variants (cycled by case number):

==  ==============  ==================================================================================
0   y_sym           y bars, symmetric, caps, in the symbol's colour
1   y_asym          y bars, lower and upper lengths differ, black bars with caps
2   line_y          line + symbols with y bars, no caps
3   xy              x and y bars, grey, caps
4   log_y           log y axis, plain ± values (the bars look lopsided on the page)
5   shared_x        two series measured at the same x values, each with its own y bars
6   three_asym      three line + symbol series, asymmetric y bars, no caps
7   x_only          x bars only
8   loglog_xy       log-log axes, x and y bars
9   small           small errors: some bars are hidden behind their symbol
10  one_sided       only the upper half of each bar is drawn, starting at the symbol's centre
11  open_symbols    open symbols (the bar shows through), legend and grid, double-column size
12  crossing        two line + symbol series close together: the bars of each run across the other's line
13  mono            everything black: symbols, bars and caps, as in many older papers
14  outlined        two series of coloured symbols with a black outline and no error bars at all
15  outlined_y      the same kind of symbols with black y bars and caps
16  fits_y          four overlapping series with y bars, each with a dashed fit line in its own colour or black
17  fits_plain      three series with dashed fit lines and no error bars at all
==  ==============  ==================================================================================

How error values are scored (:func:`score_errors`): each true point is paired with the nearest extracted
point of its series, and every bar side is compared as a *length* in normalized axis units (0 = lower
axis limit, 1 = upper; decades on a log axis), so the error is "% of the axis range" like every other
number in the benchmark. A side the figure shows and the extraction lacks is *missed*; a side the
extraction has and the figure doesn't is *spurious*.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..extract.base import LINE
from .score import _nearest_offsets, _normalizer, manual_calibration, score_series
from .synth import AXIS_TITLES, COLORS, LINEAR, LOG, NAMES, _draw, _image_pdf, _to_data, _truth, load_truth

VARIANTS = ["y_sym", "y_asym", "line_y", "xy", "log_y", "shared_x", "three_asym", "x_only", "loglog_xy",
            "small", "one_sided", "open_symbols", "crossing", "mono", "outlined", "outlined_y", "fits_y",
            "fits_plain"]
NO_BARS = ("outlined", "fits_plain")       # nothing may be read as an error bar here
SYMBOLS = ["o", "s", "^", "D", "v", "h"]   # closed outlines, symmetric about the data point
VECTOR_GATE_PCT = 0.1    # like the series gates in bench/auto.py
RASTER_GATE_PCT = 1.0
PDF_FOR = {"vector": "figure.pdf", "raster": "figure_image.pdf"}
PREFIX = "case_err_"


# ---------------------------------------------------------------------- case parameters
def _errorbar_spec(i: int, seed: int) -> dict:
    """All random choices for error-bar case `i` (pure function of seed and i)."""
    rng = np.random.default_rng([seed, 104729, i])
    variant = VARIANTS[i % len(VARIANTS)]
    x_scale = LOG if variant == "loglog_xy" else LINEAR
    y_scale = LOG if variant in ("log_y", "loglog_xy") else LINEAR
    lim_x = (1.0, 1000.0) if x_scale == LOG else (0.0, float(rng.choice([1, 10, 50, 100])))
    lim_y = (0.1, 1000.0) if y_scale == LOG else (0.0, float(rng.choice([1, 5, 20, 100])))
    n_series = {"shared_x": 2, "three_asym": 3, "open_symbols": 2, "crossing": 2,
                "outlined": 2, "outlined_y": 2, "fits_y": 4, "fits_plain": 3}.get(variant, 1)
    n_pts = int(rng.integers(6, 11))
    has_x = variant in ("xy", "x_only", "loglog_xy")
    has_y = variant != "x_only" and variant not in NO_BARS
    outlined, fits = variant.startswith("outlined"), variant.startswith("fits")
    caps = variant not in ("line_y", "three_asym")
    cols = [COLORS[k] for k in rng.permutation([0, 1, 2, 3, 4, 7])]
    names = [NAMES[k] for k in rng.permutation(len(NAMES))]
    symbols = [SYMBOLS[k] for k in rng.permutation(len(SYMBOLS))]
    spec = {
        "kind": "line+markers" if variant in ("line_y", "three_asym", "crossing") else "scatter", "hard": variant,
        "x_scale": x_scale, "y_scale": y_scale,
        "column": "double" if variant == "open_symbols" else "single",
        "size_in": (5.0, 3.6) if variant == "open_symbols" else (3.5, 2.8),
        "x_lim": lim_x, "y_lim": lim_y,
        "grid": variant == "open_symbols", "minor_ticks": False,
        "legend": n_series > 1 and variant != "shared_x" and not fits,
        "x_format": "plain" if x_scale == LINEAR else "power",
        "y_format": "plain" if y_scale == LINEAR else "power",
        "titles": AXIS_TITLES[int(rng.integers(0, len(AXIS_TITLES)))], "use_scatter_call": False,
        "caps": caps, "one_sided": variant == "one_sided",
    }
    base_u = np.linspace(rng.uniform(0.1, 0.14), rng.uniform(0.82, 0.88), n_pts)
    series = []
    for s in range(n_series):
        u = base_u if variant == "shared_x" else base_u + rng.uniform(-0.02, 0.02, n_pts) + 0.02 * s
        if has_x:   # room for the x bars between neighbours
            u = np.linspace(0.14, 0.86, n_pts)
        v = 0.25 + 0.5 * (0.5 + 0.5 * np.sin(2 * math.pi * (rng.uniform(0.4, 0.9) * u + rng.uniform(0, 1))))
        if n_series > 1:   # keep the series apart so their bars don't run into each other's symbols
            v = 0.12 + (s + 0.5 + 0.35 * (v - 0.5)) * 0.76 / n_series
        if variant == "crossing":   # close together, the second between the points of the first
            u = base_u + 0.4 * s * float(np.min(np.diff(base_u)))
            v = 0.42 + 0.12 * s + 0.08 * np.sin(2 * math.pi * (0.7 * u + 0.1))
        if fits:   # curves that level off, close together, with the points scattered about them
            top, rate = 0.45 + 0.09 * s + rng.uniform(-0.02, 0.02), rng.uniform(2.0, 6.0)
            u = base_u + rng.uniform(-0.01, 0.01, n_pts)
            v = 0.15 + (top - 0.15) * (1 - np.exp(-rate * u)) + rng.uniform(-0.025, 0.025, n_pts)
        room = 0.6 if variant == "crossing" else 0.3 if fits else 0.3 / n_series
        small = variant == "small"
        lo_len, hi_len = (0.002, 0.03) if small else (0.25 * room, 0.5 * room)
        ym = rng.uniform(lo_len, hi_len, n_pts)
        yp = ym.copy() if variant in ("y_sym", "line_y", "xy", "shared_x", "small", "open_symbols",
                                         "crossing", "mono", "outlined_y", "fits_y") else \
            rng.uniform(lo_len, hi_len, n_pts)
        x = _to_data(u, lim_x, x_scale)
        y = _to_data(v, lim_y, y_scale)
        if variant in ("log_y", "loglog_xy"):   # a plain ± in data units: lopsided on the page
            rel = rng.uniform(0.25, 0.6, n_pts)
            y_lo, y_hi = y * (1 - rel), y * (1 + rel)
        else:
            y_lo, y_hi = _to_data(v - ym, lim_y, y_scale), _to_data(v + yp, lim_y, y_scale)
        gap = 0.3 * float(np.min(np.diff(u)))
        if variant == "loglog_xy":
            relx = rng.uniform(0.1, 0.25, n_pts)
            x_lo, x_hi = x * (1 - relx), x * (1 + relx)
        else:
            xm = rng.uniform(0.4 * gap, gap, n_pts)
            x_lo, x_hi = _to_data(u - xm, lim_x, x_scale), _to_data(u + xm, lim_x, x_scale)
        series.append({
            "name": names[s], "color": "#000000" if variant == "mono" else cols[s], "marker": symbols[s],
            "marker_size": 4.0 if small else float(rng.choice([4.0, 5.0, 6.0])),
            "marker_filled": variant != "open_symbols",
            "linestyle": "-" if spec["kind"] == "line+markers" else "none",
            "linewidth": 1.0 if spec["kind"] == "line+markers" else 0.0,
            "x": x, "y": y,
            "ecolor": {"y_asym": "#000000", "xy": "#7f7f7f", "x_only": "#000000", "mono": "#000000"}.get(variant, cols[s]),
            "y_lo": None if (not has_y or variant == "one_sided") else y_lo, "y_hi": y_hi if has_y else None,
            "x_lo": x_lo if has_x else None, "x_hi": x_hi if has_x else None,
        })
        if outlined:
            series[-1] |= {"marker_size": float(rng.choice([5.0, 6.0, 7.0])), "ecolor": "#000000",
                           "edge": "#000000", "edge_width": float(rng.choice([0.5, 0.8, 1.0]))}
        if fits:
            fu = np.linspace(0.02, 0.98, 200)
            series[-1]["fit"] = {
                "x": _to_data(fu, lim_x, x_scale),
                "y": _to_data(0.15 + (top - 0.15) * (1 - np.exp(-rate * fu)), lim_y, y_scale),
                "color": "#000000" if rng.random() < 0.35 else cols[s],
                "linestyle": ["--", "-.", ":"][int(rng.choice(3, p=[0.7, 0.15, 0.15]))],
                "linewidth": float(rng.choice([0.8, 1.0, 1.5]))}
    spec["series"] = series
    return spec


# ---------------------------------------------------------------------- drawing
def _plot_series(spec: dict):
    def plot(ax, s: dict) -> None:
        face = s["color"] if s["marker_filled"] else "none"
        style = {"color": s["color"], "markersize": s["marker_size"], "markerfacecolor": face,
                 "markeredgecolor": s.get("edge", s["color"]), "label": s["name"]}
        if "edge" in s:
            style["markeredgewidth"] = s["edge_width"]
        if "fit" in s:
            f = s["fit"]
            ax.plot(f["x"], f["y"], color=f["color"], linestyle=f["linestyle"], linewidth=f["linewidth"], zorder=1.5)
        cap = 2.5 if spec["caps"] else 0.0
        if spec["one_sided"]:
            # the upper half only, drawn from the symbol's centre (as Excel draws each half), with a cap
            ax.plot(s["x"], s["y"], linestyle="none", marker=s["marker"], **style)
            for x, y, hi in zip(s["x"], s["y"], s["y_hi"]):
                ax.plot([x, x], [y, hi], color=s["ecolor"], linewidth=1.0, solid_capstyle="butt")
            ax.plot(s["x"], s["y_hi"], linestyle="none", marker="_", markersize=2 * cap, color=s["ecolor"],
                    markeredgewidth=1.0)
            return

        def lengths(lo, hi, centre):
            return None if hi is None else [centre - lo, hi - centre]

        ax.errorbar(s["x"], s["y"], yerr=lengths(s["y_lo"], s["y_hi"], s["y"]),
                    xerr=lengths(s["x_lo"], s["x_hi"], s["x"]), fmt=s["marker"],
                    linestyle="none" if s["linestyle"] == "none" else s["linestyle"], linewidth=s["linewidth"] or 1.0,
                    ecolor=s["ecolor"], elinewidth=1.0, capsize=cap, capthick=1.0, **style)
    return plot


def _add_errors(truth: dict, spec: dict, fig, ax) -> None:
    """Put each point's error values and bar-end page positions into the answer key."""
    page_h = float(fig.bbox.height)

    def page(x, y):
        dx, dy = ax.transData.transform((x, y))
        return [float(dx), float(page_h - dy)]

    for ts, s in zip(truth["series"], spec["series"]):
        ts["ecolor"] = s["ecolor"]
        for k, p in enumerate(ts["points"]):
            for axis, lo, hi in (("x", s["x_lo"], s["x_hi"]), ("y", s["y_lo"], s["y_hi"])):
                centre = p[axis]
                ends = [None if lo is None else float(lo[k]), None if hi is None else float(hi[k])]
                p[f"{axis}err"] = [None if ends[0] is None else centre - ends[0],
                                   None if ends[1] is None else ends[1] - centre]
                p[f"{axis}err_page"] = [None if e is None else (page(e, p["y"]) if axis == "x" else page(p["x"], e))
                                        for e in ends]
    truth["error_bars"] = {"caps": spec["caps"], "one_sided": spec["one_sided"],
                           "fit_lines": any("fit" in s for s in spec["series"])}


# ---------------------------------------------------------------------- public: generate
def generate_errorbar_case(out_dir: str | Path, i: int, seed: int = 0) -> Path:
    """Write error-bar case number `i` into ``out_dir/case_err_XXX`` and return that folder."""
    import matplotlib as mpl

    case_id = f"err_{i:03d}"
    case_dir = Path(out_dir) / f"case_{case_id}"
    case_dir.mkdir(parents=True, exist_ok=True)
    spec = _errorbar_spec(i, seed)
    with mpl.rc_context({"pdf.fonttype": 42, "path.simplify": False, "axes.unicode_minus": True,
                         "legend.numpoints": 1}):
        fig, ax = _draw(spec, plot_series=_plot_series(spec))
        truth = _truth(case_id, seed, spec, fig, ax)
        _add_errors(truth, spec, fig, ax)
        fig.savefig(case_dir / "figure.pdf", format="pdf",
                    metadata={"Creator": "FigLift bench", "Producer": None, "CreationDate": None})
        fig.savefig(case_dir / "figure.png", format="png", dpi=truth["raster_dpi"], metadata={"Software": None})
    _image_pdf(case_dir / "figure.png", case_dir / "figure_image.pdf", *truth["page_size"])
    (case_dir / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    return case_dir


def generate_errorbars(out_dir: str | Path, n: int = 18, seed: int = 0) -> list[Path]:
    """Generate `n` error-bar cases in `out_dir` (deterministic for a given `seed`)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return [generate_errorbar_case(out, i, seed) for i in range(n)]


def errorbar_case_dirs(out_dir: str | Path) -> list[Path]:
    """The error-bar case folders in a benchmark folder, in order."""
    return sorted(p for p in Path(out_dir).glob(PREFIX + "*") if (p / "truth.json").is_file())


# ---------------------------------------------------------------------- scoring
@dataclass
class ErrorScore:
    """How well the error bars of one case were recovered. A *side* is one half of a bar (minus or plus,
    along x or y). Errors are differences in bar length, in % of the axis range (nan if none compared)."""

    case_id: str
    variant: str
    x_scale: str
    y_scale: str
    n_true: int            # sides the figure shows
    n_found: int           # of those, extracted within the tolerance
    n_extracted: int       # sides the extraction has (on points paired with a true point, or not)
    n_spurious: int        # extracted sides the figure doesn't show
    max_err_pct: float
    mean_err_pct: float
    points_recall: float   # the ordinary series score of the same extraction
    points_max_err_pct: float
    note: str = ""

    @property
    def recall(self) -> float:
        return self.n_found / self.n_true if self.n_true else 1.0

    def passes(self, gate_pct: float) -> bool:
        """Every point found, every bar side found within `gate_pct` % of the axis range, none made up."""
        close = self.n_true == 0 or self.max_err_pct < gate_pct     # nan (nothing compared) fails
        return (self.points_recall >= 1.0 and self.n_found == self.n_true and self.n_spurious == 0 and close
                and self.points_max_err_pct < gate_pct)

    def row(self) -> dict:
        return asdict(self) | {"recall": round(self.recall, 4)}


def _lengths(truth: dict, centres: np.ndarray, sides: np.ndarray) -> np.ndarray:
    """Bar lengths in normalized axis units. `centres`: (n, 2) data values; `sides`: (n, 4) error values
    as (x_minus, x_plus, y_minus, y_plus) with nan where there is no bar. Returns (n, 4), nan kept."""
    out = np.full(sides.shape, np.nan)
    for k, axis in enumerate("xy"):
        f = _normalizer(truth["axis_limits"][axis], truth[f"{axis}_scale"])
        c = centres[:, k]
        out[:, 2 * k] = f(c) - f(c - sides[:, 2 * k])
        out[:, 2 * k + 1] = f(c + sides[:, 2 * k + 1]) - f(c)
    return out


def _as_array(rows) -> np.ndarray:
    return np.array([[math.nan if v is None else float(v) for v in r] for r in rows], dtype=float).reshape(-1, 4)


def score_errors(truth_case: dict, extracted: dict[str, list[tuple[float, float]]],
                 errors: dict[str, list[tuple]], *, tol_pct: float = 1.0) -> ErrorScore:
    """Compare extracted error values with a case's answer key.

    `extracted` is ``{series name: [(x, y), ...]}`` as for :func:`~figlift.bench.score.score_series`, and
    `errors` gives each of those points its ``(x_minus, x_plus, y_minus, y_plus)`` (None = no bar), the
    rows :meth:`figlift.core.model.Figure.error_rows` returns. Series are paired as in ``score_series``.
    """
    points = score_series(truth_case, extracted, tol_pct=tol_pct)
    tol = tol_pct / 100.0
    fx = _normalizer(truth_case["axis_limits"]["x"], truth_case["x_scale"])
    fy = _normalizer(truth_case["axis_limits"]["y"], truth_case["y_scale"])
    n_true = n_found = n_ext = n_spurious = 0
    diffs: list[float] = []
    used: set[str] = set()
    for s, ss in zip(truth_case["series"], points.series):
        tc = np.array([(p["x"], p["y"]) for p in s["points"]], dtype=float)
        tl = _lengths(truth_case, tc, _as_array([[*p.get("xerr", (None, None)), *p.get("yerr", (None, None))]
                                                  for p in s["points"]]))
        shown = np.isfinite(tl)
        n_true += int(shown.sum())
        name = ss.extracted_name
        if name is None or not len(extracted.get(name, [])):
            continue
        used.add(name)
        ec = np.asarray(extracted[name], dtype=float).reshape(-1, 2)
        el = _lengths(truth_case, ec, _as_array(errors.get(name) or [(None,) * 4] * len(ec)))
        n_ext += int(np.isfinite(el).sum())
        tn, en = np.column_stack([fx(tc[:, 0]), fy(tc[:, 1])]), np.column_stack([fx(ec[:, 0]), fy(ec[:, 1])])
        en = np.where(np.isfinite(en), en, 1e9)
        off = _nearest_offsets(tn, en)
        d = en[None, :, :] - tn[:, None, :]
        nearest = np.argmin(np.einsum("ijk,ijk->ij", d, d), axis=1)
        paired = np.all(np.abs(off) <= tol, axis=1)
        claimed = np.zeros(len(ec), dtype=bool)
        for i in np.nonzero(paired)[0]:
            j = int(nearest[i])
            claimed[j] = True
            for k in range(4):
                has_t, has_e = bool(shown[i, k]), bool(np.isfinite(el[j, k]))
                if has_t and has_e:
                    diff = abs(float(tl[i, k] - el[j, k]))
                    diffs.append(diff * 100)
                    n_found += diff <= tol
                elif has_e:
                    n_spurious += 1
        n_spurious += int(np.isfinite(el[~claimed]).sum())   # bars on points that match no true point
    for name, rows in errors.items():   # bars on series that match no true series
        if name not in used:
            k = int(np.isfinite(_as_array(rows)).sum())
            n_ext += k
            n_spurious += k
    return ErrorScore(
        case_id=truth_case.get("case_id", ""), variant=truth_case.get("hard", ""),
        x_scale=truth_case["x_scale"], y_scale=truth_case["y_scale"], n_true=n_true, n_found=int(n_found),
        n_extracted=n_ext, n_spurious=n_spurious,
        max_err_pct=max(diffs) if diffs else math.nan, mean_err_pct=float(np.mean(diffs)) if diffs else math.nan,
        points_recall=points.recall, points_max_err_pct=points.max_err_pct)


def score_auto_errors(case_dir: str | Path, method: str = "vector") -> ErrorScore:
    """Run the `method` extractor ("vector" or "raster") on one error-bar case and score its error values.

    The candidates go through :func:`figlift.extract.base.accept` into a calibrated ``Figure`` and the
    values are read with ``Figure.data_rows`` / ``error_rows``: the same path as the app and the export.
    """
    from ..core.model import Figure, Rect
    from ..extract.base import accept
    from ..pdf.document import PdfDocument
    from .auto import _extractor

    truth = load_truth(case_dir)
    cal = manual_calibration(truth)
    with PdfDocument(Path(case_dir) / PDF_FOR[method]) as doc:
        w, h = doc.page_size(0)
        candidates = _extractor(method)(doc, 0, (0.0, 0.0, w, h), calibration=cal)
    if truth.get("error_bars", {}).get("fit_lines"):     # the key holds the symbols; their fit runs just as close
        candidates = [c for c in candidates if c.kind != LINE]
    fig = Figure(page=0, rect=Rect(0.0, 0.0, w, h), calibration=cal)
    extracted: dict[str, list[tuple[float, float]]] = {}
    errors: dict[str, list[tuple]] = {}
    for i, c in enumerate(candidates):
        name = c.name if c.name and c.name not in extracted else f"{c.name} ({i + 1})"
        s = accept(c, fig, name)
        extracted[name] = fig.data(s)
        errors[name] = fig.error_rows(s)
    score = score_errors(truth, extracted, errors)
    score.note = f"{method}, {len(candidates)} candidates"
    return score


@dataclass
class ErrorReport:
    method: str
    gate_pct: float
    scores: list[ErrorScore]
    md_path: Path
    csv_path: Path

    @property
    def n_pass(self) -> int:
        return sum(s.passes(self.gate_pct) for s in self.scores)

    @property
    def passed(self) -> bool:
        return self.n_pass == len(self.scores)

    def summary(self) -> str:
        n_true = sum(s.n_true for s in self.scores)
        n_found = sum(s.n_found for s in self.scores)
        spurious = sum(s.n_spurious for s in self.scores)
        worst = max((s.max_err_pct for s in self.scores if not math.isnan(s.max_err_pct)), default=math.nan)
        return (f"Error bars, {self.method} (every bar side found within {self.gate_pct:g}% of the axis range, "
                f"none made up): {self.n_pass}/{len(self.scores)} cases pass; {n_found}/{n_true} bar sides "
                f"found, {spurious} spurious, worst error {'n/a' if math.isnan(worst) else f'{worst:.3f}%'}")


def run_errorbars(out_dir: str | Path, method: str = "vector", gate_pct: float | None = None) -> ErrorReport:
    """Score `method` on every error-bar case in `out_dir`; writes ``report_errorbars_<method>.md/.csv``."""
    out = Path(out_dir)
    dirs = errorbar_case_dirs(out)
    if not dirs:
        raise FileNotFoundError(f"No error-bar cases ({PREFIX}*/truth.json) in {out}")
    gate = gate_pct if gate_pct is not None else (VECTOR_GATE_PCT if method == "vector" else RASTER_GATE_PCT)
    scores = []
    for d in dirs:
        try:
            scores.append(score_auto_errors(d, method))
        except Exception as exc:  # one broken case must not hide the others
            t = load_truth(d)
            n = sum(v is not None for s in t["series"] for p in s["points"] for v in (*p["xerr"], *p["yerr"]))
            scores.append(ErrorScore(t["case_id"], t.get("hard", ""), t["x_scale"], t["y_scale"], n, 0, 0, 0,
                                     math.nan, math.nan, 0.0, math.nan,
                                     note=f"error: {exc.__class__.__name__}: {exc}"))
    md_path, csv_path = out / f"report_errorbars_{method}.md", out / f"report_errorbars_{method}.csv"
    rep = ErrorReport(method, gate, scores, md_path, csv_path)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        rows = [s.row() | {"passes_gate": s.passes(gate)} for s in scores]
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def fmt(v):
        return "n/a" if math.isnan(v) else f"{v:.3f}"

    lines = [f"# FigLift benchmark: error bars, {method} extraction", "", rep.summary(), "",
             "| case | variant | scales | bar sides | found | spurious | max err % | points recall | "
             "points max err % | gate | note |", "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for s in scores:
        lines.append(f"| {s.case_id} | {s.variant} | {s.x_scale}/{s.y_scale} | {s.n_true} | {s.n_found} | "
                     f"{s.n_spurious} | {fmt(s.max_err_pct)} | {s.points_recall:.3f} | "
                     f"{fmt(s.points_max_err_pct)} | {'pass' if s.passes(gate) else 'FAIL'} | {s.note} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rep


def main(argv: list[str] | None = None) -> int:
    """``python -m figlift.bench.errorbars generate OUT [-n 14] [--seed 0]`` or ``... score OUT [--method]``."""
    import argparse
    import sys

    p = argparse.ArgumentParser(prog="python -m figlift.bench.errorbars",
                                description="Error-bar benchmark cases and the scoring of extracted error values.")
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate", help="write the error-bar cases")
    g.add_argument("out")
    g.add_argument("-n", type=int, default=len(VARIANTS))
    g.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score", help="score the error values an extractor reads")
    s.add_argument("out")
    s.add_argument("--method", choices=["vector", "raster"], default="vector")
    args = p.parse_args(argv)
    if args.command == "generate":
        dirs = generate_errorbars(args.out, args.n, args.seed)
        sys.stdout.write(f"Wrote {len(dirs)} error-bar cases to {args.out}\n")
        return 0
    try:
        rep = run_errorbars(args.out, args.method)
    except FileNotFoundError as exc:
        sys.stderr.write(f"{exc}\n")
        return 2
    sys.stdout.write(f"{rep.summary()}\nReport: {rep.md_path}\n")
    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
