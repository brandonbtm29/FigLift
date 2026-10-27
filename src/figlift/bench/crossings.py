"""Benchmark cases where line series cross each other (Phase 2, image tracing).

Each case is a matplotlib plot of 2-3 line series that cross several times, written in the same format as
:mod:`figlift.bench.synth` (``figure.pdf``, ``figure_image.pdf``, ``figure.png``, ``truth.json``), so
``figlift-cli bench score-auto OUT --method raster`` scores them like any other case. Folders are named
``case_cross_000`` ... and case ids are ``cross_000`` ..., so they never clash with the standard set.

The eight variants (cycled by case number):

=====  =====================================================================================
0      two colours, steep crossing (rising sigmoid against a falling decay)
1      two colours, shallow crossings (similar sinusoids, small angle between them)
2      same colour, two lines crossing in X shapes
3      one dashed and one solid line crossing several times
4      a thick line against a thin line
5      three lines: two of one colour, one of another
6      shallow crossings on a log y axis
7      three colours crossing many times, with a legend
=====  =====================================================================================

True series carry 120-160 points each, so the true curve is smooth and the curve comparison in
:mod:`figlift.bench.score` (closest point on the extracted polyline) is meaningful.

:func:`crossing_report` runs the raster extractor on every case and reports how many points were filled
(bridged across crossings) and the error of filled and clean points separately.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .synth import AXIS_TITLES, COLORS, LINEAR, LOG, NAMES, _draw, _image_pdf, _truth

VARIANTS = ["steep", "shallow", "same_color", "dashed", "thick_thin", "three_mixed", "shallow_log", "many"]


def _series(name, color, u, v, lim_x, lim_y, scale_y, linestyle="-", linewidth=1.5) -> dict:
    x = lim_x[0] + u * (lim_x[1] - lim_x[0])
    if scale_y == LOG:
        y = 10.0 ** (math.log10(lim_y[0]) + v * (math.log10(lim_y[1]) - math.log10(lim_y[0])))
    else:
        y = lim_y[0] + v * (lim_y[1] - lim_y[0])
    return {"name": name, "color": color, "marker": "none", "marker_size": 4.0, "marker_filled": False,
            "linestyle": linestyle, "linewidth": float(linewidth), "x": x, "y": y}


def _crossing_spec(i: int, seed: int) -> dict:
    rng = np.random.default_rng([seed, 7919, i])
    variant = VARIANTS[i % len(VARIANTS)]
    y_scale = LOG if variant == "shallow_log" else LINEAR
    lim_x = (0.0, float(rng.choice([1, 10, 50, 100])))
    lim_y = (1.0, 1000.0) if y_scale == LOG else (0.0, float(rng.choice([1, 5, 20, 100])))
    n = int(rng.integers(120, 161))
    u = np.linspace(rng.uniform(0.04, 0.08), rng.uniform(0.92, 0.96), n)
    cols = [COLORS[k] for k in rng.permutation([0, 1, 2, 3, 4, 7])]   # colours, no black/olive/brown
    names = [NAMES[k] for k in rng.permutation(len(NAMES))]
    ph = rng.uniform(0, 2 * math.pi)
    series = []
    if variant == "steep":
        v1 = 0.1 + 0.8 / (1 + np.exp(-(u - rng.uniform(0.4, 0.6)) * rng.uniform(10, 16)))
        v2 = 0.1 + 0.8 * np.exp(-u * rng.uniform(2.5, 4))
        series = [(v1, cols[0], "-", 1.5), (v2, cols[1], "-", 1.5)]
    elif variant in ("shallow", "shallow_log"):
        f = rng.uniform(1.2, 2.0)
        v1 = 0.5 + 0.25 * np.sin(2 * math.pi * f * u + ph)
        v2 = 0.5 + 0.19 * np.sin(2 * math.pi * f * u + ph + rng.uniform(0.35, 0.6))
        series = [(v1, cols[0], "-", 1.5), (v2, cols[1], "-", 1.0)]
    elif variant == "same_color":
        v1 = 0.15 + 0.7 * u + 0.05 * np.sin(2 * math.pi * u)
        v2 = 0.5 + 0.3 * np.cos(2 * math.pi * rng.uniform(1.0, 1.4) * u + ph)
        c = str(rng.choice(["#000000", cols[0]]))
        series = [(v1, c, "-", 1.5), (v2, c, "-", 1.5)]
    elif variant == "dashed":
        f = rng.uniform(1.5, 2.5)
        v1 = 0.2 + 0.6 * u
        v2 = 0.5 + 0.3 * np.sin(2 * math.pi * f * u + ph)
        series = [(v1, cols[0], "-", 1.5), (v2, cols[1], "--", 1.5)]
    elif variant == "thick_thin":
        f = rng.uniform(1.0, 2.0)
        v1 = 0.5 + 0.3 * np.sin(2 * math.pi * f * u + ph)
        v2 = 0.25 + 0.5 * u
        series = [(v1, cols[0], "-", 3.0), (v2, cols[1], "-", 0.8)]
    elif variant == "three_mixed":
        v1 = 0.2 + 0.6 * u
        v2 = 0.8 - 0.6 * u
        v3 = 0.5 + 0.3 * np.sin(2 * math.pi * rng.uniform(1.0, 1.6) * u + ph)
        series = [(v1, cols[0], "-", 1.5), (v2, cols[0], "-", 1.5), (v3, cols[1], "-", 1.5)]
    else:  # many
        vs = [0.5 + a * np.sin(2 * math.pi * f * u + p) for a, f, p in
              zip(rng.uniform(0.2, 0.35, 3), rng.uniform(1.5, 2.5, 3), rng.uniform(0, 2 * math.pi, 3))]
        series = [(vs[0], cols[0], "-", 1.5), (vs[1], cols[1], "-", 1.5), (vs[2], cols[2], "-", 1.0)]
    out = []
    for k, (v, c, ls, lw) in enumerate(series):
        out.append(_series(names[k], c, u, np.clip(v, 0.03, 0.97), lim_x, lim_y, y_scale, ls, lw))
    size = [(3.5, 2.8), (5.0, 3.6), (6.5, 4.0)][i % 3]
    return {
        "kind": "line", "hard": f"crossing:{variant}", "x_scale": LINEAR, "y_scale": y_scale,
        "column": "double" if size[0] > 4 else "single", "size_in": size, "x_lim": lim_x, "y_lim": lim_y,
        "grid": bool(rng.random() < 0.4), "minor_ticks": False,
        "legend": variant in ("many", "dashed", "thick_thin"),
        "x_format": "plain", "y_format": "plain" if y_scale == LINEAR else "power",
        "titles": AXIS_TITLES[int(rng.integers(0, len(AXIS_TITLES)))], "use_scatter_call": False,
        "series": out,
    }


def generate_crossing_case(out_dir: str | Path, i: int, seed: int = 0) -> Path:
    """Write crossing case `i` into ``out_dir/case_cross_XXX`` and return that folder."""
    import matplotlib as mpl

    case_id = f"cross_{i:03d}"
    case_dir = Path(out_dir) / f"case_{case_id}"
    case_dir.mkdir(parents=True, exist_ok=True)
    spec = _crossing_spec(i, seed)
    with mpl.rc_context({"pdf.fonttype": 42, "path.simplify": False, "axes.unicode_minus": True,
                         "legend.numpoints": 1}):
        fig, ax = _draw(spec)
        truth = _truth(case_id, seed, spec, fig, ax)
        fig.savefig(case_dir / "figure.pdf", format="pdf",
                    metadata={"Creator": "FigLift bench", "Producer": None, "CreationDate": None})
        fig.savefig(case_dir / "figure.png", format="png", dpi=truth["raster_dpi"], metadata={"Software": None})
    _image_pdf(case_dir / "figure.png", case_dir / "figure_image.pdf", *truth["page_size"])
    (case_dir / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    return case_dir


def generate_crossings(out_dir: str | Path, n: int = 8, seed: int = 0) -> list[Path]:
    """Generate `n` crossing cases in `out_dir` (deterministic for a given `seed`)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return [generate_crossing_case(out, i, seed) for i in range(n)]


# ---------------------------------------------------------------------- filled vs clean errors
def _norm(truth: dict, pts: np.ndarray) -> np.ndarray:
    out = np.empty_like(pts, dtype=float)
    for k, axis in enumerate(("x", "y")):
        lo, hi = truth["axis_limits"][axis]
        v = pts[:, k]
        if truth[f"{axis}_scale"] == LOG:
            with np.errstate(divide="ignore", invalid="ignore"):
                out[:, k] = (np.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
        else:
            out[:, k] = (v - lo) / (hi - lo)
    return out


def _dist_to_curve(p: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """Distance (normalized units) from each row of p to the polyline `curve`."""
    a, b = curve[:-1], curve[1:]
    ab = b - a
    ab2 = np.maximum((ab * ab).sum(1), 1e-300)
    ap = p[:, None, :] - a[None, :, :]
    t = np.clip((ap * ab[None]).sum(2) / ab2, 0, 1)
    d = ap - t[..., None] * ab[None]
    return np.sqrt((d * d).sum(2)).min(1)


def _calibration(truth: dict):
    from .score import manual_calibration

    return manual_calibration(truth)


def crossing_report(out_dir: str | Path) -> dict:
    """Run the raster extractor on every case and compare filled (bridged) with clean points.

    Each extracted point's error is its distance to the nearest true curve, in % of the axis range
    (normalized axes, so x and y count alike). Returns overall numbers and a per-case list.
    """
    from ..extract.raster import find_series
    from ..pdf.document import PdfDocument
    from .synth import case_dirs, load_truth

    rows = []
    all_clean: list[float] = []
    all_filled: list[float] = []
    for d in case_dirs(out_dir):
        truth = load_truth(d)
        cal = _calibration(truth)
        curves = [_norm(truth, np.array([(p["x"], p["y"]) for p in s["points"]])) for s in truth["series"]]
        with PdfDocument(Path(d) / "figure_image.pdf") as doc:
            w, h = doc.page_size(0)
            cands = find_series(doc, 0, (0.0, 0.0, w, h), calibration=cal)
        clean, filled = [], []
        for c in cands:
            if not c.points:
                continue
            data = np.array([cal.to_data(x, y) for x, y in c.points])
            pn = _norm(truth, data)
            err = np.min([_dist_to_curve(pn, cv) for cv in curves], axis=0) * 100
            fl = np.array(c.filled, bool)
            clean += err[~fl].tolist()
            filled += err[fl].tolist()
        all_clean += clean
        all_filled += filled
        n = len(clean) + len(filled)
        rows.append({"case": truth["case_id"], "variant": truth.get("hard", ""), "candidates": len(cands),
                     "points": n, "filled": len(filled),
                     "max_clean_err_pct": max(clean, default=math.nan),
                     "max_filled_err_pct": max(filled, default=math.nan)})
    n_all = len(all_clean) + len(all_filled)
    return {
        "points": n_all, "filled": len(all_filled),
        "filled_fraction": len(all_filled) / n_all if n_all else math.nan,
        "max_clean_err_pct": max(all_clean, default=math.nan),
        "max_filled_err_pct": max(all_filled, default=math.nan),
        "p95_clean_err_pct": float(np.percentile(all_clean, 95)) if all_clean else math.nan,
        "p95_filled_err_pct": float(np.percentile(all_filled, 95)) if all_filled else math.nan,
        "cases": rows,
    }


def main(argv: list[str] | None = None) -> int:
    """``python -m figlift.bench.crossings generate OUT [-n 8] [--seed 0]`` or ``... report OUT``."""
    import argparse
    import sys

    p = argparse.ArgumentParser(prog="python -m figlift.bench.crossings",
                                description="Crossing-line benchmark cases for image tracing.")
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("out")
    g.add_argument("-n", type=int, default=8)
    g.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("report", help="filled vs clean point errors of the raster extractor")
    r.add_argument("out")
    args = p.parse_args(argv)
    if args.command == "generate":
        dirs = generate_crossings(args.out, args.n, args.seed)
        sys.stdout.write(f"Wrote {len(dirs)} crossing cases to {args.out}\n")
        return 0
    rep = crossing_report(args.out)
    sys.stdout.write(json.dumps(rep, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
