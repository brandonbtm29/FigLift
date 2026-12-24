"""Synthetic benchmark figures with known true values (Phase 0).

Each case is a small matplotlib plot whose data we generated ourselves, so every point's true value and
its exact position on the PDF page are known. A case folder holds:

``figure.pdf``
    The plot saved as a vector PDF (one page, page size = figure size). Tick labels are real text and the
    markers and lines are real vector paths, like a figure exported from Origin or matplotlib.
``figure_image.pdf``
    The same plot rendered to a 150 dpi bitmap and placed on an identical page, so page coordinates line
    up exactly. This mimics the many papers whose figures are embedded images.
``figure.png``
    That bitmap, for viewing.
``truth.json``
    The answer key: axis scales and limits, the axes box, every major tick (value, label text and its
    page position on the axis line) and every series with its points (data values and page positions).

Page coordinates follow FigLift's convention: PDF points (1/72 in), origin at the top-left corner of the
page, y growing downward. They come straight from matplotlib's own transforms with the figure at 72 dpi,
where matplotlib's display units are exactly PDF points measured from the bottom-left corner; only the
y direction is flipped. The figure is never saved with ``bbox_inches="tight"``, which would crop the page
and shift everything.

Cases are deterministic for a given ``seed`` and vary the chart kind, number of series, colours, marker
shapes (filled and open), linear/log axes (including log-log), negative ranges, several decades on log
axes, figure size (single or double column), tick-label formats, grid, legend and minor ticks. Every sixth
case is a deliberately hard one: overlapping series, ~200 points, or dense crossing curves.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

RASTER_DPI = 150        # the image-only PDF is rendered at this resolution
FORMAT = 1              # truth.json format version

LINEAR, LOG = "linear", "log"
SCALE_CYCLE = [(LINEAR, LINEAR), (LOG, LINEAR), (LINEAR, LOG), (LOG, LOG)]
KIND_CYCLE = ["scatter", "line", "line+markers"]
HARD_CYCLE = ["overlap", "many_points", "dense_lines"]

# Distinct, saturated colours (none close to white or to the light-grey grid) so a pixel check can find them.
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf",
          "#000000", "#bcbd22"]
# Marker shapes whose outline is symmetric about the data point (bounding-box centre = the point).
MARKERS = ["o", "s", "^", "D", "v", "x", "+", "<", ">", "h"]
UNFILLED = {"x", "+"}
LINESTYLES = ["-", "--", "-.", ":"]
NAMES = ["PES", "PVDF", "PAN", "PSf", "Control", "Gel A", "Gel B", "Gel C", "Run 1", "Run 2", "Neat", "5 wt%"]
AXIS_TITLES = [("Strain (%)", "Stress (MPa)"), ("Time (h)", "C/C0"), ("Pore diameter (um)", "Flow (L/min)"),
               ("Frequency (Hz)", "G' (Pa)"), ("Temperature (C)", "Heat flow (mW)"),
               ("Concentration (ng/L)", "Uptake (mg/g)")]
SIZES_IN = {"single": [(3.3, 2.6), (3.5, 2.8), (3.3, 3.0)], "double": [(6.5, 3.0), (6.5, 4.0), (5.0, 3.6)]}
# Fixed margins (inches) so the axes box never depends on text size or the output resolution.
MARGIN_IN = {"left": 0.85, "right": 0.18, "bottom": 0.55, "top": 0.3}


# ---------------------------------------------------------------------- case parameters
def _limits(rng: np.random.Generator, scale: str, force_negative: bool) -> tuple[float, float]:
    if scale == LOG:
        lo_exp = int(rng.integers(-3, 3))
        decades = int(rng.integers(2, 7))
        lo = 10.0 ** (lo_exp + float(rng.choice([0.0, 0.0, 0.0, 0.3])))
        hi = 10.0 ** (lo_exp + decades - float(rng.choice([0.0, 0.0, 0.0, 0.2])))
        return lo, hi
    mag = 10.0 ** int(rng.integers(-2, 4))
    span = mag * float(rng.choice([1, 2, 2.5, 4, 5, 8, 10]))
    frac = float(rng.choice([-0.5, -0.25, -1.0])) if force_negative else float(rng.choice([0, 0, 0.5, -0.2, 1]))
    lo = frac * span
    return lo, lo + span


def _to_data(u: np.ndarray, lim: tuple[float, float], scale: str) -> np.ndarray:
    """Normalized axis position (0 = lower limit, 1 = upper limit) -> data value."""
    lo, hi = lim
    if scale == LOG:
        return 10.0 ** (math.log10(lo) + u * (math.log10(hi) - math.log10(lo)))
    return lo + u * (hi - lo)


def _shape(rng: np.random.Generator, u: np.ndarray) -> np.ndarray:
    """A smooth curve on [0, 1] of the kind seen in materials papers."""
    kind = rng.integers(0, 5)
    if kind == 0:   # sigmoid (breakthrough curve, transition)
        return 1 / (1 + np.exp(-(u - rng.uniform(0.3, 0.7)) * rng.uniform(8, 18)))
    if kind == 1:   # exponential decay
        return np.exp(-u * rng.uniform(2, 5))
    if kind == 2:   # power-law rise
        return u ** rng.uniform(0.4, 2.5)
    if kind == 3:   # peak
        return np.exp(-((u - rng.uniform(0.3, 0.7)) / rng.uniform(0.1, 0.25)) ** 2)
    return u


def _case_spec(i: int, seed: int) -> dict:
    """All random choices for case `i` (pure function of seed and i)."""
    rng = np.random.default_rng([seed, i])
    x_scale, y_scale = SCALE_CYCLE[i % len(SCALE_CYCLE)]
    kind = KIND_CYCLE[(i // len(SCALE_CYCLE)) % len(KIND_CYCLE)]
    hard = HARD_CYCLE[(i // 6) % len(HARD_CYCLE)] if i % 6 == 5 else ""
    if hard == "dense_lines":
        kind = "line"
    n_series = int(rng.integers(1, 5))
    if hard in ("overlap", "dense_lines"):
        n_series = max(n_series, 2 if hard == "overlap" else 3)
    column = "double" if rng.random() < 0.4 else "single"
    sizes = SIZES_IN[column]
    size = sizes[int(rng.integers(0, len(sizes)))]
    spec = {
        "kind": kind, "hard": hard, "x_scale": x_scale, "y_scale": y_scale, "column": column, "size_in": size,
        "x_lim": _limits(rng, x_scale, force_negative=(i % 3 == 0)),
        "y_lim": _limits(rng, y_scale, force_negative=(i % 3 == 1)),
        "grid": bool(rng.random() < 0.4), "minor_ticks": bool(rng.random() < 0.4),
        "legend": bool(n_series > 1 and rng.random() < 0.8),
        "x_format": str(rng.choice(["plain", "plain", "fixed", "sci"])) if x_scale == LINEAR else str(rng.choice(["power", "plain"])),
        "y_format": str(rng.choice(["plain", "plain", "fixed", "sci"])) if y_scale == LINEAR else str(rng.choice(["power", "plain"])),
        "titles": AXIS_TITLES[int(rng.integers(0, len(AXIS_TITLES)))],
        "use_scatter_call": bool(rng.random() < 0.5),
    }
    colors = [COLORS[k] for k in rng.permutation(len(COLORS))[:n_series]]
    markers = [MARKERS[k] for k in rng.permutation(len(MARKERS))[:n_series]]
    names = [NAMES[k] for k in rng.permutation(len(NAMES))[:n_series]]

    if kind == "scatter":
        n_pts = int(rng.integers(8, 26))
    elif kind == "line":
        n_pts = int(rng.integers(15, 51))
    else:
        n_pts = int(rng.integers(6, 16))
    if hard in ("many_points", "dense_lines"):
        n_pts = 200

    series = []
    base_u = base_v = None
    for s in range(n_series):
        if kind == "scatter":
            u = np.sort(rng.uniform(0.05, 0.95, n_pts))
        else:
            u = np.linspace(rng.uniform(0.04, 0.12), rng.uniform(0.88, 0.96), n_pts)
        if hard == "dense_lines":
            cycles, phase = rng.uniform(4, 7), rng.uniform(0, 2 * math.pi)
            v = 0.5 + rng.uniform(0.25, 0.38) * np.sin(2 * math.pi * cycles * u + phase)
        elif hard == "overlap" and base_v is not None:
            # nearly coincident with the first series: a fraction of a percent apart
            u = np.clip(base_u + rng.normal(0, 0.004, base_u.size), 0.03, 0.97)
            v = base_v + rng.normal(0, 0.006, base_v.size) + 0.004 * s
        else:
            v = 0.12 + 0.72 * _shape(rng, u) + 0.12 * s / max(n_series, 1)
            if kind == "scatter":
                v = v + rng.normal(0, 0.03, u.size)
        v = np.clip(v, 0.04, 0.96)
        if base_u is None:
            base_u, base_v = u, v
        marker = "none" if kind == "line" else markers[s]
        filled = marker not in UNFILLED and marker != "none" and bool(rng.random() < 0.7)
        series.append({
            "name": names[s], "color": colors[s], "marker": marker,
            "marker_size": float(rng.choice([3.0, 4.0, 5.0, 6.0])) if hard != "many_points" else 3.0,
            "marker_filled": filled,
            "linestyle": "none" if kind == "scatter" else (LINESTYLES[s % len(LINESTYLES)] if kind == "line" else "-"),
            "linewidth": float(rng.choice([1.0, 1.5, 2.0])) if kind != "scatter" else 0.0,
            "x": _to_data(u, spec["x_lim"], x_scale), "y": _to_data(v, spec["y_lim"], y_scale),
        })
    spec["series"] = series
    return spec


# ---------------------------------------------------------------------- drawing
def _formatter(fmt: str, lim: tuple[float, float]):
    from matplotlib import ticker

    if fmt == "fixed":  # always one more decimal than the tick spacing needs, e.g. 0.50, 1.00, 1.50
        decimals = max(1, 1 - math.floor(math.log10(abs(lim[1] - lim[0]) / 5)))
        return ticker.FormatStrFormatter(f"%.{decimals}f")
    if fmt == "sci":
        f = ticker.ScalarFormatter(useMathText=True)
        f.set_powerlimits((0, 0))
        return f
    if fmt == "plain":  # on a log axis: 0.01, 0.1, 1, 10 instead of 10^n
        return ticker.FuncFormatter(lambda v, _pos: f"{v:g}")
    return None  # matplotlib default


def _draw(spec: dict, plot_series=None):
    """Build the matplotlib Figure for a case (Agg canvas, 72 dpi so display units are points).

    `plot_series(ax, series)` draws one series in place of the built-in scatter/line drawing (used by
    the error-bar cases in ``bench/errorbars.py``)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    w_in, h_in = spec["size_in"]
    fig = Figure(figsize=(w_in, h_in), dpi=72)
    FigureCanvasAgg(fig)
    m = MARGIN_IN
    ax = fig.add_axes((m["left"] / w_in, m["bottom"] / h_in,
                       1 - (m["left"] + m["right"]) / w_in, 1 - (m["bottom"] + m["top"]) / h_in))
    for s in spec["series"]:
        if plot_series is not None:
            plot_series(ax, s)
            continue
        filled = s["marker_filled"] or s["marker"] in UNFILLED
        if spec["kind"] == "scatter" and spec["use_scatter_call"]:
            colors = ({"c": s["color"]} if s["marker"] in UNFILLED else
                      {"facecolors": s["color"] if filled else "none", "edgecolors": s["color"]})
            ax.scatter(s["x"], s["y"], s=s["marker_size"] ** 2, marker=s["marker"], label=s["name"],
                       linewidths=1.0, **colors)
        else:
            ax.plot(s["x"], s["y"], label=s["name"], color=s["color"],
                    linestyle="none" if s["linestyle"] == "none" else s["linestyle"],
                    linewidth=s["linewidth"] or 1.0,
                    marker=None if s["marker"] == "none" else s["marker"], markersize=s["marker_size"],
                    markerfacecolor=s["color"] if filled else "none", markeredgecolor=s["color"])
    ax.set_xscale(spec["x_scale"])
    ax.set_yscale(spec["y_scale"])
    ax.set_xlim(*spec["x_lim"])
    ax.set_ylim(*spec["y_lim"])
    for axis, fmt, lim in ((ax.xaxis, spec["x_format"], spec["x_lim"]), (ax.yaxis, spec["y_format"], spec["y_lim"])):
        f = _formatter(fmt, lim)
        if f is not None:
            axis.set_major_formatter(f)
    if spec["minor_ticks"]:
        ax.minorticks_on()
    if spec["grid"]:
        ax.grid(True, which="major", color="0.85", linewidth=0.6)
        ax.set_axisbelow(True)
    if spec["legend"]:
        ax.legend(loc="best", fontsize=7, frameon=True)
    ax.set_xlabel(spec["titles"][0], fontsize=9)
    ax.set_ylabel(spec["titles"][1], fontsize=9)
    ax.tick_params(labelsize=8)
    fig.canvas.draw()
    return fig, ax


def plain_label(text: str) -> str:
    """Matplotlib mathtext tick label -> plain text: ``$\\mathdefault{10^{-3}}$`` -> ``10^-3``."""
    s = text.replace("$", "").replace("\\mathdefault", "").replace("\\times", "\N{MULTIPLICATION SIGN}")
    s = re.sub(r"\^\{([^{}]*)\}", r"^\1", s)
    return s.replace("{", "").replace("}", "").strip()


def _ticks(ax, axis: str, page_h: float) -> list[dict]:
    """Major ticks inside the view, with their label text and page position on the axis line."""
    ax_obj = ax.xaxis if axis == "x" else ax.yaxis
    lo, hi = sorted(ax_obj.get_view_interval())
    labels = {float(t.get_position()[0 if axis == "x" else 1]): plain_label(t.get_text())
              for t in (ax.get_xticklabels() if axis == "x" else ax.get_yticklabels())}
    scale = ax_obj.get_scale()
    out = []
    for v in ax_obj.get_majorticklocs():
        v = float(v)
        if scale == LOG:
            if v <= 0 or not (math.log10(lo) - 1e-9 <= math.log10(v) <= math.log10(hi) + 1e-9):
                continue
        elif not (lo - 1e-9 * (hi - lo) <= v <= hi + 1e-9 * (hi - lo)):
            continue
        if axis == "x":
            dx, dy = ax.get_xaxis_transform().transform((v, 0.0))
        else:
            dx, dy = ax.get_yaxis_transform().transform((0.0, v))
        out.append({"value": v, "label": labels.get(v, ""), "page_x": float(dx), "page_y": float(page_h - dy)})
    return out


def _truth(case_id: str, seed: int, spec: dict, fig, ax) -> dict:
    page_w, page_h = float(fig.bbox.width), float(fig.bbox.height)
    bb = ax.bbox
    series = []
    for s in spec["series"]:
        disp = ax.transData.transform(np.column_stack([s["x"], s["y"]]))
        pts = [{"x": float(x), "y": float(y), "page_x": float(dx), "page_y": float(page_h - dy)}
               for x, y, (dx, dy) in zip(s["x"], s["y"], disp)]
        series.append({k: s[k] for k in ("name", "color", "marker", "marker_size", "marker_filled",
                                          "linestyle", "linewidth")} | {"points": pts})
    return {
        "format": FORMAT,
        "case_id": case_id,
        "seed": seed,
        "kind": spec["kind"],
        "hard": spec["hard"],
        "x_scale": spec["x_scale"],
        "y_scale": spec["y_scale"],
        "axis_limits": {"x": list(map(float, spec["x_lim"])), "y": list(map(float, spec["y_lim"]))},
        "axis_titles": {"x": spec["titles"][0], "y": spec["titles"][1]},
        "page_size": [page_w, page_h],
        "figure_size_in": list(spec["size_in"]),
        "column": spec["column"],
        "axes_box": [float(bb.x0), float(page_h - bb.y1), float(bb.x1), float(page_h - bb.y0)],
        "raster_dpi": RASTER_DPI,
        "grid": spec["grid"],
        "minor_ticks": spec["minor_ticks"],
        "legend": spec["legend"],
        "tick_format": {"x": spec["x_format"], "y": spec["y_format"]},
        "offset_text": {"x": plain_label(ax.xaxis.get_offset_text().get_text()),
                        "y": plain_label(ax.yaxis.get_offset_text().get_text())},
        "ticks": {"x": _ticks(ax, "x", page_h), "y": _ticks(ax, "y", page_h)},
        "series": series,
    }


def _image_pdf(png: Path, out: Path, page_w: float, page_h: float) -> None:
    import pymupdf

    doc = pymupdf.open()
    try:
        page = doc.new_page(width=page_w, height=page_h)
        page.insert_image(page.rect, filename=str(png))
        doc.save(str(out), garbage=3, deflate=True)
    finally:
        doc.close()


# ---------------------------------------------------------------------- public
def generate_case(out_dir: str | Path, i: int, seed: int = 0) -> Path:
    """Write case number `i` into ``out_dir/case_XXX`` and return that folder."""
    import matplotlib as mpl

    case_id = f"case_{i:03d}"
    case_dir = Path(out_dir) / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    spec = _case_spec(i, seed)
    # TrueType text (what journals ask for) so tick labels are extractable; no path simplification so
    # every true vertex is drawn exactly where truth.json says.
    with mpl.rc_context({"pdf.fonttype": 42, "path.simplify": False, "axes.unicode_minus": True, "legend.numpoints": 1}):
        fig, ax = _draw(spec)
        truth = _truth(case_id, seed, spec, fig, ax)
        fig.savefig(case_dir / "figure.pdf", format="pdf",
                    metadata={"Creator": "FigLift bench", "Producer": None, "CreationDate": None})
        fig.savefig(case_dir / "figure.png", format="png", dpi=RASTER_DPI, metadata={"Software": None})
    _image_pdf(case_dir / "figure.png", case_dir / "figure_image.pdf", *truth["page_size"])
    (case_dir / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    return case_dir


def generate(out_dir: str | Path, n: int = 24, seed: int = 0) -> list[Path]:
    """Generate `n` benchmark cases in `out_dir` (deterministic for a given `seed`).

    Returns the case folders in order. Re-running overwrites the files of existing cases.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return [generate_case(out, i, seed) for i in range(n)]


def load_truth(case_dir: str | Path) -> dict:
    """Read a case's ``truth.json``."""
    return json.loads((Path(case_dir) / "truth.json").read_text(encoding="utf-8"))


def case_dirs(out_dir: str | Path) -> list[Path]:
    """The case folders in a benchmark folder, in order."""
    return sorted(p for p in Path(out_dir).glob("case_*") if (p / "truth.json").is_file())
