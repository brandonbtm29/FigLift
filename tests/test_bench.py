"""Phase 0 benchmark: the synthetic figures' answer keys are right, and the scorer measures what it says."""

from __future__ import annotations

import json
import math

import numpy as np
import pymupdf
import pytest

from figlift.bench.__main__ import main as bench_main
from figlift.bench.score import manual_calibration, run, score_manual, score_series
from figlift.bench.synth import generate, load_truth

N_CASES = 6
TOL_PT = 0.5


@pytest.fixture(scope="module")
def bench_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench")
    generate(out, n=N_CASES, seed=0)
    return out


@pytest.fixture(scope="module")
def cases(bench_dir):
    return sorted(p for p in bench_dir.glob("case_*"))


def _rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _same_color(a, b, tol=0.02) -> bool:
    return a is not None and b is not None and all(abs(x - y) <= tol for x, y in zip(a, b))


def _item_points(d: dict) -> list[tuple[float, float]]:
    """All points of a drawing's path items (PyMuPDF's own `rect` is wrong for some open paths)."""
    pts = []
    for it in d["items"]:
        if it[0] == "re":
            r = it[1]
            pts += [(r.x0, r.y0), (r.x1, r.y1)]
        elif it[0] == "qu":
            pts += [(p.x, p.y) for p in (it[1].ul, it[1].ur, it[1].ll, it[1].lr)]
        else:
            pts += [(p.x, p.y) for p in it[1:]]
    return pts


def _bbox_center(d: dict) -> tuple[float, float, float, float]:
    a = np.array(_item_points(d))
    lo, hi = a.min(axis=0), a.max(axis=0)
    return ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[0] - lo[0], hi[1] - lo[1])


def _nearest(points: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Distance from each target to the nearest of `points`."""
    d = points[None, :, :] - targets[:, None, :]
    return np.sqrt(np.min(np.einsum("ijk,ijk->ij", d, d), axis=1))


# ---------------------------------------------------------------------- generation
def test_files_and_truth_structure(cases):
    assert len(cases) == N_CASES
    for c in cases:
        for name in ("figure.pdf", "figure_image.pdf", "figure.png", "truth.json"):
            assert (c / name).is_file(), f"{c.name}/{name} missing"
        t = load_truth(c)
        assert t["case_id"] == c.name
        assert t["x_scale"] in ("linear", "log") and t["y_scale"] in ("linear", "log")
        assert len(t["ticks"]["x"]) >= 2 and len(t["ticks"]["y"]) >= 2
        assert 1 <= len(t["series"]) <= 4
        x0, y0, x1, y1 = t["axes_box"]
        for s in t["series"]:
            for p in s["points"]:  # every point is inside the plotting area (nothing clipped)
                assert x0 < p["page_x"] < x1 and y0 < p["page_y"] < y1
        with pymupdf.open(c / "figure.pdf") as doc, pymupdf.open(c / "figure_image.pdf") as img:
            assert doc.page_count == img.page_count == 1
            for d in (doc, img):
                assert d[0].rect.width == pytest.approx(t["page_size"][0], abs=0.01)
                assert d[0].rect.height == pytest.approx(t["page_size"][1], abs=0.01)
            assert not img[0].get_text("words")  # image-only, like a scanned/embedded figure


def test_generation_is_deterministic(tmp_path, cases):
    again = generate(tmp_path, n=2, seed=0)
    for c in again:
        assert json.loads((c / "truth.json").read_text()) == load_truth(cases[int(c.name[-3:])])


def test_cases_cover_scales_and_kinds(cases):
    truths = [load_truth(c) for c in cases]
    assert {(t["x_scale"], t["y_scale"]) for t in truths} == {("linear", "linear"), ("log", "linear"),
                                                             ("linear", "log"), ("log", "log")}
    assert {t["kind"] for t in truths} >= {"scatter", "line"}
    assert any(t["hard"] for t in truths)
    lin_lo = [t["axis_limits"][a][0] for t in truths for a in "xy" if t[f"{a}_scale"] == "linear"]
    assert min(lin_lo) < 0  # negative values on a linear axis


# ---------------------------------------------------------------------- truth vs the vector PDF
def test_ticks_match_vector_pdf(cases):
    for c in cases:
        t = load_truth(c)
        with pymupdf.open(c / "figure.pdf") as doc:
            page = doc[0]
            segs = [it for d in page.get_drawings() for it in d["items"] if it[0] == "l"]
            words = page.get_text("words")
        ends = np.array([(p.x, p.y) for it in segs for p in it[1:]])
        for axis in "xy":
            for tk in t["ticks"][axis]:
                # a short tick mark has an endpoint exactly on the axis line at the tick position
                assert _nearest(ends, np.array([[tk["page_x"], tk["page_y"]]]))[0] < TOL_PT, (c.name, axis, tk)
                label = tk["label"]
                if "^" in label or t[f"{axis}_scale"] == "log":
                    continue  # mathtext powers are split into several words
                cands = [w for w in words if w[4] == label]
                assert cands, (c.name, axis, label)
                if axis == "x":  # centred under the tick
                    w = min(cands, key=lambda w: abs((w[0] + w[2]) / 2 - tk["page_x"]))
                    assert abs((w[0] + w[2]) / 2 - tk["page_x"]) < TOL_PT
                    assert w[1] > tk["page_y"]
                else:            # right-aligned left of the axis, centred on the tick
                    w = min(cands, key=lambda w: abs((w[1] + w[3]) / 2 - tk["page_y"]))
                    assert abs((w[1] + w[3]) / 2 - tk["page_y"]) < TOL_PT
                    assert w[2] < tk["page_x"]


def test_series_match_vector_pdf(cases):
    for c in cases:
        t = load_truth(c)
        with pymupdf.open(c / "figure.pdf") as doc:
            drawings = doc[0].get_drawings()
        for s in t["series"]:
            rgb = _rgb(s["color"])
            mine = [d for d in drawings if _same_color(d.get("color"), rgb) or _same_color(d.get("fill"), rgb)]
            truth_pts = np.array([[p["page_x"], p["page_y"]] for p in s["points"]])
            if s["marker"] == "none":   # line: its vertices are the true points
                verts = np.array([pt for d in mine for pt in _item_points(d)])
            else:                       # markers: each marker path is centred on its point
                verts = np.array([_bbox_center(d)[:2] for d in mine if max(_bbox_center(d)[2:]) < 15])
            assert verts.size, (c.name, s["name"])
            dist = _nearest(verts, truth_pts)
            assert dist.max() < TOL_PT, (c.name, s["name"], float(dist.max()))


# ---------------------------------------------------------------------- truth vs the image PDF
def test_image_pdf_lines_up_with_vector_pdf(cases):
    scale = 150 / 72
    for c in cases:
        with pymupdf.open(c / "figure.pdf") as vec, pymupdf.open(c / "figure_image.pdf") as img:
            a = vec[0].get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            b = img[0].get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        assert (a.width, a.height) == (b.width, b.height)
        pa = np.frombuffer(a.samples, np.uint8).reshape(a.height, a.width, 3).astype(int)
        pb = np.frombuffer(b.samples, np.uint8).reshape(b.height, b.width, 3).astype(int)
        # same picture, different rasterizers: small anti-aliasing differences only
        assert np.mean(np.abs(pa - pb)) < 6, c.name


def test_image_pdf_pixels_have_series_color(cases):
    scale = 150 / 72
    for c in cases:
        t = load_truth(c)
        with pymupdf.open(c / "figure_image.pdf") as img:
            pix = img[0].get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        px = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).astype(float)
        hits = total = 0
        for s in t["series"]:
            rgb = np.array(_rgb(s["color"])) * 255
            r_pt = max(1.5, s["marker_size"] / 2 + 0.5) if s["marker"] != "none" else 1.0
            r = math.ceil(r_pt * scale)
            for p in s["points"]:
                i, j = int(p["page_y"] * scale), int(p["page_x"] * scale)
                patch = px[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1]
                hits += np.min(np.linalg.norm(patch - rgb, axis=2)) < 60
                total += 1
        # a few points hide under a later-drawn series or in the gap of a dotted line
        assert hits / total > 0.9, (c.name, hits, total)


# ---------------------------------------------------------------------- scoring
def test_manual_without_noise_is_exact(cases):
    for c in cases:
        s = score_manual(c, click_noise_pt=0.0)
        assert s.max_x_err_pct < 0.01 and s.max_y_err_pct < 0.01, (c.name, s.max_x_err_pct, s.max_y_err_pct)
        assert s.recall == 1.0 and s.precision == 1.0


def test_manual_calibration_round_trips_ticks(cases):
    for c in cases:
        t = load_truth(c)
        cal = manual_calibration(t)
        for axis in "xy":
            for tk in t["ticks"][axis]:
                v = cal.to_data(tk["page_x"], tk["page_y"])[0 if axis == "x" else 1]
                assert v == pytest.approx(tk["value"], rel=1e-9, abs=1e-12 * max(1.0, abs(tk["value"])))


def test_manual_with_realistic_noise_passes_gate(cases):
    for c in cases:
        s = score_manual(c, click_noise_pt=0.1)
        assert s.passes(), (c.name, s.max_x_err_pct, s.max_y_err_pct, s.recall)
        assert 0 < s.max_err_pct < 0.5


def _perfect(t: dict) -> dict[str, list[tuple[float, float]]]:
    return {s["name"]: [(p["x"], p["y"]) for p in s["points"]] for s in t["series"]}


def _multi_series_truth(cases) -> dict:
    return next(t for t in map(load_truth, cases) if len(t["series"]) >= 2)


def test_score_series_missing_series(cases):
    t = _multi_series_truth(cases)
    ext = _perfect(t)
    gone = t["series"][0]["name"]
    del ext[gone]
    s = score_series(t, ext)
    missing = next(ss for ss in s.series if ss.truth_name == gone)
    assert missing.extracted_name is None and missing.recall == 0.0 and math.isnan(missing.max_x_err_pct)
    others = [ss for ss in s.series if ss.truth_name != gone]
    assert all(ss.recall == 1.0 and ss.max_y_err_pct < 1e-9 for ss in others)
    n_missing = len(t["series"][0]["points"])
    assert s.recall == pytest.approx(1 - n_missing / s.n_true)
    assert s.precision == 1.0
    assert not s.passes()


def test_score_series_spurious_series(cases):
    t = _multi_series_truth(cases)
    ext = _perfect(t)
    (xlo, xhi), (ylo, yhi) = t["axis_limits"]["x"], t["axis_limits"]["y"]
    ext["legend box"] = [(xlo, ylo), (xhi, yhi), (xlo, yhi)]  # corners: far from every true point
    s = score_series(t, ext)
    assert s.unmatched_extracted == ["legend box"]
    assert s.recall == 1.0 and s.max_err_pct < 1e-9
    assert s.precision == pytest.approx((s.n_extracted - 3) / s.n_extracted)
    assert s.passes()


def test_score_series_matches_unnamed_series_by_geometry(cases):
    t = _multi_series_truth(cases)
    perfect = _perfect(t)
    renamed = {f"trace {k}": pts for k, pts in enumerate(reversed(list(perfect.values())))}
    s = score_series(t, renamed)
    assert all(ss.matched_by == "best" for ss in s.series)
    assert s.recall == 1.0 and s.max_err_pct < 1e-9


def test_score_series_offset_in_percent_and_decades():
    truth = {"case_id": "t", "kind": "scatter", "x_scale": "log", "y_scale": "linear",
             "axis_limits": {"x": [1.0, 1e4], "y": [-10.0, 10.0]},
             "series": [{"name": "a", "marker": "o", "points": [{"x": 10.0, "y": 0.0}, {"x": 100.0, "y": 5.0}]}]}
    # x off by 0.03 decades (0.75 % of a 4-decade axis), y off by 0.1 (0.5 % of a 20-unit axis)
    k = 10 ** 0.03
    s = score_series(truth, {"a": [(10.0 * k, 0.1), (100.0 * k, 5.1)]})
    assert s.max_x_err_pct == pytest.approx(0.75) and s.max_y_err_pct == pytest.approx(0.5)
    assert s.recall == 1.0
    s = score_series(truth, {"a": [(10.0 * k * k, 0.0), (100.0, 5.0)]})  # 1.5 % off: not found
    assert s.recall == 0.5


def test_score_series_curve_mode_ignores_sampling():
    u = np.linspace(0, 1, 11)
    truth = {"case_id": "t", "kind": "line", "x_scale": "linear", "y_scale": "linear",
             "axis_limits": {"x": [0.0, 1.0], "y": [0.0, 1.0]},
             "series": [{"name": "a", "marker": "none", "points": [{"x": x, "y": x} for x in u]}]}
    dense = [(x, x) for x in np.linspace(0, 1, 97)]  # same straight line, sampled differently
    for metric in ("curve", "vertical"):
        s = score_series(truth, {"a": dense}, line_metric=metric)
        assert s.max_err_pct < 1e-9 and s.recall == 1.0 and s.precision == 1.0


def test_run_writes_reports_and_cli(bench_dir, capsys):
    rep = run(bench_dir, click_noise_pt=0.1)
    assert rep.passed
    md = rep.md_path.read_text()
    assert "Phase 1 gate" in md and "PASS" in md and "case_000" in md
    lines = rep.csv_path.read_text().splitlines()
    assert len(lines) == 1 + N_CASES * len(rep.scores)
    assert bench_main(["score", str(bench_dir)]) == 0
    assert "Phase 1 gate" in capsys.readouterr().out
