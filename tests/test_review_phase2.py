"""Regression tests for bugs found in the Phase 2 review (automatic extraction, before v0.2.0)."""

from __future__ import annotations

import time
import tracemalloc

import numpy as np

from figlift.extract import crossings as cx
from figlift.extract import raster


# ---------------------------------------------------------------------- crossings: no dangling bridges
def _ring(h, w, centre, a, b, t, hidden):
    """An ellipse outline `t` px thick; the box `hidden` (x0, x1, y0, y1) is covered by another colour."""
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx - centre[0]) / a, (yy - centre[1]) / b)
    m = np.abs(r - 1) * min(a, b) <= t / 2
    ink = np.zeros_like(m)
    x0, x1, y0, y1 = hidden
    ink[y0:y1, x0:x1] = True
    m &= ~ink
    return m, ink


def test_loop_back_to_visited_run_is_not_bridged():
    """A closed curve with a hidden stretch: the walk comes back to where it started. It used to bridge
    into the already-visited run and stop, leaving filled points dangling at the end of the trace (no
    clean point beyond them, drawn as a line to nowhere)."""
    m, ink = _ring(120, 200, (95.4, 55.2), 68.2, 24.4, 4.44, (166, 181, 70, 88))
    runs = cx.column_runs(m, m.astype(np.float32), m | ink, ink)
    rows = cx.column_runs(m.T, m.T.astype(np.float32), (m | ink).T, ink.T)
    tr = cx.CurveTracer(runs, rows=rows)
    i0 = tr.start_near(95.4, 55.2 - 24.4, 6)
    assert i0 is not None
    res = tr.trace(i0)
    assert len(res.xs) > 20
    assert not res.filled[0] and not res.filled[-1]


def test_filled_stretches_are_always_closed_on_random_loops():
    rng = np.random.default_rng(1)
    for _ in range(40):
        a, b = rng.uniform(30, 90), rng.uniform(15, 50)
        c = (100 + rng.uniform(-5, 5), 60 + rng.uniform(-5, 5))
        gx, gy = int(rng.uniform(20, 180)), int(rng.uniform(10, 110))
        hidden = (gx, gx + int(rng.uniform(4, 20)), gy, gy + int(rng.uniform(4, 30)))
        m, ink = _ring(120, 200, c, a, b, rng.uniform(2, 5), hidden)
        runs = cx.column_runs(m, m.astype(np.float32), m | ink, ink)
        rows = cx.column_runs(m.T, m.T.astype(np.float32), (m | ink).T, ink.T)
        tr = cx.CurveTracer(runs, rows=rows)
        i0 = tr.start_near(c[0], c[1] - b, 6)
        if i0 is None:
            continue
        res = tr.trace(i0)
        assert not res.filled[0] and not res.filled[-1]


# ---------------------------------------------------------------------- markers: bounded memory
def test_dist_to_boundary_blocks_match_exact_and_refuse_huge():
    sq = np.ones((100, 100), bool)                # 10 000 pixels: more than one block of 4096
    d = raster._dist_to_boundary(sq)
    yy, xx = np.mgrid[0:100, 0:100]
    expect = np.minimum(np.minimum(yy, xx), np.minimum(99 - yy, 99 - xx)) + 0.5
    assert np.allclose(d, expect)
    assert raster._dist_to_boundary(sq, max_work=1e5) is None
    assert raster._inscribed_radius(sq) == expect.max()


def test_inscribed_radius_of_a_huge_blob_is_estimated():
    big = np.ones((600, 600), bool)
    t0 = time.perf_counter()
    r = raster._inscribed_radius(big)
    assert time.perf_counter() - t0 < 5
    assert 295 <= r <= 300.5


def test_huge_merged_blob_does_not_blow_up_memory():
    """Forcing "markers" on big solid shapes (black text, a filled band) once allocated a
    pixels x 512 distance matrix per block: 5 GB on a real paper, killed by the OS."""
    m = np.zeros((900, 900), bool)
    for y0 in (20, 90, 560, 640):                 # 40 single 40 x 40 "markers"
        for k in range(10):
            m[y0:y0 + 40, 20 + 85 * k:60 + 85 * k] = True
    m[200:500, 200:500] = True                    # one 300 x 300 blob = 56 markers' worth
    tracemalloc.start()
    try:
        t0 = time.perf_counter()
        res = raster._extract_markers(m, np.zeros_like(m), fill_holes=False, min_area=4)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert res is not None and len(res.xs) >= 40 + 50
    assert peak < 200e6
    assert time.perf_counter() - t0 < 20
