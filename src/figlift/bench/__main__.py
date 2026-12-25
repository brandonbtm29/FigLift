"""Command line for the Phase 0 benchmark.

    python -m figlift.bench generate OUT [-n 24] [--seed 0]
    python -m figlift.bench score OUT [--noise 0.1]
    python -m figlift.bench score-auto OUT [--method vector|raster] [--calibration true|auto]
    python -m figlift.bench crossings generate|report OUT    (crossing-line cases, Phase 2)
    python -m figlift.bench errorbars generate|score OUT     (error-bar cases and their error values)

``generate`` writes the synthetic cases; ``score`` runs the simulated manual (Phase 1) user over them and
writes ``report.md`` and ``report.csv`` into OUT. A top-level CLI can delegate here with ``main(argv)``.
"""

from __future__ import annotations

import argparse
import sys


def build_parser(prog: str = "python -m figlift.bench") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description="FigLift Phase 0 benchmark: synthetic figures with known values.")
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate", help="write synthetic benchmark cases")
    g.add_argument("out", help="output folder (one case_XXX folder per figure)")
    g.add_argument("-n", type=int, default=24, help="number of cases (default 24)")
    g.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    s = sub.add_parser("score", help="score the simulated manual user (Phase 1) on generated cases")
    s.add_argument("out", help="folder written by 'generate'")
    s.add_argument("--noise", type=float, default=0.1, help="click noise, points (default 0.1)")
    s.add_argument("--seed", type=int, default=0, help="random seed for the click noise (default 0)")
    a = sub.add_parser("score-auto", help="score Phase 2 automatic extraction (vector or raster) on generated cases")
    a.add_argument("out", help="folder written by 'generate'")
    a.add_argument("--method", choices=["vector", "raster"], default="vector")
    a.add_argument("--calibration", choices=["true", "auto"], default="true",
                   help="'true' = exact ticks (measures extraction only); 'auto' = read from the figure")
    return p


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["crossings"]:  # crossing-line cases for image tracing (Phase 2)
        from .crossings import main as crossings_main

        return crossings_main(argv[1:])
    if argv[:1] == ["errorbars"]:  # error-bar cases and the scoring of error values
        from .errorbars import main as errorbars_main

        return errorbars_main(argv[1:])
    args = build_parser().parse_args(argv)
    if args.command == "generate":
        from .synth import generate

        dirs = generate(args.out, n=args.n, seed=args.seed)
        print(f"Wrote {len(dirs)} cases to {args.out}")
        return 0

    if args.command == "score-auto":
        from .auto import run_auto

        try:
            rep = run_auto(args.out, args.method, args.calibration)
        except FileNotFoundError as exc:
            print(exc, file=sys.stderr)
            return 2
        print(rep.summary())
        print(f"Report: {rep.md_path}")
        return 0 if rep.passed else 1

    from .score import run

    try:
        rep = run(args.out, click_noise_pt=args.noise, seed=args.seed)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 2
    for noise in sorted(rep.scores):
        print(rep.summary(noise).replace("**", ""))
    print(f"Report: {rep.md_path}")
    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
