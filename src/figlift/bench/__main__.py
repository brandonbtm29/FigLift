"""Command line for the Phase 0 benchmark.

    python -m figlift.bench generate OUT [-n 24] [--seed 0]
    python -m figlift.bench score OUT [--noise 0.1]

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
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "generate":
        from .synth import generate

        dirs = generate(args.out, n=args.n, seed=args.seed)
        print(f"Wrote {len(dirs)} cases to {args.out}")
        return 0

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
