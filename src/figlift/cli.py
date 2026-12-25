"""Command line: ``figlift-cli``.

    figlift-cli export PROJECT.figlift OUT.xlsx     export every calibrated figure to Excel
    figlift-cli bench generate OUT [-n 24]          write the synthetic benchmark figures
    figlift-cli bench score OUT [--noise 0.1]       score the simulated manual user (Phase 1 gate)
    figlift-cli bench errorbars generate|score OUT  synthetic figures with error bars, and their scoring
    figlift-cli worker [--bind tailscale]           label figures for FigLift on your other computers
    figlift-cli ai status                           which computers can do AI labels now
    figlift-cli ai label PROJECT.figlift [-f N]     ask a model to name figure N's axes, units and legend
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["bench"]:
        from .bench.__main__ import main as bench_main

        return bench_main(argv[1:])
    if argv[:1] == ["worker"]:
        from .ai.worker import main as worker_main

        return worker_main(argv[1:])
    if argv[:1] == ["ai"]:
        from .ai.cli import main as ai_main

        return ai_main(argv[1:])

    from . import __version__

    p = argparse.ArgumentParser(prog="figlift-cli", description="FigLift command line (the app itself is 'figlift').")
    p.add_argument("--version", action="version", version=f"FigLift {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export", help="export a .figlift project to an Excel workbook")
    e.add_argument("project", help="the .figlift project file")
    e.add_argument("out", help="the .xlsx file to write")
    sub.add_parser("bench", help="synthetic benchmark: 'figlift-cli bench generate|score ...'")
    sub.add_parser("worker", help="label figures for FigLift on your other computers (docs/WORKER.md)")
    sub.add_parser("ai", help="AI labels: 'figlift-cli ai status|label ...'")
    args = p.parse_args(argv)

    if args.command == "export":
        from .core import export_xlsx, project_io

        project = project_io.load(args.project)
        out = export_xlsx.export_xlsx(project, args.out)
        print(f"Wrote {out}")
        return 0
    p.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
