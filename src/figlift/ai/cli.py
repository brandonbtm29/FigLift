"""``figlift-cli ai ...``: check the computers and label a figure from the command line.

    figlift-cli ai status                          which computers can label now, and why the others can't
    figlift-cli ai label PROJECT.figlift [-f N]    label figure N (1-based) of a project; prints the proposal
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys

from .. import settings as settings_mod
from .labels import AIError
from .router import Router


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="figlift-cli ai", description="AI labels: check the computers, label a figure.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="which computers can label now")
    lab = sub.add_parser("label", help="label one figure of a project")
    lab.add_argument("project", help="the .figlift project file")
    lab.add_argument("-f", "--figure", type=int, default=1, help="figure number, 1-based (default 1)")
    lab.add_argument("--model", default="", help="model to ask (default: settings, else the best available)")
    args = p.parse_args(argv)
    with contextlib.suppress(AttributeError, ValueError):  # a Windows console can't show e.g. "g⁻¹": don't crash on it
        sys.stdout.reconfigure(errors="replace")

    s = settings_mod.load()
    router = Router(s.ai)
    if args.cmd == "status":
        if not s.ai.enabled:
            print("AI labels are off in Settings (FigLift still works; names and units are typed by hand).")
        checks = router.check_all()
        for c in checks:
            print(("FREE  " if c.free else "SKIP  ") + c.summary())
        if not checks:
            print("No computers set up: add them in Settings > AI labels.")
        return 0 if any(c.free for c in checks) else 1

    from ..core import project_io
    from ..pdf.document import PdfDocument
    from .labels import figure_request

    project = project_io.load(args.project)
    if not 1 <= args.figure <= len(project.figures):
        print(f"The project has {len(project.figures)} figures; pick one with -f 1..{len(project.figures)}.")
        return 2
    fig = project.figures[args.figure - 1]
    with PdfDocument(project.pdf_path) as doc:
        req = figure_request(doc, fig, args.model)
    try:
        proposal, skipped = router.label(req)
    except AIError as exc:
        print(exc)
        return 1
    for c in skipped:
        print("skipped " + c.summary())
    print(json.dumps(proposal.to_dict(), ensure_ascii=False, indent=2))
    return 0
