"""Command line: ``report``, ``verify`` and ``demo --replay``. Reads the recorded tables; writes only to the terminal."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
import sys

from . import __version__
from .data import SCHEMAS, DataError, check_dataset, load
from .demo import run_demo
from .report import SECTIONS, render

EXIT_OK = 0
EXIT_FINDINGS = 1
EXIT_ERROR = 2


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", metavar="DIR", help="directory with MANIFEST.json and the CSV tables (default: the checkout's data/)")
    p = argparse.ArgumentParser(
        prog="local-model-eval-history",
        description="Tables over recorded evaluations of local open-weight models. Reads files; calls no model.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("report", parents=[common], help="print the result tables")
    r.add_argument("--section", choices=(*SECTIONS, "all"), default="all", help="one section (default: all)")
    sub.add_parser("verify", parents=[common], help="check the tables against their hashes and against each other")
    d = sub.add_parser("demo", parents=[common], help="a short, deterministic walk through the results")
    d.add_argument("--replay", action="store_true", help="required: read the recorded tables (nothing live exists)")
    d.add_argument("--pace", type=float, default=0.0, metavar="SECONDS", help="pause between scenes (for a screen recording)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "demo" and not args.replay:
            print("local-model-eval-history: demo needs --replay; this repository replays recorded results and starts no model", file=sys.stderr)
            return EXIT_ERROR
        if args.command == "demo" and not 0 <= args.pace <= 60:
            print("local-model-eval-history: --pace must be between 0 and 60 seconds", file=sys.stderr)
            return EXIT_ERROR
        ds = load(args.data)
        if args.command != "verify":
            problems = check_dataset(ds)
            if problems:
                raise DataError(f"{len(problems)} cross-table problem(s), first: {problems[0]}; run `verify` for the list")
        if args.command == "report":
            print(render(ds, args.section))
            return EXIT_OK
        if args.command == "verify":
            problems = check_dataset(ds)
            for p in problems:
                print(p)
            files = len(SCHEMAS)  # the tables that were read and hashed, not the entries the manifest happens to list
            print(f"{files} files match their recorded hashes; {len(problems)} cross-table problem(s)", file=sys.stderr)
            return EXIT_FINDINGS if problems else EXIT_OK
        run_demo(ds, pace=args.pace)
        return EXIT_OK
    except (DataError, ValueError) as e:  # ValueError: the tables are consistent but too thin for an estimate
        print(f"local-model-eval-history: {e}", file=sys.stderr)
        return EXIT_ERROR
    except BrokenPipeError:
        # The reader went away (for example `report | head -1`). Point standard output at the null device so the
        # interpreter's own flush at exit stays quiet, and end without a message.
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except (OSError, ValueError):
            pass
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
