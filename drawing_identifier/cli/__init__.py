"""Command line interface: ``drawid <command> ...``

Commands live with their arguments, by area: :mod:`.analysis` (analyze, eg, workflow,
clean, agents, vlms, config, ui), :mod:`.data` (synth, fonts, ocr-dataset, index,
search), :mod:`.training` (train-detector, finetune-*, tune-ovals) and
:mod:`.evaluation` (eval, benchmark, engines, transcribe), :mod:`.database` (db) and
:mod:`.testcases` (testcase).
"""

from __future__ import annotations

import argparse
import logging

from . import analysis, data, database, evaluation, testcases, training
from .common import config_from, config_overrides

__all__ = ["build_parser", "main", "config_from", "config_overrides"]


def build_parser() -> argparse.ArgumentParser:
    """The ``drawid`` parser with every command of every area."""
    ap = argparse.ArgumentParser(prog="drawid", description="Agentic identification of hand drawings: shapes, nesting, connections and text.")
    ap.add_argument("-v", "--verbose", action="count", default=0)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for area in (analysis, evaluation, data, database, testcases, training):
        area.register(sub)
    return ap


def main(argv: list[str] | None = None) -> int:
    """Run one ``drawid`` command; ``-v`` shows info logs, ``-vv`` debug logs. Returns the exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING - 10 * min(args.verbose, 2), format="%(levelname)s %(name)s: %(message)s")
    return int(args.func(args) or 0)
