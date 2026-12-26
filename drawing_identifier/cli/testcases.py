"""``drawid testcase ...``: pages where a person marked the diagrams, checked against the analysis.

    drawid testcase add peirce-p12 page.jpg --box 120 80 640 410 --box 150 500 700 900
    drawid testcase add peirce-p12 --box 90 1000 600 1300 --label D3 --egif "~[ (man x) ]"
    drawid testcase add peirce-p12 --box 90 80 400 200 --text "man disgraced" --lines "95,140 -> 180,140 heavy" --ovals "170,110 -> 390,170"
    drawid testcase list
    drawid testcase run                       # every case; exit code 1 when one fails
    drawid testcase run peirce-p12 --json results.json --no-vlm
    drawid testcase remove peirce-p12 D3      # unmark one diagram
    drawid testcase delete peirce-p12         # the whole case
"""

from __future__ import annotations

from .common import add_common, config_from


def _store(args):
    """The config and the case store at its ``testcases.root`` (``--root`` overrides it)."""
    from ..testcases import TestCaseStore

    cfg = config_from(args)
    return cfg, TestCaseStore(getattr(args, "root", None) or cfg.testcases.root)


def cmd_add(args) -> int:
    """Create a case from an image (when given) and mark the ``--box`` diagrams on it, each with its
    expected EGIF, words, lines and ovals (``--lines`` / ``--ovals``: rows separated by ``;``)."""
    from ..testcases import ExpectedDiagram, parse_lines, parse_ovals

    _, store = _store(args)
    if args.image:
        store.create(args.name, args.image, notes=args.notes or "")
    labels, egifs, texts, lines, ovals = args.label or [], args.egif or [], args.text or [], args.lines or [], args.ovals or []
    for i, box in enumerate(args.box or []):
        expected = parse_lines(_nth(lines, i).replace(";", "\n"))
        cuts = parse_ovals(_nth(ovals, i).replace(";", "\n"))
        store.add_diagram(args.name, ExpectedDiagram(
            label=_nth(labels, i), bbox=box, egif=_nth(egifs, i), text=_nth(texts, i), lines=expected, ovals=cuts,
        ))
    case = store.load(args.name)
    print(f"{case.name}: {len(case.diagrams)} diagram(s) marked on {case.image} ({case.width}x{case.height})")
    return 0


def _nth(values: list[str], i: int) -> str:
    """The i-th of the repeated options, or empty when fewer were given."""
    return values[i] if i < len(values) else ""


def cmd_list(args) -> int:
    """One line per case: name, image size and the marked diagrams."""
    _, store = _store(args)
    for case in store.all():
        marks = ", ".join(f"{d.label} {[int(v) for v in d.bbox]}" for d in case.diagrams) or "nothing marked"
        print(f"{case.name:<24} {case.width}x{case.height}  {marks}")
    return 0


def cmd_run(args) -> int:
    """Analyse each case's page, compare with the marked diagrams, print the result of each.

    The exit code is 1 when a case fails, so the command can guard a change in a script or CI.
    """
    from ..testcases import result_markdown, run_cases, save_results, summary_markdown

    cfg, store = _store(args)
    results = run_cases(store, cfg, args.names or None, progress=lambda i, n, name: print(f"[{i + 1}/{n}] {name}…", flush=True))
    for r in results:
        print("\n" + result_markdown(r))
    print("\n" + summary_markdown(results))
    if args.json:
        save_results(args.json, results)
    return 0 if all(r.passed for r in results) else 1


def cmd_remove(args) -> int:
    """Unmark one diagram of a case."""
    _, store = _store(args)
    case = store.remove_diagram(args.name, args.label)
    print(f"{case.name}: {len(case.diagrams)} diagram(s) marked")
    return 0


def cmd_delete(args) -> int:
    """Delete a whole case with its image."""
    _, store = _store(args)
    store.delete(args.name)
    print(f"deleted {args.name}")
    return 0


def register(sub) -> None:
    """Add ``drawid testcase <action>`` and its actions to the command line."""
    p = sub.add_parser("testcase", help="test cases: diagrams marked by a person, checked against the analysis")
    actions = p.add_subparsers(dest="testcase_cmd", required=True)
    for add in (_add_add, _add_list, _add_run, _add_remove, _add_delete):
        add(actions)


def _root(p) -> None:
    """The options every action shares: the config and the folder of the cases."""
    p.add_argument("--root", help="folder of the test cases (default: testcases.root in the config)")


def _add_add(actions) -> None:
    """``drawid testcase add NAME [IMAGE] --box X0 Y0 X1 Y1 ...``."""
    a = actions.add_parser("add", help="create a case from an image and/or mark diagrams on it")
    a.add_argument("name")
    a.add_argument("image", nargs="?", help="the page (only when creating the case)")
    a.add_argument("--box", nargs=4, type=float, action="append", metavar=("X0", "Y0", "X1", "Y1"), help="a diagram's box in the image's pixels (repeatable)")
    a.add_argument("--label", action="append", help="label of the n-th --box (default D1, D2...)")
    a.add_argument("--egif", action="append", help="expected EGIF of the n-th --box")
    a.add_argument("--text", action="append", help="expected words of the n-th --box")
    a.add_argument("--lines", action="append", help="expected lines of the n-th --box: 'x0,y0 -> x1,y1 heavy; ...' (heavy/thin optional)")
    a.add_argument("--ovals", action="append", help="expected ovals of the n-th --box: 'x0,y0 -> x1,y1; ...' (the box round each oval)")
    a.add_argument("--notes")
    a.add_argument("--config")
    _root(a)
    a.set_defaults(func=cmd_add)


def _add_list(actions) -> None:
    """``drawid testcase list``."""
    q = actions.add_parser("list", help="list the cases")
    q.add_argument("--config")
    _root(q)
    q.set_defaults(func=cmd_list)


def _add_run(actions) -> None:
    """``drawid testcase run [NAMES...]`` with the usual analysis options."""
    q = actions.add_parser("run", help="analyse the cases and compare with the marked diagrams")
    q.add_argument("names", nargs="*", help="cases to run (default: all)")
    q.add_argument("--json", help="also write the results as JSON")
    add_common(q)
    _root(q)
    q.set_defaults(func=cmd_run)


def _add_remove(actions) -> None:
    """``drawid testcase remove NAME LABEL``."""
    q = actions.add_parser("remove", help="unmark one diagram of a case")
    q.add_argument("name")
    q.add_argument("label")
    q.add_argument("--config")
    _root(q)
    q.set_defaults(func=cmd_remove)


def _add_delete(actions) -> None:
    """``drawid testcase delete NAME``."""
    q = actions.add_parser("delete", help="delete a case and its image")
    q.add_argument("name")
    q.add_argument("--config")
    _root(q)
    q.set_defaults(func=cmd_delete)
