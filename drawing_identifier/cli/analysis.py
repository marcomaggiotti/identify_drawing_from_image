"""Commands that analyse drawings and read the results: analyze, eg, workflow, clean, agents, vlms, config, ui."""

from __future__ import annotations

from pathlib import Path

import yaml

from ..config import default_config_dict
from .common import add_common, add_set, config_from, images_in


def cmd_analyze(args) -> int:
    """Analyse each image (or every image in each folder), save the results and print a summary."""
    from ..agents import Orchestrator

    orc = Orchestrator(config_from(args))
    for img in images_in(args.images):
        res = orc.analyze(str(img))
        _print_analysis(img.name, res, res.save(args.out), args.print)
    return 0


def _print_analysis(name: str, res, paths: dict, with_description: bool) -> None:
    """One page's counts, its existential graph if read, the description if asked, and the files written."""
    st = res.graph.stats()
    print(f"{name}: {st['shapes']} shapes {st['shape_types']}, {st['connections']} connections, {st['texts']} texts ({st['texts_read']} read)")
    if res.graph.eg:
        print(f"  EGIF: {res.graph.eg['egif'] or '(empty sheet)'}\n  FOL:  {res.graph.eg['fol']}")
    if with_description:
        print(res.description())
    print("  -> " + ", ".join(f"{k}: {v}" for k, v in paths.items()))


def cmd_eg(args) -> int:
    """Re-read saved analyses (JSON) as existential graphs, e.g. after correcting texts by hand."""
    from ..eg import describe, interpret_with
    from ..schema import DiagramGraph

    cfg = config_from(args).eg
    if args.lines:
        cfg = cfg.model_copy(update={"line_mode": args.lines})
    for path in map(Path, args.files):
        g = DiagramGraph.from_json(path.read_text(encoding="utf-8"))
        eg = interpret_with(g, cfg)
        print(f"# {path.name}\n")
        print(describe(eg) + "\n")
        if args.write:
            g.eg = eg.to_dict()
            path.write_text(g.to_json(), encoding="utf-8")
            path.with_suffix(".egif").write_text(eg.egif_file(), encoding="utf-8")
    return 0


def cmd_workflow(args) -> int:
    """Print (and optionally save) the default workflow or a given one, with its problems; exit 1 on an error."""
    from ..workflow import Workflow, default_workflow

    wf = Workflow.parse(args.check) if args.check else default_workflow()
    problems = wf.validate()
    if args.out:
        print(f"workflow written to {wf.save(args.out)}")
    print(f"{wf.name}: {wf.run_order_text()}")
    for sev, msg in problems:
        print(f"  {sev}: {msg}")
    has_error = any(sev == "error" for sev, _ in problems)
    if args.langgraph and not has_error:
        return _print_langgraph(wf)
    return 1 if has_error else 0


def _print_langgraph(wf) -> int:
    """The workflow as LangGraph compiles it, in Mermaid; exit 1 when LangGraph is not installed."""
    from ..agents import Orchestrator, lc_graph
    from ..config import load_config

    ok, why = lc_graph.available()
    if not ok:
        print(f"LangGraph not installed: {why}")
        return 1
    print("\n" + lc_graph.mermaid(Orchestrator(load_config(overrides={"default_vlm": "none"})), wf))
    return 0


def cmd_clean(args) -> int:
    """Write each page with the running prose removed (and the debug overlay with ``--debug``)."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rotation = None if args.orientation in (None, "auto") else int(args.orientation)
    for img in images_in(args.images):
        _clean_one(img, out, rotation, args.reach, args.debug)
    return 0


def _clean_one(img: Path, out: Path, rotation: int | None, reach: float, debug: bool) -> None:
    """Clean one page and say how much of the ink was kept."""
    import cv2

    from ..vision.clean import CleanParams, clean_page, debug_overlay
    from ..vision.image_utils import load_image
    from ..vision.preprocess import preprocess

    p = preprocess(load_image(str(img)), rotation=rotation)
    cleaned, keep, dbg = clean_page(p.image, p.ink, p.stroke_width, CleanParams(reach_frac=reach))
    cv2.imwrite(str(out / f"{img.stem}_clean.png"), cleaned)
    if debug:
        cv2.imwrite(str(out / f"{img.stem}_clean_debug.png"), debug_overlay(p.image, dbg))
    print(f"{img.name}: kept {keep.sum() / max(1, p.ink.sum()):.0%} of the ink -> {out / (img.stem + '_clean.png')}")


def cmd_agents(args) -> int:
    """List the agents and the VLM each one would use with these options."""
    from ..agents import Orchestrator

    orc = Orchestrator(config_from(args))
    print(f"mode: {orc.config.orchestrator.mode}; planner VLM: {orc.planner_vlm.name if orc.planner_vlm else 'none'}\n")
    for line in orc.describe_agents():
        print(" - " + line)
    return 0


def cmd_vlms(args) -> int:
    """List the VLM profiles (and whether each can run here), the selection rules and the ad-hoc spec format."""
    from ..vlm import VLMRegistry

    cfg = config_from(args)
    print("Configured VLM profiles (select with --vlm NAME, or per agent with --agent-vlm agent=NAME):\n")
    _print_profiles(VLMRegistry(cfg).describe())
    print(f"\ndefault_vlm: {cfg.default_vlm}  (auto order: {', '.join(cfg.auto_preference)})")
    if cfg.agent_vlms:
        print("agent_vlms: " + ", ".join(f"{k}={v}" for k, v in cfg.agent_vlms.items()))
    _print_providers()
    return 0


def _print_profiles(rows: list[dict]) -> None:
    """One aligned line per profile: name, provider, model, availability and why."""
    w = max((len(r["name"]) for r in rows), default=4)
    for r in rows:
        print(f"  {r['name']:<{w}}  {r['provider']:<17} {r['model']:<36} available={r['available']:<3}  {r['status']}")


def _print_providers() -> None:
    """How to name a model without a profile, with an example per provider."""
    from ..vlm import PROVIDER_INFO

    print("\nAd-hoc specs: provider:model[@base_url]")
    for prov, (models, how) in PROVIDER_INFO.items():
        print(f"  {prov:<17} e.g. {models}   ({how})")


def cmd_config(args) -> int:
    """Print the built-in configuration, as a starting point for a config file."""
    print(yaml.safe_dump(default_config_dict(), sort_keys=False))
    return 0


def cmd_ui(args) -> int:
    """Start the web UI."""
    from ..ui import launch

    launch(args.config, args.host, args.port, args.share, args.open)
    return 0


def register(sub) -> None:
    """Add this area's commands to the ``drawid`` parser (in the order ``--help`` lists them)."""
    for add in (_add_analyze, _add_eg, _add_workflow, _add_clean, _add_vlms, _add_agents, _add_ui, _add_config):
        add(sub)


def _add_analyze(sub) -> None:
    """``drawid analyze IMAGES...``."""
    p = sub.add_parser("analyze", help="analyse one or more images (or folders)")
    p.add_argument("images", nargs="+")
    p.add_argument("--out", default="outputs")
    p.add_argument("--print", action="store_true", help="print the structure description")
    add_common(p)
    p.set_defaults(func=cmd_analyze)


def _add_eg(sub) -> None:
    """``drawid eg FILES...``."""
    p = sub.add_parser("eg", help="read saved analyses (JSON) as Peirce existential graphs: EGIF + first-order logic")
    p.add_argument("files", nargs="+")
    p.add_argument("--config")
    p.add_argument("--lines", choices=["auto", "heavy", "all"], help="which connectors are lines of identity")
    p.add_argument("--write", action="store_true", help="store the reading in the JSON and write a .egif file next to it")
    add_set(p)
    p.set_defaults(func=cmd_eg)


def _add_workflow(sub) -> None:
    """``drawid workflow``."""
    p = sub.add_parser("workflow", help="export the default workflow graph, or check one (--check file.json)")
    p.add_argument("--out", help="write the workflow JSON here")
    p.add_argument("--check", help="validate this workflow JSON instead of the default")
    p.add_argument("--langgraph", action="store_true", help="print the workflow as compiled by LangGraph (orchestrator.mode: langgraph), as Mermaid")
    p.set_defaults(func=cmd_workflow)


def _add_clean(sub) -> None:
    """``drawid clean IMAGES...``."""
    p = sub.add_parser("clean", help="remove running prose, keep only the diagrams (writes *_clean.png)")
    p.add_argument("images", nargs="+")
    p.add_argument("--out", default="outputs/clean")
    p.add_argument("--reach", type=float, default=0.012, help="larger keeps more words attached to a figure (x page diagonal)")
    p.add_argument("--orientation", default="auto")
    p.add_argument("--debug", action="store_true", help="also write the cut / heavy-line / region overlay")
    p.set_defaults(func=cmd_clean)


def _add_vlms(sub) -> None:
    """``drawid vlms``."""
    p = sub.add_parser("vlms", help="list VLM profiles/providers and whether they are usable here")
    add_common(p)
    p.set_defaults(func=cmd_vlms)


def _add_agents(sub) -> None:
    """``drawid agents``."""
    p = sub.add_parser("agents", help="list the agents and the VLM each one would use")
    add_common(p)
    p.set_defaults(func=cmd_agents)


def _add_ui(sub) -> None:
    """``drawid ui``."""
    p = sub.add_parser("ui", help="web UI with VLM selection (needs gradio)")
    p.add_argument("--config")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    p.add_argument("--open", action="store_true", help="open the UI in the default browser")
    p.set_defaults(func=cmd_ui)


def _add_config(sub) -> None:
    """``drawid config``."""
    p = sub.add_parser("config", help="print the default configuration")
    p.set_defaults(func=cmd_config)
