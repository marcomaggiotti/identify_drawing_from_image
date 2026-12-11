"""Commands that analyse drawings and read the results: analyze, eg, workflow, clean, agents, vlms, config, ui."""

from __future__ import annotations

from pathlib import Path

import yaml

from ..config import default_config_dict
from .common import add_common, add_set, config_from, images_in


def cmd_analyze(args) -> int:
    from ..agents import Orchestrator

    orc = Orchestrator(config_from(args))
    for img in images_in(args.images):
        res = orc.analyze(str(img))
        paths = res.save(args.out)
        st = res.graph.stats()
        print(f"{img.name}: {st['shapes']} shapes {st['shape_types']}, {st['connections']} connections, {st['texts']} texts ({st['texts_read']} read)")
        if res.graph.eg:
            print(f"  EGIF: {res.graph.eg['egif'] or '(empty sheet)'}\n  FOL:  {res.graph.eg['fol']}")
        if args.print:
            print(res.description())
        print("  -> " + ", ".join(f"{k}: {v}" for k, v in paths.items()))
    return 0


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
    from ..workflow import Workflow, default_workflow

    wf = Workflow.parse(args.check) if args.check else default_workflow()
    problems = wf.validate()
    if args.out:
        print(f"workflow written to {wf.save(args.out)}")
    print(f"{wf.name}: {wf.run_order_text()}")
    for sev, msg in problems:
        print(f"  {sev}: {msg}")
    if args.langgraph and not any(sev == "error" for sev, _ in problems):
        from ..agents import Orchestrator, lc_graph
        from ..config import load_config

        ok, why = lc_graph.available()
        if not ok:
            print(f"LangGraph not installed: {why}")
            return 1
        print("\n" + lc_graph.mermaid(Orchestrator(load_config(overrides={"default_vlm": "none"})), wf))
    return 1 if any(sev == "error" for sev, _ in problems) else 0


def cmd_clean(args) -> int:
    import cv2

    from ..vision.clean import CleanParams, clean_page, debug_overlay
    from ..vision.image_utils import load_image
    from ..vision.preprocess import preprocess

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for img in images_in(args.images):
        p = preprocess(load_image(str(img)), rotation=None if args.orientation in (None, "auto") else int(args.orientation))
        cleaned, keep, dbg = clean_page(p.image, p.ink, p.stroke_width, CleanParams(reach_frac=args.reach))
        cv2.imwrite(str(out / f"{img.stem}_clean.png"), cleaned)
        if args.debug:
            cv2.imwrite(str(out / f"{img.stem}_clean_debug.png"), debug_overlay(p.image, dbg))
        print(f"{img.name}: kept {keep.sum() / max(1, p.ink.sum()):.0%} of the ink -> {out / (img.stem + '_clean.png')}")
    return 0


def cmd_agents(args) -> int:
    from ..agents import Orchestrator

    orc = Orchestrator(config_from(args))
    print(f"mode: {orc.config.orchestrator.mode}; planner VLM: {orc.planner_vlm.name if orc.planner_vlm else 'none'}\n")
    for line in orc.describe_agents():
        print(" - " + line)
    return 0


def cmd_vlms(args) -> int:
    from ..vlm import PROVIDER_INFO, VLMRegistry

    cfg = config_from(args)
    rows = VLMRegistry(cfg).describe()
    print("Configured VLM profiles (select with --vlm NAME, or per agent with --agent-vlm agent=NAME):\n")
    w = max((len(r["name"]) for r in rows), default=4)
    for r in rows:
        print(f"  {r['name']:<{w}}  {r['provider']:<17} {r['model']:<36} available={r['available']:<3}  {r['status']}")
    print(f"\ndefault_vlm: {cfg.default_vlm}  (auto order: {', '.join(cfg.auto_preference)})")
    if cfg.agent_vlms:
        print("agent_vlms: " + ", ".join(f"{k}={v}" for k, v in cfg.agent_vlms.items()))
    print("\nAd-hoc specs: provider:model[@base_url]")
    for prov, (models, how) in PROVIDER_INFO.items():
        print(f"  {prov:<17} e.g. {models}   ({how})")
    return 0


def cmd_config(args) -> int:
    print(yaml.safe_dump(default_config_dict(), sort_keys=False))
    return 0


def cmd_ui(args) -> int:
    from ..ui import launch

    launch(args.config, args.host, args.port, args.share, args.open)
    return 0


def register(sub) -> None:
    p = sub.add_parser("analyze", help="analyse one or more images (or folders)")
    p.add_argument("images", nargs="+")
    p.add_argument("--out", default="outputs")
    p.add_argument("--print", action="store_true", help="print the structure description")
    add_common(p)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("eg", help="read saved analyses (JSON) as Peirce existential graphs: EGIF + first-order logic")
    p.add_argument("files", nargs="+")
    p.add_argument("--config")
    p.add_argument("--lines", choices=["auto", "heavy", "all"], help="which connectors are lines of identity")
    p.add_argument("--write", action="store_true", help="store the reading in the JSON and write a .egif file next to it")
    add_set(p)
    p.set_defaults(func=cmd_eg)

    p = sub.add_parser("workflow", help="export the default workflow graph, or check one (--check file.json)")
    p.add_argument("--out", help="write the workflow JSON here")
    p.add_argument("--check", help="validate this workflow JSON instead of the default")
    p.add_argument("--langgraph", action="store_true", help="print the workflow as compiled by LangGraph (orchestrator.mode: langgraph), as Mermaid")
    p.set_defaults(func=cmd_workflow)

    p = sub.add_parser("clean", help="remove running prose, keep only the diagrams (writes *_clean.png)")
    p.add_argument("images", nargs="+")
    p.add_argument("--out", default="outputs/clean")
    p.add_argument("--reach", type=float, default=0.012, help="larger keeps more words attached to a figure (x page diagonal)")
    p.add_argument("--orientation", default="auto")
    p.add_argument("--debug", action="store_true", help="also write the cut / heavy-line / region overlay")
    p.set_defaults(func=cmd_clean)

    p = sub.add_parser("vlms", help="list VLM profiles/providers and whether they are usable here")
    add_common(p)
    p.set_defaults(func=cmd_vlms)

    p = sub.add_parser("agents", help="list the agents and the VLM each one would use")
    add_common(p)
    p.set_defaults(func=cmd_agents)

    p = sub.add_parser("ui", help="web UI with VLM selection (needs gradio)")
    p.add_argument("--config")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    p.add_argument("--open", action="store_true", help="open the UI in the default browser")
    p.set_defaults(func=cmd_ui)

    p = sub.add_parser("config", help="print the default configuration")
    p.set_defaults(func=cmd_config)
