"""Commands that measure: eval, benchmark, engines, transcribe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import add_common, config_from, parse_box


def cmd_eval(args) -> int:
    from ..agents import Orchestrator
    from ..evaluation import evaluate_dataset, report_markdown

    cfg = config_from(args)
    r = evaluate_dataset(args.data, Orchestrator(cfg), args.split, args.limit, args.save_dir)
    print(json.dumps(r, indent=2))
    print()
    print(report_markdown([(args.name or cfg.default_vlm, r)]))
    return 0


def cmd_benchmark(args) -> int:
    from ..agents import Orchestrator
    from ..evaluation import evaluate_dataset, report_markdown, save_report

    rows = []
    for spec in args.vlm or ["none"]:
        cfg = config_from(argparse.Namespace(**{**vars(args), "vlm": spec}))
        print(f"== {spec}")
        rows.append((spec, evaluate_dataset(args.data, Orchestrator(cfg), args.split, args.limit, None, progress=False)))
    md = report_markdown(rows)
    print(md)
    if args.report:
        Path(args.report).write_text(md + "\n", encoding="utf-8")
        save_report(Path(args.report).with_suffix(".json"), rows)
    return 0


def cmd_engines(args) -> int:
    from ..transcription.engines import TIER_NAMES
    from ..ui_bench import engine_catalogue

    infos = engine_catalogue(config_from(args), ",".join(args.vlm_spec or []))
    print("Transcription engines, in consensus order (local first, then by size and price):\n")
    for i in infos:
        mark = "ready" if i["ready"] else ("download" if i["available"] else "no")
        size = f"{i['params_b']:g}B" if i["params_b"] < 99 else "cloud"
        print(f"  {i['id']:<28} tier {i['tier']} {TIER_NAMES[i['tier']]:<18} {size:>6}  weight {i['weight']:<4} {mark:<8} {i['status']}")
    print("\nready = usable now; download = weights fetched on first explicit use; select with --engines id1,id2 or auto/local")
    return 0


def _consensus_settings(cfg, args):
    """The config's consensus settings with the command-line overrides applied."""
    given = {
        "min_agree": args.min_agree,
        "agreement": args.agreement,
        "similarity": args.similarity,
        "allow_remote": False if args.no_remote else None,
        "per_engine": True if args.per_engine else None,
    }
    return cfg.consensus.model_copy(update={k: v for k, v in given.items() if v is not None})


def _selected_engines(cfg, args):
    from ..transcription import select_engines

    specs = args.vlm_spec or []
    if args.engines in ("auto", "local"):
        selection = args.engines
    else:
        selection = [e.strip() for e in args.engines.split(",") if e.strip()] + [f"vlm:{s}" for s in specs]
    sel = select_engines(cfg, selection, extra_specs=specs)
    if sel.unavailable and isinstance(selection, str):
        print(f"  {len(sel.unavailable)} engine(s) not available, see `drawid engines`")
    else:
        for k, why in sel.unavailable.items():
            print(f"  skipped {k}: {why}")
    for k in sel.unknown:
        print(f"  unknown engine {k!r} (see `drawid engines`)")
    return sel.engines


def cmd_transcribe(args) -> int:
    from ..transcription import crop_segment
    from ..transcription.bench import consensus_of_rows, rows_to_json, run_segment_benchmark, sort_rows
    from ..transcription.consensus import ConsensusCascade
    from ..vision.image_utils import load_image

    cfg = config_from(args)
    cc = _consensus_settings(cfg, args)
    engines = _selected_engines(cfg, args)
    if not engines:
        print("no engine available")
        return 1
    seg = crop_segment(load_image(args.image), parse_box(args.box), args.pad, args.rotate)
    if args.consensus:
        casc = ConsensusCascade(engines, cc)
        print("\n".join(casc.describe()))
        res = casc.run(seg)
        for i, v in enumerate(res.votes, 1):
            reading = f"error: {v.error}" if v.error else v.text
            print(f"  {i:>2}. {v.engine_id:<26} {reading!r:<40} {'agrees' if v.agrees else ''}")
        print(res.summary())
        if args.json:
            Path(args.json).write_text(rows_to_json([], None, res, args.reference, args.box), encoding="utf-8")
        return 0
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    rows = run_segment_benchmark(seg, engines, variants, args.reference, case_sensitive=cc.case_sensitive)
    cons = consensus_of_rows(rows, cc)
    w = max(len(r.engine_id) for r in rows)
    for r in sort_rows(rows):
        score = f"CER {r.cer:.3f}" if r.cer is not None else (f"agree {r.agreement:.2f}" if r.agreement is not None else "")
        reading = f"error: {r.error}" if r.error else r.text
        print(f"  {r.engine_id:<{w}} {r.variant:<9} {score:<11} {r.seconds:>5.2f}s  {reading!r}")
    print(cons.summary())
    if args.json:
        Path(args.json).write_text(rows_to_json(rows, cons, None, args.reference, args.box), encoding="utf-8")
        print(f"saved {args.json}")
    return 0


def register(sub) -> None:
    p = sub.add_parser("eval", help="score the pipeline against a synthetic split")
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--save-dir", default=None)
    p.add_argument("--name", default=None)
    add_common(p)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("benchmark", help="compare several VLMs on the same synthetic split")
    p.add_argument("--data", required=True)
    p.add_argument("--vlm", action="append", help="profile or spec; repeat to compare (use 'none' for CV only)")
    p.add_argument("--split", default="val")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--report", default=None, help="write a markdown (+ .json) report")
    add_common(p, vlm_multi=True)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("engines", help="list transcription engines (VLMs + local OCR) in consensus order")
    p.add_argument("--vlm-spec", action="append", help="extra VLM spec to include, e.g. ollama:minicpm-v")
    add_common(p)
    p.set_defaults(func=cmd_engines)

    p = sub.add_parser("transcribe", help="read one segment with many engines and compare them, or run the consensus cascade")
    p.add_argument("image")
    p.add_argument("--box", help="segment x0,y0,x1,y1 in image pixels (default: whole image)")
    p.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270], help="rotate the segment clockwise")
    p.add_argument("--pad", type=int, default=4)
    p.add_argument("--engines", default="auto", help="auto | local | comma-separated ids (see `drawid engines`)")
    p.add_argument("--vlm-spec", action="append", help="extra VLM to include, e.g. ollama:minicpm-v (repeatable)")
    p.add_argument("--variants", default="original", help="original,enhanced,binarized,upscaled,thickened")
    p.add_argument("--reference", help="ground-truth text to score against")
    p.add_argument("--consensus", action="store_true", help="run the local-first escalating cascade instead of every engine")
    p.add_argument("--min-agree", type=int)
    p.add_argument("--agreement", type=float)
    p.add_argument("--similarity", type=float)
    p.add_argument("--no-remote", action="store_true", help="never escalate to cloud models")
    p.add_argument("--per-engine", action="store_true", help="escalate one engine at a time")
    p.add_argument("--json", help="save all readings to this JSON file")
    add_common(p)
    p.set_defaults(func=cmd_transcribe)
