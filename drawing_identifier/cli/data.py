"""Commands that make or store data: synth, fonts, ocr-dataset, index, search."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from .common import add_common, config_from, images_in


def cmd_synth(args) -> int:
    from ..synthetic import SynthConfig, generate_dataset, generate_sample

    cfg = SynthConfig(fonts_dir=args.fonts_dir)
    if args.config:
        with open(args.config, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        for k, v in (data.get("synthetic") or {}).items():
            if hasattr(cfg, k):
                setattr(cfg, k, tuple(v) if isinstance(getattr(cfg, k), tuple) else v)
    if args.preview:
        import cv2

        from ..export.render import render_overlay

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for i in range(args.preview):
            img, g = generate_sample(args.seed * 1000 + i, cfg)
            cv2.imwrite(str(out / f"preview_{i}.jpg"), img)
            cv2.imwrite(str(out / f"preview_{i}_gt.jpg"), render_overlay(img, g))
        print(f"wrote {args.preview} preview(s) to {out}")
        return 0
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    s = generate_dataset(args.out, args.n, args.seed, args.val_fraction, formats, cfg, args.workers)
    print(json.dumps({k: v for k, v in s.items() if k != "config"}, indent=2))
    return 0


def cmd_fonts(args) -> int:
    from ..synthetic.fonts import download_fonts

    return download_fonts(args.out)


def cmd_ocr_dataset(args) -> int:
    from ..transcription.corrections import build_ocr_dataset

    info = build_ocr_dataset(args.out, args.synthetic or [], args.corrections or [], args.split, args.limit, args.val_fraction)
    print(json.dumps(info, indent=2))
    return 0


def _index_inputs(paths: list[str]) -> list[Path]:
    """Result JSONs (or folders of them) as they are, anything else as images to analyse."""
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir() and any(p.glob("*.json")):
            files += sorted(p.glob("*.json"))
        elif p.suffix == ".json":
            files.append(p)
        else:
            files += images_in([str(p)])
    return files


def cmd_index(args) -> int:
    from ..index import index_graph, open_store
    from ..schema import DiagramGraph

    store, emb = open_store(args.store, args.qdrant_url)
    orc = None
    total = 0
    for f in _index_inputs(args.inputs):
        if f.suffix == ".json":
            g = DiagramGraph.from_json(f.read_text(encoding="utf-8"))
            overlay = f.with_name(f.stem + "_overlay.png")
        else:
            if orc is None:
                from ..agents import Orchestrator

                orc = Orchestrator(config_from(args))
            res = orc.analyze(str(f))
            g, overlay = res.graph, Path(res.save(args.out)["overlay"])
        n = index_graph(store, emb, g, f.stem, str(overlay) if overlay.exists() else None)
        total += n
        print(f"{f.name}: {n} shape(s) indexed")
    print(f"{total} document(s) in {args.qdrant_url or args.store}")
    return 0


def cmd_search(args) -> int:
    from ..index import open_store, search

    store, emb = open_store(args.store, args.qdrant_url)
    hits = search(store, emb, args.text, args.limit, shape_type=args.type, min_depth=args.min_depth, min_children=args.min_children, page=args.page, corrected=True if args.corrected else None)
    for pid, score, p in hits:
        mark = " (corrected)" if p.get("human_corrected") else ""
        print(f"{score:5.2f}  {p['page']}/{p['shape_id']}  {p['type']:<17} depth {p['depth']} children {p['n_children']}  {p.get('text', '')!r}{mark}  [{pid}]")
    if not hits:
        print("no match")
    return 0


def register(sub) -> None:
    p = sub.add_parser("synth", help="generate a synthetic training set (or --preview a few pages)")
    p.add_argument("--out", default="data/synth")
    p.add_argument("-n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--formats", default="yolo,coco,vlm,ocr")
    p.add_argument("--fonts-dir", default="assets/fonts", help="handwriting TTF fonts (drawid fonts)")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--preview", type=int, default=0, help="only write N preview pages with ground-truth overlays")
    p.add_argument("--config", help="YAML with a `synthetic:` section overriding SynthConfig fields")
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("fonts", help="download free handwriting fonts for the synthetic generator")
    p.add_argument("--out", default="assets/fonts")
    p.set_defaults(func=cmd_fonts)

    p = sub.add_parser("ocr-dataset", help="merge synthetic OCR crops and saved corrections into one fine-tuning set")
    p.add_argument("--synthetic", action="append", help="`drawid synth` folder (repeatable)")
    p.add_argument("--corrections", action="append", help="corrections folder saved from the Benchmark tab (repeatable)")
    p.add_argument("--out", default="data/ocr")
    p.add_argument("--split", default="train")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.set_defaults(func=cmd_ocr_dataset)

    p = sub.add_parser("index", help="add analysed pages (result JSONs or images) to the searchable store")
    p.add_argument("inputs", nargs="+", help="*.json from `drawid analyze`, folders of them, or images (analysed first)")
    p.add_argument("--store", default="data/index", help="folder, or qdrant:<folder> for embedded Qdrant")
    p.add_argument("--qdrant-url", default=None, help="Qdrant server, e.g. http://localhost:6333")
    p.add_argument("--out", default="outputs", help="where analysis results of images go")
    add_common(p)
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("search", help="find shapes by the text inside them and by structure")
    p.add_argument("text", nargs="?", default=None)
    p.add_argument("--store", default="data/index")
    p.add_argument("--qdrant-url", default=None)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--type", default=None, help="shape type, e.g. ellipse")
    p.add_argument("--min-depth", type=int, default=None)
    p.add_argument("--min-children", type=int, default=None, help="e.g. 2 = cuts holding at least two nested cuts")
    p.add_argument("--page", default=None)
    p.add_argument("--corrected", action="store_true", help="only human-corrected transcriptions")
    p.set_defaults(func=cmd_search)
