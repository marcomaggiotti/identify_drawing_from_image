"""Commands that train local models: train-detector, finetune-vlm, finetune-tesseract, finetune-ocr, tune-ovals."""

from __future__ import annotations

from pathlib import Path


def cmd_train_detector(args) -> int:
    from ..training.yolo import train_detector

    p = train_detector(args.data, args.model, args.epochs, args.imgsz, args.batch, args.device, args.project, args.name, args.workers, args.out)
    print(f"weights: {p}\nuse them with: drawid analyze IMAGE --detector cv+yolo --weights {p}")
    return 0


def cmd_finetune_vlm(args) -> int:
    from ..training.finetune_vlm import finetune_vlm

    p = finetune_vlm(
        args.data,
        args.base,
        args.out,
        epochs=args.epochs,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lora_r=args.lora_r,
        max_image_side=args.max_image_side,
        max_steps=args.max_steps,
        limit=args.limit,
    )
    print(f"adapter: {p}\nselect it with: drawid analyze IMAGE --vlm local-finetuned  (or set vlms.local-finetuned.extra.adapter_path)")
    return 0


def cmd_finetune_tesseract(args) -> int:
    from ..training.finetune_tesseract import finetune_tesseract

    path = finetune_tesseract(args.data, args.base, args.out, args.lang, args.iterations, limit=args.limit)
    print(f"model: {path}\nuse it as engine  tesseract:psm7:{args.lang}@{Path(args.out).resolve()}  (consensus.extra_engines)")
    return 0


def cmd_finetune_ocr(args) -> int:
    from ..training.finetune_ocr import finetune_smolvlm, finetune_trocr

    if args.engine == "trocr":
        path = finetune_trocr(args.data, args.base or "microsoft/trocr-base-handwritten", args.out, int(args.epochs), args.lr or 3e-5, args.batch_size, args.max_steps)
    else:
        path = finetune_smolvlm(args.data, args.base or "HuggingFaceTB/SmolVLM-500M-Instruct", args.out, args.epochs, args.lr or 1e-4, args.batch_size, max_steps=args.max_steps)
    print(f"model: {path}\nuse it as engine  {args.engine}:{Path(path).resolve()}  (consensus.extra_engines)")
    return 0


def cmd_tune_ovals(args) -> int:
    import cv2

    from ..schema import DiagramGraph
    from ..vision.oval_ensemble import ellipse_gt_from_graph, tune_policy

    pages = []
    for a in sorted((Path(args.data) / "annotations" / args.split).glob("*.json"))[: args.limit]:
        img = cv2.imread(str(Path(args.data) / "images" / args.split / f"{a.stem}.jpg"))
        if img is not None:
            pages.append((img, ellipse_gt_from_graph(DiagramGraph.from_json(a.read_text(encoding="utf-8")))))
    if not pages:
        raise SystemExit(f"no annotated pages under {args.data}/annotations/{args.split} (make some with `drawid synth`)")
    print(f"tuning the oval-ensemble policy on {len(pages)} page(s), {args.trials} trials")
    pol, r, st = tune_policy(pages, args.trials, args.seed, args.families)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pol.save(args.out)
    print(f"best reward {r:.2f} {st} -> {args.out}\nuse it with: --detector cv+spiral --set shapes.spiral_policy={args.out}")
    return 0


def register(sub) -> None:
    p = sub.add_parser("train-detector", help="train the local YOLO-seg detector on a synthetic set")
    p.add_argument("--data", required=True, help="data.yaml written by drawid synth")
    p.add_argument("--model", default="yolo11n-seg.pt", help="checkpoint or architecture (.yaml = from scratch)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default=None, help="cpu, 0, 0,1, mps ...")
    p.add_argument("--project", default="runs/detector")
    p.add_argument("--name", default="train")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default="models/detector.pt")
    p.set_defaults(func=cmd_train_detector)

    p = sub.add_parser("finetune-vlm", help="LoRA fine-tune a local VLM on the synthetic vlm_*.jsonl")
    p.add_argument("--data", required=True)
    p.add_argument("--base", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--out", default="runs/vlm-lora")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--max-image-side", type=int, default=1024)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_finetune_vlm)

    p = sub.add_parser("finetune-tesseract", help="continue Tesseract's LSTM on an OCR dataset")
    p.add_argument("--data", required=True, help="folder from `drawid ocr-dataset`")
    p.add_argument("--base", required=True, help="a FLOAT base model, e.g. tessdata_best/eng.traineddata")
    p.add_argument("--out", default="models/tessdata")
    p.add_argument("--lang", default="eg")
    p.add_argument("--iterations", type=int, default=3000)
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_finetune_tesseract)

    p = sub.add_parser("finetune-ocr", help="fine-tune TrOCR or SmolVLM (LoRA, merged) on an OCR dataset")
    p.add_argument("--data", required=True)
    p.add_argument("--engine", choices=["trocr", "smolvlm"], default="smolvlm")
    p.add_argument("--base", default=None)
    p.add_argument("--out", default="models/ocr")
    p.add_argument("--epochs", type=float, default=8)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=-1)
    p.set_defaults(func=cmd_finetune_ocr)

    p = sub.add_parser("tune-ovals", help="random-search the oval-ensemble aggregation policy on annotated (synthetic) pages")
    p.add_argument("--data", required=True, help="folder written by `drawid synth`")
    p.add_argument("--split", default="train")
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--trials", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--families", default="both", choices=["both", "raw", "clean"])
    p.add_argument("--out", default="models/oval_policy.json")
    p.set_defaults(func=cmd_tune_ovals)
