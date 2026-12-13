"""Commands that train local models: train-detector, finetune-vlm, finetune-tesseract, finetune-ocr, tune-ovals."""

from __future__ import annotations

from pathlib import Path


def cmd_train_detector(args) -> int:
    """Train the local YOLO-seg detector and say how to use its weights."""
    from ..training.yolo import DetectorTraining, train_detector

    training = DetectorTraining(args.model, args.epochs, args.imgsz, args.batch, args.device, args.project, args.name, args.workers)
    p = train_detector(args.data, training, args.out)
    print(f"weights: {p}\nuse them with: drawid analyze IMAGE --detector cv+yolo --weights {p}")
    return 0


def cmd_finetune_vlm(args) -> int:
    """LoRA fine-tune a local VLM on the synthetic records and say how to select it."""
    from ..training.finetune_vlm import VLMTrainingOptions, finetune_vlm

    options = VLMTrainingOptions(
        epochs=args.epochs,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lora_r=args.lora_r,
        max_image_side=args.max_image_side,
        max_steps=args.max_steps,
        limit=args.limit,
    )
    p = finetune_vlm(args.data, args.base, args.out, options)
    print(f"adapter: {p}\nselect it with: drawid analyze IMAGE --vlm local-finetuned  (or set vlms.local-finetuned.extra.adapter_path)")
    return 0


def cmd_finetune_tesseract(args) -> int:
    """Continue Tesseract's LSTM on an OCR dataset and say how to use it as an engine."""
    from ..training.finetune_tesseract import TesseractTraining, finetune_tesseract

    path = finetune_tesseract(args.data, args.base, args.out, TesseractTraining(args.lang, args.iterations, limit=args.limit))
    print(f"model: {path}\nuse it as engine  tesseract:psm7:{args.lang}@{Path(args.out).resolve()}  (consensus.extra_engines)")
    return 0


def cmd_finetune_ocr(args) -> int:
    """Fine-tune TrOCR or SmolVLM on an OCR dataset and say how to use it as an engine."""
    from ..training.finetune_ocr import SMOLVLM_DEFAULTS, TROCR_DEFAULTS, OCRTraining, finetune_smolvlm, finetune_trocr

    if args.engine == "trocr":
        training = OCRTraining(int(args.epochs), args.lr or TROCR_DEFAULTS.lr, args.batch_size, args.max_steps)
        path = finetune_trocr(args.data, args.base or "microsoft/trocr-base-handwritten", args.out, training)
    else:
        training = OCRTraining(args.epochs, args.lr or SMOLVLM_DEFAULTS.lr, args.batch_size, args.max_steps)
        path = finetune_smolvlm(args.data, args.base or "HuggingFaceTB/SmolVLM-500M-Instruct", args.out, training)
    print(f"model: {path}\nuse it as engine  {args.engine}:{Path(path).resolve()}  (consensus.extra_engines)")
    return 0


def cmd_tune_ovals(args) -> int:
    """Random-search the oval-ensemble policy on annotated pages and save the best one."""
    from ..vision.oval_ensemble import tune_policy

    pages = _annotated_pages(Path(args.data), args.split, args.limit)
    if not pages:
        raise SystemExit(f"no annotated pages under {args.data}/annotations/{args.split} (make some with `drawid synth`)")
    print(f"tuning the oval-ensemble policy on {len(pages)} page(s), {args.trials} trials")
    pol, r, st = tune_policy(pages, args.trials, args.seed, args.families)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pol.save(args.out)
    print(f"best reward {r:.2f} {st} -> {args.out}\nuse it with: --detector cv+spiral --set shapes.spiral_policy={args.out}")
    return 0


def _annotated_pages(data: Path, split: str, limit: int) -> list:
    """``(image, true ellipses)`` for the first ``limit`` annotated pages of a synthetic split."""
    import cv2

    from ..schema import DiagramGraph
    from ..vision.oval_ensemble import ellipse_gt_from_graph

    pages = []
    for a in sorted((data / "annotations" / split).glob("*.json"))[:limit]:
        img = cv2.imread(str(data / "images" / split / f"{a.stem}.jpg"))
        if img is not None:
            pages.append((img, ellipse_gt_from_graph(DiagramGraph.from_json(a.read_text(encoding="utf-8")))))
    return pages


def register(sub) -> None:
    """Add this area's commands to the ``drawid`` parser (in the order ``--help`` lists them)."""
    for add in (_add_train_detector, _add_finetune_vlm, _add_finetune_tesseract, _add_finetune_ocr, _add_tune_ovals):
        add(sub)


def _add_train_detector(sub) -> None:
    """``drawid train-detector``."""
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


def _add_finetune_vlm(sub) -> None:
    """``drawid finetune-vlm``."""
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


def _add_finetune_tesseract(sub) -> None:
    """``drawid finetune-tesseract``."""
    p = sub.add_parser("finetune-tesseract", help="continue Tesseract's LSTM on an OCR dataset")
    p.add_argument("--data", required=True, help="folder from `drawid ocr-dataset`")
    p.add_argument("--base", required=True, help="a FLOAT base model, e.g. tessdata_best/eng.traineddata")
    p.add_argument("--out", default="models/tessdata")
    p.add_argument("--lang", default="eg")
    p.add_argument("--iterations", type=int, default=3000)
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_finetune_tesseract)


def _add_finetune_ocr(sub) -> None:
    """``drawid finetune-ocr``."""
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


def _add_tune_ovals(sub) -> None:
    """``drawid tune-ovals``."""
    p = sub.add_parser("tune-ovals", help="random-search the oval-ensemble aggregation policy on annotated (synthetic) pages")
    p.add_argument("--data", required=True, help="folder written by `drawid synth`")
    p.add_argument("--split", default="train")
    p.add_argument("--limit", type=int, default=40)
    p.add_argument("--trials", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--families", default="both", choices=["both", "raw", "clean"])
    p.add_argument("--out", default="models/oval_policy.json")
    p.set_defaults(func=cmd_tune_ovals)
