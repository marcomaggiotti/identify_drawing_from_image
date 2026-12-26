"""Build a synthetic training set and export it for the local models.

Layout of ``out_dir``::

    images/{train,val}/syn_000001.jpg     page images
    annotations/{train,val}/*.json        full ground truth (DiagramGraph JSON)
    labels/{train,val}/*.txt              YOLO segmentation labels  -> data.yaml
    data.yaml                             ultralytics dataset file
    coco_{train,val}.json                 COCO instance segmentation
    vlm_{train,val}.jsonl                 chat samples to fine-tune a VLM (same JSON the agents ask for)
    ocr/{train,val}/*.png + ocr/{split}.tsv   handwriting crops + transcription (TrOCR etc.)
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from ..prompts import SYSTEM_PROMPT, analysis_prompt, graph_to_vlm_target
from ..schema import DiagramGraph
from .generator import SynthConfig, generate_sample

DETECTOR_CLASSES = [
    "ellipse",
    "circle",
    "rectangle",
    "rounded_rectangle",
    "triangle",
    "diamond",
    "polygon",
    "scribble",
    "line",
    "arrow",
    "text",
]
CLASS_ID = {n: i for i, n in enumerate(DETECTOR_CLASSES)}
ALL_FORMATS = ("yolo", "coco", "vlm", "ocr")


def _poly_of_polyline(paths: list[list[tuple[float, float]]], width: float, shape: tuple[int, int]) -> list[tuple[float, float]]:
    """Outline polygon of a thick polyline (a connector as a segmentation mask)."""
    pts = [np.asarray(p, float) for p in paths if len(p) >= 2]
    if not pts:
        return []
    allp = np.vstack(pts)
    x0, y0 = np.floor(allp.min(axis=0) - width - 2).astype(int)
    x1, y1 = np.ceil(allp.max(axis=0) + width + 2).astype(int)
    m = np.zeros((max(1, y1 - y0), max(1, x1 - x0)), np.uint8)
    for p in pts:
        cv2.polylines(m, [np.round(p - [x0, y0]).astype(np.int32).reshape(-1, 1, 2)], False, 1, max(2, int(round(width))))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    c = max(cnts, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2) + [x0, y0]
    return [(float(x), float(y)) for x, y in c]


def detector_objects(g: DiagramGraph) -> list[dict]:
    """Objects for detector training: shapes, connectors and text boxes with polygons."""
    objs = []
    for s in g.shapes:
        if s.type.value not in CLASS_ID or len(s.polygon) < 3:
            continue
        objs.append({"class": s.type.value, "polygon": list(s.polygon), "bbox": s.bbox.xyxy})
    for c in g.connections:
        paths = [c.path] + list(c.attributes.get("branches", []))
        width = max(4.0, 1.6 * float(c.attributes.get("width_px", 3.0)))
        poly = _poly_of_polyline(paths, width, (g.image.height, g.image.width))
        if len(poly) >= 3:
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            objs.append({"class": c.type.value, "polygon": poly, "bbox": (min(xs), min(ys), max(xs), max(ys))})
    for t in g.texts:
        x0, y0, x1, y1 = t.bbox.xyxy
        objs.append({"class": "text", "polygon": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], "bbox": (x0, y0, x1, y1), "text": t.text, "crossed_out": t.crossed_out})
    return objs


def vlm_view(g: DiagramGraph) -> DiagramGraph:
    """What the analysis prompt asks the VLM to report: running prose that is neither inside
    nor next to a shape (nor a line label/end) is left out, as the prompt says to ignore it."""
    used = {ep.text_id for c in g.connections for ep in c.endpoints if ep.text_id}
    keep = [
        t
        for t in g.texts
        if "para" not in t.source or t.inside_shape_id or t.near_shape_ids or t.connection_id or t.id in used
    ]
    v = g.model_copy(deep=True)
    v.texts = [t.model_copy(deep=True) for t in keep]
    return v


def _yolo_lines(objs: list[dict], w: int, h: int) -> list[str]:
    """YOLO segmentation label lines: class id, then the polygon in 0..1 image coordinates."""
    lines = []
    for o in objs:
        pts = np.asarray(o["polygon"], float)
        pts[:, 0] = np.clip(pts[:, 0] / w, 0, 1)
        pts[:, 1] = np.clip(pts[:, 1] / h, 0, 1)
        lines.append(f"{CLASS_ID[o['class']]} " + " ".join(f"{v:.5f}" for v in pts.ravel()))
    return lines


def _area(poly) -> float:
    """Area of a polygon (shoelace formula)."""
    p = np.asarray(poly, float)
    x, y = p[:, 0], p[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


SPLITS = ("train", "val")
JPEG_QUALITY = 92
OCR_CROP_PAD = 0.15  # padding round a text crop, as a share of its height
MIN_OCR_CROP_SIDE = 4
SEED_STRIDE = 1_000_003  # sample i of dataset seed s gets seed s * SEED_STRIDE + i
MAX_WORKERS = 8
PROGRESS_STEPS = 20  # progress lines printed per dataset


def _one(args) -> dict:
    """Generate one sample and write it in every requested format; returns its record.

    ``args`` is one job tuple (idx, seed, split, out_dir, formats, config as a dict), so it
    can be sent to a worker process."""
    idx, seed, split, out_dir, formats, cfg_dict = args
    img, g = generate_sample(seed, SynthConfig(**cfg_dict))
    sample = _Sample(Path(out_dir), split, f"syn_{idx:06d}", img, g)
    sample.write_page()
    objs = detector_objects(g)
    rec: dict = {"idx": idx, "name": sample.name, "split": split, "width": sample.w, "height": sample.h, "seed": seed}
    if "yolo" in formats:
        sample.write_yolo_labels(objs)
    if "coco" in formats:
        rec["coco"] = [_coco_annotation(o) for o in objs]
    if "vlm" in formats:
        rec["vlm"] = _vlm_sample(sample.name, g)
    if "ocr" in formats:
        rec["ocr"] = sample.write_ocr_crops()
    return rec


class _Sample:
    """One generated page and the files written for it under ``out/<kind>/<split>/<name>``."""

    def __init__(self, out: Path, split: str, name: str, img: np.ndarray, g: DiagramGraph):
        """Keep the page and its ground truth; the graph's image path is set to where the page goes."""
        self.out, self.split, self.name, self.img, self.g = out, split, name, img, g
        self.h, self.w = img.shape[:2]
        g.image.path = f"images/{split}/{name}.jpg"

    def write_page(self) -> None:
        """The page as JPEG and its full ground truth as DiagramGraph JSON."""
        cv2.imwrite(str(self.out / "images" / self.split / f"{self.name}.jpg"), self.img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        (self.out / "annotations" / self.split / f"{self.name}.json").write_text(self.g.to_json(include_trace=False), encoding="utf-8")

    def write_yolo_labels(self, objs: list[dict]) -> None:
        """The YOLO segmentation label file of the page."""
        path = self.out / "labels" / self.split / f"{self.name}.txt"
        path.write_text("\n".join(_yolo_lines(objs, self.w, self.h)) + "\n", encoding="utf-8")

    def write_ocr_crops(self) -> list[str]:
        """One upright PNG crop per transcribed text; returns the TSV rows (path, text, crossed out)."""
        rows = []
        for t in self.g.texts:
            crop = self._text_crop(t) if t.text else None
            if crop is None:
                continue
            fn = f"{self.name}_{t.id}.png"
            cv2.imwrite(str(self.out / "ocr" / self.split / fn), crop)
            rows.append(f"{self.split}/{fn}\t{t.text}\t{int(t.crossed_out)}")
        return rows

    def _text_crop(self, t) -> np.ndarray | None:
        """The text's padded crop, turned so the handwriting is upright; ``None`` when too small."""
        x0, y0, x1, y1 = (int(round(v)) for v in t.bbox.xyxy)
        pad = max(3, int(OCR_CROP_PAD * (y1 - y0)))
        crop = self.img[max(0, y0 - pad) : min(self.h, y1 + pad), max(0, x0 - pad) : min(self.w, x1 + pad)]
        if crop.size == 0 or crop.shape[0] < MIN_OCR_CROP_SIDE or crop.shape[1] < MIN_OCR_CROP_SIDE:
            return None
        # undo a 90-degree page rotation so the handwriting in the crop is upright
        if self.g.image.content_rotation == 90:
            return cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if self.g.image.content_rotation == 270:
            return cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        return crop


def _coco_annotation(o: dict) -> dict:
    """One detector object as a COCO instance-segmentation annotation (ids are added later)."""
    x0, y0, x1, y1 = o["bbox"]
    return {
        "category_id": CLASS_ID[o["class"]] + 1,
        "segmentation": [[round(float(v), 1) for v in np.asarray(o["polygon"]).ravel()]],
        "bbox": [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)],
        "area": round(_area(o["polygon"]), 1),
        "iscrowd": 0,
        "attributes": {k: o[k] for k in ("text", "crossed_out") if k in o},
    }


def _vlm_sample(name: str, g: DiagramGraph) -> dict:
    """A chat sample to fine-tune a VLM: the analysis prompt and the JSON answer the agents expect."""
    target = graph_to_vlm_target(vlm_view(g))
    return {
        "id": name,
        "images": [g.image.path],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "<image>\n" + analysis_prompt()},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False, separators=(",", ":"))},
        ],
    }


def generate_dataset(
    out_dir: str | Path,
    n: int,
    *,
    seed: int = 0,
    val_fraction: float = 0.1,
    formats: Iterable[str] = ALL_FORMATS,
    cfg: SynthConfig | None = None,
    workers: int | None = None,
    progress: bool = True,
) -> dict:
    """Generate ``n`` synthetic pages into ``out_dir`` in the requested formats; returns the summary.

    The first ``val_fraction`` of the samples form the validation split. Samples are made in
    ``workers`` processes (one: in this process); each sample's seed depends only on ``seed``
    and its index, so the dataset is the same whatever the number of workers.
    """
    out = Path(out_dir)
    formats = tuple(formats)
    cfg = cfg or SynthConfig()
    if cfg.fonts_dir and not Path(cfg.fonts_dir).is_dir():
        cfg.fonts_dir = None
    _make_dirs(out, formats)
    n_val = _validation_size(n, val_fraction)
    jobs = [(i + 1, seed * SEED_STRIDE + i, "val" if i < n_val else "train", str(out), formats, asdict(cfg)) for i in range(n)]
    recs = _run_jobs(jobs, workers or _default_workers(), progress)
    if "yolo" in formats:
        _write_yolo_dataset_file(out, n_val)
    for split in SPLITS:
        _write_split_indexes(out, split, [r for r in recs if r["split"] == split], formats)
    summary = _dataset_summary(out, recs, formats, cfg)
    (out / "dataset.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _default_workers() -> int:
    """One worker process per CPU, at most :data:`MAX_WORKERS`."""
    return max(1, min(MAX_WORKERS, (os.cpu_count() or 2)))


def _dataset_summary(out: Path, recs: list[dict], formats: tuple[str, ...], cfg: SynthConfig) -> dict:
    """What ``dataset.json`` says of a dataset: where it is, the size of each split, its formats,
    the detector's classes and the generator's settings."""
    return {
        "out_dir": str(out),
        "n_train": sum(1 for r in recs if r["split"] == "train"),
        "n_val": sum(1 for r in recs if r["split"] == "val"),
        "formats": list(formats),
        "classes": DETECTOR_CLASSES,
        "config": asdict(cfg),
    }


def _make_dirs(out: Path, formats: tuple[str, ...]) -> None:
    """The per-split folders the requested formats write into."""
    kinds = ["images", "annotations"] + [k for k, f in (("labels", "yolo"), ("ocr", "ocr")) if f in formats]
    for split in SPLITS:
        for kind in kinds:
            (out / kind / split).mkdir(parents=True, exist_ok=True)


def _validation_size(n: int, val_fraction: float) -> int:
    """How many samples go to validation: at least one when there is more than one sample."""
    return max(1, int(round(n * val_fraction))) if (n > 1 and val_fraction > 0) else 0


def _run_jobs(jobs: list[tuple], workers: int, progress: bool) -> list[dict]:
    """Run the sample jobs (in worker processes unless ``workers`` is 1); records sorted by index."""
    n = len(jobs)
    recs: list[dict] = []
    ex = ProcessPoolExecutor(max_workers=workers) if workers != 1 else None
    results = ex.map(_one, jobs, chunksize=4) if ex else map(_one, jobs)
    for k, r in enumerate(results, 1):
        recs.append(r)
        if progress and (k % max(1, n // PROGRESS_STEPS) == 0 or k == n):
            print(f"  generated {k}/{n}", flush=True)
    if ex:
        ex.shutdown()
    return sorted(recs, key=lambda r: r["idx"])


def _write_yolo_dataset_file(out: Path, n_val: int) -> None:
    """The ultralytics ``data.yaml`` (validation falls back to the training images when empty)."""
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(DETECTOR_CLASSES))
    val_dir = "images/val" if n_val else "images/train"
    (out / "data.yaml").write_text(
        f"# synthetic hand-drawn diagrams (drawing_identifier)\npath: {out.resolve()}\ntrain: images/train\nval: {val_dir}\nnames:\n{names}\n",
        encoding="utf-8",
    )


def _write_split_indexes(out: Path, split: str, part: list[dict], formats: tuple[str, ...]) -> None:
    """One split's index files: COCO JSON, VLM chat JSONL and the OCR TSV, as requested."""
    if "coco" in formats:
        (out / f"coco_{split}.json").write_text(json.dumps(_coco_index(split, part)), encoding="utf-8")
    if "vlm" in formats:
        with open(out / f"vlm_{split}.jsonl", "w", encoding="utf-8") as fh:
            for r in part:
                fh.write(json.dumps(r["vlm"], ensure_ascii=False) + "\n")
    if "ocr" in formats:
        with open(out / "ocr" / f"{split}.tsv", "w", encoding="utf-8") as fh:
            fh.write("path\ttext\tcrossed_out\n")
            for r in part:
                for row in r["ocr"]:
                    fh.write(row + "\n")


def _coco_index(split: str, part: list[dict]) -> dict:
    """The COCO file of one split: images, annotations numbered from 1, categories."""
    images, anns = [], []
    for r in part:
        images.append({"id": r["idx"], "file_name": f"images/{split}/{r['name']}.jpg", "width": r["width"], "height": r["height"]})
        for a in r["coco"]:
            anns.append({"id": len(anns) + 1, "image_id": r["idx"], **a})
    return {
        "info": {"description": "drawing_identifier synthetic hand drawings", "version": "1.0"},
        "images": images,
        "annotations": anns,
        "categories": [{"id": i + 1, "name": c} for i, c in enumerate(DETECTOR_CLASSES)],
    }
