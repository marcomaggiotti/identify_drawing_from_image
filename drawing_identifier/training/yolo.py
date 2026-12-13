"""Train the local shape/line/text detector on the synthetic dataset (ultralytics YOLO-seg)."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class DetectorTraining:
    """How to train the detector: starting model, schedule, image size, hardware and run folder.

    ``model`` may be a pretrained checkpoint (``yolo11n-seg.pt``, downloaded by ultralytics)
    or an architecture file (``yolo11n-seg.yaml``) to train from scratch when there is no
    internet access. ``extra`` is passed to ultralytics as is (any of its training settings).
    """

    model: str = "yolo11n-seg.pt"
    epochs: int = 50
    imgsz: int = 1024
    batch: int = 8
    device: str | None = None  # cpu, 0, "0,1", mps ...; None lets ultralytics choose
    project: str | Path = "runs/detector"
    name: str = "train"
    workers: int = 4
    extra: dict[str, Any] = field(default_factory=dict)


# documents: no colour jitter on hue, no vertical flips (text direction), mild geometry
DOCUMENT_AUGMENTATION = dict(hsv_h=0.0, flipud=0.0, fliplr=0.0, degrees=3.0, mosaic=0.5, plots=False)


def train_detector(data_yaml: str | Path, training: DetectorTraining | None = None, export_to: str | Path | None = "models/detector.pt") -> Path:
    """Train and return the path of the best weights (also copied to ``export_to``)."""
    t = training or DetectorTraining()
    net = _load_yolo(t.model)
    net.train(**_train_args(data_yaml, t))
    best = _best_weights(net, t)
    if export_to and best.exists():
        return _export(best, Path(export_to))
    return best


def _load_yolo(model: str):
    """The YOLO model; a ``.pt`` checkpoint that cannot be loaded (offline) falls back to its ``.yaml``."""
    try:
        from ultralytics import YOLO
    except ImportError as e:  # pragma: no cover - optional dependency
        raise RuntimeError("training the detector needs ultralytics: pip install 'drawing-identifier[yolo]'") from e
    try:
        return YOLO(model)
    except Exception as e:
        if not str(model).endswith(".pt"):
            raise
        fallback = str(model)[:-3] + ".yaml"
        log.warning("could not load %s (%s); training %s from scratch", model, e, fallback)
        return YOLO(fallback)


def _train_args(data_yaml: str | Path, t: DetectorTraining) -> dict[str, Any]:
    """The ultralytics training settings, with the document-friendly augmentation."""
    args = dict(
        data=str(data_yaml),
        epochs=t.epochs,
        imgsz=t.imgsz,
        batch=t.batch,
        project=str(Path(t.project).resolve()),
        name=t.name,
        workers=t.workers,
        exist_ok=True,
        **DOCUMENT_AUGMENTATION,
    )
    if t.device:
        args["device"] = t.device
    args.update(t.extra)
    return args


def _best_weights(net, t: DetectorTraining) -> Path:
    """The best checkpoint of the run (the last one when no best was written)."""
    best = Path(net.trainer.best) if getattr(net, "trainer", None) else Path(t.project) / t.name / "weights" / "best.pt"
    if not best.exists():
        last = best.parent / "last.pt"
        best = last if last.exists() else best
    return best


def _export(best: Path, dst: Path) -> Path:
    """Copy the weights where the analysis looks for them."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dst)
    log.info("copied %s -> %s", best, dst)
    return dst
