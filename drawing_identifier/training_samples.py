"""A corrected diagram as a training sample, to fine-tune the models on your own pages.

Once a diagram's segments are right (corrected by hand in the Diagrams tab), it is saved in the same
layout as the synthetic dataset (:mod:`drawing_identifier.synthetic.dataset`), so the existing
training commands read it as they are::

    <folder>/images/<name>.png         the diagram's own picture
    <folder>/annotations/<name>.json   its full segmentation: shapes (outlines), lines (paths, heavy or
                                       thin, what their ends touch), texts (boxes and words), the EGIF
                                       and where it comes from (page, rectangle on the page)
    <folder>/labels/<name>.txt         YOLO segmentation labels (one polygon per shape, line and text)
    <folder>/vlm_train.jsonl           one chat record per diagram: the analysis prompt and, as the
                                       answer, the JSON the VLM analyst asks for

Then ``drawid finetune-vlm --data <folder>`` fine-tunes the local VLM on them (a sample saved again
replaces its older record), and the YOLO labels train the detector. In the app: **➕ Add to the
training set** writes into the folder, **⬇ Training sample (.zip)** downloads the same files.

Everything is in the diagram's own coordinates (its picture's pixels), as for a synthetic page.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .schema import DiagramGraph

DEFAULT_FOLDER = "data/corrected"
TRAIN_FILE = "vlm_train.jsonl"


def sample_name(page_path: str | None, diagram_id: str) -> str:
    """``<page>_<diagram>``: the file name of a diagram's sample (letters, digits, ``._-`` only)."""
    page = Path(page_path).stem if page_path else "page"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", f"{page}_{diagram_id}").strip("._") or "diagram"


def local_graph(g: DiagramGraph, d: dict, size: tuple[int, int]) -> DiagramGraph:
    """The diagram's segments alone, moved into its own picture's coordinates (``size`` = width,
    height of the picture), its picture named as in the sample."""
    from .db.interpret import subgraph

    part = subgraph(g, d.get("shape_ids", []), d.get("text_ids", []), d.get("connection_ids", []))
    x0, y0 = (max(0, int(v)) for v in d["bbox"][:2])
    part.shift(-x0, -y0)
    part.diagrams = []
    part.image.width, part.image.height = int(size[0]), int(size[1])
    return part


def sample_files(g: DiagramGraph, d: dict, picture_bgr: np.ndarray, page_path: str | None, egif: str = "") -> dict[str, bytes]:
    """The files of one diagram's sample, by their path inside the folder (the JSONL record under
    :data:`TRAIN_FILE`, one line)."""
    from .prompts import SYSTEM_PROMPT, analysis_prompt, graph_to_vlm_target
    from .synthetic.dataset import _yolo_lines, detector_objects, vlm_view

    name = sample_name(page_path, d.get("id", "D"))
    h, w = picture_bgr.shape[:2]
    part = local_graph(g, d, (w, h))
    image = f"images/{name}.png"
    part.image.path = image
    ok, png = cv2.imencode(".png", np.ascontiguousarray(picture_bgr))
    if not ok:
        raise ValueError("the diagram's picture cannot be written as PNG")
    annotation = {
        "id": name, "image": image, "width": w, "height": h, "egif": egif,
        "source": {"page": page_path, "diagram": d.get("id"), "bbox_on_page": [float(v) for v in d["bbox"]]},
        "corrected_by_hand": any("you" in x.source for x in (*part.shapes, *part.connections, *part.texts)),
        "graph": part.model_dump(mode="json"),
    }
    record = {
        "id": name, "images": [image],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "<image>\n" + analysis_prompt()},
            {"role": "assistant", "content": json.dumps(graph_to_vlm_target(vlm_view(part)), ensure_ascii=False, separators=(",", ":"))},
        ],
    }
    labels = "\n".join(_yolo_lines(detector_objects(part), w, h))
    return {
        image: png.tobytes(),
        f"annotations/{name}.json": json.dumps(annotation, ensure_ascii=False, indent=1).encode("utf-8"),
        f"labels/{name}.txt": (labels + "\n" if labels else "").encode("utf-8"),
        TRAIN_FILE: (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"),
    }


def add_to_folder(files: dict[str, bytes], folder: str | Path) -> tuple[Path, int]:
    """Write a sample into the training folder: its picture, annotation and labels (replacing older
    ones of the same name) and its record in :data:`TRAIN_FILE` (replacing an older record of the same
    id). Returns the folder and how many records the training file now holds."""
    root = Path(folder)
    record = json.loads(files[TRAIN_FILE])
    for rel, data in files.items():
        if rel == TRAIN_FILE:
            continue
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    train = root / TRAIN_FILE
    rows = [json.loads(x) for x in train.read_text(encoding="utf-8").splitlines() if x.strip()] if train.exists() else []
    rows = [r for r in rows if r.get("id") != record["id"]] + [record]
    root.mkdir(parents=True, exist_ok=True)
    train.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return root, len(rows)


def zipped(files: dict[str, bytes]) -> bytes:
    """The sample's files as a ZIP, laid out as the training folder (unzip several into one folder,
    then join their ``vlm_train.jsonl`` files)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for rel, data in files.items():
            z.writestr(rel, data)
    return buf.getvalue()
