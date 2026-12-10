"""The parts of a page that are only text: writing with no drawing in it.

Every page here is handwritten: running prose and formulas next to diagrams and drawings.
Deciding from the detected shapes is fragile (cursive loops are easily taken for small
shapes), so the split is made on the ink:

1. **drawing ink** = what the page cleaner (:mod:`vision.clean`) keeps: enclosed figures
   with the words written in them, heavy lines, and the ink attached to both;
2. of the remaining ink, **long strokes** that do not look like writing (rules, brackets,
   free curves much taller or wider than a text line and nearly empty) are drawing too;
3. the rest is **text**: grown by line / word spacing into blocks (paragraphs, formula lines).

The text-only view keeps exactly that ink on blank paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..schema import DiagramGraph
from .clean import keep_mask


@dataclass
class TextBlock:
    id: str
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1
    text_ids: list[str] = field(default_factory=list)
    text: str = ""  # the readings joined in reading order ("" until the text is read)
    ink: int = 0  # ink pixels in the block

    def to_dict(self) -> dict:
        return {"id": self.id, "bbox": list(self.bbox), "text_ids": self.text_ids, "text": self.text, "ink": self.ink}


@dataclass
class TextOnly:
    mask: np.ndarray  # bool, the text-only ink
    blocks: list[TextBlock]
    line_height: float


def line_height(g: DiagramGraph | None, ink: np.ndarray, stroke_width: float) -> float:
    """Typical text line height: from the text items when there are some, else from the ink blobs."""
    if g is not None and g.texts:
        return float(np.median([max(4.0, t.bbox.h) for t in g.texts]))
    n, _, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    hs = st[1:, cv2.CC_STAT_HEIGHT] if n > 1 else np.array([])
    hs = hs[hs > 2 * stroke_width]
    return float(np.median(hs)) if len(hs) else 8.0 * stroke_width


def find_text_only(
    image_bgr: np.ndarray,
    ink: np.ndarray,
    stroke_width: float,
    g: DiagramGraph | None = None,
    join_x: float = 1.2,
    join_y: float = 0.6,
    min_block_ink: float = 1.5,
) -> TextOnly:
    """Split the ink; ``join_x`` / ``join_y`` are the gaps (in line heights) that still join writing
    into one block, ``min_block_ink`` drops specks (blocks with less ink than that many line heights²/10)."""
    ink = ink.astype(bool)
    drawing, _ = keep_mask(ink, image_bgr, stroke_width)
    text = ink & ~drawing
    lh = line_height(g, ink, stroke_width)

    # long strokes that are not writing: much bigger than a line of text in one direction, and sparse
    n, lab, st, _ = cv2.connectedComponentsWithStats(text.astype(np.uint8), connectivity=8)
    keep = np.ones(n, bool)
    keep[0] = False
    for i in range(1, n):
        x, y, w, h, a = st[i]
        fill = a / float(w * h)
        tall = h > 3.5 * lh and w < 1.5 * lh  # rules, brackets, margin lines
        tall_sparse = h > 3 * lh and fill < 0.08  # curves and arcs taller than any written line
        line_like = max(w, h) > 6 * lh and max(w, h) > 12 * min(w, h)  # page borders, long straight strokes
        long_thin = max(w, h) > 8 * lh and fill < 0.04  # free curves, long connectors
        if tall or tall_sparse or line_like or long_thin:
            keep[i] = False
    text = keep[lab]

    # group into blocks by line / word spacing
    kx, ky = max(1, int(join_x * lh)), max(1, int(join_y * lh))
    grown = cv2.dilate(text.astype(np.uint8), np.ones((ky, kx), np.uint8))
    nb, labb, stb, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    blocks: list[TextBlock] = []
    min_ink = min_block_ink * lh * lh / 10.0
    final = np.zeros_like(text)
    for i in range(1, nb):
        x, y, w, h, _ = stb[i]
        region = labb[y : y + h, x : x + w] == i
        sel = text[y : y + h, x : x + w] & region
        count = int(sel.sum())
        if count < min_ink:
            continue
        ys, xs = np.nonzero(sel)
        x0, y0, x1, y1 = int(x + xs.min()), int(y + ys.min()), int(x + xs.max()) + 1, int(y + ys.max()) + 1
        final[y : y + h, x : x + w] |= sel
        blocks.append(TextBlock("", (x0, y0, x1, y1), ink=count))
    blocks.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    for k, b in enumerate(blocks, 1):
        b.id = f"P{k}"
    if g is not None:
        _attach_texts(g, blocks, final, lh)
    return TextOnly(final, blocks, lh)


def _attach_texts(g: DiagramGraph, blocks: list[TextBlock], mask: np.ndarray, lh: float) -> None:
    """Text items whose ink is mostly text-only ink join the block that holds their centre."""
    H, W = mask.shape
    for t in g.texts:
        x0, y0, x1, y1 = (int(round(v)) for v in t.bbox.xyxy)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        cx, cy = t.bbox.center
        for b in blocks:
            bx0, by0, bx1, by1 = b.bbox
            if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                if mask[y0:y1, x0:x1].sum() > 0:
                    b.text_ids.append(t.id)
                break
    for b in blocks:
        items = sorted((g.text(i) for i in b.text_ids), key=lambda t: (round(t.bbox.center[1] / lh), t.bbox.xyxy[0]))
        b.text_ids = [t.id for t in items]
        b.text = " ".join(t.text for t in items if t.text and not t.crossed_out)


def text_only_view(image_bgr: np.ndarray, mask: np.ndarray, blocks: list[dict], frame: bool = True) -> np.ndarray:
    """Blank paper with only the text-only ink cut out of the page (and a thin frame + id per block)."""
    out = np.full_like(image_bgr, 255)
    soft = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)  # keep stroke edges
    out[soft] = image_bgr[soft]
    if frame:
        H, W = image_bgr.shape[:2]
        th = max(1, round(max(H, W) / 900))
        for b in blocks:
            x0, y0, x1, y1 = b["bbox"]
            p = 3 * th
            cv2.rectangle(out, (max(0, x0 - p), max(0, y0 - p)), (min(W - 1, x1 + p), min(H - 1, y1 + p)), (200, 140, 40), th)
            cv2.putText(out, b["id"], (max(0, x0 - p), max(12, y0 - 2 * p)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * th, (200, 140, 40), th, cv2.LINE_AA)
    return out
