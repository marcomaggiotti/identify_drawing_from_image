"""Find each separate diagram on a page, so it can be cropped and shown on its own.

A diagram is grown from *seeds*:

* closed loops in the ink (ovals, boxes, cuts) clearly taller than a text line, found
  directly in the ink so that thin or low-resolution outlines the shape detector
  misses still count. Faint outlines are often broken in the cleaned ink, so loops are
  also looked for in a looser "faint ink" mask (``faint_gray`` threshold on the
  background-flattened grey);
* closed shapes the shape step found (not the ``region`` blobs it finds in cursive).

Each seed then takes in the ink right around it (labels, lines of identity, words
written next to it) when that ink lies mostly inside the seed's surroundings, so a
prose line passing by is not swallowed. Seeds whose surroundings overlap are merged
into one diagram. Sizes are in text-line heights, so the same settings work at any
scan resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..schema import DiagramGraph, ShapeType


@dataclass(frozen=True)
class DiagramParams:
    min_height_lines: float = 1.6  # a loop must be this many text lines tall
    min_width_lines: float = 3.0
    min_hole_frac: float = 0.3  # the enclosed area must fill this much of the loop's box
    min_area_lines2: float = 16.0  # and be at least this big, in squared text-line heights (letter loops are < 10)
    min_solidity: float = 0.4  # enclosed area / its convex hull: an outline, not a tangle
    outline_solidity: float = 0.85  # a blob whose outer edge is this convex is an outline round its contents
    outline_empty: float = 0.25  # ... when at least this share of what it encloses is empty paper
    max_page_frac: float = 0.25  # a "loop" bigger than this share of the page is a page frame or a ruled box
    seal_sw: float = 2.5  # closing (x pen width) that seals small gaps in hand-drawn outlines
    faint_gray: int = 215  # grey level below which faint pencil counts when looking for loops (0 = off)
    grow_lines: float = 1.5  # how far around a seed labels and lines are taken in
    min_inside: float = 0.6  # share of a nearby blob that must lie in that zone to be taken in
    merge_lines: float = 0.3  # seeds closer than this become one diagram
    pad_lines: float = 0.4  # margin around the crop


@dataclass
class Diagram:
    id: str
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1
    seeds: list[str] = field(default_factory=list)  # "loop" / shape ids that started it
    shape_ids: list[str] = field(default_factory=list)
    text_ids: list[str] = field(default_factory=list)
    connection_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "bbox": [int(v) for v in self.bbox],
            "seeds": self.seeds,
            "shape_ids": self.shape_ids,
            "text_ids": self.text_ids,
            "connection_ids": self.connection_ids,
        }


def loop_seeds(
    ink: np.ndarray, sw: float, lh: float, p: DiagramParams = DiagramParams(), gray: np.ndarray | None = None
) -> list[tuple[int, int, int, int]]:
    """Boxes of closed loops in the ink (and, with ``gray``, in the faint ink) taller than a text line."""
    out: list[tuple[int, int, int, int]] = []
    masks = [ink]
    if gray is not None and p.faint_gray:
        masks.append(gray < p.faint_gray)
    for m in masks:
        for b in _loops(m, sw, lh, p):
            if not any(_overlap(b, o) for o in out):
                out.append(b)
    return out


def _loops(ink: np.ndarray, sw: float, lh: float, p: DiagramParams) -> list[tuple[int, int, int, int]]:
    """Insides of closed outlines: background regions the sealed ink cuts off from the page.

    Working on the holes rather than on the ink blobs keeps an oval that touches a line of
    prose (one big blob) and the ring between nested ovals; letter loops are far too small.
    """
    k = max(3, int(round(p.seal_sw * sw)) | 1)
    sealed = cv2.morphologyEx(ink.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.copyMakeBorder(sealed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = m.copy()
    cv2.floodFill(flood, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    n, lab, st, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    out = []
    rim = int(round(k + sw))  # the outline itself around the hole
    H, W = ink.shape
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if h + 2 * rim < p.min_height_lines * lh or w + 2 * rim < p.min_width_lines * lh:
            continue
        if w * h > p.max_page_frac * W * H:
            continue
        if a < p.min_hole_frac * w * h:
            continue  # a thin sliver between text lines, not the inside of an outline
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue  # closed by the page edge, not by a drawn outline
        hole = (lab[y : y + h, x : x + w] == i).astype(np.uint8)
        cs, _ = cv2.findContours(hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        filled = cv2.contourArea(c)
        if filled < p.min_area_lines2 * lh * lh or filled < p.min_solidity * cv2.contourArea(cv2.convexHull(c)):
            continue  # a letter loop or a tangle of strokes
        out.append((max(0, int(x) - rim), max(0, int(y) - rim), min(W, int(x + w) + rim), min(H, int(y + h) + rim)))
    return out + _outlines(sealed > 0, lh, p)


def _outlines(sealed: np.ndarray, lh: float, p: DiagramParams) -> list[tuple[int, int, int, int]]:
    """Blobs whose outer edge is a smooth, nearly convex loop with empty paper inside.

    Catches an oval drawn tight round its words, where the words or a line struck through
    them split the inside into pieces too small for the hole test. A line of cursive has
    a ragged outer edge; a figure drawn round something does not.
    """
    H, W = sealed.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(sealed.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if h < p.min_height_lines * lh or w < p.min_width_lines * lh or w * h > p.max_page_frac * W * H:
            continue
        cs, _ = cv2.findContours((lab[y : y + h, x : x + w] == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        inside = cv2.contourArea(c)
        if inside < p.min_area_lines2 * lh * lh or inside < p.outline_solidity * cv2.contourArea(cv2.convexHull(c)):
            continue
        if inside - a < p.outline_empty * inside:
            continue  # mostly ink: a blot or dense writing
        out.append((int(x), int(y), int(x + w), int(y + h)))
    return out


def shape_seeds(g: DiagramGraph, lh: float, p: DiagramParams = DiagramParams()) -> list[tuple[tuple[int, int, int, int], str]]:
    out = []
    for s in g.shapes:
        if s.type == ShapeType.REGION or s.crossed_out:
            continue
        if s.bbox.h < p.min_height_lines * lh or s.bbox.w < p.min_width_lines * lh:
            continue
        x0, y0, x1, y1 = s.bbox.xyxy
        out.append(((int(x0), int(y0), int(x1), int(y1)), s.id))
    return out


def _grow(b, d):
    return (b[0] - d, b[1] - d, b[2] + d, b[3] + d)


def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _encloses(outer, inner) -> bool:
    """``outer`` (a blob) goes round ``inner`` (a seed) and is not much more than an outline of it."""
    contains = outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3]
    area = lambda b: max(1, (b[2] - b[0]) * (b[3] - b[1]))  # noqa: E731
    return contains and area(outer) <= 6 * area(inner)


def _inside_share(b, zone) -> float:
    ix = max(0, min(b[2], zone[2]) - max(b[0], zone[0]))
    iy = max(0, min(b[3], zone[3]) - max(b[1], zone[1]))
    area = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / area


def find_diagrams(
    ink: np.ndarray,
    sw: float,
    lh: float,
    g: DiagramGraph | None = None,
    p: DiagramParams = DiagramParams(),
    gray: np.ndarray | None = None,
) -> list[Diagram]:
    """The page's separate diagrams, top to bottom, with the graph items inside each."""
    H, W = ink.shape
    seeds: list[tuple[tuple[int, int, int, int], str]] = [(b, "loop") for b in loop_seeds(ink, sw, lh, p, gray)]
    if g is not None:
        seeds += shape_seeds(g, lh, p)
    if not seeds:
        return []

    # take in the ink around each seed: labels, lines, words written next to it
    n, _, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    blobs = [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _ in st[1:n]]
    grown = []
    for box, why in seeds:
        zone = _grow(box, p.grow_lines * lh)
        full = box
        for b in blobs:
            if _overlap(b, zone) and (_inside_share(b, zone) >= p.min_inside or _encloses(b, box)):
                full = _union(full, b)
        grown.append([full, [why], box])

    # merge seeds that touch or overlap (an oval found both as a loop and as a shape, nested cuts, ...)
    merged = True
    while merged:
        merged = False
        for i in range(len(grown)):
            for j in range(i + 1, len(grown)):
                # seeds close to each other (nested cuts, one oval found twice, two cuts joined by a
                # short line); not two diagrams that only share a line of prose taken in nearby
                a, b = grown[i], grown[j]
                if _overlap(_grow(a[2], p.merge_lines * lh), b[2]):
                    a[0] = _union(a[0], b[0])
                    a[2] = _union(a[2], b[2])
                    a[1] += b[1]
                    del grown[j]
                    merged = True
                    break
            if merged:
                break

    pad = p.pad_lines * lh
    out = []
    for k, (box, why, _) in enumerate(sorted(grown, key=lambda d: (d[0][1], d[0][0])), 1):
        x0, y0, x1, y1 = _grow(box, pad)
        bbox = (max(0, int(x0)), max(0, int(y0)), min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1))))
        d = Diagram(f"D{k}", bbox, seeds=sorted(set(why)))
        if g is not None:
            d.shape_ids = [s.id for s in g.shapes if _center_in(s.bbox.xyxy, bbox)]
            d.text_ids = [t.id for t in g.texts if _center_in(t.bbox.xyxy, bbox)]
            d.connection_ids = [c.id for c in g.connections if c.path and all(_point_in(pt, bbox) for pt in (c.path[0], c.path[-1]))]
        out.append(d)
    return out


def _center_in(b, box) -> bool:
    return _point_in(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), box)


def _point_in(pt, box) -> bool:
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def crop(image: np.ndarray, d: dict | Diagram) -> np.ndarray:
    x0, y0, x1, y1 = d["bbox"] if isinstance(d, dict) else d.bbox
    return image[y0:y1, x0:x1].copy()
