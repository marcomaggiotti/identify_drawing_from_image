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


Box = tuple[int, int, int, int]  # x0, y0, x1, y1


@dataclass(frozen=True)
class DiagramParams:
    """Diagram-finding settings; sizes are in text-line heights (``lh``) or pen widths (``sw``)."""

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
    """One diagram: its box on the page, what started it, and the graph items inside it."""

    id: str
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1
    seeds: list[str] = field(default_factory=list)  # "loop" / shape ids that started it
    shape_ids: list[str] = field(default_factory=list)
    text_ids: list[str] = field(default_factory=list)
    connection_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Plain JSON form, as stored in the analysis result."""
        return {
            "id": self.id,
            "bbox": [int(v) for v in self.bbox],
            "seeds": self.seeds,
            "shape_ids": self.shape_ids,
            "text_ids": self.text_ids,
            "connection_ids": self.connection_ids,
        }


def loop_seeds(ink: np.ndarray, sw: float, lh: float, p: DiagramParams = DiagramParams(), gray: np.ndarray | None = None) -> list[Box]:
    """Boxes of closed loops in the ink (and, with ``gray``, in the faint ink) taller than a text line."""
    out: list[Box] = []
    masks = [ink]
    if gray is not None and p.faint_gray:
        masks.append(gray < p.faint_gray)
    for m in masks:
        for b in _loops(m, sw, lh, p):
            if not any(_overlap(b, o) for o in out):
                out.append(b)
    return out


def _loops(ink: np.ndarray, sw: float, lh: float, p: DiagramParams) -> list[Box]:
    """Insides of closed outlines: background regions the sealed ink cuts off from the page.

    Working on the holes rather than on the ink blobs keeps an oval that touches a line of
    prose (one big blob) and the ring between nested ovals; letter loops are far too small.
    """
    k = max(3, int(round(p.seal_sw * sw)) | 1)
    sealed = cv2.morphologyEx(ink.astype(np.uint8) * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(_enclosed_background(sealed), connectivity=4)
    rim = int(round(k + sw))  # the outline itself around the hole
    height, width = ink.shape
    found = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if _is_outline_inside(labels, i, (x, y, w, h, area), (rim, lh, width, height), p):
            found.append((max(0, int(x) - rim), max(0, int(y) - rim), min(width, int(x + w) + rim), min(height, int(y + h) + rim)))
    return found + _outlines(sealed > 0, lh, p)


def _enclosed_background(sealed: np.ndarray) -> np.ndarray:
    """Background not reachable from the page border (flood fill from outside)."""
    bordered = cv2.copyMakeBorder(sealed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = bordered.copy()
    cv2.floodFill(flood, np.zeros((bordered.shape[0] + 2, bordered.shape[1] + 2), np.uint8), (0, 0), 255)
    return cv2.bitwise_not(flood)[1:-1, 1:-1]


def _is_outline_inside(labels: np.ndarray, i: int, stats, sizes, p: DiagramParams) -> bool:
    """True when hole ``i`` is the inside of a drawn outline: tall and wide enough with its rim,
    not a page frame, not a sliver between text lines, not closed by the page edge, and not a
    letter loop or a tangle of strokes."""
    x, y, w, h, area = stats
    rim, lh, width, height = sizes
    if h + 2 * rim < p.min_height_lines * lh or w + 2 * rim < p.min_width_lines * lh:
        return False
    if w * h > p.max_page_frac * width * height or area < p.min_hole_frac * w * h:
        return False
    if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
        return False
    contours, _ = cv2.findContours((labels[y : y + h, x : x + w] == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = max(contours, key=cv2.contourArea)
    filled = cv2.contourArea(outline)
    return not (filled < p.min_area_lines2 * lh * lh or filled < p.min_solidity * cv2.contourArea(cv2.convexHull(outline)))


def _outlines(sealed: np.ndarray, lh: float, p: DiagramParams) -> list[Box]:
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


def shape_seeds(g: DiagramGraph, lh: float, p: DiagramParams = DiagramParams()) -> list[tuple[Box, str]]:
    """Closed shapes from the shape step big enough to start a diagram (not regions, not crossed out)."""
    found = []
    for s in g.shapes:
        if s.type == ShapeType.REGION or s.crossed_out:
            continue
        if s.bbox.h < p.min_height_lines * lh or s.bbox.w < p.min_width_lines * lh:
            continue
        x0, y0, x1, y1 = s.bbox.xyxy
        found.append(((int(x0), int(y0), int(x1), int(y1)), s.id))
    return found


def _grow(b, d):
    """The box grown by ``d`` on every side."""
    return (b[0] - d, b[1] - d, b[2] + d, b[3] + d)


def _overlap(a, b) -> bool:
    """True when two boxes overlap (touching edges do not count)."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _union(a, b):
    """The smallest box holding both boxes."""
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _box_area(b) -> int:
    """A box's area, at least 1."""
    return max(1, (b[2] - b[0]) * (b[3] - b[1]))


def _encloses(outer, inner) -> bool:
    """``outer`` (a blob) goes round ``inner`` (a seed) and is not much more than an outline of it."""
    contains = outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3]
    return contains and _box_area(outer) <= 6 * _box_area(inner)


def _inside_share(b, zone) -> float:
    """The share of box ``b`` lying inside ``zone``."""
    ix = max(0, min(b[2], zone[2]) - max(b[0], zone[0]))
    iy = max(0, min(b[3], zone[3]) - max(b[1], zone[1]))
    return ix * iy / _box_area(b)


@dataclass
class _Seed:
    """A diagram in the making: the box it grew to, why it was started, and its core (the seed boxes)."""

    box: tuple
    reasons: list[str]
    core: tuple

    def absorb(self, other: "_Seed") -> None:
        """Take in another seed (its box, core and reasons)."""
        self.box = _union(self.box, other.box)
        self.core = _union(self.core, other.core)
        self.reasons += other.reasons


def find_diagrams(
    ink: np.ndarray,
    sw: float,
    lh: float,
    g: DiagramGraph | None = None,
    p: DiagramParams = DiagramParams(),
    gray: np.ndarray | None = None,
) -> list[Diagram]:
    """The page's separate diagrams, top to bottom, with the graph items inside each.

    Seeds (loops in the ink, closed shapes of ``g``) take in the ink right around them; seeds
    close to each other become one diagram; each diagram's box is padded and clipped to the page.
    """
    found = [(b, "loop") for b in loop_seeds(ink, sw, lh, p, gray)]
    if g is not None:
        found += shape_seeds(g, lh, p)
    if not found:
        return []
    blobs = _ink_blobs(ink)
    seeds = [_grow_seed(box, why, blobs, lh, p) for box, why in found]
    _merge_close_seeds(seeds, p.merge_lines * lh)
    height, width = ink.shape
    pad = p.pad_lines * lh
    diagrams = []
    for k, seed in enumerate(sorted(seeds, key=lambda d: (d.box[1], d.box[0])), 1):
        x0, y0, x1, y1 = _grow(seed.box, pad)
        bbox = (max(0, int(x0)), max(0, int(y0)), min(width, int(np.ceil(x1))), min(height, int(np.ceil(y1))))
        diagram = Diagram(f"D{k}", bbox, seeds=sorted(set(seed.reasons)))
        if g is not None:
            _collect_items(diagram, g)
        diagrams.append(diagram)
    return diagrams


def _ink_blobs(ink: np.ndarray) -> list[Box]:
    """The boxes of the ink's connected components."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    return [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _ in stats[1:n]]


def _grow_seed(box, why: str, blobs: list[Box], lh: float, p: DiagramParams) -> _Seed:
    """Take in the ink around a seed (labels, lines, words written next to it) when it lies mostly
    in the seed's surroundings or goes round the seed; a prose line passing by is left out."""
    zone = _grow(box, p.grow_lines * lh)
    full = box
    for b in blobs:
        if _overlap(b, zone) and (_inside_share(b, zone) >= p.min_inside or _encloses(b, box)):
            full = _union(full, b)
    return _Seed(full, [why], box)


def _merge_close_seeds(seeds: list[_Seed], gap: float) -> None:
    """Merge seeds whose cores are within ``gap`` (nested cuts, one oval found twice, two cuts joined
    by a short line), until none are; two diagrams that only share prose taken in nearby stay apart."""
    while (pair := _first_close_pair(seeds, gap)) is not None:
        i, j = pair
        seeds[i].absorb(seeds.pop(j))


def _first_close_pair(seeds: list[_Seed], gap: float) -> tuple[int, int] | None:
    """The first pair (i < j) of seeds whose cores are within ``gap``."""
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            if _overlap(_grow(seeds[i].core, gap), seeds[j].core):
                return i, j
    return None


def _collect_items(diagram: Diagram, g: DiagramGraph) -> None:
    """The shapes and texts centred in the diagram, and the connections with both ends in it."""
    box = diagram.bbox
    diagram.shape_ids = [s.id for s in g.shapes if _center_in(s.bbox.xyxy, box)]
    diagram.text_ids = [t.id for t in g.texts if _center_in(t.bbox.xyxy, box)]
    diagram.connection_ids = [c.id for c in g.connections if c.path and all(_point_in(pt, box) for pt in (c.path[0], c.path[-1]))]


def _center_in(b, box) -> bool:
    """True when the centre of box ``b`` lies in ``box``."""
    return _point_in(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), box)


def _point_in(pt, box) -> bool:
    """True when the point lies in the box (edges included)."""
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def crop(image: np.ndarray, d: dict | Diagram) -> np.ndarray:
    """A copy of the image inside a diagram's box."""
    x0, y0, x1, y1 = d["bbox"] if isinstance(d, dict) else d.bbox
    return image[y0:y1, x0:x1].copy()
