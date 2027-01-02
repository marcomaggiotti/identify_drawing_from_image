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
prose line passing by is not swallowed. Then the **whole drawing** is taken in, so no
line is cut at the crop's edge:

* everything drawn connected to the seed's outline (a line of identity leaving the oval,
  a second box joined to it by a heavy line);
* every outline drawn round it (the outer cuts and frames of a nested figure);
* every detected line that ends inside it, or a heavy one that crosses it.

Seeds close to each other, and diagrams whose boxes then overlap, are merged into one.
Sizes are in text-line heights, so the same settings work at any scan resolution.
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
    open_band: float = 0.15  # an open outline's ink lies within this share of its box's smaller side from the edge ...
    open_on_border: float = 0.85  # ... for at least this share of its ink
    max_page_frac: float = 0.25  # a "loop" bigger than this share of the page is a page frame or a ruled box
    seal_sw: float = 2.5  # closing (x pen width) that seals small gaps in hand-drawn outlines
    faint_gray: int = 215  # grey level below which faint pencil counts when looking for loops (0 = off)
    grow_lines: float = 1.5  # how far around a seed labels and lines are taken in
    min_inside: float = 0.6  # share of a nearby blob that must lie in that zone to be taken in
    merge_lines: float = 0.3  # seeds closer than this become one diagram
    pad_lines: float = 0.4  # margin around the crop
    whole_drawing: bool = True  # take in the connected lines and the outlines round a diagram (lines are never cut)
    max_drawing_frac: float = 0.25  # ink bigger than this share of the page is a frame or a ruled border, not a drawing
    band_sw: float = 2.0  # how far inside a seed's box its outline is looked for (x pen width)
    merge_overlap: float = 0.5  # diagrams whose boxes overlap this share of the smaller one become one
    frame_lines: float = 1.5  # how far outside a diagram an outline drawn round it is looked for
    frame_cover: float = 0.6  # share of a side an outline must run along (dashed or broken outlines count)
    frame_elongation: float = 3.0  # an outline's stroke is this many times longer than thick
    frame_min_lines: float = 1.5  # and at least this long (letters are shorter) ...
    dash_sw: float = 2.0  # ... or a dash of a broken outline: at most this thick (x pen width)
    frame_side_cover: float = 0.8  # one stroke along this share of a left or right side is a frame's side ...
    frame_side_max: float = 1.5  # ... unless it is longer than this many times the side (a margin rule),
    frame_side_thick_lines: float = 2.5  # ... thicker than this and than ...
    frame_side_thick_share: float = 0.4  # ... this share of the box's width (part of a figure of its own),
    frame_side_gap_lines: float = 0.5  # ... or further than this from the box (the next figure's side)
    rule_frac: float = 0.6  # straight strokes longer than this share of the page are page rules, not drawing
    follow_gap_lines: float = 1.0  # a dashed outline is followed past a box's corner across gaps up to this
    shape_ink_cover: float = 0.6  # a detected shape starts a diagram only when ink runs along this share of its outline
    split_lines: float = 1.0  # a diagram is split where empty paper this wide runs right across it (0 = never)
    speck_lines: float = 0.3  # ink smaller than this (dots of a dotted rule) does not block that split
    split_seed_inside: float = 0.8  # each part must hold a seed lying this much inside it
    line_inside_lines: float = 0.5  # a line is a diagram's own when an end lies this far inside its box
    word_height_lines: float = 2.0  # ink at a line's far end at most this tall is the word written on it
    max_growth_rounds: int = 6  # rounds of taking in more outlines and lines (stops earlier when nothing changes)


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
    return found + _outlines(sealed > 0, lh, p) + _open_outlines(sealed > 0, lh, p)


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
    out = []
    for piece, (x, y, w, h), a in _figure_sized_blobs(sealed, lh, p):
        cs, _ = cv2.findContours(piece.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(cs, key=cv2.contourArea)
        inside = cv2.contourArea(c)
        if inside < p.min_area_lines2 * lh * lh or inside < p.outline_solidity * cv2.contourArea(cv2.convexHull(c)):
            continue
        if inside - a < p.outline_empty * inside:
            continue  # mostly ink: a blot or dense writing
        out.append((int(x), int(y), int(x + w), int(y + h)))
    return out


def _open_outlines(sealed: np.ndarray, lh: float, p: DiagramParams) -> list[Box]:
    """Thin blobs drawn along at least three sides of their own box: an outline left open (a
    frame cut by the page edge, a cut drawn as a "C") that has no inside for the hole test.

    A line of prose fills its box instead of running round it, and a bracket is too small.
    """
    out = []
    for piece, (x, y, w, h), _ in _figure_sized_blobs(sealed, lh, p):
        band = max(2, int(round(p.open_band * min(w, h))))
        if _border_share(piece, band) >= p.open_on_border and _sides_covered(piece, band, p.frame_cover) >= 3:
            out.append((int(x), int(y), int(x + w), int(y + h)))
    return out


def _figure_sized_blobs(sealed: np.ndarray, lh: float, p: DiagramParams):
    """Each ink blob big enough to be a figure (some text lines high and wide) but not most of the
    page: ``(its mask in its own box, (x, y, w, h), its ink area)``. Both outline tests start here."""
    H, W = sealed.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(sealed.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if h < p.min_height_lines * lh or w < p.min_width_lines * lh or w * h > p.max_page_frac * W * H:
            continue
        yield lab[y : y + h, x : x + w] == i, (x, y, w, h), a


def _border_share(piece: np.ndarray, band: int) -> float:
    """The share of a piece's ink lying within ``band`` of its box's edges."""
    inner = piece[band:-band, band:-band]
    total = int(piece.sum())
    return 1.0 - int(inner.sum()) / total if total else 0.0


def _sides_covered(piece: np.ndarray, band: int, cover: float) -> int:
    """How many sides of its box a piece runs along, covering at least ``cover`` of each."""
    shares = (
        piece[:, :band].any(axis=1).mean(),
        piece[:band, :].any(axis=0).mean(),
        piece[:, -band:].any(axis=1).mean(),
        piece[-band:, :].any(axis=0).mean(),
    )
    return sum(s >= cover for s in shares)


def shape_seeds(
    g: DiagramGraph, lh: float, p: DiagramParams = DiagramParams(), ink: np.ndarray | None = None, sw: float = 1.0
) -> list[tuple[Box, str]]:
    """Closed shapes from the shape step big enough to start a diagram (not regions, not crossed out).

    With ``ink``, a shape counts only when ink really runs along its outline (``shape_ink_cover``
    of it): a phantom rectangle the shape step pieced together from the sides of two figures
    side by side would otherwise join them into one diagram.
    """
    near = cv2.dilate(ink.astype(np.uint8), np.ones((2 * int(round(2 * sw)) + 1,) * 2, np.uint8)) > 0 if ink is not None else None
    found = []
    for s in g.shapes:
        if s.type == ShapeType.REGION or s.crossed_out:
            continue
        if s.bbox.h < p.min_height_lines * lh or s.bbox.w < p.min_width_lines * lh:
            continue
        if near is not None and _outline_inked(s, near) < p.shape_ink_cover:
            continue
        x0, y0, x1, y1 = s.bbox.xyxy
        found.append(((int(x0), int(y0), int(x1), int(y1)), s.id))
    return found


def _outline_inked(s, near: np.ndarray, samples: int = 240) -> float:
    """The share of points along a shape's outline (its polygon, or the ellipse or rectangle of
    its box) that have ink close by (``near`` is the ink grown by a couple of pen widths)."""
    x0, y0, x1, y1 = s.bbox.xyxy
    if len(s.polygon) >= 3:
        pts = np.array(s.polygon + [s.polygon[0]], float)
        seg = np.hypot(*np.diff(pts, axis=0).T)
        t = np.linspace(0, seg.sum(), samples, endpoint=False)
        cum = np.r_[0, np.cumsum(seg)]
        i = np.clip(np.searchsorted(cum, t, side="right") - 1, 0, len(seg) - 1)
        f = (t - cum[i]) / np.maximum(seg[i], 1e-9)
        xy = pts[i] + (pts[i + 1] - pts[i]) * f[:, None]
    elif s.type in (ShapeType.ELLIPSE, ShapeType.CIRCLE):
        a = np.linspace(0, 2 * np.pi, samples, endpoint=False)
        xy = np.c_[(x0 + x1) / 2 + (x1 - x0) / 2 * np.cos(a), (y0 + y1) / 2 + (y1 - y0) / 2 * np.sin(a)]
    else:
        corners = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], float)
        t = np.linspace(0, 4, samples, endpoint=False)
        k = t.astype(int)
        xy = corners[k] + (corners[k + 1] - corners[k]) * (t - k)[:, None]
    height, width = near.shape
    xs = np.clip(np.round(xy[:, 0]).astype(int), 0, width - 1)
    ys = np.clip(np.round(xy[:, 1]).astype(int), 0, height - 1)
    return float(near[ys, xs].mean())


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
    cores: list = field(default_factory=list)  # each seed box taken in, with its reason: [(box, reason)]

    def __post_init__(self):
        """A new seed's only core is its own."""
        if not self.cores:
            self.cores = [(self.core, self.reasons[0] if self.reasons else "")]

    def absorb(self, other: "_Seed") -> None:
        """Take in another seed (its box, cores and reasons)."""
        self.box = _union(self.box, other.box)
        self.core = _union(self.core, other.core)
        self.reasons += other.reasons
        self.cores += other.cores


def find_diagrams(
    ink: np.ndarray,
    sw: float,
    lh: float,
    g: DiagramGraph | None = None,
    p: DiagramParams = DiagramParams(),
    *,
    gray: np.ndarray | None = None,
    regions: list[Box] | None = None,
) -> list[Diagram]:
    """The page's separate diagrams, top to bottom, with the graph items inside each.

    Seeds (loops in the ink, closed shapes of ``g``, and the ``regions`` triage found first: lines
    of identity and ovals with gaps, which have no closed loop) take in the ink right around them;
    seeds close to each other become one diagram; each diagram's box is padded and clipped to the page.
    """
    found = [(b, "loop") for b in loop_seeds(ink, sw, lh, p, gray)]
    found += [(tuple(int(v) for v in b), "triage") for b in regions or []]
    if g is not None:
        drawn = ink | (gray < p.faint_gray) if gray is not None and p.faint_gray else ink
        found += shape_seeds(g, lh, p, drawn, sw)
    if not found:
        return []
    blobs = _ink_blobs(ink)
    seeds = [_grow_seed(box, why, blobs, lh, p) for box, why in found]
    if p.whole_drawing:
        drawing = _Drawing(ink, sw, lh, p, g)
        for seed in seeds:
            seed.box = drawing.whole(seed)
    _merge_close_seeds(seeds, p.merge_lines * lh)
    _merge_overlapping(seeds, p.merge_overlap)
    if p.split_lines:
        seeds = _Splitter(ink, sw, lh, p).split_all(seeds)
    return _numbered(seeds, ink.shape, p.pad_lines * lh, g)


def _numbered(seeds: list[_Seed], page_shape: tuple[int, int], pad: float, g: DiagramGraph | None) -> list[Diagram]:
    """The seeds as diagrams D1, D2… from top to bottom, each box padded by ``pad`` and clipped to
    the page, with the items of ``g`` (when given) inside each."""
    height, width = page_shape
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


class _Drawing:
    """Grows a diagram's box to the whole drawing it belongs to, so its lines are never cut.

    The page's ink is labelled once into connected pieces; a seed then takes in (1) every piece
    its outline is part of, i.e. everything drawn connected to it, (2) every piece that goes
    all round its box and every outline drawn round it, even a dashed or broken one, i.e. the
    outer outlines of a nested figure, and (3) every line from the line step that ends inside it
    (or a heavy one that crosses it), repeating (2) and (3) while the box grows. Pieces bigger
    than ``max_drawing_frac`` of the page (frames, ruled borders) are never taken in.
    """

    def __init__(self, ink: np.ndarray, sw: float, lh: float, p: DiagramParams, g: DiagramGraph | None):
        """Label the ink's connected pieces and keep the lines of ``g`` (when given)."""
        self.ink, self.p, self.band = ink.astype(bool), p, max(2, int(round(p.band_sw * sw)))
        self.frame_reach = max(2, int(round(p.frame_lines * lh)))
        self.min_frame_len = p.frame_min_lines * lh
        self.max_dash_thickness = p.dash_sw * sw
        self.labels, self.boxes = drawing_pieces(ink, p.rule_frac, max(1, int(round(sw))))
        height, width = ink.shape
        self.max_area = p.max_drawing_frac * width * height
        self.page = (width, height)
        self.lines = _drawing_lines(g) if g is not None else []
        self.centres = {s.id: s.bbox.center for s in g.shapes} if g is not None else {}
        self.follow_gap = p.follow_gap_lines * lh
        self.line_inside = p.line_inside_lines * lh
        self.side_thickness = p.frame_side_thick_lines * lh
        self.side_gap = p.frame_side_gap_lines * lh
        self.word_height = p.word_height_lines * lh
        self.drawable = [b for b in self.boxes.values() if self._small_enough(b)]

    def whole(self, seed: _Seed) -> tuple:
        """The seed's box grown to its whole drawing."""
        box = seed.box
        for i in self._outline_pieces(seed.core):
            box = _union(box, self.boxes[i])
        for _ in range(self.p.max_growth_rounds):
            grown = self._round(box)
            if grown == box:
                break
            box = grown
        return box

    def _small_enough(self, b) -> bool:
        """A piece that can be part of a drawing: not bigger than ``max_drawing_frac`` of the page
        and not touching the page's edge (a scan border, a shadow, a rule running off the page)."""
        width, height = self.page
        on_edge = b[0] <= 0 or b[1] <= 0 or b[2] >= width or b[3] >= height
        return _box_area(b) <= self.max_area and not on_edge

    def _outline_pieces(self, core) -> list[int]:
        """The ink pieces the seed's outline belongs to: those lying along at least three sides of
        its box (an outline touches all four; one stroke of prose passing by touches one or two)."""
        x0, y0, x1, y1 = (int(round(v)) for v in core)
        b = self.band
        strips = [self.labels[y0 : y0 + b, x0:x1], self.labels[max(y1 - b, y0) : y1, x0:x1],
                  self.labels[y0:y1, x0 : x0 + b], self.labels[y0:y1, max(x1 - b, x0) : x1]]
        sides: dict[int, int] = {}
        for strip in strips:
            for i in np.unique(strip):
                if i:
                    sides[int(i)] = sides.get(int(i), 0) + 1
        return [i for i, k in sides.items() if k >= 3 and self._small_enough(self.boxes[i])]

    def _round(self, box) -> tuple:
        """One round: the outlines going round ``box`` and the lines ending in it (or heavy ones crossing it)."""
        grown = self._framed(box)
        for b in self.boxes.values():
            if _contains(b, box) and b != box and self._small_enough(b):
                grown = _union(grown, b)
        for b in self._line_pieces(box):
            grown = _union(grown, b)
        return grown

    def _line_pieces(self, box) -> list[tuple]:
        """The boxes of the lines that are the box's own (see :meth:`_own_line`), and of the words
        at their ends outside it; pieces too big to be part of a drawing are left out."""
        deep = _grow(box, -self.line_inside)  # a line merely touching the box's edge is not its own
        pieces = []
        for c in self.lines:
            if self._own_line(c, box, deep):
                words = [b for pt in (c.path[0], c.path[-1]) if not _point_in(pt, box) for b in self._words_at(pt)]
                pieces += [b for b in [_path_box(c.path), *words] if self._small_enough(b)]
        return pieces

    def _own_line(self, c, box, deep) -> bool:
        """True when line ``c`` belongs to ``box``: an end is well inside it (inside ``deep``, the
        box less a margin) or on a shape centred in it, or the line is heavy and crosses it."""
        ends_inside = any(_point_in(pt, deep) for pt in (c.path[0], c.path[-1])) or self._attached_inside(c, box)
        return ends_inside or (c.heavy and any(_point_in(pt, deep) for pt in c.path))

    def _attached_inside(self, c, box) -> bool:
        """True when one of the line's ends is attached to a shape centred in ``box`` (a line of
        identity leaving a cut starts on its outline, at the box's very edge)."""
        for ep in c.endpoints:
            centre = self.centres.get(ep.shape_id)
            if centre is not None and _point_in(centre, box) and _point_in(ep.point, _grow(box, self.band)):
                return True
        return False

    def _words_at(self, pt) -> list[tuple]:
        """The word-sized ink pieces at a line's end outside the box (the predicate written on a
        line of identity); a whole figure the line runs into is not taken in this way."""
        height, width = self.ink.shape
        x, y = int(round(pt[0])), int(round(pt[1]))
        r = self.band
        window = self.labels[max(y - r, 0) : min(y + r + 1, height), max(x - r, 0) : min(x + r + 1, width)]
        pieces = [self.boxes[int(i)] for i in np.unique(window) if i and int(i) in self.boxes]
        return [b for b in pieces if b[3] - b[1] <= self.word_height]


    def _framed(self, box) -> tuple:
        """``box`` grown to the outline drawn round it.

        Taken in: the strokes along every side when an outline runs along at least three sides
        (a nested cut or frame, also when drawn as broken strokes the ink pieces miss), or else a
        single stroke running the whole height of a left or right side (the side of a frame whose
        other sides the box already holds). Prose above or below a diagram runs along one or two
        sides only, and never draws a long vertical stroke, so it is not taken in.
        """
        sides = [self._outline_along(box, side) for side in range(4)]
        if sum(bool(pieces) for pieces in sides) >= 3:
            taken = [b for side, pieces in enumerate(sides) if pieces for b in self._follow(pieces, side)]
        else:
            taken = [b for side in (0, 2) for b in self._pieces_beyond(box, side) if self._frame_side(b, box, side)]
        grown = box
        for b in taken:
            grown = _union(grown, b)
        return grown if self._small_enough(grown) else box

    def _follow(self, pieces: list[tuple], side: int) -> list[tuple]:
        """An outline's strokes followed along their side past the box's corners: the thin strokes
        lying in the same band as ``pieces``, each at most ``follow_gap_lines`` from the last one
        taken (a dashed frame going on to its corner, whose far side the box does not reach yet).
        A word of prose is taller than the band, so a line of writing level with the frame is not
        followed."""
        horizontal = side in (1, 3)
        across, along = ((1, 3), (0, 2)) if horizontal else ((0, 2), (1, 3))
        slack = self.max_dash_thickness
        lo, hi = min(b[across[0]] for b in pieces) - slack, max(b[across[1]] for b in pieces) + slack
        candidates = [b for b in self.drawable if b[across[0]] >= lo and b[across[1]] <= hi and self._stroke(b, horizontal)]
        return _chained(pieces, candidates, along, self.follow_gap)

    def _stroke(self, b, horizontal: bool) -> bool:
        """True when piece ``b`` is a long thin stroke or a thin dash running horizontally (or
        vertically): ``frame_elongation`` times longer than thick."""
        length, thickness = (b[2] - b[0], b[3] - b[1]) if horizontal else (b[3] - b[1], b[2] - b[0])
        long_stroke = length >= self.min_frame_len
        dash = thickness <= self.max_dash_thickness  # a piece of a dashed or broken outline
        return (long_stroke or dash) and length >= self.p.frame_elongation * max(thickness, 1)

    def _frame_side(self, b, box, side: int) -> bool:
        """True when piece ``b`` is the side of a frame round ``box``: it runs along nearly the
        whole height of the box (at least ``frame_side_cover`` of it, and not much longer: a
        page-long rule is not a frame), is a thin stroke rather than part of a figure of its own,
        and lies at the box's very edge (within ``frame_side_gap_lines``), not across a gap where
        the next figure begins. A side with rounded corners is a few line heights wide, a
        neighbouring figure's outline about as wide as the box itself."""
        height = max(box[3] - box[1], 1)
        overlap = min(b[3], box[3]) - max(b[1], box[1])
        gap = box[0] - b[2] if side == 0 else b[0] - box[2]
        return (
            overlap >= self.p.frame_side_cover * height
            and b[3] - b[1] <= self.p.frame_side_max * height
            and b[2] - b[0] <= max(self.side_thickness, self.p.frame_side_thick_share * (box[2] - box[0]))
            and gap <= self.side_gap
        )

    def _outline_along(self, box, side: int) -> list[tuple]:
        """The strokes of the outline drawn along ``box``'s side (0 left, 1 top, 2 right, 3 bottom)
        within ``frame_lines`` outside it, or [] when there is none.

        An outline is made of long thin strokes running parallel to the side (``frame_elongation``
        times longer than thick, and at least ``frame_min_lines`` long or a thin dash), together covering at least
        ``frame_cover`` of the side: a broken or dashed outline passes, while prose next to the
        diagram does not, as its letters are short and its words do not run along a vertical side.
        """
        pieces = self._pieces_beyond(box, side)
        along = [(b[1], b[3]) if side in (0, 2) else (b[0], b[2]) for b in pieces]
        span = (box[1], box[3]) if side in (0, 2) else (box[0], box[2])
        return pieces if _covered(along, span) >= self.p.frame_cover else []

    def _pieces_beyond(self, box, side: int) -> list[tuple]:
        """The boxes of the long thin ink pieces running along ``box``'s side, just outside it."""
        height, width = self.ink.shape
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        r = self.frame_reach
        region = {
            0: self.labels[max(y0, 0) : y1, max(x0 - r, 0) : max(x0, 0)],
            1: self.labels[max(y0 - r, 0) : max(y0, 0), max(x0, 0) : x1],
            2: self.labels[max(y0, 0) : y1, min(x1, width) : min(x1 + r, width)],
            3: self.labels[min(y1, height) : min(y1 + r, height), max(x0, 0) : x1],
        }[side]
        found = []
        for i in np.unique(region):
            b = self.boxes.get(int(i))
            if b is not None and self._small_enough(b) and self._stroke(b, horizontal=side in (1, 3)):
                found.append(b)
        return found


def _chained(pieces: list[tuple], candidates: list[tuple], along: tuple[int, int], gap: float) -> list[tuple]:
    """``pieces`` and every candidate reached from them along one axis (``along``: where a box
    starts and ends on it, as indices into the box), each at most ``gap`` from the run taken so
    far, which then grows to take it in."""
    start, end = min(b[along[0]] for b in pieces), max(b[along[1]] for b in pieces)
    taken = list(pieces)
    grew = True
    while grew:
        grew = False
        for b in candidates:
            if b not in taken and b[along[1]] >= start - gap and b[along[0]] <= end + gap:
                taken.append(b)
                start, end = min(start, b[along[0]]), max(end, b[along[1]])
                grew = True
    return taken


def _covered(intervals, span) -> float:
    """The share of ``span`` covered by the union of ``intervals`` (each clipped to the span)."""
    lo, hi = span
    if hi <= lo:
        return 0.0
    clipped = sorted((max(a, lo), min(b, hi)) for a, b in intervals if b > lo and a < hi)
    total, end = 0, lo
    for a, b in clipped:
        if b > end:
            total += b - max(a, end)
            end = b
    return total / (hi - lo)


def page_rules(ink: np.ndarray, frac: float, tol: int) -> tuple[np.ndarray, np.ndarray]:
    """The page's straight rules, as (vertical, horizontal) masks: strokes longer than ``frac`` of
    the page (a margin rule, the scan's border). Hand-drawn figures have no stroke that long and
    straight. ``tol`` pixels of tilt are tolerated; each mask covers its rule plus a small band."""
    height, width = ink.shape
    m = ink.astype(np.uint8)
    reach = 2 * tol + 1
    band = np.ones((3, 3), np.uint8)
    vertical = cv2.morphologyEx(cv2.dilate(m, np.ones((1, reach), np.uint8)), cv2.MORPH_OPEN, np.ones((max(2, int(frac * height)), 1), np.uint8))
    horizontal = cv2.morphologyEx(cv2.dilate(m, np.ones((reach, 1), np.uint8)), cv2.MORPH_OPEN, np.ones((1, max(2, int(frac * width))), np.uint8))
    return cv2.dilate(vertical, band) > 0, cv2.dilate(horizontal, band) > 0


def drawing_pieces(ink: np.ndarray, rule_frac: float, tol: int) -> tuple[np.ndarray, dict[int, tuple]]:
    """The ink's connected pieces as a drawing sees them: (labels, box of each label).

    Page rules are taken out first, so a figure, the prose and the scan's border are not all
    joined by running along a margin rule; a stroke that crosses a rule still joins the ink on
    its two sides, so a figure drawn across the margin stays one piece.
    """
    vertical, horizontal = page_rules(ink, rule_frac, tol)
    rules = vertical | horizontal
    n, labels = cv2.connectedComponents((ink.astype(bool) & ~rules).astype(np.uint8), connectivity=8)
    widest = 4 * (2 * tol + 1)  # a crossing goes over the rule's band, it does not run along it
    slope = 2 * tol + 1  # rows a slanting stroke may drift while crossing
    pairs = _crossings(labels, vertical, widest, slope) | _crossings(labels.T, horizontal.T, widest, slope)
    root = _join(n, pairs)
    labels = root[labels]
    boxes = {}
    from scipy import ndimage

    for i, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is not None:
            boxes[i] = (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)
    return labels, boxes


def _crossings(labels: np.ndarray, band: np.ndarray, widest: int, slope: int) -> set[tuple[int, int]]:
    """Pairs of pieces facing each other across a rule's band, within ``slope`` rows of each other
    (give the transposed arrays for horizontal rules): a stroke crossing the rule, cut in two by
    taking the rule out."""
    height, width = labels.shape
    pairs = set()
    for y in np.flatnonzero(band.any(axis=1)):
        row = band[y]
        starts = np.flatnonzero(row & ~np.r_[False, row[:-1]])
        ends = np.flatnonzero(row & ~np.r_[row[1:], False])
        for a, b in zip(starts, ends):
            if b - a + 1 > widest or a == 0 or b == width - 1:
                continue
            rows = slice(max(y - slope, 0), y + slope + 1)
            left, right = labels[rows, a - 1], labels[rows, b + 1]
            pairs.update((int(l), int(r)) for l in left[left > 0] for r in right[right > 0])
    return pairs


def _join(n: int, pairs: set[tuple[int, int]]) -> np.ndarray:
    """For each of ``n`` labels, the label of the group it is joined to by ``pairs`` (0 stays 0)."""
    parent = list(range(n))

    def find(i: int) -> int:
        """The group's root, flattening the path on the way."""
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)], dtype=np.int32)


def _drawing_lines(g: DiagramGraph) -> list:
    """The lines that belong to a drawing: heavy ones (lines of identity) and those touching or
    crossing a drawn shape; an underline or a stroke in the prose is left out."""
    drawn = {s.id for s in g.shapes if s.type != ShapeType.REGION}
    out = []
    for c in g.connections:
        touches = any(ep.shape_id in drawn for ep in c.endpoints) or any(i in drawn for i in c.crosses)
        if c.path and (c.heavy or touches):
            out.append(c)
    return out


class _Splitter:
    """Splits a diagram that holds two figures with empty paper between them (two graphs side by
    side, joined by a seed spanning both), XY-cut style.

    A corridor is a band of columns (or rows) at least ``split_lines`` wide with no ink across the
    whole diagram, ignoring specks (a dotted rule) and lines running right through the box (a
    page line); a line of identity joining the two figures blocks it, so one graph is never cut.
    Each side must hold a figure of its own (a seed lying in it), so a label next to a figure
    stays with it, and a seed spanning both sides (the phantom) is dropped.
    """

    def __init__(self, ink: np.ndarray, sw: float, lh: float, p: DiagramParams):
        """Label the ink once (without the page's rules) and keep the sizes in pixels."""
        self.labels, self.boxes = drawing_pieces(ink, p.rule_frac, max(1, int(round(sw))))
        self.gap = max(2, int(round(p.split_lines * lh)))
        self.speck = p.speck_lines * lh
        self.inside = p.split_seed_inside

    def split_all(self, seeds: list[_Seed]) -> list[_Seed]:
        """Every seed split at its corridors, recursively."""
        out = []
        for seed in seeds:
            out += self._split(seed)
        return out

    def _split(self, seed: _Seed) -> list[_Seed]:
        """``seed`` cut at its widest corridor (then each part again), or [seed] when it has none."""
        kept = self._kept(seed.box)
        for axis in sorted((0, 1), key=lambda a: -self._widest(kept, a)[1]):
            parts = self._cut(seed, kept, axis)
            if parts:
                return [q for part in parts for q in self._split(part)]
        return [seed]

    def _kept(self, box) -> np.ndarray:
        """The diagram's ink that can block a corridor: no specks, no line running right through."""
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        sub = self.labels[max(y0, 0) : y1, max(x0, 0) : x1]
        kept = sub > 0
        for i in np.unique(sub):
            b = self.boxes.get(int(i))
            if not i or b is None:
                continue
            speck = b[2] - b[0] <= self.speck and b[3] - b[1] <= self.speck
            through = (b[0] < x0 and b[2] > x1) or (b[1] < y0 and b[3] > y1)
            if speck or through:
                kept &= sub != i
        return kept

    def _widest(self, kept: np.ndarray, axis: int) -> tuple[int, int]:
        """The widest empty band across ``kept`` with ink on both sides, as (start, width): columns
        for ``axis`` 0, rows for 1; (0, 0) when there is none."""
        profile = kept.any(axis=axis)
        filled = np.flatnonzero(profile)
        if filled.size < 2:
            return 0, 0
        gaps = np.diff(filled) - 1
        k = int(np.argmax(gaps))
        return int(filled[k] + 1), int(gaps[k])

    def _cut(self, seed: _Seed, kept: np.ndarray, axis: int) -> list[_Seed]:
        """The two parts of ``seed`` on each side of its widest corridor along ``axis``, or [] when
        the corridor is too narrow or a side holds no figure of its own."""
        start, width = self._widest(kept, axis)
        if width < self.gap:
            return []
        x0, y0 = (int(round(v)) for v in seed.box[:2])
        parts = []
        for lo, hi in ((0, start), (start + width, kept.shape[1 - axis])):
            half = kept[:, lo:hi] if axis == 0 else kept[lo:hi, :]
            ys, xs = np.nonzero(half)
            if axis == 0:
                box = (x0 + lo + int(xs.min()), y0 + int(ys.min()), x0 + lo + int(xs.max()) + 1, y0 + int(ys.max()) + 1)
            else:
                box = (x0 + int(xs.min()), y0 + lo + int(ys.min()), x0 + int(xs.max()) + 1, y0 + lo + int(ys.max()) + 1)
            cores = [(c, why) for c, why in seed.cores if _inside_share(c, box) >= self.inside]
            if not cores:
                return []
            part = _Seed(box, [why for _, why in cores], cores[0][0], list(cores))
            for c, _ in cores[1:]:
                part.core = _union(part.core, c)
            parts.append(part)
        return parts


def _contains(outer, inner) -> bool:
    """True when box ``outer`` holds box ``inner`` entirely."""
    return outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3]


def _path_box(path) -> Box:
    """The box round a line's points."""
    xs, ys = [pt[0] for pt in path], [pt[1] for pt in path]
    return (int(np.floor(min(xs))), int(np.floor(min(ys))), int(np.ceil(max(xs))), int(np.ceil(max(ys))))


def _merge_overlapping(seeds: list[_Seed], share: float) -> None:
    """Merge diagrams whose boxes overlap at least ``share`` of the smaller one: after taking in
    their whole drawings, two seeds of one figure would otherwise show it twice."""
    while (pair := _first_overlapping_pair(seeds, share)) is not None:
        i, j = pair
        seeds[i].absorb(seeds.pop(j))


def _first_overlapping_pair(seeds: list[_Seed], share: float) -> tuple[int, int] | None:
    """The first pair (i < j) of seeds whose boxes overlap ``share`` of the smaller box."""
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            a, b = seeds[i].box, seeds[j].box
            if _inside_share(a, b) >= share or _inside_share(b, a) >= share:
                return i, j
    return None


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
