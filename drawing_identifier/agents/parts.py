"""One image per diagram: made by the ``separate`` step, looked at on its own by the steps after it.

``separate`` finds the diagrams in the diagram channel and cuts each one out as its own picture
(:func:`find_parts`): only that diagram's ink, on white paper, in a box that holds all of it (a
line leaving the diagram is never cut, and nothing of a neighbouring diagram comes in, even when
their boxes overlap).

The steps after it (shapes, lines, text layout, topology) look at each picture on its own:
:meth:`DiagramPart.prep` gives a step the picture as if it were the page, and :func:`placed` puts
what the step found back on the page, each element tagged with its diagram
(``attributes["diagram"]``). Topology relates only the elements of one diagram to each other
(:func:`per_part`). The ``diagrams`` step then lists the diagrams with their elements
(:func:`diagram_entries`), and the Diagrams tab, the VLMs, the steps notebook and the database show
these same pictures (:func:`pictures`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable

import cv2
import numpy as np

from ..schema import DiagramGraph

DIAGRAM_KEY = "diagram"  # the attribute naming the diagram an element was found in


@dataclass
class DiagramPart:
    """One diagram cut out of the page: its id (D1…), its box on the working page (x0, y0, x1, y1),
    and its own picture: its ink (bool), the image (BGR) and the grey page, all of the box's size,
    with only this diagram's ink on white paper. ``seeds`` says what made it a diagram."""

    id: str
    box: tuple[int, int, int, int]
    ink: np.ndarray
    image: np.ndarray
    gray: np.ndarray
    seeds: list[str] = field(default_factory=list)

    @property
    def offset(self) -> tuple[int, int]:
        """Where the picture's top-left corner is on the page."""
        return self.box[0], self.box[1]

    @property
    def size(self) -> tuple[int, int]:
        """The picture's (width, height) in pixels."""
        return self.box[2] - self.box[0], self.box[3] - self.box[1]

    def prep(self, page: Any) -> Any:
        """The picture as a working page for a step (a :class:`~drawing_identifier.vision.preprocess.Preprocessed`):
        the page's pen widths and turn, the picture's own image, grey and ink, nothing set aside."""
        return replace(page, image=self.image, gray=self.gray, ink=self.ink, rules=None,
                       ink_full=None, image_full=None, gray_full=None, notes=[])

    def holds(self, x: float, y: float) -> bool:
        """True when the page point (x, y) lies in the picture's box."""
        x0, y0, x1, y1 = self.box
        return x0 <= x < x1 and y0 <= y < y1

    def crop(self, page_array: np.ndarray) -> np.ndarray:
        """The part of a page-sized array (a mask the page-wide steps keep) inside the box."""
        x0, y0, x1, y1 = self.box
        return page_array[y0:y1, x0:x1]

    def paste(self, page_array: np.ndarray, part_array: np.ndarray) -> None:
        """Add a picture-sized mask into the page-sized one at the box (OR), in place."""
        x0, y0, x1, y1 = self.box
        page_array[y0:y1, x0:x1] |= part_array

    def entry(self, g: DiagramGraph | None = None) -> dict:
        """The diagram as listed in ``graph.diagrams``: its id, box and seeds, and the ids of the
        elements of ``g`` found in it (none without a graph)."""
        members = members_of(g, self.id) if g is not None else ([], [], [])
        return {"id": self.id, "bbox": [int(v) for v in self.box], "seeds": list(self.seeds),
                "shape_ids": members[0], "text_ids": members[1], "connection_ids": members[2]}


# --------------------------------------------------------------------------- cutting the diagrams out
def find_parts(channel: np.ndarray, image: np.ndarray, gray: np.ndarray, sw: float, lh: float, params: Any,
               regions: list[list[int]]) -> list[DiagramPart]:
    """Each diagram of the diagram channel as its own picture, numbered D1, D2… top to bottom.

    The diagrams and their boxes are found as the ``diagrams`` step finds them (seeds from the
    regions triage found and the loops in the ink, each taking in its whole drawing, so no line is
    cut and nothing is stretched along a margin rule; two drawings with empty paper right across
    between them are two diagrams; each box padded by ``params.pad_lines`` lines). Every piece of
    ink then belongs to the one diagram whose box holds most of it, and each picture keeps only its
    own ink. ``channel`` is the diagram ink, ``image`` and ``gray`` the page.
    """
    from ..vision.diagrams import find_diagrams

    found = find_diagrams(channel, sw, lh, None, params, gray=gray, regions=regions)
    owned = _owned_ink(channel, [d.bbox for d in found])
    parts = []
    for d, ink in zip(found, owned):
        if ink.any():
            parts.append(_part(f"D{len(parts) + 1}", tuple(int(v) for v in d.bbox), ink, image, gray, sw, d.seeds))
    return parts


def _owned_ink(channel: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> list[np.ndarray]:
    """Each box's own ink (page-sized masks): every connected piece of the channel goes, whole, to
    the box holding most of its pixels; a piece in no box goes to none."""
    n, labels = cv2.connectedComponents(channel.astype(np.uint8), connectivity=8)
    counts = np.zeros((len(boxes), n), np.int64)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        counts[i] = np.bincount(labels[y0:y1, x0:x1].ravel(), minlength=n)
    counts[:, 0] = 0  # the paper
    owner = np.where(counts.max(axis=0) > 0, counts.argmax(axis=0), -1)
    return [(owner[labels] == i) & channel.astype(bool) for i in range(len(boxes))]


def _part(pid: str, box: tuple, ink: np.ndarray, image: np.ndarray, gray: np.ndarray, sw: float, seeds: list[str]) -> DiagramPart:
    """The diagram ``pid`` with its picture cut out of the page round its own ink."""
    from ..vision.diagram_first import cut_out

    x0, y0, x1, y1 = box
    own = ink[y0:y1, x0:x1].copy()
    picture = cut_out(image[y0:y1, x0:x1], own, sw)
    grey = gray[y0:y1, x0:x1]
    grey = cut_out(cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR), own, sw)[:, :, 0] if grey.ndim == 2 else cut_out(grey, own, sw)
    return DiagramPart(pid, box, own, picture, grey, list(seeds))


# --------------------------------------------------------------------------- what the steps found, on the page
def placed(part: DiagramPart, shapes: Iterable = (), texts: Iterable = (), connections: Iterable = ()) -> DiagramGraph:
    """Elements found in a diagram's picture, moved to their place on the page and tagged with the
    diagram (in place; returned as a graph holding them)."""
    found = DiagramGraph(shapes=list(shapes), texts=list(texts), connections=list(connections))
    found.shift(*part.offset)
    for item in (*found.shapes, *found.texts, *found.connections):
        item.attributes[DIAGRAM_KEY] = part.id
    return found


def part_of(item: Any, parts: list[DiagramPart]) -> DiagramPart | None:
    """The diagram an element belongs to: the one it was found in (its tag), else the smallest
    picture its centre lies in (an element a VLM added), else none (text set aside)."""
    tag = item.attributes.get(DIAGRAM_KEY)
    if tag is not None:
        return next((p for p in parts if p.id == tag), None)
    cx, cy = _centre(item)
    holding = [p for p in parts if p.holds(cx, cy)]
    return min(holding, key=lambda p: p.size[0] * p.size[1], default=None)


def members_of(g: DiagramGraph, part_id: str) -> tuple[list[str], list[str], list[str]]:
    """The ids of the shapes, texts and connections of ``g`` tagged with the diagram ``part_id``."""

    def ids(items) -> list[str]:
        """The tagged items' ids."""
        return [x.id for x in items if x.attributes.get(DIAGRAM_KEY) == part_id]

    return ids(g.shapes), ids(g.texts), ids(g.connections)


def tag_members(g: DiagramGraph, parts: list[DiagramPart]) -> None:
    """Tag every element of ``g`` not tagged yet with the diagram it lies in (see :func:`part_of`)."""
    for item in (*g.shapes, *g.texts, *g.connections):
        if item.attributes.get(DIAGRAM_KEY) is None:
            part = part_of(item, parts)
            if part is not None:
                item.attributes[DIAGRAM_KEY] = part.id


def diagram_entries(g: DiagramGraph, parts: list[DiagramPart]) -> list[dict]:
    """``graph.diagrams`` for the diagrams cut out by ``separate``: each with its box and elements."""
    tag_members(g, parts)
    return [p.entry(g) for p in parts]


def per_part(g: DiagramGraph, parts: list[DiagramPart], step: Callable[[DiagramGraph], None]) -> None:
    """Run ``step`` (which relates elements to each other and may drop connections) on each
    diagram's elements on their own, then on the elements of no diagram, and put the graph back
    together: the relations of all of them, the connections none of them dropped."""
    tag_members(g, parts)
    groups: dict[str | None, DiagramGraph] = {}
    for kind in ("shapes", "texts", "connections"):
        for item in getattr(g, kind):
            sub = groups.setdefault(item.attributes.get(DIAGRAM_KEY), DiagramGraph(image=g.image))
            getattr(sub, kind).append(item)
    relations, kept = [], set()
    for sub in groups.values():
        step(sub)
        relations += sub.relations
        kept |= {id(c) for c in sub.connections}
    g.connections = [c for c in g.connections if id(c) in kept]
    g.relations = relations


def pictures(parts: list[DiagramPart]) -> dict[str, np.ndarray]:
    """Each diagram's picture by its id (what the Diagrams tab and the VLMs are shown)."""
    return {p.id: p.image for p in parts}


def _centre(item: Any) -> tuple[float, float]:
    """An element's centre: its box's for a shape or a text, the middle of its path for a line."""
    if hasattr(item, "bbox"):
        return item.bbox.center
    xs, ys = [p[0] for p in item.path], [p[1] for p in item.path]
    return ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2) if xs else (0.0, 0.0)
