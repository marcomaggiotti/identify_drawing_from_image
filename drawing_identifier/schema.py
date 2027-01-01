"""Data model shared by every agent, the synthetic generator and the exporters.

All coordinates are pixels in the *working image* (the page after cropping,
rotation and rescaling done by the preprocessing agent).  ``ImageInfo`` keeps
the transform so results can be mapped back to the original file.
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Any, Iterable

from pydantic import BaseModel, Field, PrivateAttr

Point = tuple[float, float]


class ShapeType(str, Enum):
    ELLIPSE = "ellipse"
    CIRCLE = "circle"
    RECTANGLE = "rectangle"
    ROUNDED_RECTANGLE = "rounded_rectangle"
    TRIANGLE = "triangle"
    DIAMOND = "diamond"
    POLYGON = "polygon"
    REGION = "region"  # closed area bounded by strokes, but not a regular shape
    SCRIBBLE = "scribble"  # scribbled-out area
    UNKNOWN = "unknown"


REGULAR_SHAPES = {
    ShapeType.ELLIPSE,
    ShapeType.CIRCLE,
    ShapeType.RECTANGLE,
    ShapeType.ROUNDED_RECTANGLE,
    ShapeType.TRIANGLE,
    ShapeType.DIAMOND,
    ShapeType.POLYGON,
}


class ConnectionType(str, Enum):
    LINE = "line"
    ARROW = "arrow"


class TextPlacement(str, Enum):
    INSIDE = "inside"  # written inside a shape
    NEAR = "near"  # written outside, but close to a shape boundary
    ON_LINE = "on_line"  # label of a connector
    FREE = "free"  # free text (paragraphs, notes)


class RelationType(str, Enum):
    CONTAINS = "contains"  # subject shape directly contains object (shape or text)
    OVERLAPS = "overlaps"  # two shapes intersect without containment
    TOUCHES = "touches"  # boundaries touch / are tangent
    CONNECTED = "connected"  # a connector joins subject and object
    NEAR = "near"  # text written close to a shape
    LABELS = "labels"  # text labels a connector


class BBox(BaseModel):
    x: float
    y: float
    w: float
    h: float

    @classmethod
    def from_xyxy(cls, x0: float, y0: float, x1: float, y1: float) -> "BBox":
        return cls(x=min(x0, x1), y=min(y0, y1), w=abs(x1 - x0), h=abs(y1 - y0))

    @classmethod
    def from_points(cls, pts: Iterable[Point]) -> "BBox":
        """The smallest box round the points."""
        pts = list(pts)
        if not pts:
            return cls(x=0, y=0, w=0, h=0)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return cls.from_xyxy(min(xs), min(ys), max(xs), max(ys))

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)

    @property
    def center(self) -> Point:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    @property
    def area(self) -> float:
        return max(self.w, 0.0) * max(self.h, 0.0)

    def iou(self, other: "BBox") -> float:
        """Intersection over union with another box."""
        ax0, ay0, ax1, ay1 = self.xyxy
        bx0, by0, bx1, by1 = other.xyxy
        iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
        ih = max(0.0, min(ay1, by1) - max(ay0, by0))
        inter = iw * ih
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def contains_point(self, p: Point, pad: float = 0.0) -> bool:
        x0, y0, x1, y1 = self.xyxy
        return x0 - pad <= p[0] <= x1 + pad and y0 - pad <= p[1] <= y1 + pad

    def expand(self, pad: float) -> "BBox":
        return BBox(x=self.x - pad, y=self.y - pad, w=self.w + 2 * pad, h=self.h + 2 * pad)

    def round(self, nd: int = 1) -> "BBox":
        return BBox(x=round(self.x, nd), y=round(self.y, nd), w=round(self.w, nd), h=round(self.h, nd))


class Shape(BaseModel):
    id: str
    type: ShapeType = ShapeType.UNKNOWN
    bbox: BBox
    polygon: list[Point] = Field(default_factory=list, description="Outline at the stroke centre line")
    confidence: float = 1.0
    parent_id: str | None = None
    depth: int = 0
    text_inside: list[str] = Field(default_factory=list)
    text_near: list[str] = Field(default_factory=list)
    crossed_out: bool = False
    source: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)


class Endpoint(BaseModel):
    point: Point
    shape_id: str | None = None
    text_id: str | None = None
    attachment: str = "free"  # boundary | inside | text | free
    is_head: bool = False  # arrow head end


class Connection(BaseModel):
    id: str
    type: ConnectionType = ConnectionType.LINE
    path: list[Point] = Field(default_factory=list)
    endpoints: list[Endpoint] = Field(default_factory=list)
    crosses: list[str] = Field(default_factory=list, description="Shapes whose boundary the line crosses")
    heavy: bool = False
    label_ids: list[str] = Field(default_factory=list)
    confidence: float = 1.0
    source: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)

    def attached_ids(self) -> list[str]:
        """Ids of what the line's ends touch (shape or text), in end order, without repeats."""
        out: list[str] = []
        for ep in self.endpoints:
            ref = ep.text_id or ep.shape_id
            if ref and ref not in out:
                out.append(ref)
        return out

    @property
    def bbox(self) -> BBox:
        return BBox.from_points(self.path or [ep.point for ep in self.endpoints])


class TextItem(BaseModel):
    id: str
    text: str | None = None
    bbox: BBox
    placement: TextPlacement = TextPlacement.FREE
    inside_shape_id: str | None = None
    near_shape_ids: list[str] = Field(default_factory=list)
    connection_id: str | None = None
    crossed_out: bool = False
    confidence: float = 1.0
    source: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)


class Relation(BaseModel):
    type: RelationType
    subject: str
    object: str
    via: str | None = None
    confidence: float = 1.0

    def key(self) -> tuple[str, str, str]:
        return (self.type.value, self.subject, self.object)


class ImageInfo(BaseModel):
    path: str | None = None
    original_width: int = 0
    original_height: int = 0
    width: int = 0
    height: int = 0
    rotation: int = 0  # clockwise degrees applied to the original (after crop)
    crop: BBox | None = None  # page crop in original coordinates
    scale: float = 1.0  # working / original (after crop)
    stroke_width: float | None = None
    content_rotation: int = 0  # synthetic ground truth: clockwise rotation of the page content in this image


class TraceEvent(BaseModel):
    step: int
    agent: str
    message: str
    data: dict[str, Any] = Field(default_factory=dict)
    seconds: float = 0.0


class DiagramGraph(BaseModel):
    model_config = {"extra": "ignore"}

    image: ImageInfo = Field(default_factory=ImageInfo)
    is_drawing: bool | None = None
    drawing_confidence: float | None = None
    shapes: list[Shape] = Field(default_factory=list)
    connections: list[Connection] = Field(default_factory=list)
    texts: list[TextItem] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    summary: str | None = None
    page: dict[str, Any] | None = None  # page survey (triage): share of prose / diagram / formula / drawing, diagram regions
    # parts of the page that are only text (prose, no drawing): {id, bbox, text_ids, text} (text_blocks agent)
    text_blocks: list[dict[str, Any]] = Field(default_factory=list)
    # each separate diagram: {id, bbox, seeds, shape_ids, text_ids, connection_ids} (diagrams agent)
    diagrams: list[dict[str, Any]] = Field(default_factory=list)
    # each VLM's own reading of the whole picture (vlm_analyst): {model, merged, graph | error, fusion}
    vlm_readings: list[dict[str, Any]] = Field(default_factory=list)
    eg: dict[str, Any] | None = None  # existential-graph reading (eg.py): egif, fol, areas, spots, lines, issues
    notes: list[str] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)
    _id_floor: dict[str, int] = PrivateAttr(default_factory=dict)

    # ------------------------------------------------------------------ lookup
    def shape(self, sid: str) -> Shape | None:
        return next((s for s in self.shapes if s.id == sid), None)

    def text(self, tid: str) -> TextItem | None:
        return next((t for t in self.texts if t.id == tid), None)

    def connection(self, cid: str) -> Connection | None:
        return next((c for c in self.connections if c.id == cid), None)

    def children(self, sid: str | None) -> list[Shape]:
        return [s for s in self.shapes if s.parent_id == sid]

    def roots(self) -> list[Shape]:
        return self.children(None)

    def label(self, ref: str) -> str:
        """Human readable label for a shape/text/connection id."""
        t = self.text(ref)
        if t is not None:
            return f'"{t.text}"' if t.text else ref
        s = self.shape(ref)
        if s is not None:
            return f"{s.type.value} {s.id}"
        return ref

    def drop_dangling_references(self) -> None:
        """Forget references to shapes and texts that are not in the graph (parents, inside / near
        shapes, connection ends), e.g. after elements were removed."""
        shape_ids = {s.id for s in self.shapes}
        text_ids = {t.id for t in self.texts}
        for s in self.shapes:
            if s.parent_id not in shape_ids:
                s.parent_id = None
        for t in self.texts:
            if t.inside_shape_id not in shape_ids:
                t.inside_shape_id = None
            t.near_shape_ids = [x for x in t.near_shape_ids if x in shape_ids]
        for c in self.connections:
            for ep in c.endpoints:
                if ep.shape_id and ep.shape_id not in shape_ids:
                    ep.shape_id = None
                if ep.text_id and ep.text_id not in text_ids:
                    ep.text_id = None

    # --------------------------------------------------------------- parts
    def part(self, shape_ids: Iterable[str], text_ids: Iterable[str], connection_ids: Iterable[str]) -> "DiagramGraph":
        """A copy holding only these shapes, texts and connections, and the relations between them.

        A shape whose parent is left out becomes top-level, and a text inside a left-out shape is no
        longer inside one; the page-level results (diagrams, text blocks, VLM readings, EG, trace)
        are dropped. The part can be read on its own (e.g. as an existential graph)."""
        sids, tids, cids = set(shape_ids), set(text_ids), set(connection_ids)
        out = self.model_copy(deep=True)
        out.shapes = [s for s in out.shapes if s.id in sids]
        for s in out.shapes:
            if s.parent_id not in sids:
                s.parent_id = None
        out.texts = [t for t in out.texts if t.id in tids]
        for t in out.texts:
            if t.inside_shape_id not in sids:
                t.inside_shape_id = None
        out.connections = [c for c in out.connections if c.id in cids]
        keep = sids | tids | cids
        out.relations = [r for r in out.relations if r.subject in keep and r.object in keep]
        out.diagrams, out.text_blocks, out.vlm_readings, out.eg, out.trace = [], [], [], None, []
        return out

    def diagram_part(self, d: dict[str, Any]) -> "DiagramGraph":
        """The part that is one diagram (``d``: an entry of :attr:`diagrams`, which lists its ids)."""
        return self.part(d.get("shape_ids", []), d.get("text_ids", []), d.get("connection_ids", []))

    # --------------------------------------------------------------- moving and joining
    def shift(self, dx: float, dy: float) -> None:
        """Move every element by ``(dx, dy)`` pixels, in place.

        A graph read from a crop of the page has the crop's coordinates; shifting it by the crop's
        top-left corner puts it back on the page.
        """

        def moved(p: Point) -> Point:
            """The point moved by the offset."""
            return (p[0] + dx, p[1] + dy)

        for s in self.shapes:
            s.bbox = BBox(x=s.bbox.x + dx, y=s.bbox.y + dy, w=s.bbox.w, h=s.bbox.h)
            s.polygon = [moved(p) for p in s.polygon]
        for t in self.texts:
            t.bbox = BBox(x=t.bbox.x + dx, y=t.bbox.y + dy, w=t.bbox.w, h=t.bbox.h)
        for c in self.connections:
            c.path = [moved(p) for p in c.path]
            for ep in c.endpoints:
                ep.point = moved(ep.point)

    def scale_by(self, k: float) -> None:
        """Multiply every coordinate by ``k``, in place (a graph drawn on an enlarged picture)."""

        def scaled(p: Point) -> Point:
            """The point scaled."""
            return (p[0] * k, p[1] * k)

        for s in self.shapes:
            s.bbox = BBox(x=s.bbox.x * k, y=s.bbox.y * k, w=s.bbox.w * k, h=s.bbox.h * k)
            s.polygon = [scaled(p) for p in s.polygon]
        for t in self.texts:
            t.bbox = BBox(x=t.bbox.x * k, y=t.bbox.y * k, w=t.bbox.w * k, h=t.bbox.h * k)
        for c in self.connections:
            c.path = [scaled(p) for p in c.path]
            for ep in c.endpoints:
                ep.point = scaled(ep.point)

    def absorb(self, other: "DiagramGraph") -> dict[str, str]:
        """Add a copy of another graph's shapes, texts and connections, with fresh ids.

        Used to join the readings of several crops into one graph: each crop's model numbers its
        items from 1, so every item gets the next free id here and every reference inside the copy
        (parents, labels, line ends) follows it. ``other`` is not changed. Returns old id -> new id.
        """
        part = other.model_copy(deep=True)
        prefixes = (("S", part.shapes), ("T", part.texts), ("C", part.connections))
        new_ids = {item.id: self.next_id(prefix) for prefix, items in prefixes for item in items}
        part._rename_references(new_ids)
        for _, items in prefixes:
            for item in items:
                item.id = new_ids[item.id]
        self.shapes += part.shapes
        self.texts += part.texts
        self.connections += part.connections
        return new_ids

    # --------------------------------------------------------------- id utils
    def next_id(self, prefix: str) -> str:
        """Fresh id, never reusing a number (ids of removed elements may still be referenced).
        ``renumber()`` compacts them at the end of an analysis."""
        nums = [int(x.id[len(prefix):]) for x in (*self.shapes, *self.connections, *self.texts) if x.id.startswith(prefix) and x.id[len(prefix):].isdigit()]
        self._id_floor[prefix] = max([self._id_floor.get(prefix, 0), *nums]) + 1
        return f"{prefix}{self._id_floor[prefix]}"

    def renumber(self) -> None:
        """Give stable, compact ids (S1.., C1.., T1..) ordered top-to-bottom, left-to-right."""
        smap = _reading_order_ids(self.shapes, "S")
        tmap = _reading_order_ids(self.texts, "T")
        cmap = _reading_order_ids(self.connections, "C")
        self._rename_references({**smap, **tmap, **cmap})
        for s in self.shapes:
            s.id = smap[s.id]
        for t in self.texts:
            t.id = tmap[t.id]
        for c in self.connections:
            c.id = cmap[c.id]
        self._id_floor = {}
        self.shapes.sort(key=lambda s: int(s.id[1:]))
        self.texts.sort(key=lambda t: int(t.id[1:]))
        self.connections.sort(key=lambda c: int(c.id[1:]))

    def _rename_references(self, new_ids: dict[str, str]) -> None:
        """Point every cross-reference (parents, texts, line ends, relations) at the new ids."""

        def m(x):
            """The new id of ``x`` (unchanged when it has none)."""
            return new_ids.get(x, x) if x else x

        for s in self.shapes:
            s.parent_id = m(s.parent_id)
            s.text_inside = [m(x) for x in s.text_inside]
            s.text_near = [m(x) for x in s.text_near]
        for t in self.texts:
            t.inside_shape_id = m(t.inside_shape_id)
            t.near_shape_ids = [m(x) for x in t.near_shape_ids]
            t.connection_id = m(t.connection_id)
        for c in self.connections:
            c.crosses = [m(x) for x in c.crosses]
            c.label_ids = [m(x) for x in c.label_ids]
            for ep in c.endpoints:
                ep.shape_id = m(ep.shape_id)
                ep.text_id = m(ep.text_id)
        for r in self.relations:
            r.subject = m(r.subject)
            r.object = m(r.object)
            r.via = m(r.via)

    # ------------------------------------------------------------------- I/O
    def to_json(self, include_trace: bool = True, indent: int | None = 2) -> str:
        """The graph as JSON, with or without the agents' trace."""
        exclude = None if include_trace else {"trace"}
        return self.model_dump_json(indent=indent, exclude=exclude)

    @classmethod
    def from_json(cls, data: str | bytes | dict) -> "DiagramGraph":
        """A graph from JSON text or an already parsed dict."""
        if isinstance(data, dict):
            return cls.model_validate(data)
        return cls.model_validate(json.loads(data))

    def stats(self) -> dict[str, Any]:
        """Counts for reports and the planner: shapes by type, texts read, relations, nesting depth."""
        by_type: dict[str, int] = {}
        for s in self.shapes:
            by_type[s.type.value] = by_type.get(s.type.value, 0) + 1
        return {
            "shapes": len(self.shapes),
            "shape_types": by_type,
            "connections": len(self.connections),
            "texts": len(self.texts),
            "texts_read": sum(1 for t in self.texts if t.text),
            "relations": len(self.relations),
            "max_depth": max((s.depth for s in self.shapes), default=0),
        }


ROW_HEIGHT_PX = 40  # items whose tops are this close count as one row when numbering


def _reading_order_ids(items: list, prefix: str) -> dict[str, str]:
    """Old id -> new id, numbering the items row by row (tops within a row height), left to right."""
    ordered = sorted(items, key=lambda it: (round(it.bbox.y / ROW_HEIGHT_PX), it.bbox.x))
    return {it.id: f"{prefix}{i}" for i, it in enumerate(ordered, 1)}
