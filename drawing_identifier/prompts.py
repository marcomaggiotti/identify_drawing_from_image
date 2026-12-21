"""Prompts and the compact JSON format exchanged with VLMs.

The same format is used (a) by the VLM analyst agent at inference time and
(b) as the target of the synthetic fine-tuning dataset, so a local VLM
fine-tuned with ``drawid finetune-vlm`` answers exactly what the agent expects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

from .schema import (
    BBox,
    Connection,
    ConnectionType,
    DiagramGraph,
    Endpoint,
    Shape,
    ShapeType,
    TextItem,
    TextPlacement,
)

SHAPE_TYPES = [t.value for t in ShapeType if t not in (ShapeType.UNKNOWN,)]

SYSTEM_PROMPT = (
    "You are an expert at reading hand-drawn diagrams in scanned manuscripts and notebooks "
    "(logic graphs, existential graphs, Venn/Euler diagrams, flowcharts, sketches). "
    "You are precise, you never invent elements that are not visible, and you answer with strict JSON."
)

ANALYSIS_PROMPT = """Analyse the hand drawing in this image.

Identify:
1. every closed hand-drawn SHAPE (type one of: {types}), its bounding box and which shape directly contains it (nesting);
2. every TEXT written inside or near a shape (also labels on lines). Transcribe it exactly, keep single letters and subscripts (e.g. "r", "A1", "loves");
3. every CONNECTION: a drawn line or arrow joining shapes/texts (heavy lines of identity count). Give the ids of what each end touches.

Coordinates: {coords}
Ignore paragraphs of running prose unless they are inside/next to a shape; ignore ruled paper lines and page borders.

Return ONLY this JSON:
{{"is_drawing": true,
 "shapes": [{{"id": "S1", "type": "ellipse", "bbox": [120, 80, 460, 300], "parent": null, "crossed_out": false}}],
 "texts": [{{"id": "T1", "text": "loves", "bbox": [200, 150, 290, 190], "inside": "S1", "near": [], "crossed_out": false}}],
 "connections": [{{"id": "C1", "type": "line", "heavy": true, "ends": ["T1", "S2"], "path": [[290, 170], [520, 175]]}}],
 "summary": "one sentence describing the diagram"}}
The numbers above are only an example of the format: use the real ones for this image."""


COORDS = {
    "xyxy_1000": "bbox = [x0, y0, x1, y1] as integers normalised to 0-1000 of the image width/height; path points are [x, y] on the same scale.",
    "yxyx_1000": "bbox = [y0, x0, y1, x1] as integers normalised to 0-1000 of the image height/width; path points are [y, x] on the same scale.",
    "xyxy_pixels": "bbox = [x0, y0, x1, y1] in pixels of the image you are given; path points are [x, y] pixels.",
}


def analysis_prompt(bbox_format: str = "xyxy_1000") -> str:
    """The analysis request; the JSON example keeps xyxy order, the text states the coordinate convention."""
    return ANALYSIS_PROMPT.format(types=", ".join(SHAPE_TYPES), coords=COORDS.get(bbox_format, COORDS["xyxy_1000"]))


PAGE_SURVEY_PROMPT = """This is a handwritten manuscript page: everything on it is written or drawn by hand.
Survey what it contains, as shares of the written area: running prose, diagrams (shapes, ovals, boxes, lines,
arrows with words in or near them), formulas / symbolic notation, and free drawings or sketches.
Shares are numbers between 0 and 1 that add up to 1. diagram_kinds uses words from: existential graph,
flowchart, tree, table, geometric figure, other.
Return ONLY JSON in this format (the values are an example; give the ones for this page):
{"contents": {"prose": 0.6, "diagram": 0.3, "formula": 0.1, "drawing": 0.0},
 "diagram_kinds": ["existential graph"], "n_diagrams": 2, "description": "Notes on relatives with two existential graphs."}"""

ORIENTATION_PROMPT = """These {n} images are the same page rotated by different angles (labelled 1..{n} in order).
In which one is the handwriting upright and readable left-to-right?
Return ONLY JSON, for example {{"upright": 1, "confidence": 0.8}} (upright is a number from 1 to {n})."""

TEXT_READ_PROMPT = """Each of the {n} images is a crop of handwritten text from a scanned manuscript (crop ids: {ids}, in order).
Transcribe each crop exactly as written (keep math symbols, single letters, subscripts as e.g. A1, primes as A').
If a word is struck through, still transcribe it and mark crossed_out. If a crop has no text, use "".
Return ONLY JSON: {{"items": [{{"id": "<crop id>", "text": "...", "crossed_out": false, "confidence": 0.0-1.0}}]}}"""

VERIFY_PROMPT = """You are checking an automatic analysis of a hand drawing.
Image 1: the original drawing. Image 2: the same drawing with the detections overlaid:
shapes are outlined and labelled S<n>, connections are drawn as polylines labelled C<n>, texts are boxed and labelled T<n>.

Current analysis (JSON):
{analysis}

Coordinates, in the analysis above and in your answer: {coords}

Find mistakes and return ONLY a JSON object (no comments) with these keys; use [] or {{}} when nothing changes:
- "remove_shapes": ids of detections that are not real shapes (letters, page border...), e.g. ["S3"]
- "retype_shapes": wrong shape types, e.g. {{"S2": "rectangle"}}
- "add_shapes": clearly visible shapes that were missed, e.g. [{{"type": "ellipse", "bbox": [x0, y0, x1, y1]}}] in those coordinates
- "text_corrections": wrong or missing transcriptions, e.g. {{"T4": "loves"}}
- "remove_texts": e.g. ["T9"]
- "remove_connections": e.g. ["C2"]
- "add_connections": e.g. [{{"ends": ["T1", "S2"], "type": "line"}}]
- "rerun": optionally ["shapes"] if many shapes were missed, ["text_reader"] if most text is wrong
- "is_complete": true when the analysis is essentially right, otherwise false
- "issues": short description of each problem
- "summary": one or two sentences describing what the diagram shows
Example: {{"remove_shapes": [], "retype_shapes": {{}}, "add_shapes": [], "text_corrections": {{}}, "remove_texts": [], "remove_connections": [], "add_connections": [], "rerun": [], "is_complete": true, "issues": [], "summary": "..."}}"""

DIAGRAM_CHECK_PROMPT = """You are checking how a program read ONE hand-drawn diagram (often a Peirce existential graph).
The image has two halves. LEFT: the diagram as drawn. RIGHT: the same diagram with what the program found:
shapes outlined and labelled S<n>, lines labelled C<n>, words boxed and labelled T<n>.

What the program found:
{reading}

In an existential graph each oval (a "cut") means NOT, a word is a predicate, a heavy line is a line of identity
(a thing: "something"), and things written side by side on the same area are joined by AND.
EGIF notation: ~[ ... ] is a cut, (word x) a predicate on the line x, [*x] introduces the line x,
e.g. ~[ [*x] (man x) ~[ (mortal x) ] ] means "every man is mortal".

Look at the LEFT half carefully: describe everything you can see in this one diagram, then compare it with the
program's reading. Return ONLY a JSON object with these keys:
- "kind": what the diagram is: "existential graph", "Euler/Venn diagram", "flowchart", "tree", "table", "sketch" or "other"
- "observations": every fact you can see, one short sentence each: each oval or box and what is written inside it,
  which shape is inside which, each line and the words or shapes at its two ends, lines crossing an oval, words
  outside every shape, anything crossed out, unclear or hard to read
- "verdict": "correct", "partly" or "wrong" (is the program's reading of this diagram right?)
- "cuts": how many ovals / closed curves you see in the diagram (a number)
- "words": every word written inside or next to the diagram, as you read them, e.g. ["man", "wounded"]
- "missing": what the program missed, e.g. ["the inner oval round 'mortal'"]
- "wrong": what the program found that is not there or is wrong, e.g. ["S4 is a letter, not an oval", "C2 is part of S1"]
- "misread": words the program read wrongly or did not read, e.g. {{"T5": "man"}}
- "egif": your own reading of the diagram in EGIF ("" if it is not an existential graph)
- "comment": one sentence on what the diagram says
Example: {{"kind": "existential graph", "observations": ["one oval holds the word 'mortal'", "a heavy line joins 'man' to the oval"], "verdict": "partly", "cuts": 2, "words": ["man", "mortal"], "missing": [], "wrong": ["C2 is part of S1"], "misread": {{"T3": "mortal"}}, "egif": "~[ [*x] (man x) ~[ (mortal x) ] ]", "comment": "Every man is mortal."}}"""


def diagram_check_prompt(reading: str) -> str:
    """The prompt asking a VLM to check the program's reading of one diagram (see ``agents/check.py``)."""
    return DIAGRAM_CHECK_PROMPT.format(reading=reading)


PLANNER_PROMPT = """You coordinate a team of agents that analyse a hand drawing.
Goal: find every shape (and its type), how shapes are nested/connected, and what is written inside and near them.

Agents you can call, as tools (only those marked [ready] can run now; [done] ones already gave their results):
{agents}

Current state:
{state}

Recent history:
{history}

Choose the next tool to call, or "finish" when the analysis is complete and verified.
Set "params" only to settings the tool lists (leave it empty to use its defaults).
Return ONLY JSON: {{"action": "<tool name or finish>", "params": {{}}, "reason": "short"}}"""


# ----------------------------------------------------------------- coordinates
def verify_prompt(analysis: str, bbox_format: str = "xyxy_1000") -> str:
    """The verifier's request, stating the coordinates the analysis is shown in and the answer must use."""
    return VERIFY_PROMPT.format(analysis=analysis, coords=COORDS.get(bbox_format, COORDS["xyxy_1000"]))


def to_model_point(x: float, y: float, w: int, h: int, fmt: str = "xyxy_1000", sent: tuple[int, int] | None = None) -> list[int]:
    """A page pixel point in a model's coordinates: the inverse of :func:`from_model_point`."""
    sx, sy = _scale_for(fmt, w, h, sent)
    a, b = int(round(x / sx)), int(round(y / sy))
    return [b, a] if fmt == "yxyx_1000" else [a, b]


def to_model_box(b: BBox, w: int, h: int, fmt: str = "xyxy_1000", sent: tuple[int, int] | None = None) -> list[int]:
    """A page pixel box in a model's coordinates: the inverse of :func:`from_model_box`."""
    x0, y0, x1, y1 = b.xyxy
    (ax, ay), (bx, by) = to_model_point(x0, y0, w, h, "xyxy_1000" if fmt == "yxyx_1000" else fmt, sent), to_model_point(
        x1, y1, w, h, "xyxy_1000" if fmt == "yxyx_1000" else fmt, sent
    )
    return [ay, ax, by, bx] if fmt == "yxyx_1000" else [ax, ay, bx, by]


def to_norm_box(b: BBox, w: int, h: int) -> list[int]:
    """Convert a pixel box to the 0-1000 coordinates the prompts use, independent of the image size."""
    x0, y0, x1, y1 = b.xyxy
    return [
        int(round(1000 * x0 / max(w, 1))),
        int(round(1000 * y0 / max(h, 1))),
        int(round(1000 * x1 / max(w, 1))),
        int(round(1000 * y1 / max(h, 1))),
    ]


def _scale_for(fmt: str, w: int, h: int, sent: tuple[int, int] | None) -> tuple[float, float]:
    """Multipliers from the model's coordinate space to analysis-image pixels."""
    if fmt == "xyxy_pixels":
        if sent and sent[0] and sent[1]:
            return w / float(sent[0]), h / float(sent[1])  # the model saw a resized copy
        return 1.0, 1.0
    return w / 1000.0, h / 1000.0


def from_model_point(p: Any, w: int, h: int, fmt: str = "xyxy_1000", sent: tuple[int, int] | None = None) -> tuple[float, float] | None:
    """Convert a point from a model answer to pixels, following the model's coordinate format; None when the
    value is not a point."""
    try:
        a, b = float(p[0]), float(p[1])
    except Exception:
        return None
    x, y = (b, a) if fmt == "yxyx_1000" else (a, b)
    sx, sy = _scale_for(fmt, w, h, sent)
    return (min(max(0.0, x * sx), w), min(max(0.0, y * sy), h))


def from_model_box(box: Any, w: int, h: int, fmt: str = "xyxy_1000", sent: tuple[int, int] | None = None) -> BBox | None:
    """Convert a box from a model answer to a pixel BBox. Handles the 0-1000, 0-1, (y, x) and pixel formats
    models answer in, and returns None when the value is not four numbers or the box is empty."""
    try:
        vals = [float(v) for v in box][:4]
    except Exception:
        return None
    if len(vals) != 4:
        return None
    if fmt == "yxyx_1000":
        y0, x0, y1, x1 = vals
    else:
        x0, y0, x1, y1 = vals
    if fmt != "xyxy_pixels" and max(vals) <= 1.0:
        # tolerate models that answer 0..1 fractions
        x0, y0, x1, y1 = x0 * 1000, y0 * 1000, x1 * 1000, y1 * 1000
    sx, sy = _scale_for(fmt, w, h, sent)
    x0, x1, y0, y1 = x0 * sx, x1 * sx, y0 * sy, y1 * sy
    b = BBox.from_xyxy(max(0, x0), max(0, y0), min(w, x1), min(h, y1))
    return b if b.w > 1 and b.h > 1 else None


def ref_id(v: Any) -> str | None:
    """Element reference from a model answer (ids may come back as ints)."""
    if v is None or v is False or isinstance(v, (dict, list)):
        return None
    s = str(v).strip()
    return s or None


def as_bool(v: Any, default: bool | None = False) -> bool | None:
    """A yes/no from a model answer (true/false, yes/no, 1/0 in any form); ``default`` when absent."""
    if isinstance(v, bool):
        return v
    if v is None:
        return default
    t = str(v).strip().lower()
    if t in ("true", "yes", "y", "1"):
        return True
    if t in ("false", "no", "n", "0", ""):
        return False if t else default
    return default


def bbox_polygon(b: BBox, shape_type: ShapeType, n: int = 48) -> list[tuple[float, float]]:
    """Approximate outline for a shape known only by its bounding box."""
    cx, cy = b.center
    if shape_type in (ShapeType.ELLIPSE, ShapeType.CIRCLE, ShapeType.REGION, ShapeType.UNKNOWN, ShapeType.SCRIBBLE):
        return [
            (cx + b.w / 2 * math.cos(2 * math.pi * i / n), cy + b.h / 2 * math.sin(2 * math.pi * i / n))
            for i in range(n)
        ]
    x0, y0, x1, y1 = b.xyxy
    if shape_type == ShapeType.TRIANGLE:
        return [(cx, y0), (x1, y1), (x0, y1)]
    if shape_type == ShapeType.DIAMOND:
        return [(cx, y0), (x1, cy), (cx, y1), (x0, cy)]
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def parse_shape_type(value: Any) -> ShapeType:
    """A shape type from a model answer, accepting common synonyms (oval, cut, box...)."""
    v = str(value or "unknown").lower().strip().replace(" ", "_").replace("-", "_")
    aliases = {
        "oval": "ellipse",
        "cut": "ellipse",
        "square": "rectangle",
        "box": "rectangle",
        "rect": "rectangle",
        "roundrect": "rounded_rectangle",
        "rounded_rect": "rounded_rectangle",
        "rhombus": "diamond",
        "loop": "region",
        "closed_curve": "region",
        "blob": "region",
    }
    v = aliases.get(v, v)
    try:
        return ShapeType(v)
    except ValueError:
        return ShapeType.UNKNOWN


# ------------------------------------------------------------- graph <-> JSON
MODEL_CONFIDENCE = 0.6  # confidence given to items a VLM reported


def graph_to_vlm_target(
    g: DiagramGraph, w: int | None = None, h: int | None = None, max_path_points: int = 6,
    fmt: str = "xyxy_1000", sent: tuple[int, int] | None = None,
) -> dict:
    """The graph as the JSON a VLM is asked to answer with, e.g. as a fine-tuning target (boxes on a
    0-1000 grid) or to show the verifier what the analysis found (in that model's coordinates:
    ``fmt``, and ``sent``, the size of the image it sees, for pixel formats)."""
    w = w or g.image.width
    h = h or g.image.height
    box = lambda b: to_model_box(b, w, h, fmt, sent)  # noqa: E731 - one conversion for every item
    point = lambda x, y: to_model_point(x, y, w, h, fmt, sent)  # noqa: E731
    return {
        "is_drawing": True if g.is_drawing is None else g.is_drawing,
        "shapes": [_shape_target(s, box) for s in g.shapes],
        "texts": [_text_target(t, box) for t in g.texts],
        "connections": [_connection_target(c, point, max_path_points) for c in g.connections],
        "summary": g.summary or "",
    }


def _shape_target(s: Shape, box: Callable) -> dict:
    """One shape in the answer format (``box`` converts its box to the model's coordinates)."""
    return {"id": s.id, "type": s.type.value, "bbox": box(s.bbox), "parent": s.parent_id, "crossed_out": s.crossed_out}


def _text_target(t: TextItem, box: Callable) -> dict:
    """One text item in the answer format."""
    return {
        "id": t.id,
        "text": t.text or "",
        "bbox": box(t.bbox),
        "inside": t.inside_shape_id,
        "near": list(t.near_shape_ids),
        "crossed_out": t.crossed_out,
    }


def _connection_target(c: Connection, point: Callable, max_path_points: int) -> dict:
    """One connection in the answer format, its path thinned to at most ``max_path_points`` points."""
    pts = c.path or [ep.point for ep in c.endpoints]
    if len(pts) > max_path_points:
        step = (len(pts) - 1) / (max_path_points - 1)
        pts = [pts[round(i * step)] for i in range(max_path_points)]
    return {
        "id": c.id,
        "type": c.type.value,
        "heavy": c.heavy,
        "ends": [ep.text_id or ep.shape_id for ep in c.endpoints],
        "path": [point(x, y) for x, y in pts],
    }


@dataclass(frozen=True)
class ModelFrame:
    """How the model's coordinates map to the page: page size, box format, and the size of the
    image the model actually saw (needed for pixel formats)."""

    w: int
    h: int
    bbox_format: str
    sent_size: tuple[int, int] | None

    def box(self, raw: Any) -> BBox | None:
        """A model box in page pixels (None when it cannot be read)."""
        return from_model_box(raw, self.w, self.h, self.bbox_format, self.sent_size)

    def point(self, raw: Any) -> tuple[float, float] | None:
        """A model point in page pixels (None when it cannot be read)."""
        return from_model_point(raw, self.w, self.h, self.bbox_format, self.sent_size)


def parse_vlm_graph(
    data: dict,
    w: int,
    h: int,
    bbox_format: str = "xyxy_1000",
    source: str = "vlm",
    sent_size: tuple[int, int] | None = None,
) -> DiagramGraph:
    """Turn the model's JSON (see ANALYSIS_PROMPT) into a DiagramGraph in pixel coordinates.

    ``sent_size`` is the size of the image the model actually saw (needed for pixel bbox formats).
    Items the model reported badly (not an object, no readable box) are skipped, and references to
    shapes that do not exist are dropped.
    """
    g = DiagramGraph()
    g.image.width, g.image.height = w, h
    if not isinstance(data, dict):
        return g
    frame = ModelFrame(w, h, bbox_format, sent_size)
    g.is_drawing = as_bool(data.get("is_drawing"), None)
    g.summary = data.get("summary") or None
    g.shapes = _parsed(data.get("shapes"), lambda i, raw: _parse_shape(i, raw, frame, source))
    g.texts = _parsed(data.get("texts"), lambda i, raw: _parse_text(i, raw, frame, source))
    shape_ids = {s.id for s in g.shapes}
    text_ids = {t.id for t in g.texts}
    g.connections = _parsed(data.get("connections"), lambda i, raw: _parse_connection(i, raw, frame, source, (shape_ids, text_ids)))
    g.drop_dangling_references()
    return g


def _parsed(items: Any, parse) -> list:
    """``parse(number, item)`` for each dict in the list (numbered from 1), keeping what parses."""
    found = []
    for i, raw in enumerate(items or [], 1):
        if isinstance(raw, dict):
            item = parse(i, raw)
            if item is not None:
                found.append(item)
    return found


def _parse_shape(i: int, raw: dict, frame: ModelFrame, source: str) -> Shape | None:
    """One shape of the answer (its polygon drawn from the box and the type)."""
    b = frame.box(raw.get("bbox"))
    if b is None:
        return None
    shape_type = parse_shape_type(raw.get("type"))
    return Shape(
        id=str(raw.get("id") or f"S{i}"),
        type=shape_type,
        bbox=b,
        polygon=bbox_polygon(b, shape_type),
        confidence=MODEL_CONFIDENCE,
        parent_id=ref_id(raw.get("parent")),
        crossed_out=bool(as_bool(raw.get("crossed_out"), False)),
        source=[source],
    )


def _parse_text(i: int, raw: dict, frame: ModelFrame, source: str) -> TextItem | None:
    """One text item of the answer, placed inside / near the shapes the model named."""
    b = frame.box(raw.get("bbox"))
    if b is None:
        return None
    inside = ref_id(raw.get("inside"))
    near_raw = raw.get("near") or []
    near = [r for r in (ref_id(x) for x in (near_raw if isinstance(near_raw, list) else [near_raw])) if r]
    placement = TextPlacement.INSIDE if inside else (TextPlacement.NEAR if near else TextPlacement.FREE)
    return TextItem(
        id=str(raw.get("id") or f"T{i}"),
        text=str(raw.get("text") or "") or None,
        bbox=b,
        placement=placement,
        inside_shape_id=inside,
        near_shape_ids=near,
        crossed_out=bool(as_bool(raw.get("crossed_out"), False)),
        confidence=MODEL_CONFIDENCE,
        source=[source],
    )


def _parse_connection(i: int, raw: dict, frame: ModelFrame, source: str, known_ids: tuple[set, set]) -> Connection:
    """One connection of the answer; its first end sits at the start of the path, the others at its end."""
    path = [q for q in (frame.point(p) for p in raw.get("path") or []) if q is not None]
    ends_raw = raw.get("ends") or []
    ends = list(ends_raw) if isinstance(ends_raw, list) else []
    is_arrow = str(raw.get("type")) == "arrow"
    endpoints = [_endpoint(j, ref, path, known_ids, is_arrow and j == len(ends) - 1) for j, ref in enumerate(ends)]
    connection_type = ConnectionType.ARROW if str(raw.get("type", "line")).lower() == "arrow" else ConnectionType.LINE
    return Connection(
        id=str(raw.get("id") or f"C{i}"),
        type=connection_type,
        path=path,
        endpoints=endpoints,
        heavy=bool(as_bool(raw.get("heavy"), False)),
        confidence=MODEL_CONFIDENCE,
        source=[source],
    )


def _endpoint(j: int, ref: Any, path: list, known_ids: tuple[set, set], is_head: bool) -> Endpoint:
    """End ``j`` of a connection, attached to the shape or text it names (if it exists)."""
    shape_ids, text_ids = known_ids
    point = path[0] if (j == 0 and path) else (path[-1] if path else (0.0, 0.0))
    ref = ref_id(ref)
    return Endpoint(
        point=point,
        shape_id=ref if ref in shape_ids else None,
        text_id=ref if ref in text_ids else None,
        attachment="text" if ref in text_ids else ("boundary" if ref in shape_ids else "free"),
        is_head=is_head,
    )
