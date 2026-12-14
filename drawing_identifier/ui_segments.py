"""The Analyse tab's diagram view: each diagram's segments, clickable, linked to their detection.

A *segment* is one detection inside a diagram: a shape (S#), a line or arrow (C#), or a text (T#),
with the same ids and colours as on the Detections view. The Diagrams tab draws them on the
diagram's crop; clicking one on the picture (or its name in the list beside it) goes to that
detection: the Detections tab opens with it pointed out on the page and its details below.

Everything here is plain Python on the analysis graph, so it is tested without a browser; the
Gradio wiring is in :mod:`drawing_identifier.ui`.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .agents.scope import UNREAD_KEY
from .export.render import render_overlay
from .schema import Connection, DiagramGraph, Shape, TextItem

MIN_TOLERANCE = 8.0  # px: a click this close to a line or an outline picks it
TOLERANCE_SHARE = 0.02  # ... or this share of the crop's longer side, when larger
TEXT_CHARS = 24  # characters of a reading shown in a segment's name


# ----------------------------------------------------------------------------- listing
def segment_ids(d: dict) -> list[str]:
    """The ids of a diagram's segments: its shapes, then its lines, then its texts."""
    return [*d.get("shape_ids", []), *d.get("connection_ids", []), *d.get("text_ids", [])]


def segment_label(g: DiagramGraph, ref: str) -> str:
    """A segment's name as listed: its id, what it is and, for a text, what was read."""
    s, c, t = g.shape(ref), g.connection(ref), g.text(ref)
    if s is not None:
        return f"{s.id} · {s.type.value}"
    if c is not None:
        return f"{c.id} · {_line_kind(c)}"
    if t is not None:
        return f"{t.id} · “{t.text[:TEXT_CHARS]}”" if t.text else f"{t.id} · text (not read)"
    return ref


def diagram_segments(g: DiagramGraph, d: dict) -> list[tuple[str, str]]:
    """``(name, id)`` for each segment of the diagram still in the graph (a radio list's choices)."""
    return [(segment_label(g, ref), ref) for ref in segment_ids(d) if _item(g, ref) is not None]


def _item(g: DiagramGraph, ref: str) -> Shape | Connection | TextItem | None:
    """The shape, line or text with this id (None when there is none)."""
    return g.shape(ref) or g.connection(ref) or g.text(ref)


def _line_kind(c: Connection) -> str:
    """"heavy line", "arrow"...: the line's type, with "heavy" for a line of identity."""
    return ("heavy " if c.heavy else "") + c.type.value.replace("_", " ")


# ----------------------------------------------------------------------------- clicking
def segment_at(g: DiagramGraph, d: dict, x: float, y: float) -> str | None:
    """The segment under a click at ``(x, y)`` in the diagram's crop (page pixels: divide a click
    on the enlarged picture by :func:`view_zoom` first); None when nothing is there.

    The click is moved onto the page first (the crop starts at the diagram box's corner). Every
    segment under the click is a candidate: a text whose box holds it, a line or an outline that
    passes within the tolerance, a shape whose inside holds it. The smallest of them wins (a
    line or an outline counts as the thin band round it), so a word written on a line or in an
    oval beats the oval, a line drawn across a big text box beats the box, and on empty paper the
    innermost of nested outlines is picked.
    """
    x0, y0, x1, y1 = d["bbox"]
    px, py = x + x0, y + y0
    tol = max(MIN_TOLERANCE, TOLERANCE_SHARE * max(x1 - x0, y1 - y0))
    hits: list[tuple[float, str]] = []  # (size of what was hit, id)
    for ref in segment_ids(d):
        size = _hit_size(_item(g, ref), px, py, tol)
        if size is not None:
            hits.append((size, ref))
    return min(hits)[1] if hits else None


def _hit_size(item: Shape | Connection | TextItem | None, px: float, py: float, tol: float) -> float | None:
    """How big the clicked part of ``item`` is (an area in px²), or None when the click misses it."""
    if isinstance(item, TextItem):
        if _box_distance(item.bbox.xyxy, px, py) <= tol / 2:
            return (item.bbox.w + tol) * (item.bbox.h + tol)
    elif isinstance(item, Connection):
        path = item.path or [ep.point for ep in item.endpoints]
        if _path_distance(path, px, py) <= tol:
            return _path_length(path) * 2 * tol + tol * tol
    elif isinstance(item, Shape):
        dist, inside, perimeter, area = _outline(item, px, py)
        if dist <= tol:
            return perimeter * 2 * tol
        if inside:
            return area
    return None


def _box_distance(xyxy, px: float, py: float) -> float:
    """Distance from a point to a box (0 inside it)."""
    x0, y0, x1, y1 = xyxy
    return math.hypot(max(x0 - px, 0.0, px - x1), max(y0 - py, 0.0, py - y1))


def _path_distance(path, px: float, py: float) -> float:
    """Distance from a point to a polyline (to the point itself when the path is a single point)."""
    pts = [(float(p[0]), float(p[1])) for p in path]
    if not pts:
        return math.inf
    if len(pts) == 1:
        return math.hypot(px - pts[0][0], py - pts[0][1])
    return min(_segment_distance(a, b, px, py) for a, b in zip(pts, pts[1:]))


def _segment_distance(a, b, px: float, py: float) -> float:
    """Distance from a point to the straight segment ``a``-``b``."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = dx * dx + dy * dy
    u = 0.0 if n == 0 else max(0.0, min(1.0, ((px - a[0]) * dx + (py - a[1]) * dy) / n))
    return math.hypot(px - (a[0] + u * dx), py - (a[1] + u * dy))


def _path_length(path) -> float:
    """The length of a polyline in pixels."""
    return sum(math.dist(a, b) for a, b in zip(path, path[1:]))


def _outline(s: Shape, px: float, py: float) -> tuple[float, bool, float, float]:
    """Distance from a point to the shape's outline, whether the point is inside it, and the
    outline's length and enclosed area.

    The traced outline when there is one, else the box (shapes a VLM added have only a box).
    """
    if len(s.polygon) >= 3:
        pts = np.asarray(s.polygon, np.float32).reshape(-1, 1, 2)
        signed = cv2.pointPolygonTest(pts, (float(px), float(py)), True)
        return abs(signed), signed >= 0, cv2.arcLength(pts, True), abs(cv2.contourArea(pts))
    x0, y0, x1, y1 = s.bbox.xyxy
    inside = x0 <= px <= x1 and y0 <= py <= y1
    edge = min(px - x0, x1 - px, py - y0, y1 - py) if inside else _box_distance((x0, y0, x1, y1), px, py)
    return abs(edge), inside, 2 * (s.bbox.w + s.bbox.h), s.bbox.area


# ----------------------------------------------------------------------------- pictures
VIEW_SIDE = 900  # px: a diagram's picture is enlarged until its longer side is about this long ...
MAX_ZOOM = 4.0  # ... but never more than this


def view_zoom(d: dict) -> float:
    """How much a diagram's picture is enlarged on screen (1 = page pixels).

    Small diagrams, and every diagram of a low-resolution page, are enlarged so their labels and
    lines can be told apart and clicked; large ones are shown as they are. The click handler divides
    the click's position by the same factor.
    """
    x0, y0, x1, y1 = d["bbox"]
    side = max(1, x1 - x0, y1 - y0)
    return max(1.0, min(MAX_ZOOM, VIEW_SIDE / side))


def diagram_view(image_bgr: np.ndarray, g: DiagramGraph, d: dict, selected: str | None = None) -> np.ndarray:
    """The diagram's crop (RGB), enlarged by :func:`view_zoom`, with its segments drawn and numbered
    and the selected one pointed out.

    The graph is moved and scaled onto the enlarged crop (a copy: the analysis is not changed);
    its shapes keep their order, so each keeps the colour it has on the page.
    """
    x0, y0, x1, y1 = (int(v) for v in d["bbox"])
    k = view_zoom(d)
    crop = image_bgr[y0:y1, x0:x1]
    if k > 1.0:
        crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    local = g.model_copy(deep=True)
    local.shift(-x0, -y0)
    local.scale_by(k)
    out = render_overlay(crop, local, only=set(segment_ids(d)), highlight=selected)
    return np.ascontiguousarray(out[:, :, ::-1])


def page_view(image_bgr: np.ndarray, g: DiagramGraph, selected: str | None = None) -> np.ndarray:
    """The Detections view (RGB): every detection, the selected one pointed out."""
    return np.ascontiguousarray(render_overlay(image_bgr, g, highlight=selected)[:, :, ::-1])


# ----------------------------------------------------------------------------- details
def detection_markdown(g: DiagramGraph, ref: str, diagram: str | None = None) -> str:
    """The details of one detection, for the panel under the Detections view."""
    s, c, t = g.shape(ref), g.connection(ref), g.text(ref)
    if s is not None:
        head, rows = f"{s.id} · {s.type.value}", _shape_rows(g, s)
    elif c is not None:
        head, rows = f"{c.id} · {_line_kind(c)}", _connection_rows(g, c)
    elif t is not None:
        head, rows = f"{t.id} · text", _text_rows(g, t)
    else:
        return f"Detection `{ref}` is not in this analysis any more."
    where = f" in diagram **{diagram}**" if diagram else ""
    lines = [f"### 🔎 {head}", f"Pointed out in magenta on the page{where}.", ""]
    lines += [f"- **{k}:** {v}" for k, v in rows if v not in (None, "", [])]
    return "\n".join(lines)


def _name(g: DiagramGraph, ref: str | None) -> str:
    """An id with what it is: "S3 (ellipse)", "T5 “loves”"."""
    if not ref:
        return ""
    s, t = g.shape(ref), g.text(ref)
    if s is not None:
        return f"{ref} ({s.type.value})"
    if t is not None:
        return f"{ref} “{t.text}”" if t.text else f"{ref} (not read)"
    return ref


def _names(g: DiagramGraph, refs: list[str]) -> str:
    """Several ids with what they are, comma separated."""
    return ", ".join(_name(g, r) for r in refs)


def _found_by(item: Any) -> str:
    """The confidence and the agents or engines that found or confirmed the detection."""
    by = ", ".join(item.source) if item.source else "the geometry"
    return f"{item.confidence:.2f} (found by {by})"


def _box(item: Any) -> str:
    """The detection's box on the working page, in pixels."""
    x0, y0, x1, y1 = (int(round(v)) for v in item.bbox.xyxy)
    return f"({x0}, {y0})–({x1}, {y1}), {x1 - x0}×{y1 - y0} px"


def _shape_rows(g: DiagramGraph, s: Shape) -> list[tuple[str, Any]]:
    """What a shape is, where it sits, what it holds and what touches it."""
    lines = [c.id for c in g.connections if s.id in c.attached_ids() or s.id in c.crosses]
    return [
        ("Confidence", _found_by(s)),
        ("Inside", f"{_name(g, s.parent_id)} (depth {s.depth})" if s.parent_id else "nothing: on the sheet (depth 0)"),
        ("Contains", _names(g, [x.id for x in g.children(s.id)])),
        ("Text inside", _names(g, s.text_inside)),
        ("Text near it", _names(g, s.text_near)),
        ("Lines touching or crossing it", ", ".join(lines)),
        ("Crossed out", "yes" if s.crossed_out else None),
        ("Was", s.attributes.get("previous_type") or s.attributes.get("cv_type")),
        ("Box", _box(s)),
    ]


def _connection_rows(g: DiagramGraph, c: Connection) -> list[tuple[str, Any]]:
    """What a line joins, what it crosses and what labels it."""
    ends = []
    for i, ep in enumerate(c.endpoints, 1):
        what = _name(g, ep.text_id or ep.shape_id) or "nothing (a loose end)"
        ends.append(f"end {i}: {what}" + (" ▶ arrow head" if ep.is_head else ""))
    length = _path_length(c.path)
    return [
        ("Ends", "; ".join(ends)),
        ("Crosses", _names(g, c.crosses)),
        ("Labels", _names(g, c.label_ids)),
        ("Confidence", _found_by(c)),
        ("Path", f"{len(c.path)} points, {length:.0f} px long" if c.path else None),
    ]


def _text_rows(g: DiagramGraph, t: TextItem) -> list[tuple[str, Any]]:
    """What a text says (and how it was read), and where it is written."""
    return [
        ("Reading", _reading(t)),
        ("Engines", _engines(t)),
        ("Written", _placement(g, t)),
        ("Crossed out", "yes" if t.crossed_out else None),
        ("Box", _box(t)),
    ]


def _reading(t: TextItem) -> str:
    """The text read, with its confidence, or why it was not read."""
    if t.text:
        return f"“{t.text}” · {_found_by(t)}"
    if t.attributes.get(UNREAD_KEY):
        return f"*not read*: {t.attributes[UNREAD_KEY]}"
    return "*not read* (no text reader, or no engine could read it)"


def _engines(t: TextItem) -> str | None:
    """How the consensus settled the reading (when the consensus cascade read it)."""
    cons = t.attributes.get("consensus")
    if not isinstance(cons, dict):
        return None
    status = cons.get("status", "?")
    agree = cons.get("agreement")
    who = ", ".join(cons.get("supporters") or [])
    return f"{status}" + (f", agreement {agree:.0%}" if isinstance(agree, (int, float)) else "") + (f", agreed by {who}" if who else "")


def _placement(g: DiagramGraph, t: TextItem) -> str:
    """Inside / near which shape, or on which line, the text is written."""
    if t.inside_shape_id:
        return f"inside {_name(g, t.inside_shape_id)}"
    if t.connection_id:
        return f"on line {t.connection_id}"
    if t.near_shape_ids:
        return f"near {_names(g, t.near_shape_ids)}"
    return "free on the page"
