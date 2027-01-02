"""Spatial reasoning on a DiagramGraph: nesting, overlaps, text placement, line attachment."""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..schema import (
    DiagramGraph,
    Relation,
    RelationType,
    ShapeType,
    TextPlacement,
)
from .geometry import as_contour, polygon_area, rasterize_polygon, resample_polyline


CONTAINER_MIN_AREA_RATIO = 1.05  # a container must be at least this much larger than what it holds
OVERLAP_MIN_SHARE = 0.03  # of the smaller shape's area
OVERLAP_RASTER_SIDE = 700.0  # shapes are compared on a raster at most this many pixels across
MAX_NEAR_SHAPES = 3
CROSSED_OUT_DENSITY = 0.33  # ink share inside a shape above which it is scribbled over


def _shape_area(s) -> float:
    """The area of a shape's polygon, or of its box when it has no polygon."""
    return polygon_area(s.polygon) if len(s.polygon) >= 3 else s.bbox.area


def _ancestors(s, by_id: dict) -> list[str]:
    """The ids of a shape's containers, innermost first (stops on a cycle or a missing parent)."""
    found: list[str] = []
    p = s.parent_id
    while p and p not in found:
        found.append(p)
        p = by_id[p].parent_id if p in by_id else None
    return found


def compute_containment(g: DiagramGraph, min_inside: float = 0.92) -> None:
    """Direct parent of every shape = smallest shape that contains (almost) all of its outline."""
    shapes = sorted(g.shapes, key=_shape_area)
    contours = {s.id: as_contour(s.polygon) for s in shapes if len(s.polygon) >= 3}
    areas = {s.id: _shape_area(s) for s in shapes}
    for s in shapes:
        s.parent_id = _smallest_container(s, shapes, contours, areas, min_inside)
    by_id = {s.id: s for s in g.shapes}
    for s in g.shapes:
        s.depth = len(_ancestors(s, by_id))


def _smallest_container(s, shapes_by_area: list, contours: dict, areas: dict, min_inside: float) -> str | None:
    """The first (smallest) clearly larger shape holding ``min_inside`` of the outline of ``s``."""
    pts = s.polygon if len(s.polygon) >= 3 else [s.bbox.center]
    sample = pts[:: max(1, len(pts) // 40)]
    for cand in shapes_by_area:
        if cand.id == s.id or areas[cand.id] <= areas[s.id] * CONTAINER_MIN_AREA_RATIO or cand.id not in contours:
            continue
        c = contours[cand.id]
        inside = sum(cv2.pointPolygonTest(c, (float(x), float(y)), False) >= 0 for x, y in sample) / len(sample)
        if inside >= min_inside:
            return cand.id
    return None


def shape_pairs_overlap(g: DiagramGraph, sw: float) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """(overlapping pairs, touching pairs) among shapes not nested in each other.

    Two shapes overlap when their filled areas share more than a few percent of the smaller one;
    otherwise they touch when their outlines come within about two stroke widths.
    """
    masks = _filled_masks(g)
    by_id = {s.id: s for s in g.shapes}
    ancestors = {s.id: set(_ancestors(s, by_id)) for s in g.shapes}
    # densified outlines: simplified polygons have few vertices along long straight edges
    step = max(1.0, sw)
    dense = {s.id: resample_polyline(list(s.polygon) + [s.polygon[0]], step) for s in g.shapes if len(s.polygon) >= 3}
    trees = {sid: cKDTree(p) for sid, p in dense.items()}
    overlaps, touches = [], []
    for a, b in _side_by_side(list(masks), by_id, ancestors, sw):
        if _areas_overlap(masks[a], masks[b]):
            overlaps.append((a, b))
        elif _outlines_touch(trees[a], dense[b], sw):
            touches.append((a, b))
    return overlaps, touches


def _side_by_side(ids: list[str], by_id: dict, ancestors: dict[str, set], sw: float):
    """The pairs of shapes, each once, that can overlap or touch: neither inside the other, and
    their boxes, grown by three stroke widths, meeting."""
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            if a in ancestors[b] or b in ancestors[a]:
                continue
            if by_id[a].bbox.expand(3 * sw).iou(by_id[b].bbox.expand(3 * sw)) > 0:
                yield a, b


def _areas_overlap(mask_a: np.ndarray, mask_b: np.ndarray) -> bool:
    """Whether two filled areas share more than :data:`OVERLAP_MIN_SHARE` of the smaller one."""
    inter = np.logical_and(mask_a, mask_b).sum()
    smaller = min(mask_a.sum(), mask_b.sum())
    return bool(smaller and inter / smaller > OVERLAP_MIN_SHARE)


def _outlines_touch(tree_a: cKDTree, outline_b: np.ndarray, sw: float) -> bool:
    """Whether outline b comes within about two stroke widths of outline a (given as a KD-tree)."""
    d, _ = tree_a.query(outline_b, k=1)
    return bool(len(d)) and float(d.min()) <= 2.0 * sw + 1


def _filled_masks(g: DiagramGraph) -> dict[str, np.ndarray]:
    """Each shape's filled polygon on a small common raster."""
    width = max(1, g.image.width)
    height = max(1, g.image.height)
    scale = min(1.0, OVERLAP_RASTER_SIDE / max(width, height))
    size = (int(height * scale) + 2, int(width * scale) + 2)
    return {s.id: rasterize_polygon(s.polygon, size, scale=scale) for s in g.shapes if len(s.polygon) >= 3}


def place_texts(g: DiagramGraph, text_h: float, near_scale: float = 2.5) -> None:
    """inside = innermost shape containing the text centre; near = shapes whose outline is close.

    Scribbles are marks over a shape, not containers, so they never hold text."""
    contours = {s.id: as_contour(s.polygon) for s in g.shapes if len(s.polygon) >= 3 and s.type != ShapeType.SCRIBBLE}
    areas = {s.id: _shape_area(s) for s in g.shapes}
    for s in g.shapes:
        s.text_inside, s.text_near = [], []
    for t in g.texts:
        _place_text(t, contours, areas, near_scale * text_h)
    _list_texts_on_shapes(g)


def _place_text(t, contours: dict, areas: dict, near_distance: float) -> None:
    """Set the shape a text is inside, the (up to three, closest first) shapes it is near, and its placement."""
    cx, cy = t.bbox.center
    containing = [sid for sid, c in contours.items() if cv2.pointPolygonTest(c, (cx, cy), False) >= 0]
    t.inside_shape_id = min(containing, key=lambda sid: areas[sid]) if containing else None
    half = 0.5 * math.hypot(t.bbox.w, t.bbox.h)
    near = [sid for sid, c in contours.items() if sid not in containing and -cv2.pointPolygonTest(c, (cx, cy), True) - half <= near_distance]
    near.sort(key=lambda sid: -cv2.pointPolygonTest(contours[sid], (cx, cy), True))
    t.near_shape_ids = near[:MAX_NEAR_SHAPES]
    if t.placement != TextPlacement.ON_LINE or t.inside_shape_id:
        if t.inside_shape_id:
            t.placement = TextPlacement.INSIDE
        else:
            t.placement = TextPlacement.NEAR if t.near_shape_ids else TextPlacement.FREE


def _list_texts_on_shapes(g: DiagramGraph) -> None:
    """Fill each shape's ``text_inside`` / ``text_near`` from the texts' placement."""
    by_id = {s.id: s for s in g.shapes}
    for t in g.texts:
        if t.inside_shape_id in by_id:
            by_id[t.inside_shape_id].text_inside.append(t.id)
        for sid in t.near_shape_ids:
            if sid in by_id:
                by_id[sid].text_near.append(t.id)


WORD_AHEAD_LINES = 2.0  # a free line end takes a word straight ahead of it up to this many text heights away


def _box_distance(boxes: np.ndarray, px: float, py: float) -> np.ndarray:
    """Distance from a point to each box (0 inside)."""
    dx = np.maximum.reduce([boxes[:, 0] - px, np.zeros(len(boxes)), px - boxes[:, 2]])
    dy = np.maximum.reduce([boxes[:, 1] - py, np.zeros(len(boxes)), py - boxes[:, 3]])
    return np.hypot(dx, dy)


class _Attachments:
    """What a connector end can attach to: the shapes' outlines and the text boxes, with tolerances."""

    def __init__(self, g: DiagramGraph, sw: float, text_h: float, attach_scale: float):
        """Index the shapes' outlines, areas and boxes, and the text boxes."""
        self.sw = sw
        self.contours = {s.id: as_contour(s.polygon) for s in g.shapes if len(s.polygon) >= 3}
        self.areas = {s.id: _shape_area(s) for s in g.shapes}
        self.boxes = {s.id: s.bbox for s in g.shapes if s.id in self.contours}
        self.tolerance = attach_scale * sw + 2
        self.text_tolerance = max(self.tolerance, 0.6 * text_h)
        self.word_reach = WORD_AHEAD_LINES * text_h
        self.text_boxes = np.array([t.bbox.xyxy for t in g.texts], float).reshape(-1, 4)
        self.text_ids = [t.id for t in g.texts]

    def attach(self, ep) -> None:
        """Set what one end touches: a text label, a shape outline, a shape interior, or nothing."""
        px, py = ep.point
        text_id = self._nearest_text(px, py)
        near = [sid for sid, b in self.boxes.items() if b.contains_point((px, py), pad=self.tolerance)]
        on_outline = [sid for sid in near if abs(cv2.pointPolygonTest(self.contours[sid], (px, py), True)) <= self.tolerance]
        inside = [sid for sid in near if cv2.pointPolygonTest(self.contours[sid], (px, py), False) >= 0]
        ep.text_id = text_id
        if on_outline:
            ep.shape_id = min(on_outline, key=lambda sid: self.areas[sid])
            ep.attachment = "text" if text_id else "boundary"
        elif inside:
            ep.shape_id = min(inside, key=lambda sid: self.areas[sid])
            ep.attachment = "text" if text_id else "inside"
        else:
            ep.shape_id = None
            ep.attachment = "text" if text_id else "free"

    def attach_free_end(self, ep, path: list) -> None:
        """A line end that touches nothing takes the word written just ahead of it.

        A line in a hand-drawn diagram (a line of identity) always ends at a word or a shape; the
        writer often leaves a small gap before the word (``man  ▬▬(disgraced)``), wider than the
        usual tolerance. So a free end looks further, up to ``WORD_AHEAD_LINES`` text heights, but
        only straight ahead: the word must lie in the line's direction and level with its end."""
        if ep.attachment != "free" or len(path) < 2 or not len(self.text_ids):
            return
        end = np.array(ep.point, float)
        far = np.array(path[-1] if np.hypot(*(np.array(path[0], float) - end)) < np.hypot(*(np.array(path[-1], float) - end)) else path[0], float)
        direction = end - far
        if np.hypot(*direction) < 1e-6:
            return
        direction /= np.hypot(*direction)
        best, best_d = None, self.word_reach
        for tid, (x0, y0, x1, y1) in zip(self.text_ids, self.text_boxes):
            centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            to = centre - end
            ahead = float(to @ direction)
            side = abs(float(to[0] * direction[1] - to[1] * direction[0]))
            d = float(_box_distance(np.array([[x0, y0, x1, y1]]), *end)[0])
            if ahead > 0 and side <= max(y1 - y0, x1 - x0) / 2 + self.tolerance and d < best_d:
                best, best_d = tid, d
        if best is not None:
            ep.text_id, ep.attachment = best, "text"

    def _nearest_text(self, px: float, py: float) -> str | None:
        """The text box nearest to the point, if within the text tolerance."""
        if not len(self.text_ids):
            return None
        d = _box_distance(self.text_boxes, px, py)
        k = int(np.argmin(d))
        return self.text_ids[k] if d[k] <= self.text_tolerance else None

    def crossed_outlines(self, c) -> list[str]:
        """The shapes whose outline the line crosses away from its own ends."""
        if len(c.path) < 2:
            return []
        pts = resample_polyline(c.path, max(2.0, self.sw))
        ends = np.array([ep.point for ep in c.endpoints], float).reshape(-1, 2)
        line_box = c.bbox.expand(1)
        return [
            sid for sid, b in self.boxes.items()
            if b.expand(self.tolerance).iou(line_box) > 0 and self._crosses(sid, pts, ends)
        ]

    def _crosses(self, sid: str, pts: np.ndarray, ends: np.ndarray) -> bool:
        """True when the sampled line goes in or out of the shape somewhere not next to a line end."""
        inside = np.array([cv2.pointPolygonTest(self.contours[sid], (float(x), float(y)), False) for x, y in pts]) > 0
        for k in np.nonzero(inside[1:] != inside[:-1])[0]:
            if len(ends) == 0 or np.min(np.hypot(*(ends - pts[k]).T)) > self.tolerance * 1.5:
                return True
        return False


def attach_endpoints(g: DiagramGraph, endpoints, sw: float, text_h: float, attach_scale: float = 3.0) -> None:
    """Decide what each of these line ends touches (a word, a shape's outline or inside), as
    :func:`attach_connections` does for every line; e.g. for the ends of a line corrected by hand."""
    targets = _Attachments(g, sw, text_h, attach_scale)
    for ep in endpoints:
        targets.attach(ep)


def attach_connections(g: DiagramGraph, sw: float, text_h: float, attach_scale: float = 3.0) -> None:
    """Decide what each connector end touches (text label, shape outline, shape interior), and
    which outlines each connector crosses. Ends stated by a VLM (``locked_ends``) are kept."""
    targets = _Attachments(g, sw, text_h, attach_scale)
    for c in g.connections:
        if c.attributes.get("locked_ends"):
            continue
        for ep in c.endpoints:
            targets.attach(ep)
            targets.attach_free_end(ep, c.path)
        c.crosses = targets.crossed_outlines(c)


def label_connections(g: DiagramGraph, text_h: float) -> None:
    """Texts written next to a connector (not at its ends) become its labels."""
    for c in g.connections:
        c.label_ids = []
    if not g.connections:
        return
    end_texts = {ep.text_id for c in g.connections for ep in c.endpoints if ep.text_id}
    paths = [(c, resample_polyline(c.path, 3.0), c.bbox.expand(1.5 * text_h)) for c in g.connections if len(c.path) >= 2]
    for t in g.texts:
        t.connection_id = None
        if t.id in end_texts:
            continue
        c = _line_beside(t, paths, text_h)
        if c is not None:
            t.connection_id = c.id
            c.label_ids.append(t.id)
            if not t.inside_shape_id and not t.near_shape_ids:
                t.placement = TextPlacement.ON_LINE


def _line_beside(t, paths: list[tuple], text_h: float):
    """The line a text is written beside: of the ``(line, points, reach)`` in ``paths``, the one
    nearest to the text's edge, at most 0.8 line heights away (None when there is none)."""
    cx, cy = t.bbox.center
    half = 0.5 * max(t.bbox.w, t.bbox.h)
    best = None
    for c, pts, reach in paths:
        if not reach.contains_point((cx, cy), pad=half):
            continue
        d = float(np.min(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy))) - half
        if d <= 0.8 * text_h and (best is None or d < best[0]):
            best = (d, c)
    return best[1] if best is not None else None


def prune_connections(g: DiagramGraph, text_h: float) -> int:
    """Drop thin geometric strokes that connect nothing (underlines, strike-throughs, long letter strokes)."""
    keep, dropped = [], 0
    for c in g.connections:
        if "cv" in c.source and len(c.source) == 1 and not c.heavy and c.type.value == "line":
            ids = set(c.attached_ids())
            on_shape = any(ep.attachment == "boundary" for ep in c.endpoints)
            length = float(c.attributes.get("length_px", 0.0))
            if len(ids) < 2 and not on_shape and not c.crosses and length < 12 * text_h:
                dropped += 1
                continue
        keep.append(c)
    g.connections = keep
    return dropped


def build_relations(g: DiagramGraph, overlaps, touches) -> None:
    """All relations of the graph (containment, nearness, labels, overlaps, touches, connections),
    each once."""
    rel: dict[tuple, Relation] = {}

    def add(r: Relation):
        """Keep the first relation with this key."""
        rel.setdefault(r.key(), r)

    for s in g.shapes:
        if s.parent_id:
            add(Relation(type=RelationType.CONTAINS, subject=s.parent_id, object=s.id))
    for t in g.texts:
        if t.inside_shape_id:
            add(Relation(type=RelationType.CONTAINS, subject=t.inside_shape_id, object=t.id))
        for sid in t.near_shape_ids:
            add(Relation(type=RelationType.NEAR, subject=t.id, object=sid))
        if t.connection_id:
            add(Relation(type=RelationType.LABELS, subject=t.id, object=t.connection_id))
    for a, b in overlaps:
        add(Relation(type=RelationType.OVERLAPS, subject=a, object=b))
    for a, b in touches:
        add(Relation(type=RelationType.TOUCHES, subject=a, object=b))
    for c in g.connections:
        ids = c.attached_ids()
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                add(Relation(type=RelationType.CONNECTED, subject=ids[i], object=ids[j], via=c.id))
    g.relations = list(rel.values())


def update_topology(g: DiagramGraph, sw: float, text_h: float, near_scale: float = 2.5, attach_scale: float = 3.0) -> None:
    """Recompute every spatial fact of the graph from its shapes, texts and connections."""
    compute_containment(g)
    place_texts(g, text_h, near_scale)
    attach_connections(g, sw, text_h, attach_scale)
    prune_connections(g, text_h)
    label_connections(g, text_h)
    overlaps, touches = shape_pairs_overlap(g, sw)
    build_relations(g, overlaps, touches)
    _mark_crossed_out(g)


def _mark_crossed_out(g: DiagramGraph) -> None:
    """Shapes with a densely scribbled interior are crossed out (plain regions never are)."""
    for s in g.shapes:
        density = s.attributes.get("ink_density")
        if density is not None and density > CROSSED_OUT_DENSITY and s.type != ShapeType.REGION:
            s.crossed_out = True
