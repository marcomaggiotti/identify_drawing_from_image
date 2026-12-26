"""Connector (line / arrow / line-of-identity) extraction.

Shape outlines are erased from the ink; what is left is lines and text.
Components are separated with skeleton statistics: a connector's skeleton is
about as long as its extent, a written word's skeleton is several times longer.
Heavy strokes (Peirce's lines of identity) are extracted first by stroke width.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.morphology import skeletonize

from .geometry import disk, neighbour_count, simplify

N8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]


@dataclass
class LineCandidate:
    """A traced connector in page coordinates."""

    path: list[tuple[float, float]]  # main polyline (longest skeleton path)
    endpoints: list[tuple[float, float]]
    heads: list[tuple[float, float]] = field(default_factory=list)  # arrow tips
    heavy: bool = False
    length: float = 0.0
    width: float = 0.0
    mask_bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    pieces: int = 1


@dataclass
class LineParams:
    """Line-tracing settings; sizes are in stroke widths unless they say px."""

    stroke_width: float = 2.0
    heavy_ratio: float = 1.6
    min_line_scale: float = 10.0
    max_ratio: float = 1.7  # skeleton length / extent above which a component is text
    min_length_px: float = 0.0  # e.g. 2.5 x text height, set by the agent
    # a branching line of identity has 3-4 ends; handwriting has many
    max_endpoints: int = 5
    max_runs: float = 1.45  # runs per scanline above which a component reads as handwriting
    max_bulge: float = 0.0  # > 0: a connector must look like a minus or an arc (see minus_or_arc)
    max_turn_deg: float = 150.0


CURSIVE_CHECK_RATIO = 1.15  # skeleton/extent above which the scanline test for cursive is applied
MAX_THIN_WIDTH = 2.5  # stroke widths: wider ordinary components are blobs or scribbles
MIN_HEAVY_WIDTH = 1.3  # stroke widths: thinner components of the heavy pass are ordinary lines
SIMPLIFY_TOLERANCE = 0.6  # stroke widths


def runs_per_scanline(comp: np.ndarray) -> float:
    """Mean ink runs per occupied scanline across the short axis: ~1.0 for one drawn
    line, 1.4+ for cursive (loops and ascenders cross a scanline several times)."""
    h, w = comp.shape
    axis = 0 if w >= h else 1
    c = comp.astype(np.int8)
    transitions = np.abs(np.diff(c, axis=axis)).sum(axis=axis)
    edge = c.take(0, axis=axis) + c.take(-1, axis=axis)
    runs = (transitions + edge) / 2.0
    occupied = comp.any(axis=axis)
    return float(runs[occupied].mean()) if occupied.any() else 99.0


def shape_ring_mask(shape_hw: tuple[int, int], contours: list[np.ndarray], sw: float) -> np.ndarray:
    """A band along every shape outline, wide enough to cover the drawn stroke."""
    ring = np.zeros(shape_hw, np.uint8)
    t = max(2, int(round(1.8 * sw + 2)))
    for c in contours:
        if len(c) >= 3:
            cv2.polylines(ring, [np.round(c).astype(np.int32).reshape(-1, 1, 2)], True, 1, t)
    return ring.astype(bool)


# ------------------------------------------------------------------ skeletons
def _bfs_far(skel_pts: set, start):
    """Breadth-first search over skeleton pixels: the farthest pixel, distances and parents."""
    dist = {start: 0}
    prev = {start: None}
    q = deque([start])
    while q:
        p = q.popleft()
        for dx, dy in N8:
            n = (p[0] + dx, p[1] + dy)
            if n in skel_pts and n not in dist:
                dist[n] = dist[p] + 1
                prev[n] = p
                q.append(n)
    far = max(dist, key=dist.get)
    return far, dist, prev


def _path_to(prev, end):
    """The path from the search's start to ``end``, following the parents."""
    out = []
    p = end
    while p is not None:
        out.append(p)
        p = prev[p]
    return out[::-1]


def _squared_distance(p, q) -> float:
    """Squared distance between two points (no square root: only compared)."""
    return (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2


def analyse_skeleton(skel: np.ndarray, offset=(0, 0), sw: float = 2.0) -> dict:
    """Endpoints, junctions, arrow heads and the longest path of one skeleton component.

    Short spurs (noise) and pairs of short barbs meeting at a junction (arrow heads) are pruned
    first; the longest path through what remains is the line, and its ends are the line ends.
    """
    skel = skel.copy()
    spur = max(3, int(round(1.5 * sw)) + 1)
    barb_max = _max_barb_length(skel, sw)
    heads = _prune(skel, spur, barb_max)
    # built in two steps on purpose: when the skeleton has no free end, the search starts from the
    # first pixel in this set's iteration order, and existing results depend on that order
    pts = set(zip(*np.nonzero(skel)[::-1]))
    pts = {(int(x), int(y)) for x, y in pts}
    if not pts:
        return {"path": [], "endpoints": [], "heads": [], "length": 0}
    eys, exs = np.nonzero(neighbour_count(skel) == 1)
    endpoints = [(int(x), int(y)) for x, y in zip(exs, eys)]
    path = _longest_path(pts, endpoints[0] if endpoints else next(iter(pts)))
    close = (2 * sw) ** 2
    # the ends of the longest path are line ends even when pruning left a tiny junction knot there
    for end in (path[0], path[-1]):
        if all(_squared_distance(end, e) > close for e in endpoints):
            endpoints.append(end)
    head_pts = _heads_at_endpoints(heads, endpoints, barb_max)
    merged = _merge_close_points(endpoints, close)

    def shift(p):
        return (float(p[0] + offset[0]), float(p[1] + offset[1]))

    return {
        "path": [shift(p) for p in path],
        "endpoints": [shift(e) for e in merged],
        "heads": [shift(h) for h in head_pts],
        "length": float(len(pts)),
    }


def _max_barb_length(skel: np.ndarray, sw: float) -> int:
    """The longest branch still counted as an arrow barb: a few stroke widths or 15% of the extent."""
    ys, xs = np.nonzero(skel)
    extent = max(int(xs.max() - xs.min()), int(ys.max() - ys.min())) if len(xs) else 0
    return max(8, int(round(6 * sw)), int(0.15 * extent))


def _prune(skel: np.ndarray, spur: int, barb_max: int) -> list[tuple[int, int]]:
    """Remove noise spurs and arrow barbs from the skeleton (in place), in up to two passes.

    Returns the junctions where arrow heads were found.
    """
    heads: list[tuple[int, int]] = []
    for _ in range(2):  # noise spurs, then the arrow barbs they hid
        degree = neighbour_count(skel)
        branches = _branches(skel, degree, barb_max)
        removed = _remove_arrow_barbs(skel, degree, branches, spur, barb_max, heads)
        for pixels, _ in branches:
            if len(pixels) <= spur:
                _erase(skel, pixels)
                removed = True
        if not removed:
            break
    return heads


def _branches(skel: np.ndarray, degree: np.ndarray, barb_max: int) -> list[tuple[list, tuple[int, int]]]:
    """Every branch from an end point to the junction it reaches (pixels, junction)."""
    eys, exs = np.nonzero(degree == 1)
    found = []
    for x, y in zip(exs, eys):
        pixels, junction = _walk_to_junction(skel, degree, (int(x), int(y)), 10 * barb_max)
        if junction is not None:
            found.append((pixels, junction))
    return found


def _walk_to_junction(skel: np.ndarray, degree: np.ndarray, start: tuple[int, int], limit: int):
    """Walk from an end point until a junction; returns (pixels, junction or None)."""
    pixels = [start]
    previous = None
    current = start
    while True:
        neighbours = [n for n in _skeleton_neighbours(skel, current) if n != previous and n not in pixels]
        if not neighbours:
            return pixels, None
        junction = next((n for n in neighbours if degree[n[1], n[0]] >= 3), None)
        if junction is not None:
            return pixels, junction
        previous, current = current, neighbours[0]
        pixels.append(current)
        if len(pixels) > limit:
            return pixels, None


def _skeleton_neighbours(skel: np.ndarray, p: tuple[int, int]) -> list[tuple[int, int]]:
    """The skeleton pixels next to pixel ``p`` (8-connected, in :data:`N8` order), inside the image."""
    height, width = skel.shape
    x, y = p
    return [(x + dx, y + dy) for dx, dy in N8 if 0 <= x + dx < width and 0 <= y + dy < height and skel[y + dy, x + dx]]


def _remove_arrow_barbs(skel, degree, branches, spur: int, barb_max: int, heads: list) -> bool:
    """Arrow heads: two or more short barbs meeting at the same junction cluster are erased and
    the junction is recorded in ``heads``. Returns True when anything was erased."""
    junction_clusters = cv2.connectedComponents(cv2.dilate((degree >= 3).astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8)[1]
    by_cluster: dict[int, list] = {}
    for pixels, junction in branches:
        by_cluster.setdefault(int(junction_clusters[junction[1], junction[0]]), []).append((pixels, junction))
    removed = False
    total = int(skel.sum())
    for group in by_cluster.values():
        barbs = [b for b in group if spur < len(b[0]) <= barb_max]
        if len(barbs) >= 2 and total > 3 * sum(len(b[0]) for b in barbs):
            for pixels, _ in barbs:
                _erase(skel, pixels)
            heads.append(barbs[0][1])
            removed = True
    return removed


def _erase(skel: np.ndarray, pixels) -> None:
    """Clear skeleton pixels given as (x, y)."""
    for x, y in pixels:
        skel[y, x] = False


def _longest_path(pts: set, start) -> list[tuple[int, int]]:
    """The longest shortest path through the skeleton (two breadth-first searches)."""
    a, _, _ = _bfs_far(pts, start)
    b, _, prev = _bfs_far(pts, a)
    return _path_to(prev, b)


def _heads_at_endpoints(heads, endpoints, barb_max: int) -> list[tuple[int, int]]:
    """Each arrow head collapses into the end point nearest to it, if it is close enough."""
    found = []
    for h in heads:
        nearest = min(endpoints, key=lambda e: _squared_distance(e, h))
        if _squared_distance(nearest, h) <= (barb_max * 1.5) ** 2:
            found.append(nearest)
    return found


def _merge_close_points(points, squared_radius: float) -> list[tuple[int, int]]:
    """Drop points within the radius of one kept earlier (staircase artefacts)."""
    merged: list[tuple[int, int]] = []
    for p in points:
        if all(_squared_distance(p, m) > squared_radius for m in merged):
            merged.append(p)
    return merged


# --------------------------------------------------------------- extraction
def extract_lines(ink: np.ndarray, ring: np.ndarray, params: LineParams) -> tuple[list[LineCandidate], np.ndarray, np.ndarray]:
    """Return (connectors, text_mask, connector_mask).

    Heavy strokes are traced first, then the ordinary ones; components that look like writing
    (wiggly, cursive, blobby or with many loose ends) are left for the text mask.
    """
    sw = max(1.0, params.stroke_width)
    residual = ink & ~ring
    min_len = max(params.min_line_scale * sw, params.min_length_px)
    heavy = _heavy_stroke_mask(residual, params.heavy_ratio, sw)
    lines: list[LineCandidate] = []
    conn_mask = np.zeros_like(ink)
    for heavy_pass, mask in ((True, heavy), (False, residual & ~heavy)):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if max(w, h) < min_len:
                continue
            comp = labels[y : y + h, x : x + w] == i
            line = _connector(comp, (x, y, w, h, area), heavy_pass, params, sw)
            if line is not None:
                lines.append(line)
                conn_mask[y : y + h, x : x + w] |= comp
    lines = join_across_rings(lines, ring, sw)
    grow = cv2.dilate(conn_mask.astype(np.uint8), disk(1)).astype(bool)
    text_mask = residual & ~grow
    return lines, text_mask, conn_mask


def _heavy_stroke_mask(residual: np.ndarray, heavy_ratio: float, sw: float) -> np.ndarray:
    """Ink at least ``heavy_ratio`` stroke widths thick, grown back to its full width.

    Distance values are quantised; the 0.75 offset keeps ordinary 2-3px pen strokes out.
    """
    dist = cv2.distanceTransform(residual.astype(np.uint8), cv2.DIST_L2, 5)
    heavy_r = 0.5 * heavy_ratio * sw + 0.75
    core = dist >= heavy_r
    return (cv2.dilate(core.astype(np.uint8), disk(int(math.ceil(heavy_r)) + 1)) > 0) & residual


def _connector(comp: np.ndarray, stats, heavy_pass: bool, params: LineParams, sw: float) -> LineCandidate | None:
    """The connector traced in one ink component, or None when the component reads as writing."""
    x, y, w, h, area = stats
    skeleton = skeletonize(comp)
    skeleton_length = float(skeleton.sum())
    if skeleton_length == 0:
        return None
    ratio = skeleton_length / max(math.hypot(w, h), 1.0)
    mean_width = float(area) / skeleton_length
    if _reads_as_writing(comp, ratio, mean_width, heavy_pass, params, sw):
        return None
    info = analyse_skeleton(skeleton, (x, y), sw)
    if len(info["path"]) < 2 or len(info["endpoints"]) > params.max_endpoints:
        return None  # many loose ends: a word or a scribble, not a connector
    path = simplify(info["path"], SIMPLIFY_TOLERANCE * sw, closed=False)
    if params.max_bulge > 0 and not minus_or_arc(path, params.max_bulge, params.max_turn_deg, sw):
        return None  # a hook, a wiggle or a loop: a letter or a stray stroke, not a line
    return LineCandidate(
        path=path,
        endpoints=info["endpoints"],
        heads=info["heads"],
        heavy=heavy_pass and mean_width >= MIN_HEAVY_WIDTH * sw,
        length=skeleton_length,
        width=mean_width,
        mask_bbox=(int(x), int(y), int(x + w), int(y + h)),
    )


COARSE_SHARE = 0.08  # the course of a line is judged at this share of its length
BEND_DEG = 35.0  # a turn of the course smaller than this is not a bend


def minus_or_arc(path: list, max_bulge: float, max_turn_deg: float, sw: float) -> bool:
    """Whether a traced path looks like a minus (straight) or an arc (one smooth bend).

    Two tests: the path never strays from the straight line between its ends by more than
    ``max_bulge`` of that line's length (a semicircle bulges 0.5, a closed loop much more), and
    it bends always the same way, by at most ``max_turn_deg`` in all, ignoring wobbles of
    a stroke width (a hook or an S turns back, a letter turns many times)."""
    pts = np.asarray(path, float)
    if len(pts) < 2:
        return False
    chord = pts[-1] - pts[0]
    length = float(np.hypot(*chord))
    if length < 2 * sw:
        return False
    normal = np.array([-chord[1], chord[0]]) / length
    offsets = (pts - pts[0]) @ normal
    if float(np.abs(offsets).max()) > max_bulge * length + sw:
        return False
    # the overall course, not the pen's wobble: simplified at a few stroke widths or a few
    # per cent of the length, whichever is coarser
    coarse = np.asarray(simplify(pts.tolist(), max(2.0 * sw, COARSE_SHARE * length), closed=False), float)
    if len(coarse) < 3:
        return True
    seg = np.diff(coarse, axis=0)
    ang = np.arctan2(seg[:, 1], seg[:, 0])
    turns = (np.diff(ang) + np.pi) % (2 * np.pi) - np.pi
    big = turns[np.abs(turns) > np.radians(BEND_DEG)]
    if len(big) and (big > 0).any() and (big < 0).any():
        return False  # bends clearly both ways: an S, a hook back, a letter
    return float(np.degrees(np.abs(turns).sum())) <= max_turn_deg


def _reads_as_writing(comp, ratio: float, mean_width: float, heavy_pass: bool, params: LineParams, sw: float) -> bool:
    """Wiggly (handwriting), crossing its own scanlines (cursive), or a blob / scribble."""
    if ratio > params.max_ratio:
        return True
    if ratio > CURSIVE_CHECK_RATIO and runs_per_scanline(comp) > params.max_runs:
        return True
    return not heavy_pass and mean_width > MAX_THIN_WIDTH * sw


# ------------------------------------------------------------------ joining
class _UnionFind:
    """Disjoint sets over 0..n-1 with path halving."""

    def __init__(self, n: int):
        """Every element starts in its own set."""
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        """The representative of i's set."""
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i


def join_across_rings(lines: list[LineCandidate], ring: np.ndarray, sw: float) -> list[LineCandidate]:
    """Erasing outlines cuts lines that cross them; glue the pieces back together.

    Pairs of ends of the same kind of line (heavy or not), both next to an outline, are joined
    closest first; each end is used once.
    """
    if len(lines) < 2:
        return lines
    sets, used_ends = _linked(len(lines), _ring_links(lines, ring, sw))
    groups: dict[int, list[int]] = {}
    for i in range(len(lines)):
        groups.setdefault(sets.find(i), []).append(i)
    joined = []
    for idx in groups.values():
        if len(idx) == 1:
            joined.append(lines[idx[0]])
        else:
            joined.append(_merge_pieces([lines[i] for i in idx], {e for (k, e) in used_ends if k in idx}))
    return joined


def _linked(n: int, links: list[tuple]) -> tuple[_UnionFind, set]:
    """Join ``n`` lines along the candidate ``links`` (closest first): each end is used once, and
    a link between two pieces already joined is skipped. Returns the groups and the ends used, as
    (line index, end)."""
    sets = _UnionFind(n)
    used_ends: set = set()
    for _, i, j, ea, eb in links:
        if (i, ea) in used_ends or (j, eb) in used_ends:
            continue
        ri, rj = sets.find(i), sets.find(j)
        if ri == rj:
            continue
        sets.parent[rj] = ri
        used_ends.update({(i, ea), (j, eb)})
    return sets, used_ends


def _ring_links(lines: list[LineCandidate], ring: np.ndarray, sw: float) -> list[tuple]:
    """Candidate joins (distance, i, j, end of i, end of j), closest first."""
    gap = 2.0 * (1.8 * sw + 2) + 2 * sw
    height, width = ring.shape
    reach = int(math.ceil(sw)) + 2

    def on_ring(p) -> bool:
        x, y = int(round(p[0])), int(round(p[1]))
        return ring[max(0, y - reach) : min(height, y + reach + 1), max(0, x - reach) : min(width, x + reach + 1)].any()

    links = []
    for i, a in enumerate(lines):
        for j in range(i + 1, len(lines)):
            if a.heavy == lines[j].heavy:
                links += [(d, i, j, ea, eb) for d, ea, eb in _close_ends(a, lines[j], gap) if on_ring(ea) and on_ring(eb)]
    links.sort()
    return links


def _close_ends(a: LineCandidate, b: LineCandidate, gap: float) -> list[tuple]:
    """The pairs of ends, one of each line, at most ``gap`` apart: (distance, end of a, end of b)."""
    pairs = []
    for ea in a.endpoints:
        for eb in b.endpoints:
            d = math.dist(ea, eb)
            if d <= gap:
                pairs.append((d, ea, eb))
    return pairs


def _merge_pieces(parts: list[LineCandidate], joined_ends: set) -> LineCandidate:
    """One line from the pieces of a line cut by outlines; the joined ends are no longer ends."""
    endpoints = [e for p in parts for e in p.endpoints if e not in joined_ends]
    path = _stitch_paths([p.path for p in parts])
    return LineCandidate(
        path=path,
        endpoints=endpoints or [path[0], path[-1]],
        heads=[h for p in parts for h in p.heads],
        heavy=parts[0].heavy,
        length=sum(p.length for p in parts),
        width=float(np.mean([p.width for p in parts])),
        mask_bbox=_covering_box([p.mask_bbox for p in parts]),
        pieces=len(parts),
    )


def _covering_box(boxes: list[tuple]) -> tuple:
    """The smallest box (x0, y0, x1, y1) holding all ``boxes``."""
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _stitch_paths(paths: list[list]) -> list:
    """Concatenate paths greedily: each time the remaining path (either way round) whose end is
    nearest to either end of the path built so far."""
    remaining = paths[1:]
    path = list(paths[0])
    while remaining:
        k, oriented, at_end = _nearest_join(path, remaining)
        path = path + list(oriented) if at_end else list(oriented) + path
        remaining.pop(k)
    return path


def _nearest_join(path: list, remaining: list[list]) -> tuple[int, list, bool]:
    """Which remaining path to add next, which way round, and whether after ``path``'s end (or
    before its start): the one leaving the smallest gap, the first such on a tie."""
    options = ((k, oriented, at_end) for k, c in enumerate(remaining) for oriented in (c, c[::-1]) for at_end in (True, False))
    return min(options, key=lambda o: _join_gap(path, o[1], o[2]))


def _join_gap(path: list, oriented: list, at_end: bool) -> float:
    """The gap left by adding ``oriented`` after ``path``'s end (or before its start)."""
    return math.dist(path[-1], oriented[0]) if at_end else math.dist(path[0], oriented[-1])
