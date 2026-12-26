"""Closed-shape detection from an ink mask.

Idea: every closed hand-drawn curve encloses one or more *holes* (background
regions not connected to the page exterior).  Each hole is turned into a
region at the stroke centre line, fitted against primitives (ellipse,
rectangle, rounded rectangle, triangle, diamond, polygon) and classified.

Lines crossing a shape split its interior into several holes; adjacent sibling
holes are therefore also merged (up to ``max_merge``) and the union is kept
when it is a better primitive than its parts.  Overlapping shapes (Euler/Venn
style) come out naturally because one hole can belong to several unions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from ..schema import ShapeType
from .geometry import disk, neighbour_count, odd


@dataclass
class ShapeFit:
    """The primitive that fits a region best, its IoU score, every primitive's score and extra
    attributes (axis ratio, angle, corners, solidity...)."""

    type: ShapeType
    score: float
    scores: dict[str, float]
    attributes: dict = field(default_factory=dict)


@dataclass
class ShapeCandidate:
    """A fitted region: the holes it was made from, its box, mask and outline, and its fit."""

    holes: frozenset[int]
    roi: tuple[int, int, int, int]  # x0, y0, x1, y1
    mask: np.ndarray  # bool region inside roi (stroke centre line)
    contour: np.ndarray  # (N, 2) float, full-image coordinates
    fit: ShapeFit
    area: float

    @property
    def type(self) -> ShapeType:
        """The fitted shape type."""
        return self.fit.type

    @property
    def bbox_xyxy(self) -> tuple[float, float, float, float]:
        """The outline's box in page coordinates."""
        c = self.contour
        return float(c[:, 0].min()), float(c[:, 1].min()), float(c[:, 0].max()), float(c[:, 1].max())


# ----------------------------------------------------------------- primitives
def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two boolean masks of the same size."""
    inter = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    return inter / union if union else 0.0


def _draw(shape: tuple[int, int], fn) -> np.ndarray:
    """A boolean mask of shape with a primitive painted by fn(canvas)."""
    m = np.zeros(shape, np.uint8)
    fn(m)
    return m.astype(bool)


def _rounded_rect_poly(cx, cy, w, h, angle_deg, r, n_arc=8) -> np.ndarray:
    """The outline of a (rounded) rectangle as points: corner arcs of radius r, then rotated."""
    r = max(0.0, min(r, w / 2, h / 2))
    pts = []
    corners = [(w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)]
    for ox, oy, a0 in corners:
        for k in range(n_arc + 1):
            a = math.radians(a0 + 90 * k / n_arc)
            pts.append((ox + r * math.cos(a), oy + r * math.sin(a)))
    pts = np.asarray(pts)
    t = math.radians(angle_deg)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return pts @ rot.T + np.array([cx, cy])


# ------------------------------------------------------------------ fitting
MIN_OUTLINE_POINTS = 6
MIN_OUTLINE_AREA = 20
EXTENT_PERCENTILES = (0.5, 99.5)  # robust extents: ignore the odd stray pixel
ROUNDED_CORNER_FRACTIONS = (0.15, 0.3)  # corner radius as a share of the shorter side
POLYGON_CORNERS = (5, 8)
POLYGON_APPROX_TOLERANCE = 0.025  # share of the perimeter
POLYGON_PENALTY = 0.06  # any blob fits a 5-8-gon: demand a clearly better fit
SIMPLICITY_PRIOR = {"ellipse": 0.012, "rectangle": 0.006}  # prefer the simpler shape on near-ties
CORNER_STANDING_PRIOR = 0.015  # a square standing on a corner reads as a diamond
CORNER_STANDING_TOLERANCE = 12  # degrees from 45° that still count as standing on a corner
CIRCLE_MIN_AXIS_RATIO = 0.85


@dataclass
class _Region:
    """A filled region and its pixel coordinates, which every primitive fit starts from."""

    mask: np.ndarray
    xs: np.ndarray
    ys: np.ndarray

    @classmethod
    def of(cls, mask: np.ndarray) -> "_Region":
        """Wrap a mask (any dtype) as a boolean region."""
        inside = mask.astype(bool)
        ys, xs = np.nonzero(inside)
        return cls(inside, xs, ys)

    def overlap(self, draw) -> float:
        """IoU between the region and a primitive painted by ``draw(canvas)``."""
        return _mask_iou(self.mask, _draw(self.mask.shape, draw))


def fit_primitives(mask: np.ndarray) -> ShapeFit:
    """Classify a filled region mask by IoU against fitted primitives.

    Each primitive (ellipse, rectangle, rounded rectangle, triangle, diamond, 5-8-gon) is fitted to
    the region and painted; the one that overlaps the region best wins, with a small bonus for the
    simpler shapes so near-ties go to the simpler explanation.
    """
    outline = _main_outline(mask)
    if outline is None:
        return ShapeFit(ShapeType.UNKNOWN, 0.0, {})
    region = _Region.of(mask)
    scores: dict[str, float] = {}
    scores["ellipse"], attrs = _fit_ellipse(region)
    scores["rectangle"], scores["rounded_rectangle"], rect_angle = _fit_rectangles(region, outline)
    hull = cv2.convexHull(outline)
    triangle = _fit_triangle(region, hull)
    if triangle is not None:
        scores["triangle"] = triangle
    scores["diamond"] = _fit_diamond(region)
    polygon = _fit_polygon(region, outline)
    if polygon is not None:
        scores["polygon"], attrs["vertices"] = polygon
    best = _most_likely(scores, rect_angle)
    shape_type = ShapeType(best)
    if shape_type == ShapeType.ELLIPSE and attrs["axis_ratio"] >= CIRCLE_MIN_AXIS_RATIO:
        shape_type = ShapeType.CIRCLE
    attrs["solidity"] = _solidity(outline, hull)
    return ShapeFit(shape_type, float(scores[best]), {name: round(s, 4) for name, s in scores.items()}, attrs)


def _main_outline(mask: np.ndarray) -> np.ndarray | None:
    """The largest outer contour of the mask, or None when it is too small to classify."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    outline = max(contours, key=cv2.contourArea)
    if len(outline) < MIN_OUTLINE_POINTS or cv2.contourArea(outline) < MIN_OUTLINE_AREA:
        return None
    return outline


def _fit_ellipse(region: _Region) -> tuple[float, dict]:
    """Ellipse from the second moments of the filled region, which is robust to wobbly outlines.

    Returns the score and the attributes kept on the shape (axis ratio, angle).
    """
    cx, cy = region.xs.mean(), region.ys.mean()
    covariance = np.cov(np.stack([region.xs - cx, region.ys - cy]))
    variances, axes = np.linalg.eigh(covariance)
    variances = np.maximum(variances, 1e-6)
    major = 2.0 * math.sqrt(variances[1])
    minor = 2.0 * math.sqrt(variances[0])
    angle = math.degrees(math.atan2(axes[1, 1], axes[0, 1]))
    half_axes = (max(1, round(major)), max(1, round(minor)))
    score = region.overlap(lambda im: cv2.ellipse(im, (round(cx), round(cy)), half_axes, angle, 0, 360, 1, -1))
    return score, {"axis_ratio": round(minor / major, 3) if major > 0 else 1.0, "angle": round(angle, 1)}


def _fit_rectangles(region: _Region, outline: np.ndarray) -> tuple[float, float, float]:
    """Sharp and rounded rectangles: orientation from the minimum-area rectangle, size from the
    region's robust extents along that orientation.

    Returns the sharp rectangle's score, the best rounded rectangle's score and the angle.
    """
    (rcx, rcy), _, angle = cv2.minAreaRect(outline)
    t = math.radians(angle)
    u = (region.xs - rcx) * math.cos(t) + (region.ys - rcy) * math.sin(t)
    v = -(region.xs - rcx) * math.sin(t) + (region.ys - rcy) * math.cos(t)
    u0, u1 = np.percentile(u, EXTENT_PERCENTILES)
    v0, v1 = np.percentile(v, EXTENT_PERCENTILES)
    width, height = (u1 - u0) + 1, (v1 - v0) + 1
    cx = rcx + ((u0 + u1) / 2) * math.cos(t) - ((v0 + v1) / 2) * math.sin(t)
    cy = rcy + ((u0 + u1) / 2) * math.sin(t) + ((v0 + v1) / 2) * math.cos(t)

    def score(corner_fraction: float) -> float:
        poly = _rounded_rect_poly(cx, cy, width, height, angle, corner_fraction * min(width, height))
        return region.overlap(lambda im: cv2.fillPoly(im, [np.round(poly).astype(np.int32)], 1))

    sharp = score(0.0)
    rounded = max([0.0] + [score(f) for f in ROUNDED_CORNER_FRACTIONS])
    return sharp, rounded, angle


def _fit_triangle(region: _Region, hull: np.ndarray) -> float | None:
    """The smallest triangle around the convex hull; None when OpenCV cannot fit one."""
    try:
        _, triangle = cv2.minEnclosingTriangle(hull.astype(np.float32))
        if triangle is None:
            return None
        corners = np.round(triangle.reshape(-1, 2)).astype(np.int32)
        return region.overlap(lambda im: cv2.fillPoly(im, [corners], 1))
    except cv2.error:
        return None


def _fit_diamond(region: _Region) -> float:
    """A diamond with its corners at the midpoints of the bounding box's sides."""
    x0, x1 = region.xs.min(), region.xs.max() + 1
    y0, y1 = region.ys.min(), region.ys.max() + 1
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    corners = np.array([[mx, y0], [x1, my], [mx, y1], [x0, my]])
    return region.overlap(lambda im: cv2.fillPoly(im, [np.round(corners).astype(np.int32)], 1))


def _fit_polygon(region: _Region, outline: np.ndarray) -> tuple[float, int] | None:
    """A generic polygon with 5 to 8 corners (score, corners), or None for other corner counts."""
    perimeter = cv2.arcLength(outline, True)
    corners = cv2.approxPolyDP(outline, POLYGON_APPROX_TOLERANCE * perimeter, True)
    if not POLYGON_CORNERS[0] <= len(corners) <= POLYGON_CORNERS[1]:
        return None
    return region.overlap(lambda im: cv2.fillPoly(im, [corners], 1)) - POLYGON_PENALTY, len(corners)


def _most_likely(scores: dict[str, float], rect_angle: float) -> str:
    """The best-scoring primitive after the simplicity priors."""
    prior = dict(SIMPLICITY_PRIOR)
    if abs(((rect_angle % 90) + 90) % 90 - 45) < CORNER_STANDING_TOLERANCE:
        prior["diamond"] = CORNER_STANDING_PRIOR
    return max(scores, key=lambda name: scores[name] + prior.get(name, 0))


def _solidity(outline: np.ndarray, hull: np.ndarray) -> float:
    """Area of the outline over the area of its convex hull (1.0 = convex)."""
    hull_area = cv2.contourArea(hull)
    return round(float(cv2.contourArea(outline) / hull_area), 3) if hull_area > 0 else 0.0


def _candidate_iou(a: "ShapeCandidate", b: "ShapeCandidate") -> float:
    """IoU of two candidates' regions, compared on the union of their boxes."""
    ax0, ay0, ax1, ay1 = a.roi
    bx0, by0, bx1, by1 = b.roi
    x0, y0, x1, y1 = min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)
    if min(ax1, bx1) <= max(ax0, bx0) or min(ay1, by1) <= max(ay0, by0):
        return 0.0
    mask_a = np.zeros((y1 - y0, x1 - x0), bool)
    mask_b = np.zeros_like(mask_a)
    mask_a[ay0 - y0 : ay1 - y0, ax0 - x0 : ax1 - x0] = a.mask
    mask_b[by0 - y0 : by1 - y0, bx0 - x0 : bx1 - x0] = b.mask
    return _mask_iou(mask_a, mask_b)


# ------------------------------------------------------------------- detector
@dataclass
class ShapeDetectorParams:
    """Detector settings; sizes are in stroke widths so they work at any resolution."""

    stroke_width: float = 2.0
    heavy_width: float = 4.0
    min_shape_scale: float = 7.0
    gap_close_scale: float = 2.0
    bridge_gap_scale: float = 8.0
    fit_threshold: float = 0.86
    min_region_score: float = 0.5
    keep_subregions: bool = False
    max_merge: int = 3
    max_holes: int = 400


PAGE_FRAME_SHARE = 0.92  # a hole this wide and tall is the frame round the page, not a shape
MAX_HOLE_SETS = 4000  # stop enumerating merges of sibling holes after this many
MERGE_TOLERANCE = 0.01  # a merged region may fit up to this much worse than its best part
SUBSUMED_TOLERANCE = 0.03  # a smaller shape inside a larger one is dropped unless it fits this much better
DUPLICATE_IOU = 0.9
CLUTTERED_DUPLICATE_IOU = 0.85
VENN_UNION_IOU = 0.8  # a cluttered outline this close to shapes already found is their union
PIECE_INSIDE_SHARE = 0.9
WHOLE_BEATS_PIECES = 0.02  # an outline replaces its pieces only when it fits clearly better
SHARED_OUTLINE_SHARE = 0.25  # a leftover region sharing this much outline is cut out of a shape
MIN_COMPONENT_SIDE = 1.2  # in minimum shape sizes
MIN_ENCLOSED_SHARE = 0.6  # a component must enclose this much more area than its own ink


def _bridge_radius(sw: float, heavy: float) -> int:
    """How far a hole is grown so it closes over lines entering the shape (half a heavy line)."""
    return int(math.ceil(max(heavy, 2.5 * sw) / 2.0)) + 2


def _region_from_holes(hole_mask: np.ndarray, sw: float, heavy: float) -> np.ndarray:
    """Hole(s) -> filled region whose boundary runs along the stroke centre line.

    Dilating by about half the heavy-line width bridges lines that enter the
    shape (slits), filling recovers nested content, eroding brings the outline back.
    """
    r = _bridge_radius(sw, heavy)
    m = cv2.dilate(hole_mask.astype(np.uint8), disk(r))
    m = ndi.binary_fill_holes(m).astype(np.uint8)
    back = max(0, r - int(math.ceil(sw / 2.0)))
    if back:
        m = cv2.erode(m, disk(back))
    return m.astype(bool)


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """The largest 8-connected component of a mask."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask.astype(bool)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == i


def _make_candidate(region: np.ndarray, roi, holes=frozenset()) -> ShapeCandidate | None:
    """Fit a region (in ``roi`` coordinates) and wrap it as a candidate; None when it is empty."""
    if not region.any():
        return None
    x0, y0 = roi[0], roi[1]
    fit = fit_primitives(region)
    cnts, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64) + [x0, y0]
    return ShapeCandidate(frozenset(holes), tuple(int(v) for v in roi), region, c, fit, float(region.sum()))


def _boundary_overlap(inner: ShapeCandidate, outer: ShapeCandidate, tol: float) -> float:
    """Fraction of ``inner``'s outline lying on ``outer``'s outline."""
    oc = outer.contour.astype(np.float32).reshape(-1, 1, 2)
    pts = inner.contour[:: max(1, len(inner.contour) // 120)]
    near = sum(abs(cv2.pointPolygonTest(oc, (float(px), float(py)), True)) <= tol for px, py in pts)
    return near / max(1, len(pts))


def detect_shapes(ink: np.ndarray, params: ShapeDetectorParams) -> list[ShapeCandidate]:
    """Closed shapes drawn in an ink mask.

    Every closed curve encloses background holes. Each hole, and each small group of neighbouring
    holes (a shape cut by lines), is filled and fitted against the primitives; the best fits that do
    not repeat each other are kept. Outlines whose inside is too cluttered for the hole analysis are
    added from the ink components, and the remaining holes come out as plain regions.
    """
    return _ShapeSearch(ink, params).run()


class _ShapeSearch:
    """One run of :func:`detect_shapes`: the closed ink, its holes and the candidates fitted so far."""

    def __init__(self, ink: np.ndarray, params: ShapeDetectorParams):
        """Prepare the ink (pen lifts joined, small gaps closed) and find its holes."""
        self.params = params
        self.sw = max(1.0, params.stroke_width)
        self.heavy = max(self.sw, params.heavy_width)
        self.min_dim = params.min_shape_scale * self.sw
        self.height, self.width = ink.shape
        if params.bridge_gap_scale > 0:
            ink = bridge_gaps(ink, self.sw, params.bridge_gap_scale * self.sw, min_extent=1.5 * self.min_dim)
        self.ink = ink
        kernel = odd(params.gap_close_scale * self.sw, 3)
        self.closed = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, disk(kernel // 2))
        self.labels, self.holes = self._find_holes()
        self.pad = _bridge_radius(self.sw, self.heavy) + 3
        self._fitted: dict[frozenset, ShapeCandidate | None] = {}

    def run(self) -> list[ShapeCandidate]:
        """The detection steps, in order (see :func:`detect_shapes`)."""
        singles = self._single_hole_candidates()
        candidates = list(singles.values()) + self._merged_candidates(singles)
        accepted = self._best_distinct(candidates)
        accepted = self._add_cluttered_outlines(accepted)
        shapes = self._add_leftover_regions(singles, accepted)
        self._measure_ink_density(shapes)
        return shapes

    # -- holes
    def _find_holes(self) -> tuple[np.ndarray, dict[int, tuple[int, int, int, int]]]:
        """Background components enclosed by ink (labels, {label: box}), largest first when capped."""
        background = (self.closed == 0).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(background, connectivity=4)
        holes = {}
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if self._is_shape_hole(x, y, w, h, area):
                holes[i] = (x, y, x + w, y + h)
        if len(holes) > self.params.max_holes:
            keep = sorted(holes, key=lambda i: -stats[i, cv2.CC_STAT_AREA])[: self.params.max_holes]
            holes = {i: holes[i] for i in keep}
        return labels, holes

    def _is_shape_hole(self, x: int, y: int, w: int, h: int, area: int) -> bool:
        """Not the page exterior, not the frame round the page, and big enough for a shape."""
        touches_border = x == 0 or y == 0 or x + w >= self.width or y + h >= self.height
        too_small = min(w, h) < self.min_dim or area < 0.5 * self.min_dim * self.min_dim
        page_frame = w > PAGE_FRAME_SHARE * self.width and h > PAGE_FRAME_SHARE * self.height
        return not (touches_border or too_small or page_frame)

    def _roi_of(self, ids) -> tuple[int, int, int, int]:
        """The padded box around a set of holes, clipped to the page."""
        x0 = min(self.holes[i][0] for i in ids) - self.pad
        y0 = min(self.holes[i][1] for i in ids) - self.pad
        x1 = max(self.holes[i][2] for i in ids) + self.pad
        y1 = max(self.holes[i][3] for i in ids) + self.pad
        return max(0, x0), max(0, y0), min(self.width, x1), min(self.height, y1)

    def _candidate(self, ids: frozenset) -> ShapeCandidate | None:
        """The fitted region of a set of holes (each set is fitted once)."""
        if ids not in self._fitted:
            x0, y0, x1, y1 = self._roi_of(ids)
            hole_mask = np.isin(self.labels[y0:y1, x0:x1], list(ids))
            region = _region_from_holes(hole_mask, self.sw, self.heavy)
            self._fitted[ids] = _make_candidate(region, (x0, y0, x1, y1), ids)
        return self._fitted[ids]

    def _single_hole_candidates(self) -> dict[int, ShapeCandidate]:
        """One candidate per hole."""
        singles = {i: self._candidate(frozenset([i])) for i in self.holes}
        return {i: c for i, c in singles.items() if c is not None}

    # -- merging sibling holes
    def _merged_candidates(self, singles: dict[int, ShapeCandidate]) -> list[ShapeCandidate]:
        """Unions of neighbouring holes that fit at least as well as their best part."""
        adjacency = self._sibling_adjacency(singles)
        merged = []
        for hole_set in self._connected_hole_sets(singles, adjacency):
            union = self._candidate(hole_set)
            if union is None:
                continue
            best_part = max(singles[i].fit.score for i in hole_set)
            if union.fit.score >= self.params.fit_threshold and union.fit.score >= best_part - MERGE_TOLERANCE:
                merged.append(union)
        return merged

    def _sibling_adjacency(self, singles: dict[int, ShapeCandidate]) -> dict[int, set[int]]:
        """Holes separated by one thin stroke, leaving out a hole nested inside the other."""
        reach = int(math.ceil(max(self.sw, self.heavy))) + 2
        adjacency: dict[int, set[int]] = {i: set() for i in singles}
        for i in singles:
            x0, y0, x1, y1 = self.holes[i]
            X0, Y0 = max(0, x0 - reach), max(0, y0 - reach)
            X1, Y1 = min(self.width, x1 + reach), min(self.height, y1 + reach)
            around = self.labels[Y0:Y1, X0:X1]
            grown = cv2.dilate((around == i).astype(np.uint8), disk(reach)).astype(bool)
            for j in np.unique(around[grown]):
                j = int(j)
                if j != i and j in singles:
                    adjacency[i].add(j)
        for i in list(adjacency):
            adjacency[i] = {j for j in adjacency[i] if not self._nested(singles, i, j)}
        return adjacency

    def _nested(self, singles: dict[int, ShapeCandidate], i: int, j: int) -> bool:
        """True if hole j lies inside the region of hole i (or vice versa)."""
        for a, b in ((i, j), (j, i)):
            outer = singles[a]
            bx0, by0, bx1, by1 = self.holes[b]
            ys, xs = np.nonzero(self.labels[by0:by1, bx0:bx1] == b)
            if len(xs) == 0:
                continue
            px, py = xs[len(xs) // 2] + bx0, ys[len(ys) // 2] + by0
            rx0, ry0, rx1, ry1 = outer.roi
            if rx0 <= px < rx1 and ry0 <= py < ry1 and outer.mask[py - ry0, px - rx0]:
                return True
        return False

    def _connected_hole_sets(self, singles: dict[int, ShapeCandidate], adjacency: dict[int, set[int]]) -> set[frozenset]:
        """Connected sets of 2..max_merge neighbouring holes."""
        found: set[frozenset] = set()
        frontier = {frozenset([i]) for i in singles}
        for _ in range(max(0, self.params.max_merge - 1)):
            grown = {hole_set | {j} for hole_set in frontier for i in hole_set for j in adjacency[i] if j not in hole_set}
            grown -= found
            found |= grown
            frontier = grown
            if len(found) > MAX_HOLE_SETS:
                break
        return found

    # -- choosing
    def _best_distinct(self, candidates: list[ShapeCandidate]) -> list[ShapeCandidate]:
        """Good fits, larger unions first, without repeats or parts of a shape already kept."""
        good = sorted((c for c in candidates if c.fit.score >= self.params.fit_threshold), key=lambda c: (-len(c.holes), -c.fit.score))
        accepted: list[ShapeCandidate] = []
        for c in good:
            subsumed = any(c.holes < a.holes and a.fit.score >= c.fit.score - SUBSUMED_TOLERANCE for a in accepted)
            if subsumed or any(_candidate_iou(c, a) > DUPLICATE_IOU for a in accepted):
                continue
            accepted.append(c)
        return accepted

    def _add_cluttered_outlines(self, accepted: list[ShapeCandidate]) -> list[ShapeCandidate]:
        """Outlines with cluttered interiors that the hole analysis could not assemble.

        When such an outline covers shapes already found, those are either genuine Venn pieces (they
        fit better than their union, which is then dropped) or partial pieces of the one outline (it
        fits better than them all, and replaces them).
        """
        for outline in self._cluttered_outline_candidates():
            if any(_candidate_iou(outline, a) > CLUTTERED_DUPLICATE_IOU for a in accepted):
                continue
            union, pieces = _coverage(outline, accepted)
            if union.any() and _mask_iou(union, outline.mask) > VENN_UNION_IOU:
                if not (pieces and outline.fit.score > max(a.fit.score for a in pieces) + WHOLE_BEATS_PIECES):
                    continue
                accepted = [a for a in accepted if not any(a is p for p in pieces)]
            accepted.append(outline)
        return accepted

    def _cluttered_outline_candidates(self) -> list[ShapeCandidate]:
        """Closed curves whose interior is cluttered (text touching the outline, many crossing lines).

        Each ink component is filled; thin protrusions (lines leaving the shape, text written
        across the outline) are removed by an opening, and what remains is fitted.
        """
        n, labels, stats, _ = cv2.connectedComponentsWithStats(self.closed, connectivity=8)
        opening = int(math.ceil(max(self.heavy, 2.0 * self.sw))) + 1
        pad = opening + 3
        found = []
        for i in range(1, n):
            x, y, w, h, _area = stats[i]
            if min(w, h) < MIN_COMPONENT_SIDE * self.min_dim:
                continue
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(self.width, x + w + pad), min(self.height, y + h + pad)
            region = self._outline_region(labels[y0:y1, x0:x1] == i, opening)
            if region is None:
                continue
            candidate = _make_candidate(region, (x0, y0, x1, y1))
            if candidate is not None and candidate.fit.score >= self.params.fit_threshold:
                candidate.fit.attributes["from_component"] = True
                found.append(candidate)
        return found

    def _outline_region(self, component: np.ndarray, opening: int) -> np.ndarray | None:
        """The filled inside of one ink component without its protrusions; None for a word or a line."""
        filled = ndi.binary_fill_holes(component)
        enclosed = filled.sum() - component.sum()
        if enclosed < max(MIN_ENCLOSED_SHARE * component.sum(), 0.5 * self.min_dim * self.min_dim):
            return None
        opened = cv2.morphologyEx(filled.astype(np.uint8), cv2.MORPH_OPEN, disk(opening)).astype(bool)
        if not opened.any():
            return None
        region = _largest_component(opened)
        back = int(math.ceil(self.sw / 2.0))
        return cv2.erode(region.astype(np.uint8), disk(back)).astype(bool) if back else region

    def _add_leftover_regions(self, singles: dict[int, ShapeCandidate], accepted: list[ShapeCandidate]) -> list[ShapeCandidate]:
        """Holes not used by any shape become plain regions (areas between strokes).

        Subdivisions of a shape (a hole inside an accepted union, or one sharing a good part of the
        outline of a cluttered shape) are only kept with ``keep_subregions``.
        """
        covered = set().union(*[a.holes for a in accepted]) if accepted else set()
        tolerance = 2.0 * self.sw + 2.0
        shapes = list(accepted)
        for i, c in singles.items():
            if any(c is a for a in accepted):
                continue
            if i not in covered and c.fit.score < self.params.min_region_score:
                continue  # a thin sliver between strokes
            subdivision = i in covered or any(_cut_from(c, a, tolerance) for a in accepted)
            if subdivision and not self.params.keep_subregions:
                continue
            c.fit = _as_region(c.fit, subdivision)
            if not any(_candidate_iou(c, a) > DUPLICATE_IOU for a in shapes):
                shapes.append(c)
        return shapes

    def _measure_ink_density(self, shapes: list[ShapeCandidate]) -> None:
        """Ink share inside each shape: heavily scribbled interiors are crossed out."""
        for c in shapes:
            x0, y0, x1, y1 = c.roi
            inner = cv2.erode(c.mask.astype(np.uint8), disk(int(math.ceil(1.5 * self.sw)) + 1)).astype(bool)
            if inner.any():
                c.fit.attributes["ink_density"] = round(float(self.ink[y0:y1, x0:x1][inner].mean()), 3)


def _as_region(fit: ShapeFit, subdivision: bool) -> ShapeFit:
    """A fit relabelled as a plain region, marked as a subdivision of a shape when it is one."""
    attrs = {**fit.attributes, **({"subdivision": True} if subdivision else {})}
    return ShapeFit(ShapeType.REGION, fit.score, fit.scores, attrs)


def _coverage(outline: ShapeCandidate, accepted: list[ShapeCandidate]) -> tuple[np.ndarray, list[ShapeCandidate]]:
    """The union of the accepted shapes overlapping ``outline`` (in its box) and those lying
    (almost) entirely inside it."""
    x0, y0, x1, y1 = outline.roi
    union = np.zeros(outline.mask.shape, bool)
    pieces = []
    for a in accepted:
        ax0, ay0, ax1, ay1 = a.roi
        ix0, iy0, ix1, iy1 = max(x0, ax0), max(y0, ay0), min(x1, ax1), min(y1, ay1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        part = a.mask[iy0 - ay0 : iy1 - ay0, ix0 - ax0 : ix1 - ax0]
        union[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] |= part
        inside = np.count_nonzero(part & outline.mask[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0])
        if inside >= PIECE_INSIDE_SHARE * max(1, np.count_nonzero(a.mask)):
            pieces.append(a)
    return union, pieces


def _cut_from(region: ShapeCandidate, shape: ShapeCandidate, tolerance: float) -> bool:
    """True when ``region`` is an area cut out of a cluttered ``shape`` by lines or text."""
    return bool(
        shape.fit.attributes.get("from_component")
        and _candidate_iou(region, shape) > 0
        and _boundary_overlap(region, shape, tolerance) > SHARED_OUTLINE_SHARE
    )


# ----------------------------------------------------------------- pen lifts
FACING_MIN_COSINE = 0.4  # two stroke ends are joined only when they point at each other


def stroke_endpoints(ink: np.ndarray, sw: float, min_extent: float) -> list[tuple[tuple[int, int], tuple[float, float]]]:
    """Skeleton end points of long strokes with their outgoing direction (unit vector)."""
    skeleton = _long_stroke_skeleton(ink, min_extent)
    ys, xs = np.nonzero(neighbour_count(skeleton) == 1)
    steps = max(4, int(3 * sw))
    found = []
    for x, y in zip(xs, ys):
        path = _walk_skeleton(skeleton, (x, y), steps)
        if len(path) < 3:
            continue
        bx, by = path[-1]
        direction = np.array([x - bx, y - by], float)
        length = np.linalg.norm(direction)
        if length > 0:
            found.append(((int(x), int(y)), (float(direction[0] / length), float(direction[1] / length))))
    return found


def _long_stroke_skeleton(ink: np.ndarray, min_extent: float) -> np.ndarray:
    """The skeleton of the ink components at least ``min_extent`` long in x or y."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    long_enough = np.zeros(n, bool)
    long_enough[1:] = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]) >= min_extent
    return skeletonize(long_enough[labels])


_NEIGHBOURS = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dx, dy) != (0, 0)]


def _walk_skeleton(skeleton: np.ndarray, start: tuple[int, int], steps: int) -> list[tuple[int, int]]:
    """Follow the skeleton from an end point for up to ``steps`` pixels, never stepping back.

    The last pixel reached gives the direction the stroke comes from.
    """
    path = [start]
    previous = None
    current = start
    for _ in range(steps):
        following = _next_skeleton_pixel(skeleton, current, previous, path)
        if following is None:
            break
        previous, current = current, following
        path.append(current)
    return path


def _next_skeleton_pixel(skeleton: np.ndarray, current, previous, path) -> tuple[int, int] | None:
    """The first skeleton neighbour of ``current`` not visited yet."""
    cx, cy = current
    height, width = skeleton.shape
    for dx, dy in _NEIGHBOURS:
        px, py = cx + dx, cy + dy
        if 0 <= px < width and 0 <= py < height and skeleton[py, px] and (px, py) != previous and (px, py) not in path:
            return (px, py)
    return None


def bridge_gaps(ink: np.ndarray, sw: float, max_gap: float, min_extent: float) -> np.ndarray:
    """Join pen lifts: connect pairs of stroke end points that point at each other, closest first."""
    ends = stroke_endpoints(ink, sw, min_extent)
    if len(ends) < 2:
        return ink
    points = np.array([e[0] for e in ends], float)
    pairs = sorted(cKDTree(points).query_pairs(max_gap), key=lambda ij: np.linalg.norm(points[ij[0]] - points[ij[1]]))
    used: set[int] = set()
    bridged = ink.astype(np.uint8).copy()
    thickness = max(1, int(round(sw)))
    for i, j in pairs:
        if i in used or j in used or not _facing(points[i], ends[i][1], points[j], ends[j][1]):
            continue
        cv2.line(bridged, ends[i][0], ends[j][0], 1, thickness)
        used.update((i, j))
    return bridged.astype(bool)


def _facing(p: np.ndarray, p_direction, q: np.ndarray, q_direction) -> bool:
    """True when the stroke ending at ``p`` points towards ``q`` and the one ending at ``q`` towards ``p``."""
    v = q - p
    distance = np.linalg.norm(v)
    if distance < 1:
        return False
    v = v / distance
    return np.dot(v, p_direction) >= FACING_MIN_COSINE and np.dot(-v, q_direction) >= FACING_MIN_COSINE
