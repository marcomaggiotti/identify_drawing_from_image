"""Remove running prose from a manuscript page, keep only the diagrams.

Ported from the author's ``clean_eg.py`` and made scale-aware (the original
pixel constants were tuned on 826x1273 Houghton cards; here they are
fractions of the page diagonal or multiples of the pen width):

1. **cut ovals**: seal the ink with a closing, flood the background from
   the border; unreached white pockets are enclosed areas. A pocket counts as
   a cut when it is big enough and holds a little ink (the words floating
   inside); empty pockets are cursive loops.
2. **lines of identity**: strokes much heavier than the pen (distance
   transform), kept only near a cut.
3. cut and line seeds are grown into **diagram regions**.
4. ink is kept **by connected component**: any blob that reaches a diagram
   region is kept whole (outline, interior words, words hanging on lines),
   prose sharing a bounding box is not.

``reach`` trades cleanliness for completeness: larger values recover more
attached words but may grab neighbouring prose.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CleanParams:
    """Prose-removal settings; sizes are fractions of the page diagonal or multiples of the pen width."""

    seal_frac: float = 0.006  # closing that seals hand-drawn rings (x page diagonal)
    min_oval_frac: float = 0.0198  # sqrt(min pocket area) (x diagonal)
    max_oval_area_frac: float = 0.25  # reject page-sized pockets
    min_oval_w_frac: float = 0.020
    min_oval_h_frac: float = 0.012
    min_inside_ink: float = 0.05  # a cut encloses *some* ink
    thick_scale: float = 1.3  # heavy line: half-width >= thick_scale x pen width
    line_link_frac: float = 0.024  # heavy strokes kept only this close to a cut
    cluster_frac: float = 0.024  # dilation merging one figure's parts
    min_cluster_frac: float = 0.029  # sqrt(min region area) (x diagonal)
    reach_frac: float = 0.012  # cleanliness <-> completeness knob
    ignore_blue: bool = True  # archival stamps / blue pencil are not part of a graph
    stamp_corner: tuple[float, float] | None = None  # (h, w) fractions of a top-left stamp to ignore


MAX_BLUE_SHARE = 0.20  # a pocket with more blue pencil than this is a stamp or a note, not a cut
MAX_STAMP_SHARE = 0.30


def _square_kernel(n: float) -> np.ndarray:
    """A square structuring element of side ``n`` (at least 3)."""
    n = max(3, int(round(n)))
    return np.ones((n, n), np.uint8)


@dataclass
class _Ignored:
    """Ink that is never part of a graph: blue pencil and an archival stamp (255 = ignored)."""

    blue: np.ndarray
    stamp: np.ndarray

    def share(self, x: int, y: int, w: int, h: int) -> tuple[float, float]:
        """The blue and stamp shares of a box."""
        return (self.blue[y : y + h, x : x + w] > 0).mean(), (self.stamp[y : y + h, x : x + w] > 0).mean()

    def mask(self) -> np.ndarray:
        """True wherever ink is ignored."""
        return (self.blue > 0) | (self.stamp > 0)


def keep_mask(ink: np.ndarray, bgr: np.ndarray | None = None, stroke_width: float = 2.0, p: CleanParams | None = None) -> tuple[np.ndarray, dict]:
    """(bool mask of ink to keep, debug layers) for a bool ``ink`` mask; the steps are listed in the
    module docstring."""
    p = p or CleanParams()
    diagonal = float(np.hypot(*ink.shape))
    ink8 = ink.astype(np.uint8) * 255
    ignored = _Ignored(_blue_pencil(bgr, ink8, p), _stamp(ink8, p))
    ovals = _cut_ovals(ink8, ignored, diagonal, p)
    heavy = _heavy_lines_near(ovals, ink8, ignored, stroke_width, diagonal, p)
    diagram = _diagram_regions(ovals, heavy, diagonal, p)
    reach = cv2.dilate(diagram, _square_kernel(p.reach_frac * diagonal)) > 0
    keep = _components_reaching(ink8, reach)
    return keep, {"oval_seed": ovals > 0, "thick": heavy > 0, "diagram": diagram > 0}


def _blue_pencil(bgr: np.ndarray | None, ink8: np.ndarray, p: CleanParams) -> np.ndarray:
    """Clearly blue pixels (255), when ignoring blue pencil and the page is in colour."""
    if bgr is None or bgr.ndim != 3 or not p.ignore_blue:
        return np.zeros_like(ink8)
    b, g, r = (bgr[:, :, i].astype(np.int16) for i in range(3))
    return (((b - r) > 20) & ((b - g) > 10) & (b > 80)).astype(np.uint8) * 255


def _stamp(ink8: np.ndarray, p: CleanParams) -> np.ndarray:
    """The top-left stamp area (255), when one is configured."""
    stamp = np.zeros_like(ink8)
    if p.stamp_corner:
        height, width = ink8.shape
        stamp[: int(height * p.stamp_corner[0]), : int(width * p.stamp_corner[1])] = 255
    return stamp


def _cut_ovals(ink8: np.ndarray, ignored: _Ignored, diagonal: float, p: CleanParams) -> np.ndarray:
    """Step 1: enclosed pockets of paper big enough for a cut and holding a little ink (255)."""
    height, width = ink8.shape
    seal = max(3, int(round(p.seal_frac * diagonal)) | 1)
    sealed = cv2.morphologyEx(ink8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (seal, seal)), iterations=2)
    flood = sealed.copy()
    cv2.floodFill(flood, np.zeros((height + 2, width + 2), np.uint8), (0, 0), 255)
    pockets = cv2.bitwise_and(cv2.bitwise_not(sealed), cv2.bitwise_not(flood))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(pockets, 8)
    ovals = np.zeros_like(ink8)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if _is_cut(ink8, ignored, (x, y, w, h, area), diagonal, p):
            ovals[y : y + h, x : x + w][labels[y : y + h, x : x + w] == i] = 255
    return ovals


def _is_cut(ink8: np.ndarray, ignored: _Ignored, stats, diagonal: float, p: CleanParams) -> bool:
    """True for a pocket of the right size holding some ink, and not mostly blue pencil or stamp."""
    x, y, w, h, area = stats
    height, width = ink8.shape
    if not ((p.min_oval_frac * diagonal) ** 2 < area < p.max_oval_area_frac * height * width):
        return False
    if w < p.min_oval_w_frac * diagonal or h < p.min_oval_h_frac * diagonal:
        return False
    if (ink8[y : y + h, x : x + w] > 0).mean() < p.min_inside_ink:
        return False  # empty pocket: a cursive loop, not a cut
    blue, stamp = ignored.share(x, y, w, h)
    return not (blue > MAX_BLUE_SHARE or stamp > MAX_STAMP_SHARE)


def _heavy_lines_near(ovals, ink8, ignored: _Ignored, stroke_width: float, diagonal: float, p: CleanParams) -> np.ndarray:
    """Step 2: ink much heavier than the pen (lines of identity), only near a cut (255)."""
    dist = cv2.distanceTransform(ink8, cv2.DIST_L2, 5)
    heavy = ((dist >= max(2.0, p.thick_scale * stroke_width)) * 255).astype(np.uint8)
    heavy[ignored.mask()] = 0
    return cv2.bitwise_and(heavy, cv2.dilate(ovals, _square_kernel(p.line_link_frac * diagonal)))


def _diagram_regions(ovals, heavy, diagonal: float, p: CleanParams) -> np.ndarray:
    """Step 3: cuts and lines grown into regions; regions too small for a figure are dropped (255)."""
    c = p.cluster_frac * diagonal
    grown = cv2.morphologyEx(cv2.dilate(cv2.bitwise_or(ovals, heavy), _square_kernel(c)), cv2.MORPH_CLOSE, _square_kernel(c + 8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grown, 8)
    diagram = np.zeros_like(ovals)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > (p.min_cluster_frac * diagonal) ** 2:
            diagram[labels == i] = 255
    return diagram


def _components_reaching(ink8: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """Step 4: whole ink components that touch the reach of a diagram region."""
    n, labels = cv2.connectedComponents(ink8, connectivity=8)
    touched = np.zeros(n, bool)
    touched[np.unique(labels[reach & (ink8 > 0)])] = True
    touched[0] = False
    return touched[labels]


def clean_page(bgr: np.ndarray, ink: np.ndarray, stroke_width: float = 2.0, p: CleanParams | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """(page with only the diagram ink on white paper, keep mask, debug layers)."""
    keep, dbg = keep_mask(ink, bgr, stroke_width, p)
    out = np.full_like(bgr, 255)
    out[keep] = bgr[keep]
    return out, keep, dbg


def debug_overlay(bgr: np.ndarray, dbg: dict) -> np.ndarray:
    """The page with the diagram regions tinted, the cuts in red and the heavy lines in green."""
    vis = bgr.copy()
    vis[dbg["diagram"]] = (0.55 * vis[dbg["diagram"]] + np.array([0, 0, 115])).astype(np.uint8)
    vis[dbg["oval_seed"]] = (0, 0, 255)
    vis[dbg["thick"]] = (0, 200, 0)
    return vis
