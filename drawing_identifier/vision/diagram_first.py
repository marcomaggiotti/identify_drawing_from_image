"""Find the hand-drawn diagrams before anything else (the triage step), so the page can be split
into a diagram channel and a text channel right after preprocessing.

Why a separate finder: the later steps look for closed outlines, but on a real manuscript page
the diagrams are often not closed rings. Peirce's graphs, for instance, are drawn as:

* a **line of identity** alone: a heavy bar between words, ``man ▬ ▬wounded``, with no outline;
* an **oval with gaps**: its ``(`` not meeting the top arc, or drawn as separate arcs ``( ... )``;
* an oval drawn tight round its words, touching the prose below, so no empty inside is left.

Three kinds of evidence are therefore collected, each grown into a region with the words that
belong to it, and regions that touch become one diagram:

1. **bars**: ink at least ``bar_thick_sw`` pen widths thick in a straight, elongated core (the
   writing's thick spots are short and round). A bar takes in the words written on the same line
   right next to it;
2. **ovals from arcs**: the ink's skeleton is cut at its branch points into pieces; the long
   pieces are grouped while they lie on one ellipse, and the ellipse is kept when the group's own
   arcs trace most of it (gaps allowed), on at least three of its four sides, and every arc lies
   on it. Working on the arcs, not on holes, finds broken and tight ovals alike;
3. **closed loops**: the existing hole test (:func:`drawing_identifier.vision.diagrams.loop_seeds`).

All sizes are in text-line heights (``lh``) or pen widths (``sw``), so the same settings work at
any resolution. The arcs are searched on a copy scaled so a text line is ``work_lh`` pixels high,
which keeps the search fast on large scans.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # x0, y0, x1, y1


@dataclass
class DiagramFirstParams:
    """Settings of the diagram-first finder (sizes in text-line heights ``lh`` or pen widths ``sw``)."""

    bars: bool = True  # lines of identity (heavy bars) start a diagram
    bar_thick_sw: float = 1.0  # a bar's core: ink whose half-thickness is at least this x pen width (2 pens thick)
    bar_thick_page: float = 1.3  # ... and thicker than this x the page's usual heavy-ish stroke (75th percentile)
    bar_min_lines: float = 0.9  # and at least this long
    bar_elongation: float = 3.0  # and this many times longer than thick (thick letters are round)
    bar_max_thick_lines: float = 0.7  # and thinner than this: a heavily written word is as thick as its letters
    bar_fill: float = 0.6  # and solid: the core fills this share of its rectangle (a word written heavily does not)
    bar_max_slope: float = 35.0  # degrees from horizontal: steeper thick strokes are letters (l, I, the bar of a Pi)
    bar_max_lines: float = 40.0  # longer is a rule, not a line between words (a bar touching the page's edge is its frame)
    bar_clear_lines: float = 0.7  # a bar has blank paper on both sides, this far out (a strike-through or
    bar_clear_share: float = 0.3  # an underline has letters there): at most this share of it may touch ink
    word_gap_lines: float = 2.0  # a bar or oval takes in words on its line up to this far away
    word_band_lines: float = 0.8  # ... whose middle is within this of the bar's line
    letter_gap_lines: float = 0.8  # then the letters of those words: closer than this (the 'm' of 'man')
    word_reach_lines: float = 8.0  # words reach at most this far on each side, from the end of the drawing's
    # own ink (a line of identity running out of an oval is the drawing: its word is counted from its free end)
    bar_alone_lines: float = 1.5  # a bar's line is blank this far past its words (a dash in prose is not)
    ovals: bool = True  # ovals traced by arcs (with gaps) start a diagram
    work_lh: float = 12.0  # the arcs are searched on a copy where a text line is this many pixels high
    arc_min_lines: float = 1.6  # skeleton pieces shorter than this are letters, not arcs
    oval_min_major_lines: float = 3.5  # an oval round words is at least this wide ...
    oval_min_minor_lines: float = 1.4  # ... and this high
    oval_max_ratio: float = 8.0  # longer / shorter axis
    oval_cover: float = 0.6  # the group's own arcs run along this share of the ellipse
    oval_side_cover: float = 0.5  # ... and along this share of both long sides and of at least one end
    oval_member_sw: float = 1.1  # every arc lies on the outline: 90% of its points within this many pen widths
    oval_near_lines: float = 3.0  # arcs this close to each other are tried together
    oval_max_group: int = 8  # at most this many arcs make one oval
    loops: bool = True  # closed loops (the hole test) start a diagram
    merge_overlap: float = 0.2  # regions overlapping by this share of the smaller one become one diagram
    same_line_lines: float = 4.0  # ... and two lines of identity on one line closer than this (man ▬  ▬wounded)
    pad_lines: float = 0.3  # margin round each region
    max_region_frac: float = 0.5  # a region bigger than this share of the page is not one diagram


@dataclass
class Region:
    """One diagram found before the analysis: its box (page pixels) and why it counts."""

    box: Box
    reasons: list[str] = field(default_factory=list)

    def to_list(self) -> list[int]:
        """``[x0, y0, x1, y1]``, the form the page survey stores."""
        return [int(v) for v in self.box]


def find_diagram_regions(
    ink: np.ndarray, sw: float, lh: float, p: DiagramFirstParams | None = None, gray: np.ndarray | None = None,
    ovals: list | None = None,
) -> list[Region]:
    """The page's hand-drawn diagrams as regions, top to bottom (see the module docstring).

    ``ovals``, when given, receives every oval found as ``(box, outline)`` in page pixels: the
    shape step uses them as cuts, since an oval drawn open or broken is no closed outline for
    the shape detector.
    """
    p = p or DiagramFirstParams()
    ink = ink.astype(bool)
    found: list[Region] = []
    joined_bars: list[tuple[Box, Box]] = []  # (bar, bar with its words) not alone on their line
    if p.bars:
        for b in heavy_bars(ink, sw, lh, p):
            box = _with_words(b, ink, lh, p)
            if _alone_on_its_line(box, ink, lh, p):  # a graph is written on a line of its own
                found.append(Region(box, ["line of identity"]))
            else:
                joined_bars.append((b, box))
    if p.ovals:
        found_ovals = gapped_oval_outlines(ink, sw, lh, p)
        if ovals is not None:
            ovals.extend(found_ovals)
        found += [Region(_with_words(b, ink, lh, p, from_ink_end=True), ["oval"]) for b, _ in found_ovals]
    if p.loops:
        from .diagrams import DiagramParams, loop_seeds

        found += [Region(b, ["closed outline"]) for b in loop_seeds(ink, sw, lh, DiagramParams(), gray)]
    found += _bars_into_figures(joined_bars, found, 2.0 * sw)
    regions = _merged(found, p.merge_overlap, p.same_line_lines * lh, 3.0 * lh)
    return _finished(regions, ink.shape, lh, p)


# ----------------------------------------------------------------------------- 1. bars
def heavy_bars(ink: np.ndarray, sw: float, lh: float, p: DiagramFirstParams) -> list[Box]:
    """Boxes of lines of identity: straight cores of ink at least two pen widths thick, long and
    elongated. Thick spots in the writing (a pressed loop, a full stop) are short or round."""
    dist = cv2.distanceTransform(ink.astype(np.uint8) * 255, cv2.DIST_L2, 5)
    # on a low-resolution scan every stroke is a few pixels and the pen-width estimate is low: a bar
    # must also stand out from the page's own strokes (their widths measured along the skeleton)
    usual = _stroke_widths(ink, dist)
    core = (dist >= max(1.5, p.bar_thick_sw * sw, 0.5 * p.bar_thick_page * usual)).astype(np.uint8)
    core = cv2.dilate(core, np.ones((3, 3), np.uint8))  # join a core broken by one thin pixel
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w < p.bar_min_lines * lh:
            continue
        piece = labels[y : y + h, x : x + w] == i
        pts, long, short = _core_extent(piece, (x, y), p.bar_max_thick_lines * lh)
        if h > w * np.tan(np.radians(p.bar_max_slope)) or not p.bar_min_lines * lh <= long <= p.bar_max_lines * lh:
            continue
        if _on_scan_border((x, y, w, h), ink.shape):
            continue
        solid = len(pts) / max(1.0, long * short) >= p.bar_fill
        thin = short <= p.bar_max_thick_lines * lh
        if long / short >= p.bar_elongation and solid and thin and _clear_sides(ink, pts, sw, lh, p):
            out.append((int(x), int(y), int(x + w), int(y + h)))
    return out


def _core_extent(piece: np.ndarray, offset: tuple[int, int], max_thick: float) -> tuple[np.ndarray, float, float]:
    """A thick core's pixels (in page coordinates, ``offset`` being where its box starts), its
    length and its thickness. When the box round it is thicker than ``max_thick`` the core may be
    a line with a word joined to one end: its thickness is then measured along the line, the word
    ignored."""
    pts = (np.column_stack(np.nonzero(piece)[::-1]) + list(offset)).astype(np.float32)
    (_, _), (a, b), _ = cv2.minAreaRect(pts)
    long, short = max(a, b), max(1.0, min(a, b))
    if short > max_thick:
        short = _straight_thickness(piece)
    return pts, long, short


def _on_scan_border(box: tuple, shape: tuple) -> bool:
    """Whether a box (x, y, w, h) touches the edge of an image of ``shape``: the scan's border."""
    x, y, w, h = box
    return x <= 1 or y <= 1 or x + w >= shape[1] - 1 or y + h >= shape[0] - 1


def _bars_into_figures(bars: list[tuple[Box, Box]], figures: list[Region], tol: float) -> list[Region]:
    """Lines of identity drawn into an oval or a closed outline (``man ▬(disgraced)``), with their words.

    Such a bar is not alone on its line (the figure continues it), so it was not a diagram on its
    own; touching the figure, it is part of it, and the word at its free end belongs to the graph.
    """
    out = []
    for bar, with_words in bars:
        grown = (bar[0] - tol, bar[1] - tol, bar[2] + tol, bar[3] + tol)
        if any(r.reasons != ["line of identity"] and _overlapping(grown, r.box, 0.0001) for r in figures):
            out.append(Region(with_words, ["line of identity"]))
    return out


def _stroke_widths(ink: np.ndarray, dist: np.ndarray) -> float:
    """The page's heavier strokes: the 75th percentile of the ink's width along its skeleton
    (on a copy at most 1200 px wide, enough for this and quick)."""
    from skimage.morphology import skeletonize

    s = min(1.0, 1200 / max(ink.shape))
    if s < 1.0:
        small = cv2.resize(ink.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_AREA) > 0
        d = cv2.distanceTransform(small.astype(np.uint8) * 255, cv2.DIST_L2, 5)
    else:
        small, d = ink, dist
    sk = skeletonize(small)
    return float(np.percentile(2 * d[sk], 75)) / s if sk.any() else 0.0


def _straight_thickness(piece: np.ndarray) -> float:
    """The thickness of a near-horizontal stroke measured column by column, when at least 80% of
    its columns lie on one straight, evenly thick line (the rest may be a word joined to an end);
    infinity when they do not (a word written heavily: its columns jump up and down)."""
    cols = np.nonzero(piece.any(axis=0))[0]
    if len(cols) < 5:
        return float("inf")
    rows = np.arange(piece.shape[0])[:, None]
    count = piece[:, cols].sum(axis=0).astype(float)
    centre = (piece[:, cols] * rows).sum(axis=0) / count
    t = float(np.median(count))
    slope, icpt = np.polyfit(cols, centre, 1)
    on_line = (np.abs(centre - (slope * cols + icpt)) <= max(1.5, 0.5 * t)) & (count <= 1.6 * t)
    return max(1.0, t) if on_line.mean() >= 0.8 else float("inf")


def _clear_sides(ink: np.ndarray, core: np.ndarray, sw: float, lh: float, p: DiagramFirstParams) -> bool:
    """Whether the bar runs through blank paper: along its middle 80%, at most ``bar_clear_share``
    of the cross-sections find ink on either side within ``bar_clear_lines`` (beyond the bar's
    own thickness). A line of identity joins words at its ends and has nothing above or below it;
    a strike-through has letters on both sides, an underline has them on one."""
    (cx, cy), (a, b), ang = cv2.minAreaRect(core)
    t = np.radians(ang if a >= b else ang + 90)
    along, across = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    half_len, half_thick = max(a, b) / 2, min(a, b) / 2
    H, W = ink.shape
    start = half_thick + sw + 1.0  # just past the stroke's own edge (the core is a pen width inside it)
    offsets = np.arange(start, max(start + 0.4 * lh, half_thick + p.bar_clear_lines * lh), 1.0)
    for side in (-1, 1):
        hits = []
        for u in np.linspace(-0.8 * half_len, 0.8 * half_len, 20):
            q = np.array([cx, cy]) + u * along + side * np.outer(offsets, across)
            q = np.round(q).astype(int)
            ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
            hits.append(bool(ink[q[ok, 1], q[ok, 0]].any()))
        if np.mean(hits) > p.bar_clear_share:
            return False
    return True


def _with_words(box: Box, ink: np.ndarray, lh: float, p: DiagramFirstParams, from_ink_end: bool = False) -> Box:
    """``box`` grown along its line to take in the words written right next to it.

    The ink in the box's band (``word_band_lines`` round its middle) is projected onto the page's
    width; the box is extended to the next ink up to ``word_gap_lines`` away (the next word), then
    on through that word's letters (gaps up to ``letter_gap_lines``), on each side. Working on the
    projection, not on separate pieces, takes in a word joined to the line by a cursive stroke too.
    Only one word gap is jumped on each side: on a line of prose the next words would follow.
    With ``from_ink_end`` (ovals) the words' reach (``word_reach_lines``) is counted from where the
    ink joined to the box stops: a line of identity drawn out of an oval leads to its word however
    long the line is. A bar's reach is counted from the bar itself, so a dash in a sentence cannot
    run along the whole line of prose."""
    x0, y0, x1, y1 = box
    mid = (y0 + y1) / 2
    band = p.word_band_lines * lh
    top, bottom = max(0, int(mid - band)), min(ink.shape[0], int(np.ceil(mid + band)) + 1)
    cols = ink[top:bottom].any(axis=0)
    word_gap, letter_gap, reach = p.word_gap_lines * lh, p.letter_gap_lines * lh, int(p.word_reach_lines * lh)
    if from_ink_end:
        right = _extend(cols, x1, +1, word_gap, letter_gap, reach)
        left = _extend(cols, x0, -1, word_gap, letter_gap, reach)
    else:
        right = min(_extend(cols, x1, +1, word_gap, letter_gap), x1 + reach)
        left = max(_extend(cols, x0, -1, word_gap, letter_gap), x0 - reach)
    rows = ink[top:bottom, left:right + 1].any(axis=1)
    ys = np.nonzero(rows)[0]
    if len(ys):
        y0, y1 = min(y0, top + int(ys[0])), max(y1, top + int(ys[-1]) + 1)
    return left, y0, right + 1, y1


def _alone_on_its_line(box: Box, ink: np.ndarray, lh: float, p: DiagramFirstParams) -> bool:
    """Whether the band of ``box``'s line is blank for ``bar_alone_lines`` on both sides of it:
    a line of identity with its words stands on a line of its own; a dash, an underline or a
    strike-through in a sentence has more words right next to it."""
    x0, y0, x1, y1 = box
    mid = (y0 + y1) / 2
    band = 0.4 * lh  # the middle of the line only: ascenders and descenders of the lines round it stay out
    top, bottom = max(0, int(mid - band)), min(ink.shape[0], int(np.ceil(mid + band)) + 1)
    gap = int(p.bar_alone_lines * lh)
    left = ink[top:bottom, max(0, x0 - gap) : max(0, x0 - 1)]
    right = ink[top:bottom, min(ink.shape[1], x1 + 1) : min(ink.shape[1], x1 + gap)]
    return not left.any() and not right.any()


def _extend(cols: np.ndarray, start: int, step: int, first_gap: float, gap: float, reach: float = float("inf")) -> int:
    """From column ``start`` going ``step`` (+1 right, -1 left): the last inked column reached
    when gaps of blank columns up to ``first_gap`` may be jumped once and up to ``gap`` after that,
    at most ``reach`` columns past the first blank column (the end of the ink joined to ``start``:
    a line drawn out of the box, however long, does not use up the words' reach)."""
    n = len(cols)
    x, last, blank, allowed, jumped = start, start, 0, first_gap, False
    free_from: int | None = None  # the first blank column: from here on we are looking for words
    while 0 <= x + step < n:
        x += step
        if free_from is None and not cols[x]:
            free_from = x
        if free_from is not None and abs(x - free_from) > reach:
            break
        if cols[x]:
            if blank > gap:
                jumped = True
                allowed = gap  # past the first word gap: only letter gaps from now on
            last, blank = x, 0
            if jumped:
                allowed = gap
        else:
            blank += 1
            if blank > allowed:
                break
    return last


# ----------------------------------------------------------------------------- 2. ovals from arcs
def gapped_ovals(ink: np.ndarray, sw: float, lh: float, p: DiagramFirstParams) -> list[Box]:
    """Boxes of ovals traced by arcs, gaps allowed (see the module docstring), in page pixels."""
    return [b for b, _ in gapped_oval_outlines(ink, sw, lh, p)]


SAME_OVAL_IOU = 0.6  # two arc groups tracing ovals this alike found the same oval


def gapped_oval_outlines(ink: np.ndarray, sw: float, lh: float, p: DiagramFirstParams) -> list[tuple[Box, list[tuple[float, float]]]]:
    """Ovals traced by arcs, gaps allowed, as ``(box, outline)`` in page pixels; the outline is the
    closed convex curve through the arcs (it bridges the gaps). Searched on a copy scaled to
    ``work_lh``; the same oval reached from several of its arcs is kept once."""
    s = min(1.0, p.work_lh / max(lh, 1.0))
    small = ink if s >= 1.0 else cv2.resize(ink.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_AREA) > 0
    finder = _OvalFinder(small, max(1.0, sw * s), lh * s, p)
    out: list[tuple[Box, list[tuple[float, float]]]] = []
    for fit in sorted(finder.ovals(), key=lambda f: -f["cover"]):
        box = tuple(int(round(v / s)) for v in fit["box"])
        outline = [(round(float(x) / s, 1), round(float(y) / s, 1)) for x, y in fit["hull"]]
        if any(_box_iou(box, b) >= SAME_OVAL_IOU or _shares_outline(outline, o, 2.0 * sw) for b, o in out):
            continue
        out.append((box, outline))
    return out


SHARED_OUTLINE = 0.3  # an oval with this much of its outline on another's is made of that one's arcs


def _shares_outline(a: list, b: list, tol: float) -> bool:
    """Whether outline ``a`` runs along outline ``b`` for a good part of its length: a small "oval"
    closed by the end of a bigger one and a stroke crossing it (a margin rule) is not an oval of its
    own. A real oval drawn inside another stays clear of the outer outline."""
    poly = np.array(b, np.float32).reshape(-1, 1, 2)
    pts = np.array(a, np.float32)
    if len(pts) < 3:
        return False
    # sample the outline evenly, not only at the hull's corners
    closed = np.vstack([pts, pts[:1]])
    seg = np.diff(closed, axis=0)
    n = np.maximum(1, (np.hypot(seg[:, 0], seg[:, 1]) / max(tol, 1.0)).astype(int))
    samples = np.vstack([closed[i] + seg[i] * (np.arange(k)[:, None] / k) for i, k in enumerate(n)])
    near = [abs(cv2.pointPolygonTest(poly, (float(x), float(y)), True)) <= tol for x, y in samples]
    return float(np.mean(near)) >= SHARED_OUTLINE


def _box_iou(a: Box, b: Box) -> float:
    """Intersection over union of two ``(x0, y0, x1, y1)`` boxes."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class _OvalFinder:
    """Groups skeleton arcs into ellipses on the (scaled) ink."""

    def __init__(self, ink: np.ndarray, sw: float, lh: float, p: DiagramFirstParams):
        """Cut the skeleton into arcs and keep the long ones."""
        self.ink, self.sw, self.lh, self.p = ink, sw, lh, p
        self.arcs = _skeleton_arcs(ink, p.arc_min_lines * lh)
        self.boxes = [cv2.boundingRect(a) for a in self.arcs]

    def ovals(self) -> list[dict]:
        """Every oval some group of arcs traces well enough: ``{box, hull, cover}`` (duplicates kept)."""
        out = []
        for i in range(len(self.arcs)):
            best = self._grow_group(i)
            if best is not None:
                out.append(best)
        return out

    def _neighbours(self, i: int) -> list[int]:
        """Arcs whose boxes come within ``oval_near_lines`` of arc ``i``'s box."""
        x, y, w, h = self.boxes[i]
        g = self.p.oval_near_lines * self.lh
        return [j for j, (X, Y, W, H) in enumerate(self.boxes) if j != i and X < x + w + g and X + W > x - g and Y < y + h + g and Y + H > y - g]

    def _grow_group(self, i: int) -> dict | None:
        """Start from arc ``i`` and add, one at a time, the neighbouring arc that most raises the
        ellipse's coverage while every arc still lies on it; return the final ellipse's box when it
        passes the tests (as the fit: box, outline, coverage), else None."""
        group, best = [i], self._fit([i])
        candidates = self._neighbours(i)
        while len(group) < self.p.oval_max_group:
            step = None
            for j in candidates:
                if j in group:
                    continue
                fit = self._fit(group + [j])
                if fit is not None and (best is None or fit["cover"] > best["cover"] + 0.03) and (step is None or fit["cover"] > step[1]["cover"]):
                    step = (j, fit)
            if step is None:
                break
            group.append(step[0])
            best = step[1]
        return best if best is not None and self._passes(best) else None

    def _fit(self, group: list[int]) -> dict | None:
        """The closed convex outline through the group's arcs (their convex hull) and how well they
        trace it; None when it is not a plausible oval (too small, too thin, too big) or one of the
        arcs does not lie on it (a word inside the oval is not part of its outline).

        A convex hull, not an ellipse, because hand-drawn ovals round words are mostly pill-shaped:
        long straight sides and round ends, which an ellipse fits badly at the ends."""
        pts = np.concatenate([self.arcs[k] for k in group])
        if len(pts) < 10:
            return None
        hull = cv2.convexHull(pts).reshape(-1, 2)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(hull)
        major, minor = max(rw, rh), min(rw, rh)
        p, lh = self.p, self.lh
        if minor < p.oval_min_minor_lines * lh or major < p.oval_min_major_lines * lh or major / max(minor, 1.0) > p.oval_max_ratio:
            return None
        H, W = self.ink.shape
        x, y, w, h = cv2.boundingRect(hull.astype(np.int32))
        if w * h > 0.25 * W * H:
            return None
        pad = int(4 * self.sw) + 2
        ox, oy = max(0, x - pad), max(0, y - pad)
        ww, hh = min(W, x + w + pad) - ox, min(H, y + h + pad) - oy
        outline = (np.round(hull) - [ox, oy]).astype(np.int32)
        curve = np.full((hh, ww), 255, np.uint8)
        cv2.polylines(curve, [outline.reshape(-1, 1, 2)], True, 0, 1)
        to_curve = cv2.distanceTransform(curve, cv2.DIST_L2, 3)
        for k in group:  # every arc must lie on the outline: an oval's strokes are smooth and convex,
            q = (self.arcs[k] - [ox, oy]).astype(int)  # letters wiggle away from it (measured: <= 1 vs >= 1.7 pens)
            if np.percentile(to_curve[q[:, 1], q[:, 0]], 90) > p.oval_member_sw * self.sw:
                return None
        own = np.full((hh, ww), 255, np.uint8)
        q = (pts - [ox, oy]).astype(int)
        own[q[:, 1], q[:, 0]] = 0
        to_own = cv2.distanceTransform(own, cv2.DIST_L2, 3)
        ring = np.column_stack(np.nonzero(curve == 0)[::-1])  # every pixel of the outline (x, y)
        near = to_own[ring[:, 1], ring[:, 0]] <= 2.5 * self.sw
        sides = _side_cover(ring + [ox, oy], near, (cx, cy), ang if rw >= rh else ang + 90, major)
        return {"box": (x, y, x + w, y + h), "hull": hull, "cover": float(near.mean()), "sides": sides}

    def _passes(self, fit: dict) -> bool:
        """The group's arcs trace enough of the outline: both long sides and at least one end (an
        oval may be left open at one end; two parallel strokes of prose cover no end, and the
        loops of a few letters leave one long side bare)."""
        p = self.p
        end_a, end_b, side_a, side_b = fit["sides"]
        return fit["cover"] >= p.oval_cover and min(side_a, side_b) >= p.oval_side_cover and max(end_a, end_b) >= p.oval_side_cover


def _side_cover(ring: np.ndarray, near: np.ndarray, centre: tuple[float, float], angle: float, major: float) -> list[float]:
    """Share of the outline traced by the arcs on each of its four sides: the two ends (beyond 60%
    of the half-length along the long axis) and the two long sides."""
    t = np.radians(angle)
    d = ring - np.array(centre)
    u = (d[:, 0] * np.cos(t) + d[:, 1] * np.sin(t)) / max(major / 2, 1.0)
    v = -d[:, 0] * np.sin(t) + d[:, 1] * np.cos(t)
    sides = [u > 0.6, u < -0.6, (np.abs(u) <= 0.6) & (v < 0), (np.abs(u) <= 0.6) & (v >= 0)]
    return [float(near[m].mean()) if m.any() else 0.0 for m in sides]


def _skeleton_arcs(ink: np.ndarray, min_len: float) -> list[np.ndarray]:
    """The ink's skeleton cut at its branch points into pieces; the pieces at least ``min_len``
    pixels long, each as an (n, 2) float32 array of (x, y) points."""
    from skimage.morphology import skeletonize

    sk = skeletonize(ink)
    neighbours = cv2.filter2D(sk.astype(np.uint8), -1, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT) - sk
    branch = cv2.dilate((sk & (neighbours >= 3)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats((sk & ~branch).astype(np.uint8), connectivity=8)
    arcs = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_len:
            ys, xs = np.nonzero(labels == i)
            arcs.append(np.column_stack([xs, ys]).astype(np.float32))
    return arcs


# ----------------------------------------------------------------------------- 3. regions
def _overlapping(a: Box, b: Box, share: float) -> bool:
    """Whether two boxes overlap by at least ``share`` of the smaller one (an oval inside another,
    a line of identity running into its oval). Boxes that only touch stay apart: on a page of
    graphs drawn close together each is its own diagram."""
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return False
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy >= share * max(1, smaller)


def _same_line(a: Box, b: Box, gap: float, low: float) -> bool:
    """Whether two one-line boxes (at most ``low`` tall) sit on the same line (each covers the
    middle of the other's height) at most ``gap`` apart side by side. Bigger figures are joined
    only when they touch: side by side they are separate diagrams."""
    if a[3] - a[1] > low or b[3] - b[1] > low:
        return False
    mid_a, mid_b = (a[1] + a[3]) / 2, (b[1] + b[3]) / 2
    level = b[1] <= mid_a <= b[3] or a[1] <= mid_b <= a[3]
    return level and a[0] - gap <= b[2] and b[0] - gap <= a[2]


def _merged(regions: list[Region], share: float, line_gap: float = 0.0, low: float = 0.0) -> list[Region]:
    """Regions that overlap (by ``share`` of the smaller), or two lines of identity on one line (at
    most ``low`` tall, within ``line_gap``: ``man ▬  ▬wounded``), joined into one, until none do.
    Ovals side by side stay apart: they are separate graphs."""
    regions = [Region(r.box, list(r.reasons)) for r in regions]
    changed = True
    while changed:
        changed = False
        for i in range(len(regions)):
            for j in range(i + 1, len(regions)):
                a, b = regions[i], regions[j]
                bars_only = a.reasons == b.reasons == ["line of identity"]  # two halves of one graph
                if _overlapping(a.box, b.box, share) or (bars_only and _same_line(a.box, b.box, line_gap, low)):
                    a.box = (min(a.box[0], b.box[0]), min(a.box[1], b.box[1]), max(a.box[2], b.box[2]), max(a.box[3], b.box[3]))
                    a.reasons = sorted(set(a.reasons + b.reasons))
                    del regions[j]
                    changed = True
                    break
            if changed:
                break
    return regions


def _finished(regions: list[Region], shape: tuple[int, int], lh: float, p: DiagramFirstParams) -> list[Region]:
    """Each region padded and clipped to the page, page-sized ones dropped, sorted top to bottom."""
    H, W = shape
    pad = p.pad_lines * lh
    out = []
    for r in regions:
        x0, y0, x1, y1 = r.box
        box = (max(0, int(x0 - pad)), max(0, int(y0 - pad)), min(W, int(np.ceil(x1 + pad))), min(H, int(np.ceil(y1 + pad))))
        if (box[2] - box[0]) * (box[3] - box[1]) <= p.max_region_frac * W * H:
            out.append(Region(box, r.reasons))
    return sorted(out, key=lambda r: (r.box[1], r.box[0]))


def channel_masks(ink: np.ndarray, regions: list[Region]) -> tuple[np.ndarray, np.ndarray]:
    """(diagram ink, text ink): the ink inside the diagram regions, and the rest (the prose)."""
    inside = np.zeros(ink.shape, bool)
    for r in regions:
        x0, y0, x1, y1 = r.box
        inside[y0:y1, x0:x1] = True
    ink = ink.astype(bool)
    return ink & inside, ink & ~inside


def cut_out(image: np.ndarray, keep: np.ndarray, sw: float) -> np.ndarray:
    """The page with only the ink in ``keep`` left on clean white paper.

    Each kept stroke is copied from the page with a rim of about a stroke width, so its soft
    edges stay as scanned; everything else (the text set aside, stains, the paper's grain)
    becomes white. Used for the "diagrams only" pictures.
    """
    grow = max(3, int(round(1.5 * sw)) | 1)
    near = cv2.dilate(keep.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))) > 0
    out = np.full_like(image, 255)
    out[near] = image[near]
    return out
