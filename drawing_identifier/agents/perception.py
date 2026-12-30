"""Perception agents: preprocessing, triage, shapes, connections, text layout, topology."""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import replace
from typing import Any

import cv2
import numpy as np

from ..prompts import ORIENTATION_PROMPT, PAGE_SURVEY_PROMPT, SYSTEM_PROMPT
from ..schema import BBox, Connection, ConnectionType, Endpoint, ImageInfo, Shape, ShapeType, TextItem
from ..vision.geometry import resample_polyline, simplify
from ..vision.lines import LineParams, extract_lines, shape_ring_mask
from ..vision.image_utils import rotate
from ..vision.preprocess import polisher_for, preprocess
from ..vision.shapes import ShapeDetectorParams, detect_shapes
from ..vision.text_layout import estimate_text_height, group_text
from ..vision.topology import update_topology
from .base import Agent, AgentReport, AnalysisContext
from .parts import DIAGRAM_KEY, DiagramPart, diagram_entries, per_part, placed, part_of

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- preprocess
class PreprocessAgent(Agent):
    name = "preprocess"
    description = "Crop the page from the scanner frame, fix orientation (asks the VLM when unsure), flatten the background and binarise the ink."
    provides = ("preprocessed",)
    uses_vlm = True
    # Preprocessing runs once per analysis: it makes the cleaned working image that every later
    # step measures its coordinates on, so it never makes anything stale (and never re-runs).
    invalidates = ()

    def run(self, ctx: AnalysisContext, rotation: int | None = None, **_: Any) -> AgentReport:
        """Make the working image once: crop, turn upright, binarise; optionally cut out far text.

        Steps, in order: preprocess with a fixed (``rotation``, a workflow node setting) or
        estimated rotation, let the VLM settle upright vs upside down when unsure, cut out
        text far from the drawings when ``clean_prose`` is on, and record the image facts on
        the graph. A second call on the same analysis is skipped: the image is already made
        and the later steps' coordinates are measured on it.
        """
        if ctx.prep is not None:
            return AgentReport(self.name, "skipped: the page is already preprocessed (it is done once)", skipped=True)
        fixed = rotation if rotation is not None else _configured_rotation(self.config.preprocess.orientation)
        prep = self._preprocess(ctx, fixed)
        how = "fixed" if fixed is not None else "classical"
        if fixed is None:
            prep, how = self._orient_with_vlm(ctx, prep, how)
        if self.config.preprocess.clean_prose:
            _cut_far_text(ctx, prep, self.config.preprocess.clean_reach)
        ctx.prep = prep
        ctx.graph.image = _image_info(ctx.source, prep)
        ctx.graph.notes.extend(prep.notes)
        w, h = ctx.graph.image.width, ctx.graph.image.height
        return AgentReport(
            self.name,
            f"working image {w}x{h}, rotation {prep.rotation} ({how}), stroke width {prep.stroke_width:.1f}px",
            {"rotation": prep.rotation, "orientation_method": how, "stroke_width": prep.stroke_width},
        )

    def _preprocess(self, ctx: AnalysisContext, rotation: int | None):
        """Run the image preprocessing with this step's settings; ``None`` estimates the rotation."""
        cfg = self.config.preprocess
        return preprocess(ctx.original, rotation, polisher_for(cfg), cfg.orientation_params, cfg.stroke_width)

    def _orient_with_vlm(self, ctx: AnalysisContext, prep, how: str):
        """Ask the VLM whether the page is upside down, when the settings say it is worth a call.

        Returns the (possibly re-made) preprocessing and how the rotation was decided:
        ``vlm`` when the VLM turned the page, ``classical+vlm`` when it confirmed it.
        """
        if self.vlm is None or not _ask_vlm_orientation(self.config.preprocess.orientation_use_vlm, prep):
            return prep, how
        choice = self._ask_orientation(prep.image)
        if choice == 0:
            return prep, "classical+vlm"
        if choice is None:
            return prep, how
        return self._preprocess(ctx, (prep.rotation + choice) % 360), "vlm"

    def _ask_orientation(self, img: np.ndarray) -> int | None:
        """Show the page as-is and upside-down side by side; returns extra rotation (0 or 180)."""
        h, w = img.shape[:2]
        s = 700.0 / max(h, w)
        small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        tiles = []
        for i, r in enumerate((0, 180), 1):
            t = rotate(small, r).copy()
            t = cv2.copyMakeBorder(t, 60, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(t, str(i), (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 3)
            tiles.append(t)
        hh = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
        sheet = cv2.hconcat(tiles)
        prompt = ORIENTATION_PROMPT.format(n=2) + "\n(The two candidates are shown side by side in one image, labelled 1 and 2 in red.)"
        try:
            ans = self.vlm.generate_json(prompt, [sheet], system=SYSTEM_PROMPT, max_tokens=200)
            return {1: 0, 2: 180}.get(_upright_choice(ans))
        except Exception as e:  # VLM trouble must never break the pipeline
            log.warning("orientation VLM call failed: %s", e)
            return None


def _configured_rotation(orientation: Any) -> int | None:
    """The rotation fixed in the config: ``auto`` -> ``None`` (estimate it), ``none`` -> 0, else degrees."""
    mode = str(orientation).lower()
    if mode == "auto":
        return None
    return 0 if mode == "none" else int(orientation)


def _cut_far_text(ctx: AnalysisContext, prep, reach: float) -> None:
    """Remove ink that is not attached to a drawing, so the shape search sees only the diagrams.

    The full ink is kept on ``prep.ink_full`` because the text-only step and the UI still
    need the text that was cut out; the cut-out ink is kept as the ``far_text_mask`` artifact.
    """
    from ..vision.clean import CleanParams, keep_mask

    keep, _ = keep_mask(prep.ink, prep.image, prep.stroke_width, CleanParams(reach_frac=reach))
    removed = 1.0 - keep.sum() / max(1, prep.ink.sum())
    prep.ink_full = prep.ink
    ctx.artifacts["far_text_mask"] = prep.ink & ~keep
    prep.ink = prep.ink & keep
    prep.notes.append(f"text far from the drawings cut out: {removed:.0%} of the ink")


def _image_info(source: str | None, prep) -> ImageInfo:
    """The image facts the graph keeps: original and working size, rotation, crop, scale, pen width."""
    h, w = prep.ink.shape
    ow, oh = prep.original_size
    crop = BBox(x=prep.crop[0], y=prep.crop[1], w=prep.crop[2], h=prep.crop[3]) if prep.crop else None
    return ImageInfo(
        path=source,
        original_width=ow,
        original_height=oh,
        width=w,
        height=h,
        rotation=prep.rotation,
        crop=crop,
        scale=round(prep.scale, 5),
        stroke_width=round(prep.stroke_width, 2),
    )


def _ask_vlm_orientation(mode: bool | str, prep) -> bool:
    """Whether to spend a VLM call on the 0-vs-180 question.

    ``true``/``always``: every page. ``vertical`` (default): only when the classical
    estimate turned the page, where 90 vs 270 is a guess; an upright-looking page
    skips the call, which saves one slow request per page on a local model.
    ``false``/``never``: never.
    """
    m = str(mode).strip().lower()
    if m in ("false", "never", "no", "0", "none"):
        return False
    if m in ("true", "always", "yes", "1"):
        return True
    return bool(prep.rotation % 180)


def _upright_choice(ans: Any) -> int:
    """Read the candidate number from an orientation answer.

    Small local models often answer a bare number (``2``), a string (``"1"``) or a list
    instead of ``{"upright": 2}``.
    """
    if isinstance(ans, list) and ans:
        ans = ans[0]
    if isinstance(ans, dict):
        ans = ans.get("upright", ans.get("answer", 1))
    if isinstance(ans, (int, float)):
        return int(ans)
    m = re.search(r"\d+", str(ans))
    return int(m.group()) if m else 1


# --------------------------------------------------------------------------- triage (page survey)
CONTENT_KINDS = ("prose", "diagram", "formula", "drawing")


class TriageAgent(Agent):
    name = "triage"
    description = (
        "Find the hand-drawn diagrams first (every page is assumed hand-written / hand-drawn): lines of identity (heavy "
        "bars between words), ovals traced by arcs even with gaps, and closed loops, each with the words on its line; "
        "then the page's mix of prose, diagrams, formulas and drawings (a VLM, when available, refines the mix)."
    )
    requires = ("preprocessed",)
    provides = ("triaged",)
    uses_vlm = True
    # run again (e.g. with rectangles a person corrected), everything built on the old regions is stale
    invalidates = ("separated", "shapes", "connections", "text_regions", "text_read", "topology", "verified", "eg",
                   "text_blocks", "diagrams", "vlm_analysis", "diagram_check")

    def run(self, ctx: AnalysisContext, regions: list | None = None, **_: Any) -> AgentReport:
        """Find the diagram regions and measure the page's mix of writing and diagrams; a VLM, when
        available, refines the shares.

        ``regions``, when given, are the diagram rectangles ``[x0, y0, x1, y1]`` (working-page
        pixels) a person drew or corrected: they are used as they are instead of being found, and
        the VLM is not asked again (its earlier description of the page is kept). Run a second
        time, triage first puts back the whole page the ``separate`` step had cut down, so the
        next steps start again from the new regions.
        """
        restore_before_separate(ctx)
        given = _given_regions(regions, ctx.prep.size)
        survey = self._classical(ctx.prep, given)
        if given is None:
            survey.update(self._ask_vlm(ctx.prep.page_image))
        else:
            earlier = ctx.graph.page or {}
            survey.update({k: earlier[k] for k in ("diagram_kinds", "description") if k in earlier})
        g = ctx.graph
        g.page = survey
        if survey.get("description") and not g.summary:
            g.summary = survey["description"]
        mix = ", ".join(f"{k} {v:.0%}" for k, v in survey["contents"].items() if v >= 0.01) or "no ink"
        boxes = region_table(survey["diagram_regions"])
        where = "; ".join(f"{r['id']} at ({r['x']}, {r['y']}) {r['width']}×{r['height']}" for r in boxes)
        return AgentReport(
            self.name,
            f"page: {mix}; {len(boxes)} diagram region(s) ({survey['method']})" + (f": {where}" if where else ""),
            {"contents": survey["contents"], "n_diagram_regions": len(boxes), "ink_fraction": survey["ink_fraction"], "regions": boxes},
        )

    def _ask_vlm(self, image: np.ndarray) -> dict[str, Any]:
        """The VLM's page survey, or nothing when there is no VLM or its answer is unusable."""
        if self.vlm is None:
            return {}
        try:
            ans = self.vlm.generate_json(PAGE_SURVEY_PROMPT, [image], system=SYSTEM_PROMPT, max_tokens=400)
        except Exception as e:  # VLM trouble must never break the pipeline
            log.warning("page survey VLM call failed: %s", e)
            return {}
        return _vlm_survey(ans)

    def _classical(self, prep, given: list[list[int]] | None = None) -> dict[str, Any]:
        """The diagram regions found first (vision.diagram_first), and the share of the ink inside them.

        Done before any shape or text step, on the whole page: the regions decide what the
        ``separate`` step keeps for the diagram channel, so the later steps never see the prose.
        With ``given`` regions (a person's rectangles) those are the regions, and only the ovals
        inside them are kept as cuts for the shape step.
        """
        from ..vision.diagram_first import DiagramFirstParams, find_diagram_regions
        from ..vision.text_blocks import line_height

        ink = prep.page_ink.astype(bool)
        total = int(ink.sum())
        lh = line_height(None, ink, prep.stroke_width)
        params = DiagramFirstParams(**self.config.triage.diagram_first)
        ovals: list = []
        regions = find_diagram_regions(ink, prep.stroke_width, lh, params, gray=prep.page_gray, ovals=ovals)
        if given is not None:
            from ..vision.diagram_first import Region

            regions = [Region(tuple(b), [GIVEN_REASON]) for b in given]
            ovals = [o for o in ovals if any(_centre_in(o[0], b) for b in given)]
        inside = np.zeros(ink.shape, bool)
        for r in regions:
            x0, y0, x1, y1 = r.box
            inside[y0:y1, x0:x1] = True
        diagram = float((inside & ink).sum()) / total if total else 0.0
        return {
            "method": "classical" if given is None else "given",
            "contents": {"prose": round(1.0 - diagram, 3), "diagram": round(diagram, 3), "formula": 0.0, "drawing": 0.0},
            "diagram_regions": [r.to_list() for r in regions],
            # every oval, open or broken ones included, with its outline: the shape step adds them as cuts
            "ovals": [{"bbox": list(b), "outline": outline} for b, outline in ovals],
            "diagram_reasons": [r.reasons for r in regions],
            "line_height": round(float(lh), 1),
            "ink_fraction": round(total / ink.size, 4) if ink.size else 0.0,
        }


GIVEN_REASON = "given by you"  # why a region counts when a person drew or corrected its rectangle


def _given_regions(regions: list | None, size: tuple[int, int]) -> list[list[int]] | None:
    """A person's rectangles ``[x0, y0, x1, y1]`` clipped to the page, the empty or malformed ones
    dropped, top to bottom (then left to right) as triage lists its own; None when none was given
    (triage then finds them itself). An empty list is kept: no diagram on the page."""
    if regions is None:
        return None
    w, h = size
    out = []
    for r in regions:
        try:
            x0, y0, x1, y1 = (int(round(float(v))) for v in r)
        except (TypeError, ValueError):
            continue
        x0, x1 = sorted((min(max(x0, 0), w), min(max(x1, 0), w)))
        y0, y1 = sorted((min(max(y0, 0), h), min(max(y1, 0), h)))
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            out.append([x0, y0, x1, y1])
    return sorted(out, key=lambda b: (b[1], b[0]))


def _centre_in(box, region) -> bool:
    """Whether the centre of ``box`` lies inside ``region`` (both ``[x0, y0, x1, y1]``)."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def region_table(regions: list) -> list[dict[str, Any]]:
    """The diagram regions as the rectangles people read and edit: D1, D2… with the top-left
    corner (x, y), width and height in working-page pixels."""
    return [{"id": f"D{i}", "x": int(x0), "y": int(y0), "width": int(x1 - x0), "height": int(y1 - y0)}
            for i, (x0, y0, x1, y1) in enumerate(regions, 1)]


BEFORE_SEPARATE = "before_separate"  # the artifact holding the page as it was before the separate step cut it


def remember_before_separate(ctx: AnalysisContext) -> None:
    """Keep the page as it is before the separate step cuts it down (once), so triage or separate,
    run again, can start from the whole page."""
    prep = ctx.prep
    if BEFORE_SEPARATE not in ctx.artifacts:
        ctx.artifacts[BEFORE_SEPARATE] = {
            "image": prep.image, "gray": prep.gray, "ink": prep.ink, "image_full": prep.image_full,
            "gray_full": prep.gray_full, "ink_full": prep.ink_full, "far_text_mask": ctx.artifacts.get("far_text_mask"),
        }


def restore_before_separate(ctx: AnalysisContext) -> None:
    """Put back the page as it was before the separate step (nothing to do when it has not run),
    and forget the diagram pictures it cut."""
    kept = ctx.artifacts.pop(BEFORE_SEPARATE, None)
    if kept is None or ctx.prep is None:
        return
    prep = ctx.prep
    prep.image, prep.gray, prep.ink = kept["image"], kept["gray"], kept["ink"]
    prep.image_full, prep.gray_full, prep.ink_full = kept["image_full"], kept["gray_full"], kept["ink_full"]
    if kept["far_text_mask"] is None:
        ctx.artifacts.pop("far_text_mask", None)
    else:
        ctx.artifacts["far_text_mask"] = kept["far_text_mask"]
    ctx.parts = []


# --------------------------------------------------------------------------- separate (two channels)
class SeparateAgent(Agent):
    name = "separate"
    description = (
        "Split the ink into two channels right after triage, diagrams first: the diagram channel (the ink in the "
        "diagram regions) is cut into one picture per diagram, and the shape, line and text-layout steps look at "
        "each picture on its own; the text not related to the diagrams is set aside for the Text only view and the "
        "text-blocks step. Nothing is cut when no diagram was found."
    )
    requires = ("triaged",)
    provides = ("separated",)
    invalidates = ("shapes", "connections", "text_regions", "topology", "verified", "eg", "text_blocks", "diagrams")

    def run(self, ctx: AnalysisContext, **_: Any) -> AgentReport:
        """Keep only the diagram channel in ``prep.ink`` (the whole page stays in ``prep.ink_full`` and
        the text channel in the ``far_text_mask`` artifact), then cut each diagram out as its own
        picture (``ctx.parts``), listed at once in ``graph.diagrams`` so the Diagrams tab shows them."""
        restore_before_separate(ctx)  # run again, it starts from the whole page
        prep = ctx.prep
        ctx.parts = []
        regions = (ctx.graph.page or {}).get("diagram_regions") or []
        if not self.config.separate.enabled:
            return AgentReport(self.name, "skipped: separate.enabled is false (every step sees all the ink)", skipped=True)
        if not regions:
            return AgentReport(self.name, "no diagram found by triage: nothing cut, every step sees all the ink", skipped=True)
        ink = prep.page_ink.astype(bool)
        lh = (ctx.graph.page or {}).get("line_height") or 20.0
        given = (ctx.graph.page or {}).get("method") == "given"
        diagram, text = _split_channels(ink, regions, self.config.separate.margin_lines * lh, lh, given)
        remember_before_separate(ctx)
        _keep_only_diagrams(prep, ink, diagram)
        ctx.artifacts["far_text_mask"] = text
        share = text.sum() / max(1, int(ink.sum()))
        prep.notes.append(f"text not related to the diagrams set aside: {share:.0%} of the ink")
        summary = f"diagram channel: {len(regions)} region(s), {1 - share:.0%} of the ink; text channel: {share:.0%}"
        if self.config.separate.one_image_per_diagram:
            ctx.parts = self._cut_out(ctx, regions, lh)
            ctx.graph.diagrams = [p.entry() for p in ctx.parts]
            sizes = ", ".join(f"{p.id} {p.size[0]}×{p.size[1]}" for p in ctx.parts)
            summary += f"; {len(ctx.parts)} diagram picture(s), each looked at on its own: {sizes}"
        return AgentReport(self.name, summary, {"n_regions": len(regions), "text_share": round(float(share), 3), "n_diagrams": len(ctx.parts)})

    def _cut_out(self, ctx: AnalysisContext, regions: list, lh: float) -> list:
        """Each diagram of the channel as its own picture (:func:`~drawing_identifier.agents.parts.find_parts`),
        found with the ``diagrams`` settings; the growth round a seed stays within the channel's margin
        (further out is the next diagram, never the same one)."""
        from ..vision.diagrams import DiagramParams
        from .parts import find_parts

        cfg, prep = self.config.diagrams, ctx.prep
        params = DiagramParams(
            faint_gray=cfg.faint_gray, min_area_lines2=cfg.min_area_lines2, grow_lines=min(cfg.grow_lines, self.config.separate.margin_lines),
            pad_lines=cfg.pad_lines, whole_drawing=cfg.whole_drawing, frame_lines=cfg.frame_lines, split_lines=cfg.split_lines,
        )
        return find_parts(prep.ink, prep.page_image, prep.gray, prep.stroke_width, lh, params, regions)


def _keep_only_diagrams(prep, ink: np.ndarray, diagram: np.ndarray) -> None:
    """From here on every step sees the diagrams only: the ink, the image and the grey page are cut
    down to the diagram channel (white paper elsewhere), so the shapes, the lines, the VLMs, the
    text reader and the pictures never get the prose back. The whole page stays in ``ink_full``,
    ``image_full`` and ``gray_full`` for the text steps and the page views."""
    from ..vision.diagram_first import cut_out

    if prep.image_full is None:
        prep.image_full, prep.gray_full = prep.image, prep.gray
    prep.ink_full = ink
    prep.ink = diagram
    prep.image = cut_out(prep.image_full, diagram, prep.stroke_width)
    gray = cut_out(cv2.cvtColor(prep.gray_full, cv2.COLOR_GRAY2BGR) if prep.gray_full.ndim == 2 else prep.gray_full, diagram, prep.stroke_width)
    prep.gray = gray[:, :, 0] if prep.gray_full.ndim == 2 else gray


FIGURE_HOLE_LINES2 = 4.0  # a piece of ink enclosing paper this big (in squared text lines) is a figure
FIGURE_TALL_LINES = 2.5  # ... and so is an open outline this tall
FIGURE_SPAN_LINES2 = 16.0  # ... spanning this much paper (its convex hull, in squared text lines)
FIGURE_SPARSE = 0.15  # ... with ink on at most this share of it (an outline, not a clump of prose)


def diagram_channel(ctx: AnalysisContext) -> np.ndarray | None:
    """The diagram ink the ``separate`` step keeps (or will keep) for the triage regions, or None
    when triage found nothing. Lets the triage picture show the cut-out right when the diagrams
    are recognised, with exactly the split the next step applies."""
    regions = (ctx.graph.page or {}).get("diagram_regions") or []
    if ctx.prep is None or not regions:
        return None
    lh = (ctx.graph.page or {}).get("line_height") or 20.0
    given = (ctx.graph.page or {}).get("method") == "given"
    return _split_channels(ctx.prep.page_ink.astype(bool), regions, ctx.config.separate.margin_lines * lh, lh, given)[0]


def _split_channels(ink: np.ndarray, regions: list[list[int]], margin: float, lh: float, given: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(diagram ink, text ink). The ink inside the regions is diagram ink; a piece of ink reaching
    out of them is kept whole when at least half of it lies inside them grown by ``margin`` (a line
    leaving a diagram is never cut in two), else only its part inside is kept (a long stray stroke
    or a prose line touching an oval does not drag the rest of the page into the diagram). A piece
    that is a figure by itself (it encloses paper bigger than a few letters) is always diagram ink,
    whether triage framed it or not: only writing is ever set aside.

    ``given``: the regions are rectangles a person drew. They are taken as they are: no margin, and
    no figure outside them is brought in (a piece is still kept whole when most of it is inside).
    """
    H, W = ink.shape
    near, strict = np.zeros(ink.shape, bool), np.zeros(ink.shape, bool)
    m = 0 if given else int(round(margin))
    for x0, y0, x1, y1 in regions:
        near[max(0, y0 - m) : min(H, y1 + m), max(0, x0 - m) : min(W, x1 + m)] = True
        strict[max(0, y0) : min(H, y1), max(0, x0) : min(W, x1)] = True
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    total = np.bincount(labels[ink], minlength=n)
    inside = np.bincount(labels[ink & near], minlength=n)
    whole = inside * 2 >= np.maximum(total, 1)
    if not given:
        whole |= _figures(labels, stats, lh)
    whole[0] = False
    # a piece mostly inside (the margin helps a word end or a line leaving the diagram) is kept
    # whole; of the others only the part inside the region itself is kept, so the margin never
    # brings in bits of the prose lines just above or below a diagram
    diagram = (whole[labels] & ink) | (ink & strict)
    return diagram, ink & ~diagram


def _figures(labels: np.ndarray, stats: np.ndarray, lh: float) -> np.ndarray:
    """Per ink piece: whether it is a figure by itself. Either it encloses paper bigger than a few
    letters (a closed outline; a letter's loop is far smaller), or it is an open outline: taller
    than a text line or two and spanning a wide stretch of paper with little ink in it (a frame
    with a gap). A straight stroke (a margin rule, a stray line across the page) spans almost no
    paper, and a clump of joined-up prose is dense."""
    from scipy.ndimage import binary_fill_holes

    min_hole, min_span = FIGURE_HOLE_LINES2 * lh * lh, FIGURE_SPAN_LINES2 * lh * lh
    out = np.zeros(len(stats), bool)
    for i in range(1, len(stats)):
        x, y, w, h, area = stats[i]
        if w * h - area < min_hole:
            continue
        piece = labels[y : y + h, x : x + w] == i
        if int((binary_fill_holes(piece) & ~piece).sum()) >= min_hole:
            out[i] = True
        elif h >= FIGURE_TALL_LINES * lh:
            pts = np.column_stack(np.nonzero(piece)[::-1]).astype(np.int32)
            span = cv2.contourArea(cv2.convexHull(pts))
            out[i] = span >= min_span and area <= FIGURE_SPARSE * span
    return out


MAX_DIAGRAM_KINDS = 8
MAX_DESCRIPTION_CHARS = 400


def _vlm_survey(ans: Any) -> dict[str, Any]:
    """The usable part of a VLM survey answer (shares renormalised to sum to 1)."""
    if not isinstance(ans, dict):
        return {}
    out: dict[str, Any] = {}
    shares = _content_shares(ans.get("contents"))
    if shares:
        out["contents"] = shares
        out["method"] = "vlm"
    kinds = ans.get("diagram_kinds")
    if isinstance(kinds, list):
        out["diagram_kinds"] = [str(k) for k in kinds if k][:MAX_DIAGRAM_KINDS]
    if isinstance(ans.get("n_diagrams"), (int, float)):
        out["n_diagrams"] = int(ans["n_diagrams"])
    if ans.get("description"):
        out["description"] = str(ans["description"])[:MAX_DESCRIPTION_CHARS]
    return out


def _content_shares(raw: Any) -> dict[str, float]:
    """Prose / diagram / formula / drawing shares scaled to sum to 1; empty when none is positive."""
    raw = raw if isinstance(raw, dict) else {}
    shares = {k: _non_negative(raw.get(k, 0)) for k in CONTENT_KINDS}
    total = sum(shares.values())
    if total <= 0:
        return {}
    return {k: round(v / total, 3) for k, v in shares.items()}


def _non_negative(value: Any) -> float:
    """A share from a model answer: a number clipped at 0; anything unreadable counts as 0."""
    try:
        return max(0.0, float(value or 0))
    except (TypeError, ValueError):
        return 0.0


# --------------------------------------------------------------------------- text-only parts
class TextBlocksAgent(Agent):
    name = "text_blocks"
    description = (
        "Find the parts of the page that are only text (prose and formulas with no drawing): the ink left once the "
        "figures, the words written in them, heavy lines and long strokes are removed, grouped into blocks; "
        "the Analyse tab shows them cut out."
    )
    requires = ("topology",)
    provides = ("text_blocks",)

    def run(self, ctx: AnalysisContext, **_: Any) -> AgentReport:
        """Cut out the ink that is only writing and group it into blocks (shown in the Text only view)."""
        from ..vision.text_blocks import find_text_only

        g, prep = ctx.graph, ctx.prep
        ink = prep.page_ink
        res = find_text_only(prep.page_image, ink, prep.stroke_width, g)
        ctx.artifacts["text_only_mask"] = res.mask
        g.text_blocks = [b.to_dict() for b in res.blocks]
        share = res.mask.sum() / max(1, int(ink.sum()))
        n_items = sum(len(b.text_ids) for b in res.blocks)
        return AgentReport(
            self.name,
            f"{len(res.blocks)} text-only block(s), {share:.0%} of the ink, {n_items} of {len(g.texts)} text item(s)",
            {"n_blocks": len(res.blocks), "ink_share": round(float(share), 3), "n_text_items": n_items},
        )


class DiagramsAgent(Agent):
    name = "diagrams"
    description = (
        "Find each separate diagram on the page (closed outlines taller than a text line, with the labels and lines "
        "round them) so it can be cropped and shown on its own; works even where the shape detector misses a faint outline."
    )
    requires = ("topology",)
    provides = ("diagrams",)

    def run(self, ctx: AnalysisContext, **_: Any) -> AgentReport:
        """Find each separate diagram's box (for the Diagrams view and the database)."""
        from ..vision.diagrams import DiagramParams, find_diagrams
        from ..vision.text_blocks import line_height

        cfg = self.config.diagrams
        g, prep = ctx.graph, ctx.prep
        if not cfg.enabled:
            g.diagrams = []
            return AgentReport(self.name, "skipped: diagrams.enabled is false", skipped=True)
        if ctx.parts:  # cut out by `separate`: the same diagrams, now with what was found in each picture
            g.diagrams = diagram_entries(g, ctx.parts)
            sizes = ", ".join(f"{p.id} {p.size[0]}x{p.size[1]}" for p in ctx.parts)
            return AgentReport(self.name, f"{len(ctx.parts)} diagram(s), as cut out by separate: {sizes}", {"n_diagrams": len(ctx.parts)})
        # the diagram channel when `separate` ran (the prose cannot be taken in), else the whole page;
        # the line height is always measured on the whole page (the channel has few words)
        ink = prep.ink if "separated" in ctx.facts else prep.page_ink
        lh = line_height(None, prep.page_ink, prep.stroke_width)
        separated = "separated" in ctx.facts
        # after `separate` the channel holds each drawing with its words: growing further round a
        # seed would only reach the next graph, so the growth is kept within the channel's margin
        # (the search for the rest of the drawing, the frames round it and lines leaving it, still runs)
        grow = min(cfg.grow_lines, self.config.separate.margin_lines) if separated else cfg.grow_lines
        p = DiagramParams(
            faint_gray=cfg.faint_gray, min_area_lines2=cfg.min_area_lines2, grow_lines=grow, pad_lines=cfg.pad_lines,
            whole_drawing=cfg.whole_drawing, frame_lines=cfg.frame_lines, split_lines=cfg.split_lines,
        )
        triage = (g.page or {}).get("diagram_regions") or []  # found first, before any shape (TriageAgent)
        found = find_diagrams(ink, prep.stroke_width, lh, g, p, gray=prep.gray, regions=triage)
        g.diagrams = [d.to_dict() for d in found]
        sizes = ", ".join(f"{d.id} {d.bbox[2] - d.bbox[0]}x{d.bbox[3] - d.bbox[1]}" for d in found)
        return AgentReport(self.name, f"{len(found)} diagram(s)" + (f": {sizes}" if sizes else ""), {"n_diagrams": len(found)})


# --------------------------------------------------------------------------- one picture per diagram
def _pictures(ctx: AnalysisContext) -> list[tuple[Any, DiagramPart | None]]:
    """What a perception step looks at: each diagram's picture on its own, as a working page, with
    its diagram (after ``separate`` cut them out); else the working page as a whole, with None."""
    if not ctx.parts:
        return [(ctx.prep, None)]
    return [(part.prep(ctx.prep), part) for part in ctx.parts]


def _in_pictures(ctx: AnalysisContext) -> str:
    """The end of a step's summary saying it looked at each diagram's picture on its own."""
    return f" (in {len(ctx.parts)} diagram picture(s), each on its own)" if ctx.parts else ""


def _moved_shapes(shapes: list[Shape], part: DiagramPart) -> list[Shape]:
    """Copies of page shapes in the coordinates of a diagram's picture."""
    from ..schema import DiagramGraph

    moved = DiagramGraph(shapes=[s.model_copy(deep=True) for s in shapes])
    moved.shift(-part.offset[0], -part.offset[1])
    return moved.shapes


# --------------------------------------------------------------------------- shapes
def _iou_xyxy(a, b) -> float:
    """Intersection over union of two ``(x0, y0, x1, y1)`` boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class ShapeDetectionAgent(Agent):
    name = "shapes"
    description = "Find closed hand-drawn shapes and classify them (ellipse, circle, rectangle, rounded rectangle, triangle, diamond, polygon, irregular region) with classical CV and, if configured, the locally trained detector."
    requires = ("preprocessed",)
    provides = ("shapes",)
    invalidates = ("connections", "text_regions", "topology", "verified", "eg", "text_blocks", "diagrams")

    def __init__(self, config, vlm=None):
        super().__init__(config, vlm)
        self._local = None

    def _local_detector(self):
        """The trained shape detector when the config asks for it, loaded once; else ``None``."""
        cfg = self.config.shapes
        if "yolo" not in cfg.detector or not cfg.weights:
            return None
        if self._local is None:
            from ..training.local_detector import LocalDetector

            self._local = LocalDetector(cfg.weights, conf=cfg.yolo_conf)
        return self._local

    def _fuse_spiral(self, prep, shapes: list[Shape]) -> int:
        """Second, independent witness: the ensemble oval detector (many diverse traces + consensus).

        A strongly agreed ellipse confirms (retypes) an irregular region it matches, or is added
        when the main detector missed that outline entirely (open / gappy cuts). Returns how
        many shapes were added or retyped."""
        from ..vision.oval_ensemble import AggPolicy, detect_ovals

        cfg = self.config.shapes
        pol = AggPolicy.load(cfg.spiral_policy) if cfg.spiral_policy else AggPolicy()
        changed = 0
        for d in detect_ovals(prep.image, pol, cfg.spiral_families).detections:
            strong = d.agreement >= cfg.spiral_min_agree and (len(d.families) > 1 or cfg.spiral_families != "both")
            best, best_iou = _best_ellipse_match(d, shapes, prep.ink.shape)
            if best is not None and best_iou >= SPIRAL_CONFIRM_IOU:
                changed += _confirm_with_spiral(best, d, strong)
            elif strong and best_iou < SPIRAL_NEW_MAX_IOU:
                shapes.append(_spiral_shape(d))
                changed += 1
        return changed

    def _params(self, prep, relax: bool, overrides: dict[str, Any]) -> ShapeDetectorParams:
        """Detector settings from the config, the planner's overrides (clamped) and, if asked, relaxed."""
        cfg = self.config.shapes
        params = ShapeDetectorParams(
            stroke_width=prep.stroke_width,
            heavy_width=prep.heavy_width,
            min_shape_scale=_num(overrides.get("min_shape_scale"), cfg.min_shape_scale, 1.0, 50.0),
            gap_close_scale=_num(overrides.get("gap_close_scale"), cfg.gap_close_scale, 0.5, 10.0),
            fit_threshold=_num(overrides.get("fit_threshold"), cfg.fit_threshold, 0.5, 0.99),
            keep_subregions=cfg.keep_subregions,
            max_merge=cfg.max_merge,
        )
        if relax:
            params.min_shape_scale *= 0.7
            params.gap_close_scale *= 1.6
            params.bridge_gap_scale *= 1.5
            params.fit_threshold -= 0.04
        return params

    @staticmethod
    def _detect_cv(prep, params: ShapeDetectorParams) -> list[Shape]:
        """Shapes found by the classical detector, as graph shapes with simplified outlines."""
        out = []
        for c in detect_shapes(prep.ink, params):
            out.append(
                Shape(
                    id="",
                    type=c.type,
                    bbox=BBox.from_xyxy(*c.bbox_xyxy).round(),
                    polygon=simplify(c.contour.tolist(), max(1.0, 0.6 * prep.stroke_width), closed=True),
                    confidence=round(float(min(1.0, c.fit.score)), 3),
                    source=["cv"],
                    attributes={"fit_scores": c.fit.scores, **c.fit.attributes},
                )
            )
        return out

    def _fuse_local(self, prep, shapes: list[Shape]) -> int:
        """Detections of the trained detector confirm / retype a matching shape or are added.

        Returns how many shape detections the trained detector made."""
        det = self._local_detector()
        if det is None:
            return 0
        local = [d for d in det.detect(prep.image) if d["class"] in {t.value for t in ShapeType}]
        for d in local:
            match = max(shapes, key=lambda s: _iou_xyxy(s.bbox.xyxy, d["bbox"]), default=None)
            if match is not None and _iou_xyxy(match.bbox.xyxy, d["bbox"]) >= LOCAL_MATCH_IOU:
                _confirm_with_local(match, d)
            else:
                shapes.append(_local_shape(d))
        return len(local)

    def _find(self, prep, detectors: set[str], relax: bool, overrides: dict[str, Any]) -> tuple[list[Shape], int, int]:
        """The shapes in one picture (a diagram's, or the whole channel) with the configured
        detectors, and how many detections the trained detector and the oval ensemble made."""
        shapes: list[Shape] = []
        if "cv" in detectors or (self._local_detector() is None and "spiral" not in detectors):
            shapes = self._detect_cv(prep, self._params(prep, relax, overrides))
        n_local = self._fuse_local(prep, shapes)
        n_spiral = self._fuse_spiral(prep, shapes) if "spiral" in detectors else 0
        return shapes, n_local, n_spiral

    @staticmethod
    def _store(g, shapes: list[Shape], mode: str, relax: bool) -> str:
        """Put the new shapes in the graph: ``merge`` adds only new outlines, ``replace`` swaps detector output.

        Returns the summary line for the step's report."""
        if mode == "merge":
            added = 0
            for s in shapes:  # checked one by one: a shape added here also blocks its own duplicates
                if all(_iou_xyxy(s.bbox.xyxy, o.bbox.xyxy) < MERGE_DUPLICATE_IOU for o in g.shapes):
                    _add_with_ids(g, [s])
                    added += 1
            return f"re-scan ({'relaxed' if relax else 'default'}) added {added} shape(s)"
        g.shapes = [s for s in g.shapes if not {"cv", "yolo", "triage"} & set(s.source)]
        _add_with_ids(g, shapes)
        return f"{len(shapes)} shape(s): " + ", ".join(f"{n} {t}" for t, n in sorted(Counter(s.type.value for s in shapes).items()))

    def run(self, ctx: AnalysisContext, mode: str = "replace", relax: bool = False, **overrides: Any) -> AgentReport:
        """Detect the shapes with the configured detectors and store them on the graph.

        ``mode="merge"`` (a re-scan asked by the verifier) only adds outlines not found yet;
        ``relax`` loosens the thresholds for faint drawings; ``overrides`` are the planner's
        numeric settings (``min_shape_scale``, ``gap_close_scale``, ``fit_threshold``).
        """
        relax = _flag(relax)
        detectors = set(self.config.shapes.detector.split("+"))
        shapes, n_local, n_spiral = [], 0, 0
        for prep, part in _pictures(ctx):  # each diagram's picture on its own (or the whole channel)
            found, local, spiral = self._find(prep, detectors, relax, overrides)
            shapes += placed(part, shapes=found).shapes if part is not None else found
            n_local, n_spiral = n_local + local, n_spiral + spiral
        summary = self._store(ctx.graph, shapes, mode, relax) + _in_pictures(ctx)
        if mode != "merge":
            n_triage = _add_triage_ovals(ctx.graph)
            if n_triage:
                summary += f" + {n_triage} oval(s) found by triage (drawn open or broken)"
        if n_local:
            summary += f" (local detector: {n_local} detections)"
        if "spiral" in detectors:
            summary += f" (oval ensemble: {n_spiral} added/confirmed)"
        data: dict[str, Any] = {"n_shapes": len(ctx.graph.shapes)}
        if mode == "merge":
            data["invalidates"] = ["topology", "verified"]  # existing connections/texts stay valid
        return AgentReport(self.name, summary, data)


TRIAGE_OVAL_IOU = 0.5  # a detected shape this close to a triage oval is that oval


def _add_triage_ovals(g) -> int:
    """Add the ovals triage found that the shape detector missed, as ellipses with their outline.

    The detector needs a closed outline; ovals drawn open or in pieces (two arcs round a word) are
    found by triage from their arcs instead, and are the cuts of an existential graph all the same.
    Returns how many were added.
    """
    added = 0
    for o in (g.page or {}).get("ovals") or []:
        box = BBox.from_xyxy(*o["bbox"])
        if any(box.iou(s.bbox) >= TRIAGE_OVAL_IOU for s in g.shapes):
            continue
        poly = [(float(x), float(y)) for x, y in o["outline"]]
        shape = Shape(id="", type=ShapeType.ELLIPSE, bbox=box, polygon=poly, confidence=0.7, source=["triage"],
                      attributes={"open_outline": True})
        _add_with_ids(g, [shape])
        added += 1
    return added


LOCAL_MATCH_IOU = 0.5  # a trained-detector box this close to a shape describes that shape
MERGE_DUPLICATE_IOU = 0.5  # a re-scanned shape this close to a stored one is not new
VAGUE_SHAPE_TYPES = (ShapeType.REGION, ShapeType.POLYGON, ShapeType.UNKNOWN)


def _add_with_ids(g, shapes: list[Shape]) -> None:
    """Give each shape the next free ``S`` id and add it to the graph."""
    for s in shapes:
        s.id = g.next_id("S")
        g.shapes.append(s)


def _confirm_with_local(shape: Shape, det: dict) -> None:
    """Record the trained detector's vote; it retypes a vague shape or one it is surer about."""
    if "yolo" not in shape.source:
        shape.source.append("yolo")
    if shape.type in VAGUE_SHAPE_TYPES or det["conf"] > shape.confidence:
        shape.attributes["cv_type"] = shape.type.value
        shape.type = ShapeType(det["class"])
    shape.confidence = round(max(shape.confidence, det["conf"]), 3)


def _local_shape(det: dict) -> Shape:
    """A new shape for a trained-detector box no other detector found (box outline when it has no polygon)."""
    poly = det.get("polygon") or []
    box = BBox.from_xyxy(*det["bbox"])
    if len(poly) < 3:
        from ..prompts import bbox_polygon

        poly = bbox_polygon(box, ShapeType(det["class"]))
    return Shape(id="", type=ShapeType(det["class"]), bbox=box.round(), polygon=[tuple(p) for p in poly], confidence=round(det["conf"], 3), source=["yolo"])


SPIRAL_CONFIRM_IOU = 0.6  # an ensemble ellipse this close to a shape is the same outline
SPIRAL_NEW_MAX_IOU = 0.3  # ...and one this far from every shape is an outline the detector missed
SPIRAL_CONFIRMATION_BOOST = 0.1
CIRCLE_AXIS_RATIO = 0.85  # minor/major axis above this reads as a circle


def _best_ellipse_match(det, shapes: list[Shape], shape_hw) -> tuple[Shape | None, float]:
    """The shape whose outline overlaps the ensemble ellipse most, and that overlap (mask IoU)."""
    best, best_iou = None, 0.0
    for s in shapes:
        iou = _ellipse_shape_iou(det, s, shape_hw)
        if iou > best_iou:
            best, best_iou = s, iou
    return best, best_iou


def _confirm_with_spiral(shape: Shape, det, strong: bool) -> int:
    """Record the ensemble's vote on a matching shape; a strong vote retypes an irregular region.

    Returns 1 when the shape was retyped, 0 when it was only confirmed."""
    if "spiral" not in shape.source:
        shape.source.append("spiral")
    shape.attributes["spiral_agreement"] = det.agreement
    retyped = 0
    if shape.type == ShapeType.REGION and strong:
        shape.attributes["cv_type"] = shape.type.value
        shape.type = _ellipse_type(det)
        retyped = 1
    shape.confidence = round(min(1.0, shape.confidence + SPIRAL_CONFIRMATION_BOOST), 3)
    return retyped


def _spiral_shape(det) -> Shape:
    """A new shape for an ellipse only the ensemble found."""
    poly = det.polygon(72)
    return Shape(
        id="",
        type=_ellipse_type(det),
        bbox=BBox.from_points(poly).round(),
        polygon=poly,
        confidence=round(float(det.confidence), 3),
        source=["spiral"],
        attributes={"spiral_agreement": det.agreement, "families": det.families, "boundary_support": det.bsupport},
    )


def _ellipse_type(det) -> ShapeType:
    """Ellipse or circle, from the ratio of the detection's axes."""
    return ShapeType.ELLIPSE if min(det.axes) / max(det.axes) < CIRCLE_AXIS_RATIO else ShapeType.CIRCLE


def _ellipse_shape_iou(det, s: Shape, shape_hw) -> float:
    """Mask IoU between an ensemble ellipse and a shape polygon (on a small raster)."""
    from ..vision.geometry import mask_iou, rasterize_polygon

    x0, y0, x1, y1 = s.bbox.xyxy
    dx0 = det.center[0] - max(det.axes) / 2
    dy0 = det.center[1] - max(det.axes) / 2
    ox, oy = min(x0, dx0) - 2, min(y0, dy0) - 2
    span = max(x1, det.center[0] + max(det.axes) / 2) - ox + 4, max(y1, det.center[1] + max(det.axes) / 2) - oy + 4
    sc = 128.0 / max(span)
    shp = (int(span[1] * sc) + 2, int(span[0] * sc) + 2)
    a = rasterize_polygon(det.polygon(48), shp, (ox, oy), sc)
    b = rasterize_polygon(s.polygon, shp, (ox, oy), sc)
    return mask_iou(a, b)


def _num(v: Any, default: float, lo: float, hi: float) -> float:
    """Numeric override coming from a planner VLM: fall back to the default when unusable."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float(default)
    return float(min(hi, max(lo, x))) if x == x else float(default)


def _flag(v: Any) -> bool:
    """A yes/no setting that a planner VLM may send as text (``"true"``, ``"yes"``, ``"1"``)."""
    if isinstance(v, str):
        return v.strip().lower() in ("true", "yes", "1", "y")
    return bool(v)


# --------------------------------------------------------------------------- connections
class ConnectionAgent(Agent):
    name = "connections"
    description = "Trace lines, arrows and heavy lines of identity between shapes and labels (erasing outlines first, re-joining lines cut at outlines)."
    requires = ("shapes",)
    provides = ("connections",)
    invalidates = ("text_regions", "topology", "verified", "eg", "text_blocks", "diagrams")

    def run(self, ctx: AnalysisContext, **_: Any) -> AgentReport:
        """Trace the connectors once the shape outlines are erased (in each diagram's picture on its
        own), and replace the detected ones on the graph."""
        found = self._trace(ctx)
        g = ctx.graph
        g.connections = [c for c in g.connections if "cv" not in c.source]
        for c in found:
            c.id = g.next_id("C")
            g.connections.append(c)
        n_heavy = sum(1 for c in found if c.heavy)
        n_arrow = sum(1 for c in found if c.type == ConnectionType.ARROW)
        return AgentReport(self.name, f"{len(found)} connector(s): {n_heavy} heavy, {n_arrow} arrow(s)" + _in_pictures(ctx), {"n_connections": len(found)})

    def _trace(self, ctx: AnalysisContext) -> list[Connection]:
        """The lines left once the shape outlines are erased, on the page; keeps the page-sized masks
        later steps use as artifacts (the ring round the outlines, the text and connector ink).

        The ring and the text height are measured on the whole channel; the lines are traced in each
        diagram's picture with the ring of its own shapes only."""
        prep, cfg = ctx.prep, self.config.connections
        contours = [np.asarray(s.polygon) for s in ctx.graph.shapes if len(s.polygon) >= 3]
        ring = shape_ring_mask(prep.ink.shape, contours, prep.stroke_width)
        params = LineParams(
            stroke_width=prep.stroke_width,
            heavy_ratio=cfg.heavy_ratio,
            min_line_scale=cfg.min_line_scale,
            min_length_px=MIN_LINE_TEXT_HEIGHTS * estimate_text_height(prep.ink & ~ring, prep.stroke_width),
            max_bulge=cfg.max_bulge,
            max_turn_deg=cfg.max_turn_deg,
        )
        if not ctx.parts:
            lines, text_mask, conn_mask = extract_lines(prep.ink, ring, params)
            ctx.artifacts.update({"ring": ring, "text_mask": text_mask, "connector_mask": conn_mask})
            band = _oval_band(ctx.graph.shapes, prep, cfg.oval_band)
            return [_connection("", ln) for ln in lines if not _along_an_oval(ln, band)]
        return self._trace_parts(ctx, params)

    def _trace_parts(self, ctx: AnalysisContext, params: LineParams) -> list[Connection]:
        """The lines of every diagram's picture, each traced with the ring of the diagram's own shapes."""
        prep, cfg = ctx.prep, self.config.connections
        ring, text_mask, conn_mask = (np.zeros(prep.ink.shape, bool) for _ in range(3))
        found: list[Connection] = []
        for part in ctx.parts:
            local = part.prep(prep)
            own = _moved_shapes([s for s in ctx.graph.shapes if part_of(s, ctx.parts) is part], part)
            contours = [np.asarray(s.polygon) for s in own if len(s.polygon) >= 3]
            part_ring = shape_ring_mask(local.ink.shape, contours, prep.stroke_width)
            lines, part_text, part_conn = extract_lines(local.ink, part_ring, params)
            for page_mask, part_mask in ((ring, part_ring), (text_mask, part_text), (conn_mask, part_conn)):
                part.paste(page_mask, part_mask.astype(bool))
            band = _oval_band(own, local, cfg.oval_band)
            found += placed(part, connections=[_connection("", ln) for ln in lines if not _along_an_oval(ln, band)]).connections
        ctx.artifacts.update({"ring": ring, "text_mask": text_mask, "connector_mask": conn_mask})
        return found


OVAL_TYPES = (ShapeType.ELLIPSE, ShapeType.CIRCLE, ShapeType.ROUNDED_RECTANGLE)


ALONG_OVAL_SHARE = 0.5  # a traced line with this much of its length in an oval's band is part of the oval


def _along_an_oval(line, band: np.ndarray) -> bool:
    """Whether a traced line runs along an oval's outline (an arc or an end of the oval itself)
    rather than leaving it: most of its path lies in the band round the outline. A line that
    only starts or ends at the oval keeps its end there, so it still attaches to the oval."""
    pts = resample_polyline(line.path, 2.0)
    if not len(pts):
        return False
    h, w = band.shape
    xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return float(band[ys, xs].mean()) >= ALONG_OVAL_SHARE


def _oval_band(shapes, prep, band: float) -> np.ndarray:
    """A wide band along every oval's outline: an oval means a diagram, and its ink (its arcs,
    the ends of a broken oval, the wobble of a hand-drawn one) is never a connector. Wider than
    the ring every shape gets, because the outline found for a hand-drawn oval (above all one
    triage found from its arcs) only roughly follows the ink."""
    out = np.zeros(prep.ink.shape, np.uint8)
    t = max(2, int(round(2 * band * prep.stroke_width)))
    for s in shapes:
        if s.type in OVAL_TYPES and len(s.polygon) >= 3:
            cv2.polylines(out, [np.round(np.asarray(s.polygon)).astype(np.int32).reshape(-1, 1, 2)], True, 1, t)
    return out.astype(bool)


MIN_LINE_TEXT_HEIGHTS = 2.5  # a connector is at least this many text heights long
SINGLE_PIECE_CONFIDENCE = 0.8
JOINED_PIECES_CONFIDENCE = 0.7  # a line re-joined across an outline is less certain


def _connection(cid: str, ln) -> Connection:
    """The graph connection for a traced line: an arrow when it has heads, else a plain line."""
    heads = set(ln.heads)
    return Connection(
        id=cid,
        type=ConnectionType.ARROW if heads else ConnectionType.LINE,
        path=[(round(x, 1), round(y, 1)) for x, y in ln.path],
        endpoints=[Endpoint(point=(round(p[0], 1), round(p[1], 1)), is_head=p in heads) for p in ln.endpoints],
        heavy=ln.heavy,
        confidence=SINGLE_PIECE_CONFIDENCE if ln.pieces == 1 else JOINED_PIECES_CONFIDENCE,
        source=["cv"],
        attributes={"length_px": round(ln.length, 1), "width_px": round(ln.width, 2), "pieces": ln.pieces},
    )


# --------------------------------------------------------------------------- text layout
class TextLayoutAgent(Agent):
    name = "text_layout"
    description = "Group the remaining ink into words / text lines and locate them (does not read them)."
    requires = ("connections",)
    provides = ("text_regions",)
    invalidates = ("text_read", "topology", "verified", "eg", "text_blocks", "diagrams")

    def run(self, ctx: AnalysisContext, **_: Any) -> AgentReport:
        """Locate the words left after shapes and connectors are removed, keeping earlier readings.

        Diagrams first: only the words inside the diagrams found by triage are located. The lines
        of the text channel (the prose the ``separate`` step set aside) are added only when the
        text outside the diagrams is asked for too (``text.scope: page``, "Read the text outside
        the diagrams too"), tagged ``channel: text`` so the readers and the logic can tell them apart."""
        text_mask = ctx.artifacts.get("text_mask")
        if text_mask is None:
            text_mask = ctx.prep.ink
        if ctx.parts:
            blobs, th, method = self._words_of_parts(ctx, text_mask)
        else:
            found, th, method = self._words(ctx.prep.image, text_mask, ctx.artifacts.get("ring"), ctx)
            blobs = [(b, None) for b in _inside_diagrams(ctx, found)]
        ctx.text_height = th
        prose = self._text_channel(ctx) if self.config.text.scope == "page" else []
        _store_text_regions(ctx.graph, [(b, "diagram", part) for b, part in blobs] + [(b, "text", None) for b in prose])
        extra = f" + {len(prose)} in the text channel" if prose else ""
        return AgentReport(
            self.name,
            f"{len(blobs)} text region(s) by {method}{extra}, text height ~{th:.0f}px" + _in_pictures(ctx),
            {"n_texts": len(blobs), "n_text_channel": len(prose), "text_height": th},
        )

    def _words(self, image: np.ndarray, text_mask: np.ndarray, ring: np.ndarray | None, ctx: AnalysisContext,
               th: float | None = None) -> tuple[list, float, str]:
        """The words of one picture (its text ink, kept from crossing the outlines in ``ring``), the
        text height used and how they were found (ink grouping, or CRAFT when configured)."""
        blobs, th = group_text(text_mask, ring, ctx.prep.stroke_width, th)
        if self.config.text.regions != "craft":
            return blobs, th, "ink grouping"
        blobs, method = _craft_blobs(image, text_mask, blobs, ctx.graph)
        return blobs, th, method

    def _words_of_parts(self, ctx: AnalysisContext, text_mask: np.ndarray) -> tuple[list, float, str]:
        """The words of every diagram's picture, each grouped on its own (with one text height for
        all, measured on the whole channel), moved to the page: (word, diagram) pairs."""
        th = estimate_text_height(text_mask, ctx.prep.stroke_width)
        ring = ctx.artifacts.get("ring")
        blobs, method = [], "ink grouping"
        for part in ctx.parts:
            own = part.crop(text_mask) & part.ink
            found, _, method = self._words(part.image, own, part.crop(ring) if ring is not None else None, ctx, th)
            x0, y0 = part.offset
            blobs += [(replace(b, bbox=(b.bbox[0] + x0, b.bbox[1] + y0, b.bbox[2] + x0, b.bbox[3] + y0)), part.id) for b in found]
        return blobs, th, method

    @staticmethod
    def _text_channel(ctx: AnalysisContext) -> list:
        """The words of the text channel (empty when nothing was set aside)."""
        far = ctx.artifacts.get("far_text_mask")
        if far is None or not far.any():
            return []
        blobs, _ = group_text(far, None, ctx.prep.stroke_width)
        return blobs


def _inside_diagrams(ctx: AnalysisContext, blobs: list) -> list:
    """The words whose centre lies in a diagram region found by triage (grown by the separate
    margin), once the page was separated; all of them otherwise. Bits of ink outside every
    region (a stray stroke kept whole) are not words of a diagram."""
    regions = (ctx.graph.page or {}).get("diagram_regions") or []
    if "separated" not in ctx.facts or not regions:
        return blobs
    m = ctx.config.separate.margin_lines * ((ctx.graph.page or {}).get("line_height") or 20.0)

    def inside(b) -> bool:
        """The word's centre is in one of the (grown) regions."""
        cx, cy = (b.bbox[0] + b.bbox[2]) / 2, (b.bbox[1] + b.bbox[3]) / 2
        return any(x0 - m <= cx <= x1 + m and y0 - m <= cy <= y1 + m for x0, y0, x1, y1 in regions)

    return [b for b in blobs if inside(b)]


TEXT_DUPLICATE_IOU = 0.5  # an existing (VLM) text this close is the same word
SAME_REGION_IOU = 0.6  # a region this close to one read before keeps that reading
NEW_REGION_CONFIDENCE = 0.5


def _craft_blobs(image: np.ndarray, text_mask: np.ndarray, blobs: list, g) -> tuple[list, str]:
    """Text regions of a picture from the CRAFT detector; falls back to the ink grouping (``blobs``)
    when it is not installed, with a note on the graph ``g``."""
    from ..vision.text_layout import TextBlob, craft_regions

    try:
        boxes = craft_regions(image)
    except Exception as e:  # missing easyocr / weights: keep the morphological regions
        note = f"CRAFT text regions unavailable ({e.__class__.__name__}); used ink grouping"
        if note not in g.notes:
            g.notes.append(note)
        return blobs, "ink grouping"
    found = [TextBlob(b, int(text_mask[b[1] : b[3], b[0] : b[2]].sum()), 1) for b in boxes]
    return [b for b in found if b.ink_pixels > 0], "CRAFT"  # drop boxes over erased outlines / connectors only


def _store_text_regions(g, blobs: list) -> None:
    """Replace the detected text regions on the graph; ``blobs`` are (region, channel, diagram)
    triples (the diagram whose picture the word was found in, or None).

    A region where a VLM already put a text is skipped (that text keeps its transcription);
    on a re-run, a region matching one read before keeps what was read. Text of the text
    channel carries ``attributes["channel"] = "text"``."""
    previous = [t for t in g.texts if "cv" in t.source]
    g.texts = [t for t in g.texts if "cv" not in t.source]
    for b, channel, diagram in blobs:
        box = BBox.from_xyxy(*b.bbox)
        if any(t.bbox.iou(box) > TEXT_DUPLICATE_IOU for t in g.texts):
            continue
        item = TextItem(id=g.next_id("T"), bbox=box, confidence=NEW_REGION_CONFIDENCE, source=["cv"])
        if channel == "text":
            item.attributes["channel"] = "text"
        if diagram is not None:
            item.attributes[DIAGRAM_KEY] = diagram
        old = max(previous, key=lambda t: t.bbox.iou(box), default=None)
        if old is not None and old.text and old.bbox.iou(box) > SAME_REGION_IOU:
            item.text, item.confidence, item.crossed_out, item.source = old.text, old.confidence, old.crossed_out, list(old.source)
        g.texts.append(item)


# --------------------------------------------------------------------------- topology
class TopologyAgent(Agent):
    name = "topology"
    description = "Compute nesting (which shape contains which), overlaps/touching shapes, which text is inside/near which shape, and what each line end is attached to."
    requires = ("shapes",)
    provides = ("topology",)
    invalidates = ("eg", "text_blocks", "diagrams")  # the existential-graph reading is built on the topology

    def run(self, ctx: AnalysisContext, **_: Any) -> AgentReport:
        """Recompute every relation between shapes, texts and line ends; after ``separate`` cut the
        diagrams out, only between the elements of the same diagram (two diagrams whose boxes
        overlap never nest in each other or share a line)."""

        def relate(g) -> None:
            """Every relation among the elements of ``g``."""
            update_topology(g, ctx.sw, ctx.th, near_scale=self.config.text.near_scale, attach_scale=self.config.connections.attach_scale)

        if ctx.parts:
            per_part(ctx.graph, ctx.parts, relate)
        else:
            relate(ctx.graph)
        g = ctx.graph
        n_contains = sum(1 for r in g.relations if r.type.value == "contains")
        n_conn = sum(1 for r in g.relations if r.type.value == "connected")
        return AgentReport(
            self.name,
            f"{len(g.relations)} relation(s): {n_contains} contains, {n_conn} connected; max depth {g.stats()['max_depth']}",
            {"n_relations": len(g.relations)},
        )
