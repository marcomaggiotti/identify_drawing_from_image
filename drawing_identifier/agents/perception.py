"""Perception agents: preprocessing, triage, shapes, connections, text layout, topology."""

from __future__ import annotations

import logging
import re
from typing import Any

import cv2
import numpy as np

from ..prompts import ORIENTATION_PROMPT, PAGE_SURVEY_PROMPT, SYSTEM_PROMPT
from ..schema import BBox, Connection, ConnectionType, Endpoint, ImageInfo, Shape, ShapeType, TextItem
from ..vision.geometry import simplify
from ..vision.lines import LineParams, extract_lines, shape_ring_mask
from ..vision.image_utils import rotate
from ..vision.preprocess import preprocess
from ..vision.shapes import ShapeDetectorParams, detect_shapes
from ..vision.text_layout import estimate_text_height, group_text
from ..vision.topology import update_topology
from .base import Agent, AgentReport, AnalysisContext

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- preprocess
class PreprocessAgent(Agent):
    name = "preprocess"
    description = "Crop the page from the scanner frame, fix orientation (asks the VLM when unsure), flatten the background and binarise the ink."
    provides = ("preprocessed",)
    uses_vlm = True
    invalidates = ("triaged", "shapes", "connections", "text_regions", "topology", "vlm_analysis", "text_read", "verified", "eg", "text_blocks", "diagrams")

    def run(self, ctx: AnalysisContext, rotation: int | None = None, **_: Any) -> AgentReport:
        cfg = self.config.preprocess
        # a new working image invalidates every coordinate on the blackboard
        g = ctx.graph
        g.shapes, g.connections, g.texts, g.relations = [], [], [], []
        ctx.artifacts.clear()
        ctx.text_height = None
        fixed: int | None = rotation
        if fixed is None and str(cfg.orientation).lower() not in ("auto",):
            fixed = 0 if str(cfg.orientation).lower() == "none" else int(cfg.orientation)
        prep = preprocess(ctx.original, cfg.max_side, cfg.crop_page, fixed, cfg.remove_rules, polish=cfg.polish, orientation=cfg.orientation_params)
        how = "fixed" if fixed is not None else "classical"
        if fixed is None and self.vlm is not None and _ask_vlm_orientation(cfg.orientation_use_vlm, prep):
            choice = self._ask_orientation(prep.image)
            if choice is not None and choice != 0:
                new_rot = (prep.rotation + choice) % 360
                prep = preprocess(ctx.original, cfg.max_side, cfg.crop_page, new_rot, cfg.remove_rules, polish=cfg.polish, orientation=cfg.orientation_params)
                how = "vlm"
            elif choice == 0:
                how = "classical+vlm"
        if cfg.clean_prose:
            from ..vision.clean import CleanParams, keep_mask

            keep, _ = keep_mask(prep.ink, prep.image, prep.stroke_width, CleanParams(reach_frac=cfg.clean_reach))
            removed = 1.0 - keep.sum() / max(1, prep.ink.sum())
            # keep the full ink: the text-only step and the UI still need the text that was cut out
            prep.ink_full = prep.ink
            ctx.artifacts["far_text_mask"] = prep.ink & ~keep
            prep.ink = prep.ink & keep
            prep.notes.append(f"text far from the drawings cut out: {removed:.0%} of the ink")
        ctx.prep = prep
        h, w = prep.ink.shape
        ow, oh = prep.original_size
        crop = BBox(x=prep.crop[0], y=prep.crop[1], w=prep.crop[2], h=prep.crop[3]) if prep.crop else None
        ctx.graph.image = ImageInfo(
            path=ctx.source,
            original_width=ow,
            original_height=oh,
            width=w,
            height=h,
            rotation=prep.rotation,
            crop=crop,
            scale=round(prep.scale, 5),
            stroke_width=round(prep.stroke_width, 2),
        )
        ctx.graph.notes.extend(prep.notes)
        return AgentReport(
            self.name,
            f"working image {w}x{h}, rotation {prep.rotation} ({how}), stroke width {prep.stroke_width:.1f}px",
            {"rotation": prep.rotation, "orientation_method": how, "stroke_width": prep.stroke_width},
        )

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
        "Survey the handwritten page (every page is assumed hand-written / hand-drawn): how much of it is prose, "
        "diagrams, formulas and free drawings, and where the diagrams are (enclosed shapes and heavy lines grown into regions)."
    )
    requires = ("preprocessed",)
    provides = ("triaged",)
    uses_vlm = True

    def run(self, ctx: AnalysisContext, **_: Any) -> AgentReport:
        prep = ctx.prep
        survey = self._classical(prep)
        if self.vlm is not None:
            try:
                ans = self.vlm.generate_json(PAGE_SURVEY_PROMPT, [prep.image], system=SYSTEM_PROMPT, max_tokens=400)
                survey.update(_vlm_survey(ans))
            except Exception as e:
                log.warning("page survey VLM call failed: %s", e)
        g = ctx.graph
        g.page = survey
        if survey.get("description") and not g.summary:
            g.summary = survey["description"]
        mix = ", ".join(f"{k} {v:.0%}" for k, v in survey["contents"].items() if v >= 0.01) or "no ink"
        return AgentReport(
            self.name,
            f"page: {mix}; {len(survey['diagram_regions'])} diagram region(s) ({survey['method']})",
            {"contents": survey["contents"], "n_diagram_regions": len(survey["diagram_regions"]), "ink_fraction": survey["ink_fraction"]},
        )

    @staticmethod
    def _classical(prep) -> dict[str, Any]:
        """Diagram ink = ink reachable from enclosed shapes / heavy lines (vision.clean); the rest is writing."""
        from ..vision.clean import keep_mask

        ink = (prep.ink_full if prep.ink_full is not None else prep.ink).astype(bool)  # the whole page, even when text was cut out
        total = int(ink.sum())
        keep, dbg = keep_mask(ink, prep.image, prep.stroke_width)
        diagram = float((keep & ink).sum()) / total if total else 0.0
        n, _, st, _ = cv2.connectedComponentsWithStats(dbg["diagram"].astype(np.uint8), connectivity=8)
        regions = [[int(x), int(y), int(x + w), int(y + h)] for x, y, w, h, _ in st[1:n]]
        return {
            "method": "classical",
            "contents": {"prose": round(1.0 - diagram, 3), "diagram": round(diagram, 3), "formula": 0.0, "drawing": 0.0},
            "diagram_regions": sorted(regions, key=lambda r: (r[1], r[0])),
            "ink_fraction": round(total / ink.size, 4) if ink.size else 0.0,
        }


def _vlm_survey(ans: Any) -> dict[str, Any]:
    """The usable part of a VLM survey answer (shares renormalised to sum to 1)."""
    out: dict[str, Any] = {}
    if not isinstance(ans, dict):
        return out
    raw = ans.get("contents") if isinstance(ans.get("contents"), dict) else {}
    shares = {}
    for k in CONTENT_KINDS:
        try:
            shares[k] = max(0.0, float(raw.get(k, 0) or 0))
        except (TypeError, ValueError):
            shares[k] = 0.0
    if sum(shares.values()) > 0:
        tot = sum(shares.values())
        out["contents"] = {k: round(v / tot, 3) for k, v in shares.items()}
        out["method"] = "vlm"
    kinds = ans.get("diagram_kinds")
    if isinstance(kinds, list):
        out["diagram_kinds"] = [str(k) for k in kinds if k][:8]
    if isinstance(ans.get("n_diagrams"), (int, float)):
        out["n_diagrams"] = int(ans["n_diagrams"])
    if ans.get("description"):
        out["description"] = str(ans["description"])[:400]
    return out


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
        from ..vision.text_blocks import find_text_only

        g, prep = ctx.graph, ctx.prep
        ink = prep.ink_full if prep.ink_full is not None else prep.ink
        res = find_text_only(prep.image, ink, prep.stroke_width, g)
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
        from ..vision.diagrams import DiagramParams, find_diagrams
        from ..vision.text_blocks import line_height

        cfg = self.config.diagrams
        g, prep = ctx.graph, ctx.prep
        if not cfg.enabled:
            g.diagrams = []
            return AgentReport(self.name, "skipped: diagrams.enabled is false", skipped=True)
        ink = prep.ink_full if prep.ink_full is not None else prep.ink
        lh = line_height(None, ink, prep.stroke_width)  # from the ink: text items can be whole lines
        p = DiagramParams(
            faint_gray=cfg.faint_gray, min_area_lines2=cfg.min_area_lines2, grow_lines=cfg.grow_lines, pad_lines=cfg.pad_lines
        )
        found = find_diagrams(ink, prep.stroke_width, lh, g, p, gray=prep.gray)
        g.diagrams = [d.to_dict() for d in found]
        sizes = ", ".join(f"{d.id} {d.bbox[2] - d.bbox[0]}x{d.bbox[3] - d.bbox[1]}" for d in found)
        return AgentReport(self.name, f"{len(found)} diagram(s)" + (f": {sizes}" if sizes else ""), {"n_diagrams": len(found)})


# --------------------------------------------------------------------------- shapes
def _iou_xyxy(a, b) -> float:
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
        when the main detector missed that outline entirely (open / gappy cuts)."""
        from ..vision.oval_ensemble import AggPolicy, detect_ovals

        cfg = self.config.shapes
        pol = AggPolicy.load(cfg.spiral_policy) if cfg.spiral_policy else AggPolicy()
        res = detect_ovals(prep.image, pol, cfg.spiral_families)
        n = 0
        for d in res.detections:
            strong = d.agreement >= cfg.spiral_min_agree and (len(d.families) > 1 or cfg.spiral_families != "both")
            best, best_iou = None, 0.0
            for s in shapes:
                iou = _ellipse_shape_iou(d, s, prep.ink.shape)
                if iou > best_iou:
                    best, best_iou = s, iou
            if best is not None and best_iou >= 0.6:
                if "spiral" not in best.source:
                    best.source.append("spiral")
                best.attributes["spiral_agreement"] = d.agreement
                if best.type == ShapeType.REGION and strong:
                    best.attributes["cv_type"] = best.type.value
                    best.type = ShapeType.ELLIPSE if min(d.axes) / max(d.axes) < 0.85 else ShapeType.CIRCLE
                    n += 1
                best.confidence = round(min(1.0, best.confidence + 0.1), 3)
            elif strong and best_iou < 0.3:
                poly = d.polygon(72)
                st = ShapeType.ELLIPSE if min(d.axes) / max(d.axes) < 0.85 else ShapeType.CIRCLE
                shapes.append(
                    Shape(
                        id="",
                        type=st,
                        bbox=BBox.from_points(poly).round(),
                        polygon=poly,
                        confidence=round(float(d.confidence), 3),
                        source=["spiral"],
                        attributes={"spiral_agreement": d.agreement, "families": d.families, "boundary_support": d.bsupport},
                    )
                )
                n += 1
        return n

    def _params(self, prep, relax: bool, overrides: dict[str, Any]) -> ShapeDetectorParams:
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
        """Detections of the trained detector confirm / retype a matching shape or are added."""
        det = self._local_detector()
        if det is None:
            return 0
        local = [d for d in det.detect(prep.image) if d["class"] in {t.value for t in ShapeType}]
        for d in local:
            box = d["bbox"]
            match = max(shapes, key=lambda s: _iou_xyxy(s.bbox.xyxy, box), default=None)
            if match is not None and _iou_xyxy(match.bbox.xyxy, box) >= 0.5:
                if "yolo" not in match.source:
                    match.source.append("yolo")
                if match.type in (ShapeType.REGION, ShapeType.POLYGON, ShapeType.UNKNOWN) or d["conf"] > match.confidence:
                    match.attributes["cv_type"] = match.type.value
                    match.type = ShapeType(d["class"])
                match.confidence = round(max(match.confidence, d["conf"]), 3)
                continue
            poly = d.get("polygon") or []
            b = BBox.from_xyxy(*box)
            if len(poly) < 3:
                from ..prompts import bbox_polygon

                poly = bbox_polygon(b, ShapeType(d["class"]))
            shapes.append(Shape(id="", type=ShapeType(d["class"]), bbox=b.round(), polygon=[tuple(p) for p in poly], confidence=round(d["conf"], 3), source=["yolo"]))
        return len(local)

    @staticmethod
    def _store(g, shapes: list[Shape], mode: str, relax: bool) -> str:
        """Put the new shapes in the graph: ``merge`` adds only new outlines, ``replace`` swaps detector output."""
        if mode == "merge":
            added = 0
            for s in shapes:
                if all(_iou_xyxy(s.bbox.xyxy, o.bbox.xyxy) < 0.5 for o in g.shapes):
                    s.id = g.next_id("S")
                    g.shapes.append(s)
                    added += 1
            return f"re-scan ({'relaxed' if relax else 'default'}) added {added} shape(s)"
        g.shapes = [s for s in g.shapes if "cv" not in s.source and "yolo" not in s.source]
        for s in shapes:
            s.id = g.next_id("S")
            g.shapes.append(s)
        return f"{len(shapes)} shape(s): " + ", ".join(f"{n} {t}" for t, n in sorted(_count(s.type.value for s in shapes).items()))

    def run(self, ctx: AnalysisContext, mode: str = "replace", relax: bool = False, **overrides: Any) -> AgentReport:
        prep = ctx.prep
        relax = _flag(relax)
        tokens = set(self.config.shapes.detector.split("+"))
        shapes: list[Shape] = []
        if "cv" in tokens or (self._local_detector() is None and "spiral" not in tokens):
            shapes = self._detect_cv(prep, self._params(prep, relax, overrides))
        n_local = self._fuse_local(prep, shapes)
        n_spiral = self._fuse_spiral(prep, shapes) if "spiral" in tokens else 0
        summary = self._store(ctx.graph, shapes, mode, relax)
        if n_local:
            summary += f" (local detector: {n_local} detections)"
        if "spiral" in tokens:
            summary += f" (oval ensemble: {n_spiral} added/confirmed)"
        data: dict[str, Any] = {"n_shapes": len(ctx.graph.shapes)}
        if mode == "merge":
            data["invalidates"] = ["topology", "verified"]  # existing connections/texts stay valid
        return AgentReport(self.name, summary, data)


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
    if isinstance(v, str):
        return v.strip().lower() in ("true", "yes", "1", "y")
    return bool(v)


def _count(items) -> dict:
    out: dict = {}
    for i in items:
        out[i] = out.get(i, 0) + 1
    return out


# --------------------------------------------------------------------------- connections
class ConnectionAgent(Agent):
    name = "connections"
    description = "Trace lines, arrows and heavy lines of identity between shapes and labels (erasing outlines first, re-joining lines cut at outlines)."
    requires = ("shapes",)
    provides = ("connections",)
    invalidates = ("text_regions", "topology", "verified", "eg", "text_blocks", "diagrams")

    def run(self, ctx: AnalysisContext, **_: Any) -> AgentReport:
        prep = ctx.prep
        cfg = self.config.connections
        contours = [np.asarray(s.polygon) for s in ctx.graph.shapes if len(s.polygon) >= 3]
        ring = shape_ring_mask(prep.ink.shape, contours, prep.stroke_width)
        th = estimate_text_height(prep.ink & ~ring, prep.stroke_width)
        lines, text_mask, conn_mask = extract_lines(
            prep.ink,
            ring,
            LineParams(
                stroke_width=prep.stroke_width,
                heavy_ratio=cfg.heavy_ratio,
                min_line_scale=cfg.min_line_scale,
                min_length_px=2.5 * th,
            ),
        )
        ctx.artifacts.update({"ring": ring, "text_mask": text_mask, "connector_mask": conn_mask})
        g = ctx.graph
        g.connections = [c for c in g.connections if "cv" not in c.source]
        for ln in lines:
            heads = set(ln.heads)
            eps = [Endpoint(point=(round(p[0], 1), round(p[1], 1)), is_head=p in heads) for p in ln.endpoints]
            g.connections.append(
                Connection(
                    id=g.next_id("C"),
                    type=ConnectionType.ARROW if heads else ConnectionType.LINE,
                    path=[(round(x, 1), round(y, 1)) for x, y in ln.path],
                    endpoints=eps,
                    heavy=ln.heavy,
                    confidence=0.8 if ln.pieces == 1 else 0.7,
                    source=["cv"],
                    attributes={"length_px": round(ln.length, 1), "width_px": round(ln.width, 2), "pieces": ln.pieces},
                )
            )
        n_heavy = sum(1 for ln in lines if ln.heavy)
        n_arrow = sum(1 for ln in lines if ln.heads)
        return AgentReport(self.name, f"{len(lines)} connector(s): {n_heavy} heavy, {n_arrow} arrow(s)", {"n_connections": len(lines)})


# --------------------------------------------------------------------------- text layout
class TextLayoutAgent(Agent):
    name = "text_layout"
    description = "Group the remaining ink into words / text lines and locate them (does not read them)."
    requires = ("connections",)
    provides = ("text_regions",)
    invalidates = ("text_read", "topology", "verified", "eg", "text_blocks", "diagrams")

    def run(self, ctx: AnalysisContext, **_: Any) -> AgentReport:
        text_mask = ctx.artifacts.get("text_mask")
        if text_mask is None:
            text_mask = ctx.prep.ink
        blobs, th = group_text(text_mask, ctx.artifacts.get("ring"), ctx.prep.stroke_width)
        ctx.text_height = th
        method = "ink grouping"
        if self.config.text.regions == "craft":
            from ..vision.text_layout import TextBlob, craft_regions

            try:
                boxes = craft_regions(ctx.prep.image)
                blobs = [TextBlob(b, int(text_mask[b[1] : b[3], b[0] : b[2]].sum()), 1) for b in boxes]
                blobs = [b for b in blobs if b.ink_pixels > 0]  # boxes over erased outlines / connectors only
                method = "CRAFT"
            except Exception as e:  # missing easyocr / weights: keep the morphological regions
                ctx.graph.notes.append(f"CRAFT text regions unavailable ({e.__class__.__name__}); used ink grouping")
        g = ctx.graph
        previous = [t for t in g.texts if "cv" in t.source]
        g.texts = [t for t in g.texts if "cv" not in t.source]
        for b in blobs:
            x0, y0, x1, y1 = b.bbox
            box = BBox.from_xyxy(x0, y0, x1, y1)
            # an existing (VLM) text at the same spot keeps its transcription
            if any(t.bbox.iou(box) > 0.5 for t in g.texts):
                continue
            item = TextItem(id=g.next_id("T"), bbox=box, confidence=0.5, source=["cv"])
            # on a re-run, keep what was already read for the same region
            old = max(previous, key=lambda t: t.bbox.iou(box), default=None)
            if old is not None and old.text and old.bbox.iou(box) > 0.6:
                item.text, item.confidence, item.crossed_out, item.source = old.text, old.confidence, old.crossed_out, list(old.source)
            g.texts.append(item)
        return AgentReport(self.name, f"{len(blobs)} text region(s) by {method}, text height ~{th:.0f}px", {"n_texts": len(blobs), "text_height": th})


# --------------------------------------------------------------------------- topology
class TopologyAgent(Agent):
    name = "topology"
    description = "Compute nesting (which shape contains which), overlaps/touching shapes, which text is inside/near which shape, and what each line end is attached to."
    requires = ("shapes",)
    provides = ("topology",)
    invalidates = ("eg", "text_blocks", "diagrams")  # the existential-graph reading is built on the topology

    def run(self, ctx: AnalysisContext, **_: Any) -> AgentReport:
        update_topology(
            ctx.graph,
            ctx.sw,
            ctx.th,
            near_scale=self.config.text.near_scale,
            attach_scale=self.config.connections.attach_scale,
        )
        g = ctx.graph
        n_contains = sum(1 for r in g.relations if r.type.value == "contains")
        n_conn = sum(1 for r in g.relations if r.type.value == "connected")
        return AgentReport(
            self.name,
            f"{len(g.relations)} relation(s): {n_contains} contains, {n_conn} connected; max depth {g.stats()['max_depth']}",
            {"n_relations": len(g.relations)},
        )
