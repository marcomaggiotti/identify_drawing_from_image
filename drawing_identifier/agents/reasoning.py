"""VLM-backed agents: text reading, holistic analysis + fusion, verification."""

from __future__ import annotations

import json
import logging
from typing import Any

import cv2
import numpy as np

from ..export.render import render_overlay
from ..prompts import (
    SYSTEM_PROMPT,
    ModelFrame,
    analysis_prompt,
    as_bool,
    bbox_polygon,
    graph_to_vlm_target,
    parse_shape_type,
    parse_vlm_graph,
    ref_id,
    verify_prompt,
)
from ..schema import (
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
from .. import progress
from .base import Agent, AgentReport, AnalysisContext
from .parts import DIAGRAM_KEY, part_of
from .scope import UNREAD_KEY, UNREAD_OUTSIDE, in_zones, reading_zones

log = logging.getLogger(__name__)


def _add_source(item, tag: str) -> None:
    """Record that ``tag`` (an agent or engine) contributed to the item, once."""
    if tag not in item.source:
        item.source.append(tag)


# --------------------------------------------------------------------------- text reader
READ_ORDER = {TextPlacement.INSIDE: 0, TextPlacement.NEAR: 1, TextPlacement.ON_LINE: 1, TextPlacement.FREE: 2}
MIN_CROP_HEIGHT = 56  # px: smaller crops are enlarged, OCR engines read tiny text badly
TRUSTED_READING = 0.5  # texts read with at least this confidence are not read again
DEFAULT_READING_CONFIDENCE = 0.7  # for engines that give no confidence


class TextReaderAgent(Agent):
    name = "text_reader"
    description = (
        "Read (transcribe) the handwriting in the text regions: with the agent's VLM, a local OCR "
        "(Tesseract / EasyOCR / TrOCR), or a consensus cascade that starts with local and small engines "
        "and escalates to bigger / cloud models only for the regions they disagree on. With text.scope "
        "diagrams (the default) only the text in the diagrams is read; the prose only when asked."
    )
    requires = ("text_regions",)
    provides = ("text_read",)
    uses_vlm = True
    invalidates = ("verified", "eg", "text_blocks", "diagrams")

    def can_run(self) -> bool:
        """Off with ``text.ocr: none``; the ``vlm`` mode needs a VLM."""
        mode = self.config.text.ocr
        if mode == "none":
            return False
        if mode == "vlm":
            return self.vlm is not None
        return True

    def run(self, ctx: AnalysisContext, force: bool = False, ids: list[str] | None = None, **_: Any) -> AgentReport:
        """Read the texts that still need it with the configured engine or the consensus cascade.

        With ``text.scope: diagrams`` the texts outside the diagrams are left unread (marked so, and
        counted in the report); texts asked for by id are always read.
        """
        todo, outside = self._texts_to_read(ctx, force, ids)
        if not todo:
            return AgentReport(self.name, "nothing to read" + _outside_note(outside), {"outside": outside})
        # a text of the text channel (prose, read when asked) is cut from the whole page
        crops = {t.id: self._crop(*self._picture_of(ctx, t), ctx.th) for t in todo}
        if self.config.text.ocr == "consensus":
            rep = self._run_consensus(todo, crops)
        else:
            rep = self._run_single_engine(todo, crops)
        rep.summary += _outside_note(outside)
        rep.data["outside"] = outside
        return rep

    def _texts_to_read(self, ctx: AnalysisContext, force: bool, ids: list[str] | None) -> tuple[list[TextItem], int]:
        """The texts to read now, and how many were left out because they are outside the diagrams.

        Unread or unsure texts (all of them with ``force``, except those the verifier corrected), or
        exactly ``ids``; with ``text.scope: diagrams`` only those in a diagram's box (an explicit
        ``ids`` list is read whatever the scope). Inside shapes first, then near, then free, top to
        bottom. A text left out gets ``attributes["unread"]`` saying why, so the views can tell
        "not read on purpose" from "could not be read".
        """
        if ids:
            wanted = set(ids)
            todo, outside = [t for t in ctx.graph.texts if t.id in wanted], []
        else:
            todo, outside = self._unsure_texts(ctx, force)
        for t in outside:
            if not t.text:
                t.attributes[UNREAD_KEY] = UNREAD_OUTSIDE
        for t in todo:
            t.attributes.pop(UNREAD_KEY, None)  # it is being read now
        todo.sort(key=lambda t: (READ_ORDER[t.placement], t.bbox.y, t.bbox.x))
        return todo[: self.config.text.max_items], len(outside)

    def _unsure_texts(self, ctx: AnalysisContext, force: bool) -> tuple[list[TextItem], list[TextItem]]:
        """The texts not read yet or not read surely (every text with ``force``, except those the
        verifier corrected), split into those to read and those outside the reading zones (none
        are outside when every text is to be read)."""
        todo = [t for t in ctx.graph.texts if (force and "verifier" not in t.source) or not t.text or t.confidence < TRUSTED_READING]
        zones = reading_zones(ctx, self.config)
        outside = [] if zones is None else [t for t in todo if not in_zones(t.bbox, zones)]
        return [t for t in todo if t not in outside], outside

    @staticmethod
    def _picture_of(ctx: AnalysisContext, t: TextItem) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        """Where a text is cut from, and its box there: a text of the text channel (prose, read when
        asked) from the whole page; a text of a diagram from that diagram's own picture (so nothing of
        a neighbouring diagram comes in); else from the working image."""
        box = t.bbox.xyxy
        if t.attributes.get("channel") == "text":
            return ctx.page_image, box
        part = part_of(t, ctx.parts) if ctx.parts else None
        if part is None:
            return ctx.image, box
        x0, y0 = part.offset
        return part.image, (box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0)

    def _crop(self, img: np.ndarray, box: tuple[float, float, float, float], th: float) -> np.ndarray:
        """The box (x0, y0, x1, y1 in ``img``) with a margin, enlarged to at least ``MIN_CROP_HEIGHT`` px."""
        pad = int(self.config.text.crop_pad + 0.25 * th)
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        h, w = img.shape[:2]
        crop = img[max(0, y0 - pad) : min(h, y1 + pad), max(0, x0 - pad) : min(w, x1 + pad)]
        if crop.size == 0:
            crop = np.full((32, 32, 3), 255, np.uint8)
        if crop.shape[0] < MIN_CROP_HEIGHT:
            s = MIN_CROP_HEIGHT / crop.shape[0]
            crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), MIN_CROP_HEIGHT), interpolation=cv2.INTER_CUBIC)
        return crop

    def _single_engine(self, mode: str):
        """The engine named by ``text.ocr`` (a short name or any engine id)."""
        from ..transcription import EasyOCRTranscriber, TesseractTranscriber, TrOCRTranscriber, VLMTranscriber, select_engines

        if mode == "vlm":
            return VLMTranscriber(self.vlm, self.vlm.name, self.config.text.batch_size)
        if mode == "trocr":
            return TrOCRTranscriber("base-handwritten")
        if mode == "tesseract":
            return TesseractTranscriber(7)
        if mode == "easyocr":
            return EasyOCRTranscriber("en")
        sel = select_engines(self.config, [mode])  # any engine id, e.g. tesseract:psm6 or vlm:ollama-qwen
        if not sel.engines:
            raise ValueError(f"text.ocr engine {mode!r} is not usable: {sel.unavailable or sel.unknown}")
        return sel.engines[0]

    def _run_single_engine(self, todo: list[TextItem], crops: dict[str, np.ndarray]) -> AgentReport:
        """Read every crop with one engine (its preferred image variant)."""
        from ..transcription import make_variants

        mode = self.config.text.ocr
        engine = self._single_engine(mode)
        readings = engine.read_batch({k: make_variants(c)[engine.preferred_variant] for k, c in crops.items()})
        tag = "vlm_ocr" if mode == "vlm" else engine.id
        n = sum(_apply_reading(t, readings.get(t.id), tag) for t in todo)
        errors = sum(1 for r in readings.values() if not r.ok)
        return AgentReport(
            self.name,
            f"transcribed {n}/{len(todo)} text region(s) with {engine.id}" + (f" ({errors} failed)" if errors else ""),
            {"read": n, "requested": len(todo), "engine": engine.id},
        )

    def _run_consensus(self, todo: list[TextItem], crops: dict[str, np.ndarray]) -> AgentReport:
        """Read every crop with the consensus cascade (local engines first)."""
        from ..transcription import select_engines
        from ..transcription.consensus import ConsensusCascade

        sel = select_engines(self.config, self.config.consensus.engines)
        if not sel.engines:
            return AgentReport(self.name, f"no transcription engine available ({sel.unavailable})", skipped=True)
        results = ConsensusCascade(sel.engines, self.config.consensus).run_batch(crops)
        status: dict[str, int] = {}
        n = 0
        for t in todo:
            r = results[t.id]
            status[r.status] = status.get(r.status, 0) + 1
            n += _apply_consensus(t, r)
        return self._consensus_report(n, len(todo), len(sel.engines), results, status)

    def _consensus_report(self, n: int, requested: int, engines: int, results: dict, status: dict[str, int]) -> AgentReport:
        """How many texts were read, how they were settled, and how many (remote) engine calls it took."""
        calls = sum(r.calls for r in results.values())
        remote = sum(r.remote_calls for r in results.values())
        local_only = sum(1 for r in results.values() if r.status == "consensus" and r.remote_calls == 0)
        return AgentReport(
            self.name,
            f"consensus transcribed {n}/{requested} region(s) with {engines} engine(s): "
            + ", ".join(f"{v} {k}" for k, v in sorted(status.items()))
            + f"; {local_only} settled locally, {calls} engine call(s) of which {remote} remote",
            {"read": n, "requested": requested, "calls": calls, "remote_calls": remote, "settled_locally": local_only, **{f"n_{k}": v for k, v in status.items()}},
        )


def _outside_note(outside: int) -> str:
    """The report's note on the texts left unread because they are outside the diagrams."""
    if not outside:
        return ""
    return f"; {outside} text(s) outside the diagrams not read (text.scope: page reads them)"


def _apply_reading(t: TextItem, r, tag: str) -> bool:
    """Take one engine's reading of a text; True when it gave text."""
    if r is None or not r.ok:
        return False
    if r.text:
        t.text = r.text
    t.crossed_out = bool(r.crossed_out or t.crossed_out)
    t.confidence = round(DEFAULT_READING_CONFIDENCE if r.confidence is None else r.confidence, 3)
    _add_source(t, tag)
    return bool(r.text)


def _apply_consensus(t: TextItem, r) -> bool:
    """Take the cascade's result for a text (a full consensus counts more than a best effort) and
    keep its details on the text; True when it gave text."""
    if r.text:
        t.text = r.text
        t.crossed_out = r.crossed_out or t.crossed_out
        t.confidence = round(r.agreement if r.status == "consensus" else 0.5 * r.agreement, 3)
        _add_source(t, "consensus")
    t.attributes["consensus"] = {k: v for k, v in r.to_dict().items() if k != "votes"}
    return bool(r.text)


# --------------------------------------------------------------------------- VLM analyst
def _match(boxes_a: list[BBox], b: BBox, min_iou: float) -> int | None:
    """The index of the box best matching ``b``: the highest IoU above ``min_iou``, else a loose
    match (``b``'s centre inside a box of similar size)."""
    best, best_i = None, None
    for i, a in enumerate(boxes_a):
        iou = a.iou(b)
        if iou >= min_iou and (best is None or iou > best):
            best, best_i = iou, i
    if best_i is None:
        cx, cy = b.center
        for i, a in enumerate(boxes_a):
            if a.contains_point((cx, cy)) and 0.5 < (a.area / max(b.area, 1)) < 2.0:
                return i
    return best_i


def _failed_reading(model: str, error: Exception) -> dict:
    """A reading entry for a VLM whose answer could not be used."""
    return {"model": model, "merged": False, "error": f"{error.__class__.__name__}: {error}"[:300]}


class VLMAnalystAgent(Agent):
    name = "vlm_analyst"
    description = (
        "Ask the VLM for a holistic reading of the drawing (shapes, texts, connections) and fuse it with the "
        "geometric detections: confirms types, adds missed elements, provides transcriptions. With text.scope "
        "diagrams (the default) the VLM is shown each diagram's crop, not the whole page."
    )
    requires = ("text_regions",)
    provides = ("vlm_analysis",)
    uses_vlm = True
    needs_vlm = True

    others: list = []  # other available VLMs that also read the page (set by the orchestrator)

    def run(self, ctx: AnalysisContext, **_: Any) -> AgentReport:
        """Merge the main VLM's reading into the detections; the other VLMs' readings are kept beside it.

        What the VLMs are shown follows ``text.scope``: each diagram's crop (the default), or the
        whole page. When the diagrams step ran and found no diagram, there is nothing to show them.
        """
        if not self.config.vlm_analyst.enabled:
            return AgentReport(self.name, "disabled in config", skipped=True)
        ctx.graph.vlm_readings = []
        zones = self._zones(ctx)
        if zones == []:
            return AgentReport(self.name, "no diagram on the page: nothing for the VLM to read (text.scope: page shows it the whole page)", skipped=True)
        merged = self._merge_main_reading(ctx, zones)
        self._add_second_opinions(ctx, zones)
        return self._report(ctx.graph, merged, zones)

    def _zones(self, ctx: AnalysisContext) -> list[dict] | None:
        """The diagrams to show the VLMs, largest first and at most ``vlm_analyst.max_diagrams`` of
        them; None to show the whole page (see agents/scope.py)."""
        zones = reading_zones(ctx, self.config)
        if zones is None:
            return None
        by_size = sorted(zones, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]), reverse=True)
        return by_size[: max(0, int(self.config.vlm_analyst.max_diagrams))]

    def _read(self, vlm, ctx: AnalysisContext, zones: list[dict] | None) -> tuple[DiagramGraph, dict]:
        """One VLM's reading as a graph in page pixels, and how it was read (for the views).

        With ``zones`` the VLM reads each diagram's crop on its own and the answers are joined into
        one graph (moved back to their place on the page); without, it reads the whole page.
        """
        if zones is None:
            return self._read_image(vlm, ctx.page_image), {"scope": "page"}
        return self._read_diagrams(vlm, ctx, zones)

    def _read_image(self, vlm, image: np.ndarray) -> DiagramGraph:
        """The VLM's reading of one image (the page or a crop), in that image's pixels."""
        h, w = image.shape[:2]
        fmt = vlm.profile.bbox_format
        data = vlm.generate_json(analysis_prompt(fmt), [image], system=SYSTEM_PROMPT, max_tokens=vlm.profile.max_tokens)
        return parse_vlm_graph(data, w, h, fmt, source="vlm", sent_size=vlm.sent_size(image))

    def _read_diagrams(self, vlm, ctx: AnalysisContext, zones: list[dict]) -> tuple[DiagramGraph, dict]:
        """Read every diagram's crop and join the answers into one graph on the page.

        A crop whose answer cannot be used is listed in ``failed`` and the others still count; only
        when every crop failed is the reading unusable (the first error is raised). The summaries
        are kept per diagram ("D1: ...").
        """
        g = DiagramGraph()
        g.image.width, g.image.height = ctx.image.shape[1], ctx.image.shape[0]
        summaries: list[str] = []
        failed: list[dict] = []
        errors: list[Exception] = []
        for n, d in enumerate(zones, 1):
            progress.emit("detail", text=f"{d['id']} ({n}/{len(zones)})")
            x0, y0 = (int(v) for v in d["bbox"][:2])
            try:
                part = self._read_image(vlm, ctx.diagram_picture(d))  # the diagram's own picture
            except Exception as e:
                log.warning("vlm_analyst (%s) could not read %s: %s", vlm.name, d["id"], e)
                failed.append({"diagram": d["id"], "error": f"{e.__class__.__name__}: {e}"[:300]})
                errors.append(e)
                continue
            part.shift(x0, y0)
            for item in (*part.shapes, *part.texts, *part.connections):
                item.attributes[DIAGRAM_KEY] = d["id"]  # read in this diagram's picture
            g.absorb(part)
            if part.summary:
                summaries.append(f"{d['id']}: {part.summary}")
            if g.is_drawing is None:
                g.is_drawing = part.is_drawing
        if errors and len(errors) == len(zones):
            raise errors[0]
        g.summary = " ".join(summaries) or None
        return g, {"scope": "diagrams", "diagrams": [d["id"] for d in zones], "failed": failed}

    def _merge_main_reading(self, ctx: AnalysisContext, zones: list[dict] | None) -> tuple[DiagramGraph, dict] | None:
        """The main VLM's reading fused into the detections, with its summary; None when unusable.

        Its own view of the page (its ids, before fusion) is kept to show beside the detections.
        """
        g = ctx.graph
        try:
            vg, how = self._read(self.vlm, ctx, zones)
            stats = fuse(g, vg)
        except Exception as e:
            log.warning("vlm_analyst failed: %s", e)
            g.vlm_readings.append(_failed_reading(self.vlm.name, e))
            return None
        g.vlm_readings.append({"model": self.vlm.name, "merged": True, "fusion": stats, **how, "graph": vg.model_dump(mode="json", exclude={"trace"})})
        if vg.summary:
            g.summary = vg.summary
        if g.is_drawing is None and vg.is_drawing is not None:
            g.is_drawing = vg.is_drawing
        return vg, stats

    def _add_second_opinions(self, ctx: AnalysisContext, zones: list[dict] | None) -> None:
        """The other VLMs' readings (of the same diagrams or page), shown side by side, not merged."""
        g = ctx.graph
        for other in self.others:
            try:
                og, how = self._read(other, ctx, zones)
                g.vlm_readings.append({"model": other.name, "merged": False, **how, "graph": og.model_dump(mode="json", exclude={"trace"})})
            except Exception as e:
                log.warning("vlm_analyst (%s) failed: %s", other.name, e)
                g.vlm_readings.append(_failed_reading(other.name, e))

    def _report(self, g: DiagramGraph, merged: tuple[DiagramGraph, dict] | None, zones: list[dict] | None) -> AgentReport:
        """What the VLM saw (of which diagrams) and what the fusion changed."""
        extra = f"; {len(self.others)} other VLM(s) also read it" if self.others else ""
        where = "the whole page" if zones is None else f"{len(zones)} diagram crop(s)"
        if merged is None:
            return AgentReport(self.name, f"VLM answer unusable ({where}){extra}", {"readings": len(g.vlm_readings)}, skipped=True)
        vg, stats = merged
        return AgentReport(
            self.name,
            "VLM read {where}: {vs} shapes / {vt} texts / {vc} connections; fused: {matched_shapes} matched, {added_shapes} shapes added, {retyped} retyped, {texts_filled} texts transcribed, {added_texts} texts added, {added_conns} connections added".format(
                where=where, vs=len(vg.shapes), vt=len(vg.texts), vc=len(vg.connections), **stats
            )
            + extra,
            {**stats, "readings": len(g.vlm_readings), "crops": 0 if zones is None else len(zones)},
        )


SHAPE_MATCH_IOU = 0.45
TEXT_MATCH_IOU = 0.3
SHAPE_DUPLICATE_IOU = 0.3  # an unmatched VLM shape overlapping a detection this much is not added
CONFIRMATION_BOOST = 0.15  # confidence added to a detection the VLM also saw
TRUSTED_TYPE = 0.9  # a detected type this sure is kept even when the VLM disagrees
VAGUE_TYPES = (ShapeType.REGION, ShapeType.POLYGON, ShapeType.UNKNOWN)
ADDED_CONFIDENCE = 0.5
FILLED_TEXT_CONFIDENCE = 0.6


def fuse(g: DiagramGraph, vg: DiagramGraph) -> dict[str, int]:
    """Merge a VLM reading ``vg`` into the geometric graph ``g`` (in place) and count the changes.

    Shapes and texts the VLM saw are matched to detections by box; matches are confirmed (and vague
    types retyped), the rest are added. Connections between matched or added items are added when
    the graph does not connect them yet.
    """
    return _Fusion(g).merge(vg)


class _Fusion:
    """One fusion: the graph, the change counts, and the VLM's ids mapped to the graph's."""

    def __init__(self, g: DiagramGraph):
        """Start with no changes and no mapped ids."""
        self.g = g
        self.stats = dict(matched_shapes=0, added_shapes=0, retyped=0, texts_filled=0, added_texts=0, added_conns=0)
        self.ids: dict[str, str] = {}

    def merge(self, vg: DiagramGraph) -> dict[str, int]:
        """Shapes first, then texts, then the connections between them."""
        for vs in vg.shapes:
            self._shape(vs)
        for vt in vg.texts:
            self._text(vt)
        connected = {frozenset(c.attached_ids()) for c in self.g.connections}
        for vc in vg.connections:
            self._connection(vc, connected)
        return self.stats

    def _shape(self, vs: Shape) -> None:
        """Confirm the matching detection, or add the shape unless it overlaps one."""
        g = self.g
        i = _match([s.bbox for s in g.shapes], vs.bbox, SHAPE_MATCH_IOU)
        if i is not None:
            self.ids[vs.id] = g.shapes[i].id
            self.stats["matched_shapes"] += 1
            self._confirm(g.shapes[i], vs)
        elif not any(s.bbox.iou(vs.bbox) > SHAPE_DUPLICATE_IOU for s in g.shapes):
            new_id = g.next_id("S")
            self.ids[vs.id] = new_id
            g.shapes.append(vs.model_copy(update={"id": new_id, "parent_id": None, "confidence": ADDED_CONFIDENCE}))
            self.stats["added_shapes"] += 1

    def _confirm(self, s: Shape, vs: Shape) -> None:
        """Raise the detection's confidence; take the VLM's type when the detected one is vague or unsure."""
        _add_source(s, "vlm")
        s.confidence = round(min(1.0, s.confidence + CONFIRMATION_BOOST), 3)
        if vs.type not in (ShapeType.UNKNOWN, s.type) and (s.type in VAGUE_TYPES or s.confidence < TRUSTED_TYPE):
            s.attributes["cv_type"] = s.type.value
            s.type = vs.type
            self.stats["retyped"] += 1
        if vs.crossed_out:
            s.crossed_out = True

    def _text(self, vt: TextItem) -> None:
        """Fill the matching text's reading if it has none, or add the text."""
        g = self.g
        i = _match([t.bbox for t in g.texts], vt.bbox, TEXT_MATCH_IOU)
        if i is None:
            new_id = g.next_id("T")
            self.ids[vt.id] = new_id
            g.texts.append(vt.model_copy(update={"id": new_id, "inside_shape_id": None, "near_shape_ids": [], "confidence": ADDED_CONFIDENCE}))
            self.stats["added_texts"] += 1
            return
        t = g.texts[i]
        self.ids[vt.id] = t.id
        if vt.text and not t.text:
            t.text = vt.text
            t.confidence = FILLED_TEXT_CONFIDENCE
            self.stats["texts_filled"] += 1
        t.crossed_out = t.crossed_out or vt.crossed_out
        _add_source(t, "vlm")

    def _connection(self, vc: Connection, connected: set) -> None:
        """Add a connection between two or more mapped items not connected yet; its ends are locked."""
        ends = [e for e in (self.ids.get(ep.text_id or ep.shape_id or "", None) for ep in vc.endpoints) if e]
        if len(ends) < 2 or frozenset(ends) in connected:
            return
        endpoints = [self._endpoint_at(e) for e in ends]
        path = vc.path if len(vc.path) >= 2 else [ep.point for ep in endpoints]
        self.g.connections.append(
            Connection(
                id=self.g.next_id("C"),
                type=vc.type,
                path=path,
                endpoints=endpoints,
                heavy=vc.heavy,
                confidence=ADDED_CONFIDENCE,
                source=["vlm"],
                attributes={"locked_ends": True},
            )
        )
        connected.add(frozenset(ends))
        self.stats["added_conns"] += 1

    def _endpoint_at(self, item_id: str) -> Endpoint:
        """A connection end at the centre of a text or a shape."""
        g = self.g
        item = g.text(item_id) or g.shape(item_id)
        point = item.bbox.center if item else (0.0, 0.0)
        is_text = g.text(item_id) is not None
        return Endpoint(point=point, text_id=item_id if is_text else None, shape_id=None if is_text else item_id, attachment="text" if is_text else "boundary")


# --------------------------------------------------------------------------- verifier
MAX_ANALYSIS_CHARS = 24000  # the analysis shown to the verifier is cut beyond this
RERUNNABLE = ("shapes", "text_reader", "connections")
CORRECTED_TEXT_CONFIDENCE = 0.8
ADDED_SHAPE_DUPLICATE_IOU = 0.5


class VerifierAgent(Agent):
    name = "verifier"
    description = "Show the VLM the drawing next to an overlay of the current detections (numbered marks) and apply its corrections; can ask other agents to re-run."
    requires = ("topology",)
    provides = ()  # sets "verified" itself, only when the VLM says the analysis is complete
    uses_vlm = True
    needs_vlm = True

    def run(self, ctx: AnalysisContext, **_: Any) -> AgentReport:
        """Ask the VLM to check the analysis, apply its corrections, and either mark the analysis
        verified or request the re-runs it asked for."""
        if not self.config.verifier.enabled:
            return AgentReport(self.name, "disabled in config", skipped=True)
        g = ctx.graph
        fmt, sent = self.vlm.profile.bbox_format, self.vlm.sent_size(ctx.image)
        prompt = verify_prompt(_analysis_json(g, fmt, sent), fmt)  # the analysis in the model's own coordinates
        images = [ctx.image, render_overlay(ctx.image, g)]
        try:
            ans = self.vlm.generate_json(prompt, images, system=SYSTEM_PROMPT)
        except Exception as e:
            log.warning("verifier failed: %s", e)
            ctx.facts.add("verified")  # do not loop forever on a broken VLM
            return AgentReport(self.name, f"VLM call failed: {e.__class__.__name__}", skipped=True)
        if not isinstance(ans, dict):
            ans = {}
        changes = apply_corrections(g, ans, fmt, sent)
        ctx.feedback.append(ans)
        _record_summary_and_issues(g, ans)
        reruns = _requested_reruns(ans)
        complete = bool(as_bool(ans.get("is_complete"), not any(changes.values())))
        _update_facts(ctx, complete, reruns)
        changed = ", ".join(f"{k}={v}" for k, v in changes.items() if v)
        return AgentReport(
            self.name,
            f"{'complete' if complete else 'needs work'}; applied {changed or 'no changes'}"
            + (f"; re-run requested: {reruns}" if reruns else ""),
            {"is_complete": complete, **changes, "rerun": reruns, "invalidates": ["topology"] if any(changes.values()) else []},
        )


def _analysis_json(g: DiagramGraph, fmt: str = "xyxy_1000", sent: tuple[int, int] | None = None) -> str:
    """The current analysis in the answer format and the model's coordinates, without the summary, cut to
    ``MAX_ANALYSIS_CHARS``."""
    target = graph_to_vlm_target(g, fmt=fmt, sent=sent)
    target.pop("summary", None)
    analysis = json.dumps(target, separators=(",", ":"))
    if len(analysis) > MAX_ANALYSIS_CHARS:
        analysis = analysis[:MAX_ANALYSIS_CHARS] + "...(truncated)"
    return analysis


def _record_summary_and_issues(g: DiagramGraph, ans: dict) -> None:
    """Keep the verifier's summary and note each issue it raised."""
    if ans.get("summary"):
        g.summary = str(ans["summary"])
    issues = ans.get("issues") or []
    for issue in issues if isinstance(issues, list) else [issues]:
        g.notes.append(f"verifier: {issue}")


def _requested_reruns(ans: dict) -> list[str]:
    """The agents the verifier asked to run again (only those that can be re-run)."""
    requested = ans.get("rerun") or []
    return [r for r in (requested if isinstance(requested, list) else [requested]) if r in RERUNNABLE]


def _update_facts(ctx: AnalysisContext, complete: bool, reruns: list[str]) -> None:
    """Verified when complete; otherwise queue the requested re-runs."""
    ctx.facts.add("verifier_ran")
    if complete:
        ctx.facts.add("verified")
    else:
        ctx.facts.discard("verified")
        ctx.requests.extend(r for r in reruns if r not in ctx.requests)


def _as_list(v: Any) -> list:
    """A list from a list, nothing from an empty value, else a list of the one value."""
    return v if isinstance(v, list) else ([] if v in (None, "", {}) else [v])


def _as_dict(v: Any) -> dict:
    """The value if it is a dict, else an empty dict."""
    return v if isinstance(v, dict) else {}


def apply_corrections(g: DiagramGraph, ans: dict, bbox_format: str = "xyxy_1000", sent_size: tuple[int, int] | None = None) -> dict[str, int]:
    """Apply a verifier answer to the graph and count the changes. Malformed fields are ignored, never fatal.

    Removals come first and references to removed items are cleared before anything is added, so
    no reference can latch onto a new element.
    """
    changes = dict(removed_shapes=0, retyped=0, added_shapes=0, text_fixed=0, removed_texts=0, removed_conns=0, added_conns=0)
    g.shapes, changes["removed_shapes"] = _without_listed(g.shapes, ans.get("remove_shapes"))
    g.texts, changes["removed_texts"] = _without_listed(g.texts, ans.get("remove_texts"))
    g.connections, changes["removed_conns"] = _without_listed(g.connections, ans.get("remove_connections"))
    g.drop_dangling_references()
    changes["retyped"] = _retype_shapes(g, _as_dict(ans.get("retype_shapes")))
    frame = ModelFrame(g.image.width, g.image.height, bbox_format, sent_size)
    changes["added_shapes"] = _add_shapes(g, _as_list(ans.get("add_shapes")), frame)
    changes["text_fixed"] = _correct_texts(g, _as_dict(ans.get("text_corrections")))
    changes["added_conns"] = _add_connections(g, _as_list(ans.get("add_connections")))
    return changes


def _without_listed(items: list, listed_raw: Any) -> tuple[list, int]:
    """The items whose ids are not listed, and how many were removed."""
    listed = {r for r in (ref_id(x) for x in _as_list(listed_raw)) if r}
    if not listed:
        return items, 0
    kept = [it for it in items if it.id not in listed]
    return kept, len(items) - len(kept)


def _retype_shapes(g: DiagramGraph, types: dict) -> int:
    """Give shapes the types the verifier named (the previous type is kept as an attribute)."""
    n = 0
    for sid, raw_type in types.items():
        s = g.shape(str(sid))
        new_type = parse_shape_type(raw_type)
        if s is not None and new_type != ShapeType.UNKNOWN and new_type != s.type:
            s.attributes["previous_type"] = s.type.value
            s.type = new_type
            _add_source(s, "verifier")
            n += 1
    return n


def _add_shapes(g: DiagramGraph, raws: list, frame: ModelFrame) -> int:
    """Add the shapes the verifier saw that do not overlap an existing one."""
    n = 0
    for raw in raws:
        if not isinstance(raw, dict):
            continue
        b = frame.box(raw.get("bbox"))
        if b is None or any(s.bbox.iou(b) > ADDED_SHAPE_DUPLICATE_IOU for s in g.shapes):
            continue
        shape_type = parse_shape_type(raw.get("type"))
        g.shapes.append(Shape(id=g.next_id("S"), type=shape_type, bbox=b.round(), polygon=bbox_polygon(b, shape_type), confidence=ADDED_CONFIDENCE, source=["verifier"]))
        n += 1
    return n


def _correct_texts(g: DiagramGraph, corrections: dict) -> int:
    """Replace the readings the verifier corrected (non-empty and different only)."""
    n = 0
    for tid, text in corrections.items():
        t = g.text(str(tid))
        if t is not None and isinstance(text, (str, int, float)) and str(text).strip() and str(text).strip() != t.text:
            t.text = str(text).strip()
            t.confidence = CORRECTED_TEXT_CONFIDENCE
            _add_source(t, "verifier")
            n += 1
    return n


def _add_connections(g: DiagramGraph, raws: list) -> int:
    """Add the connections the verifier named between existing items; their ends are locked."""
    n = 0
    for raw in raws:
        if not isinstance(raw, dict):
            continue
        items = _named_items(g, raw.get("ends"))
        if len(items) < 2:
            continue
        g.connections.append(_verifier_connection(g, items, is_arrow=str(raw.get("type", "")) == "arrow"))
        n += 1
    return n


def _named_items(g: DiagramGraph, ends: Any) -> list[tuple[str, Any]]:
    """The texts and shapes of ``g`` that the verifier's ``ends`` name, each with its id (a name
    of no item is dropped)."""
    ids = [r for r in (ref_id(e) for e in _as_list(ends)) if r]
    return [(e, it) for e, it in ((e, g.text(e) or g.shape(e)) for e in ids) if it is not None]


def _verifier_connection(g: DiagramGraph, items: list[tuple[str, Any]], is_arrow: bool) -> Connection:
    """A connection the verifier named, through the centres of ``items`` in order (an arrow's
    head on the last); its ends are locked, so the topology step does not move them."""
    endpoints = [_end_on(e, it, is_head=is_arrow and k == len(items) - 1) for k, (e, it) in enumerate(items)]
    return Connection(
        id=g.next_id("C"), type=ConnectionType.ARROW if is_arrow else ConnectionType.LINE, path=[ep.point for ep in endpoints],
        endpoints=endpoints, confidence=ADDED_CONFIDENCE, source=["verifier"], attributes={"locked_ends": True},
    )


def _end_on(item_id: str, item: Any, is_head: bool) -> Endpoint:
    """A line's end at the centre of a text or a shape, attached to it."""
    on_text = isinstance(item, TextItem)
    return Endpoint(
        point=item.bbox.center,
        text_id=item_id if on_text else None,
        shape_id=item_id if isinstance(item, Shape) else None,
        attachment="text" if on_text else "boundary",
        is_head=is_head,
    )
