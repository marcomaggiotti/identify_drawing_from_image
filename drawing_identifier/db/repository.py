"""The drawings database: files, their diagrams and text zones, every tool's answer and the consensus.

:class:`DrawingDB` is the one entry point the UI and the command line use. It turns analysis
results and user actions into documents (``db/documents.py``), keeps images in the blob store
(``db/blobs.py``) and the documents in a :class:`~drawing_identifier.db.store.DocumentStore`
(local SQLite now, Azure Cosmos DB later).

    db = DrawingDB.open(load_config())
    f = db.save_analysis(result, "scans/page_12.jpg")          # file + diagrams + text zones
    zone = db.select_text_zone(f.id, [120, 80, 460, 130])       # read a zone you selected
    db.correct_text(f.id, zone.id, "loves")                      # a person's reading wins
    d = db.diagrams(f.id)[0]
    db.interpret_diagram_with_vlm(f.id, d.id, vlm)              # one more tool's interpretation
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..config import AppConfig, ConsensusConfig, load_config
from ..schema import BBox, DiagramGraph
from .blobs import MEDIA_TYPES, LocalBlobStore, encode_png, sha256
from .consensus import (
    HUMAN_WEIGHT,
    diagram_consensus,
    interpretation_key,
    structure_signature,
    summarize_graph,
    text_consensus,
)
from .documents import (
    Consensus,
    DiagramDoc,
    Document,
    FileDoc,
    ImageRef,
    Interpretation,
    PageRef,
    Reading,
    TextZoneDoc,
    new_id,
    now,
)
from .store import DocumentStore, open_store

log = logging.getLogger(__name__)


class NoEngineAvailable(RuntimeError):
    """No transcription engine can read text right now (no OCR installed, no VLM reachable)."""


# --------------------------------------------------------------------------- geometry helpers
def iou(a: list[float], b: list[float]) -> float:
    """Intersection over union of two [x0, y0, x1, y1] boxes: how much two zones are the same zone."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def inside_share(inner: list[float], outer: list[float]) -> float:
    """Share of ``inner``'s area that lies inside ``outer``: is this text zone part of that diagram?"""
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = max(1e-9, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return ix * iy / area


def norm_box(box: Iterable[float], width: int, height: int) -> list[float]:
    """Corners in any order -> [x0, y0, x1, y1] clipped to the page, rounded to 0.1 px."""
    x0, y0, x1, y1 = (float(v) for v in box)
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    clip = lambda v, hi: round(min(max(v, 0.0), float(hi)), 1)  # noqa: E731
    return [clip(x0, width), clip(y0, height), clip(x1, width), clip(y1, height)]


def page_to_original(box: list[float], page: PageRef) -> list[float]:
    """Map a box from page (working image) pixels back onto the original scan.

    The page was made as: crop the original, scale it, rotate it clockwise. This undoes the three
    steps in reverse order for all four corners (same convention as ``evaluation.map_to_original``).
    """
    rot = int(page.rotation or 0) % 360
    w, h = page.width, page.height
    W0, H0 = (h, w) if rot in (90, 270) else (w, h)  # size before the rotation
    s = page.scale or 1.0
    ox, oy = (page.crop[0], page.crop[1]) if page.crop else (0.0, 0.0)

    def f(x: float, y: float) -> tuple[float, float]:
        """Undo the rotation, then the scale, then the crop, for one point."""
        if rot == 90:
            x, y = y, H0 - 1 - x
        elif rot == 180:
            x, y = W0 - 1 - x, H0 - 1 - y
        elif rot == 270:
            x, y = W0 - 1 - y, x
        return x / s + ox, y / s + oy

    pts = [f(box[0], box[1]), f(box[2], box[3]), f(box[0], box[3]), f(box[2], box[1])]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)]


def subgraph(g: DiagramGraph, shape_ids: Iterable[str], text_ids: Iterable[str], connection_ids: Iterable[str]) -> DiagramGraph:
    """The part of a page graph that belongs to one diagram (its shapes, texts, connections, relations).

    Shapes whose parent is outside the diagram become top-level; relations are kept only between
    kept items. The result can be interpreted on its own (``eg.interpret``).
    """
    sids, tids, cids = set(shape_ids), set(text_ids), set(connection_ids)
    out = g.model_copy(deep=True)
    out.shapes = [s for s in out.shapes if s.id in sids]
    for s in out.shapes:
        if s.parent_id not in sids:
            s.parent_id = None
    out.texts = [t for t in out.texts if t.id in tids]
    for t in out.texts:
        if t.inside_shape_id not in sids:
            t.inside_shape_id = None
    out.connections = [c for c in out.connections if c.id in cids]
    keep = sids | tids | cids
    out.relations = [r for r in out.relations if r.subject in keep and r.object in keep]
    out.diagrams, out.text_blocks, out.vlm_readings, out.eg, out.trace = [], [], [], None, []
    return out


def graph_in_box(g: DiagramGraph, box: list[float], pad: float = 0.05) -> DiagramGraph:
    """The shapes / texts / connections of ``g`` whose centre lies in ``box`` (grown by ``pad``).

    Used for a VLM's reading of the whole page, whose ids do not match the analysis ids: what it
    drew inside the diagram's box is its view of that diagram.
    """
    x0, y0, x1, y1 = box
    dx, dy = pad * (x1 - x0), pad * (y1 - y0)
    zone = BBox.from_xyxy(x0 - dx, y0 - dy, x1 + dx, y1 + dy)

    def inside(b: BBox) -> bool:
        """An item belongs to the zone when its centre is inside the (padded) box."""
        return zone.contains_point(b.center)

    sids = [s.id for s in g.shapes if inside(s.bbox)]
    tids = [t.id for t in g.texts if inside(t.bbox)]
    cids = [c.id for c in g.connections if c.path and zone.contains_point(c.path[len(c.path) // 2])]
    return subgraph(g, sids, tids, cids)


# --------------------------------------------------------------------------- the database
SAME_ZONE_IOU = 0.6  # a new text this close to an old zone is that zone
SAME_DIAGRAM_IOU = 0.5


def _zone_owners(g: DiagramGraph, diagrams: list) -> dict[str, str]:
    """Analysis text id -> id of the diagram document whose diagram lists that text."""
    by_label = {d.label: d for d in diagrams}
    owner: dict[str, str] = {}
    for d in g.diagrams:
        for tid in d.get("text_ids", []):
            if d["id"] in by_label:
                owner[tid] = by_label[d["id"]].id
    return owner


class DrawingDB:
    """Files, diagrams, text zones, tools' answers and consensus, on top of a document store."""

    def __init__(self, store: DocumentStore, blobs: LocalBlobStore, config: AppConfig | None = None):
        """Use this store and blob folder; ``config`` gives the consensus, EG and database settings."""
        self.store = store
        self.blobs = blobs
        self.config = config or load_config()

    @classmethod
    def open(cls, config: AppConfig | None = None) -> "DrawingDB":
        """Open the database named in the config's ``database:`` section (local SQLite by default)."""
        config = config or load_config()
        d = config.database
        return cls(open_store(d.url, d.cosmos_database, d.cosmos_container), LocalBlobStore(d.blobs), config)

    @property
    def consensus_params(self) -> ConsensusConfig:
        """The consensus thresholds (``consensus:`` in the config), shared by text and diagrams."""
        return self.config.consensus

    # ------------------------------------------------------------------ low level
    def _save(self, doc: Document) -> Document:
        """Write a document (whole) and stamp ``updatedAt``."""
        doc.touch()
        self.store.upsert(doc.to_item())
        return doc

    def _get(self, model: type[Document], file_id: str, doc_id: str) -> Any:
        """Read one document by id from its file's partition, as ``model``; KeyError when missing."""
        item = self.store.read(doc_id, file_id)
        if item is None:
            raise KeyError(f"{doc_id} not found in file {file_id}")
        return model.model_validate(item)

    def _image_ref(self, bgr: np.ndarray) -> ImageRef:
        """Store an image array in the blob store and return its reference."""
        h, w = bgr.shape[:2]
        return ImageRef(blob=self.blobs.put_image(bgr), width=w, height=h)

    # ------------------------------------------------------------------ files
    def add_file(self, source: str | Path | np.ndarray, name: str | None = None) -> FileDoc:
        """Add a scanned page (a file path or an image array); returns the existing record if it is already in.

        The file's id comes from the SHA-256 of its bytes, so adding the same scan twice gives the
        same record (no duplicates), and the original bytes are kept unchanged in the blob store.
        Until it is analysed, the page image is the original itself.
        """
        from ..vision.image_utils import load_image

        if isinstance(source, np.ndarray):
            data, ext = encode_png(source), ".png"
            bgr = source
            name = name or "upload.png"
        else:
            p = Path(source)
            data, ext = p.read_bytes(), (p.suffix.lower() or ".png")
            bgr = load_image(str(p))
            name = name or p.name
        digest = sha256(data)
        file_id = f"f-{digest[:24]}"
        existing = self.store.read(file_id, file_id)
        if existing is not None:
            return FileDoc.model_validate(existing)
        h, w = bgr.shape[:2]
        original = ImageRef(blob=self.blobs.put_bytes(data, ext), width=w, height=h, mediaType=MEDIA_TYPES.get(ext, "image/png"))
        page_blob = original.blob if ext == ".png" else self.blobs.put_image(bgr)  # EXIF-rotated, viewable everywhere
        doc = FileDoc(id=file_id, fileId=file_id, name=name, sha256=digest, original=original, page=PageRef(blob=page_blob, width=w, height=h))
        return self._save(doc)

    def get_file(self, file_id: str) -> FileDoc | None:
        """The file record, or None."""
        item = self.store.read(file_id, file_id)
        return FileDoc.model_validate(item) if item else None

    def list_files(self) -> list[FileDoc]:
        """Every file, newest first (a cross-partition query: fine for a list, avoid it in loops)."""
        files = [FileDoc.model_validate(i) for i in self.store.query(type="file")]
        return sorted(files, key=lambda f: f.updatedAt, reverse=True)

    def delete_file(self, file_id: str) -> int:
        """Delete a file and everything that belongs to it (its whole partition). Blobs stay (they may be shared)."""
        return self.store.delete_partition(file_id)

    def page_image(self, file: FileDoc) -> np.ndarray:
        """The upright page image (BGR) that every box of this file refers to."""
        return self.blobs.get_image(file.page.blob)

    def diagrams(self, file_id: str) -> list[DiagramDoc]:
        """The file's diagrams, in label order (D1, D2...)."""
        ds = [DiagramDoc.model_validate(i) for i in self.store.query(pk=file_id, type="diagram")]
        return sorted(ds, key=lambda d: (len(d.label), d.label, d.createdAt))

    def zones(self, file_id: str) -> list[TextZoneDoc]:
        """The file's text zones, top to bottom then left to right."""
        zs = [TextZoneDoc.model_validate(i) for i in self.store.query(pk=file_id, type="textZone")]
        return sorted(zs, key=lambda z: (z.bbox[1], z.bbox[0]))

    def get_diagram(self, file_id: str, diagram_id: str) -> DiagramDoc:
        """One diagram document."""
        return self._get(DiagramDoc, file_id, diagram_id)

    def get_zone(self, file_id: str, zone_id: str) -> TextZoneDoc:
        """One text-zone document."""
        return self._get(TextZoneDoc, file_id, zone_id)

    def file_overview(self, file_id: str) -> dict[str, Any]:
        """A file with all its diagrams and text zones, as plain JSON (one single-partition query)."""
        items = self.store.query(pk=file_id)
        return {
            "file": next((i for i in items if i["type"] == "file"), None),
            "diagrams": [i for i in items if i["type"] == "diagram"],
            "textZones": [i for i in items if i["type"] == "textZone"],
        }

    def stats(self) -> dict[str, int]:
        """How many files, diagrams and text zones the database holds."""
        out = {"files": 0, "diagrams": 0, "textZones": 0}
        for t, k in (("file", "files"), ("diagram", "diagrams"), ("textZone", "textZones")):
            out[k] = len(self.store.query(type=t))
        return out

    # ------------------------------------------------------------------ analysis results
    def save_analysis(self, result: Any, source: str | Path | np.ndarray | None = None, name: str | None = None) -> FileDoc:
        """Store an analysis: the file, its page image, one document per diagram and per text zone.

        * The page image is the analysis' upright working image; all boxes refer to it.
        * Each diagram gets the interpretation of every tool that read it: ``pipeline`` (the agents'
          fused result) and ``vlm:<model>`` for each VLM that read the whole page.
        * Each detected text becomes a text zone with the analysis' reading.
        * Saving a new analysis of the same file replaces what the previous analysis wrote but keeps
          the work done since: zones selected by hand, engine readings, VLM interpretations of a
          crop and people's corrections (matched to the new boxes by overlap).
        """
        g: DiagramGraph = result.graph
        ctx = result.context
        file = self.add_file(source if source is not None else ctx.original, name)
        info = g.image
        page_img = ctx.page_image  # the whole page: zones can be selected on the prose too
        ph, pw = page_img.shape[:2]
        crop = [info.crop.x, info.crop.y, info.crop.w, info.crop.h] if info.crop else None
        file.page = PageRef(blob=self.blobs.put_image(page_img), width=pw, height=ph, rotation=int(info.rotation or 0), crop=crop, scale=float(info.scale or 1.0))
        file.status = "analysed"
        file.analysis = {
            "at": now(),
            "summary": g.summary,
            "stats": g.stats(),
            "egif": (g.eg or {}).get("egif"),
            "fol": (g.eg or {}).get("fol"),
            "vlms": [r.get("model") for r in g.vlm_readings],
            "diagrams": len(g.diagrams),
            "texts": len(g.texts),
            "strokeWidth": info.stroke_width,
        }
        self._save(file)

        old_diagrams = [d for d in self.diagrams(file.id)]
        old_zones = [z for z in self.zones(file.id)]
        diagram_docs = self._save_diagrams(file, g, page_img, old_diagrams)
        self._save_text_zones(file, g, page_img, diagram_docs, old_zones)
        for d in diagram_docs:
            self._link_zones(file.id, d)
        return file

    def _save_diagrams(self, file: FileDoc, g: DiagramGraph, page_img: np.ndarray, old: list[DiagramDoc]) -> list[DiagramDoc]:
        """One diagram document per diagram of the analysis, re-using the old document it overlaps.

        Interpretations made by the analysis are replaced; those added later (VLM on the crop, a
        person) are kept. Old analysis diagrams that no longer exist are deleted unless a person
        interpreted them.
        """
        from ..vision.diagrams import crop as crop_diagram

        out: list[DiagramDoc] = []
        used: set[str] = set()
        for d in g.diagrams:
            box = [float(v) for v in d["bbox"]]
            match = max((o for o in old if o.id not in used), key=lambda o: iou(o.bbox, box), default=None)
            if match is not None and iou(match.bbox, box) >= SAME_DIAGRAM_IOU:
                doc = match
                used.add(doc.id)
                doc.interpretations = [i for i in doc.interpretations if i.origin != "analysis"]
            else:
                doc = DiagramDoc(id=new_id("dg"), fileId=file.id, bbox=box)
            doc.label, doc.bbox, doc.origin = d["id"], box, "analysis"
            doc.bboxOriginal = page_to_original(box, file.page)
            doc.crop = self._image_ref(crop_diagram(page_img, d))
            doc.interpretations += self._analysis_interpretations(g, d)
            doc.consensus = diagram_consensus(doc.interpretations, self.consensus_params)
            out.append(self._save(doc))
        for o in old:
            if o.id not in used and o.origin == "analysis" and not any(i.origin == "human" for i in o.interpretations):
                self.store.delete(o.id, file.id)
        return out

    def _analysis_interpretations(self, g: DiagramGraph, d: dict[str, Any]) -> list[Interpretation]:
        """The interpretations of one diagram that an analysis provides.

        ``pipeline``: the agents' fused graph restricted to the diagram's own shapes, texts and lines.
        ``vlm:<model>``: what each VLM that read the whole page drew inside the diagram's box,
        with nesting recomputed so it can be read as an existential graph the same way.
        """
        out = [self.interpret_graph(subgraph(g, d.get("shape_ids", []), d.get("text_ids", []), d.get("connection_ids", [])), "pipeline", "analysis")]
        box = [float(v) for v in d["bbox"]]
        for r in g.vlm_readings:
            tool = f"vlm:{r.get('model')}"
            if r.get("error") or not r.get("graph"):
                out.append(Interpretation(tool=tool, origin="analysis", error=r.get("error") or "no reading"))
                continue
            vg = DiagramGraph.model_validate(r["graph"])
            sub = graph_in_box(vg, box)
            self._topology(sub, g.image.stroke_width or 2.0)
            it = self.interpret_graph(sub, tool, "analysis")
            it.note = "merged into the detections" if r.get("merged") else "second opinion"
            out.append(it)
        return out

    def _save_text_zones(self, file: FileDoc, g: DiagramGraph, page_img: np.ndarray, diagrams: list[DiagramDoc], old: list[TextZoneDoc]) -> None:
        """One text zone per text the analysis found, keeping the readings and corrections made since.

        A text that belongs to a diagram (its ``text_ids``) is a ``label`` of that diagram; others are
        ``text``. Old analysis zones that match no new text are deleted unless someone worked on
        them (engine readings or a correction); zones selected by hand are never touched.
        """
        owner = _zone_owners(g, diagrams)
        old_analysis = [z for z in old if z.origin == "analysis"]
        used: set[str] = set()
        for t in g.texts:
            zone = self._zone_for_text(file, t, old_analysis, used)
            zone.diagramId = owner.get(t.id)
            zone.kind = "label" if zone.diagramId else "text"
            self._fill_zone_from_analysis(zone, t, page_img)
            self._save(zone)
        for z in old_analysis:
            if z.id not in used and not any(r.origin in ("engine", "human") for r in z.readings):
                self.store.delete(z.id, file.id)

    def _zone_for_text(self, file: FileDoc, t, old_analysis: list[TextZoneDoc], used: set[str]) -> TextZoneDoc:
        """The old analysis zone this text overlaps (its analysis readings dropped), or a new zone.

        The chosen old zone is added to ``used`` so it is matched only once."""
        box = norm_box(t.bbox.xyxy, file.page.width, file.page.height)
        match = max((z for z in old_analysis if z.id not in used), key=lambda z: iou(z.bbox, box), default=None)
        if match is not None and iou(match.bbox, box) >= SAME_ZONE_IOU:
            used.add(match.id)
            match.readings = [r for r in match.readings if r.origin != "analysis"]
            zone = match
        else:
            zone = TextZoneDoc(id=new_id("tz"), fileId=file.id, bbox=box, origin="analysis")
        zone.bbox, zone.analysisTextId = box, t.id
        zone.bboxOriginal = page_to_original(box, file.page)
        return zone

    def _fill_zone_from_analysis(self, zone: TextZoneDoc, t, page_img: np.ndarray) -> None:
        """The zone's crop, the analysis' reading of it (when it read one), and the new consensus."""
        from ..transcription import crop_segment

        zone.crop = self._image_ref(crop_segment(page_img, zone.bbox, pad=4))
        if t.text:
            reader = next((s for s in reversed(t.source) if s != "cv"), "analysis")
            zone.readings.append(Reading(tool=f"analysis:{reader}", text=t.text, confidence=t.confidence, crossedOut=t.crossed_out, origin="analysis"))
        zone.consensus = text_consensus(zone.readings, self.consensus_params)

    def _link_zones(self, file_id: str, diagram: DiagramDoc) -> DiagramDoc:
        """Set a diagram's own text: every zone assigned to it, or lying (mostly) inside its box."""
        ids = []
        for z in self.zones(file_id):
            if z.diagramId == diagram.id or (z.diagramId is None and inside_share(z.bbox, diagram.bbox) >= 0.6):
                if z.diagramId is None:
                    z.diagramId, z.kind = diagram.id, "label"
                    self._save(z)
                ids.append(z.id)
        diagram.textZoneIds = ids
        return self._save(diagram)

    # ------------------------------------------------------------------ interpretations
    @staticmethod
    def _topology(g: DiagramGraph, sw: float) -> None:
        """Recompute nesting and text placement for a graph that comes from a VLM.

        VLM answers do not always give nesting the way the detectors do; recomputing it with the
        same code makes every tool's graph comparable. Failures leave the VLM's own nesting.
        """
        from ..vision.topology import update_topology

        hs = sorted(t.bbox.h for t in g.texts if t.bbox.h > 0)
        th = hs[len(hs) // 2] if hs else 20.0
        try:
            update_topology(g, sw, th)
        except Exception as e:  # a VLM graph with odd geometry: keep what it said
            log.debug("topology of a VLM graph failed: %s", e)

    def interpret_graph(self, g: DiagramGraph, tool: str, origin: str = "analysis") -> Interpretation:
        """Read one tool's graph of a diagram: existential graph (EGIF, first-order logic), structure, counts.

        The same interpreter (``eg.py``) is applied to every tool's graph, so the interpretations
        differ only by what each tool saw, which is exactly what the consensus compares.
        """
        from ..eg import interpret_with

        it = Interpretation(tool=tool, origin=origin)  # type: ignore[arg-type]
        try:
            eg = interpret_with(g, self.config.eg)
            it.egif, it.fol = eg.egif, eg.fol
            it.issues = [f"{i.severity}: {i.message}" for i in eg.issues][:20]
            it.counts = {
                "shapes": len(g.shapes),
                "cuts": max(0, len(eg.areas) - 1),
                "texts": len(g.texts),
                "unread": sum(1 for t in g.texts if not t.text),
                "lines": len(eg.lines),
                "connections": len(g.connections),
            }
        except Exception as e:  # never lose the other tools' interpretations because of one
            it.error = f"{e.__class__.__name__}: {e}"[:300]
        it.structure = structure_signature(g)
        it.key = interpretation_key(it)
        if self.config.database.store_graphs:
            it.graph = summarize_graph(g)
        return it

    def add_interpretation(self, file_id: str, diagram_id: str, interp: Interpretation) -> DiagramDoc:
        """Add one tool's interpretation to a diagram (replacing that tool's previous one) and recompute the consensus."""
        d = self.get_diagram(file_id, diagram_id)
        if interp.origin != "human":
            d.interpretations = [i for i in d.interpretations if i.tool != interp.tool]
        d.interpretations.append(interp)
        d.consensus = diagram_consensus(d.interpretations, self.consensus_params)
        return self._save(d)

    def interpret_diagram_with_vlm(self, file_id: str, diagram_id: str, vlm: Any) -> DiagramDoc:
        """Ask a VLM to read the diagram's crop alone (not the whole page) and add its interpretation.

        A crop shows the diagram large, which helps small local models read the words in it. The
        answer goes through the same parser, nesting and interpreter as every other tool.
        """
        from ..prompts import SYSTEM_PROMPT, analysis_prompt, parse_vlm_graph

        d = self.get_diagram(file_id, diagram_id)
        tool = f"vlm-crop:{vlm.name}"
        if d.crop is None:
            raise ValueError(f"diagram {d.label or d.id} has no crop")
        img = self.blobs.get_image(d.crop.blob)
        h, w = img.shape[:2]
        fmt = vlm.profile.bbox_format
        try:
            data = vlm.generate_json(analysis_prompt(fmt), [img], system=SYSTEM_PROMPT, max_tokens=vlm.profile.max_tokens)
            vg = parse_vlm_graph(data, w, h, fmt, source="vlm", sent_size=vlm.sent_size(img))
            file = self.get_file(file_id)
            sw = (file.analysis or {}).get("strokeWidth") if file else None
            self._topology(vg, float(sw or 2.0))
            it = self.interpret_graph(vg, tool, "vlm")
            it.note = "read from the diagram's crop"
        except Exception as e:
            it = Interpretation(tool=tool, origin="vlm", error=f"{e.__class__.__name__}: {e}"[:300])
        return self.add_interpretation(file_id, diagram_id, it)

    def add_human_interpretation(self, file_id: str, diagram_id: str, egif: str, note: str = "") -> DiagramDoc:
        """A person's reading of the diagram, in EGIF; it outweighs every tool and confirms the consensus.

        The first-order formula is derived when the EGIF parses; earlier human readings are kept as
        history (the latest one counts).
        """
        it = Interpretation(tool="human", origin="human", egif=egif.strip(), note=note, weight=HUMAN_WEIGHT)
        it.key = interpretation_key(it)
        return self.add_interpretation(file_id, diagram_id, it)

    def refresh_consensus(self, file_id: str) -> None:
        """Recompute every consensus of a file (after changing the consensus settings, for example)."""
        for d in self.diagrams(file_id):
            d.consensus = diagram_consensus(d.interpretations, self.consensus_params)
            self._save(d)
        for z in self.zones(file_id):
            z.consensus = text_consensus(z.readings, self.consensus_params)
            self._save(z)

    # ------------------------------------------------------------------ text zones
    def add_text_zone(self, file_id: str, bbox: Iterable[float], origin: str = "user") -> TextZoneDoc:
        """Create a text zone on the page (coordinates of the page image) and attach it to its diagram.

        The crop is stored at once, so the zone can be read again later with other engines without
        the page. A zone mostly (60 %) inside a diagram's box becomes one of that diagram's labels.
        """
        from ..transcription import crop_segment

        file = self.get_file(file_id)
        if file is None:
            raise KeyError(f"file {file_id} not found")
        box = norm_box(bbox, file.page.width, file.page.height)
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            raise ValueError("the selected zone is empty: click two opposite corners")
        page = self.page_image(file)
        zone = TextZoneDoc(id=new_id("tz"), fileId=file_id, bbox=box, origin=origin)  # type: ignore[arg-type]
        zone.bboxOriginal = page_to_original(box, file.page)
        zone.crop = self._image_ref(crop_segment(page, box, pad=4))
        owner = max(self.diagrams(file_id), key=lambda d: inside_share(box, d.bbox), default=None)
        if owner is not None and inside_share(box, owner.bbox) >= 0.6:
            zone.diagramId, zone.kind = owner.id, "label"
        self._save(zone)
        if zone.diagramId:
            d = self.get_diagram(file_id, zone.diagramId)
            if zone.id not in d.textZoneIds:
                d.textZoneIds.append(zone.id)
                self._save(d)
        return zone

    def engines(self, selection: str | list[str] | None = None) -> list[Any]:
        """The transcription engines to use: ``auto`` (all available), ``local``, or a list of engine ids.

        Raises :class:`NoEngineAvailable` with the reasons when none can run, so the UI can say why.
        """
        from ..transcription import select_engines

        sel = select_engines(self.config, selection or self.config.consensus.engines)
        if not sel.engines:
            why = "; ".join(f"{k}: {v}" for k, v in list(sel.unavailable.items())[:6]) or "none configured"
            raise NoEngineAvailable(f"no transcription engine available ({why})")
        return sel.engines

    def process_text_zone(self, file_id: str, zone_id: str, engines: list[Any] | None = None, selection: str | list[str] | None = None, read_all: bool = False) -> TextZoneDoc:
        """Read a text zone with transcription engines and update its consensus.

        By default the local-first cascade is used: cheap local engines first, bigger or remote
        ones only while they disagree (``consensus:`` in the config). ``read_all`` asks every engine
        instead (to compare them). Each engine's answer is stored as a reading, replacing that
        engine's previous reading of the zone, then the consensus is recomputed from all readings,
        including people's corrections.
        """
        from ..transcription.consensus import ConsensusCascade

        zone = self.get_zone(file_id, zone_id)
        if zone.crop is None:
            raise ValueError("this zone has no crop")
        crop = self.blobs.get_image(zone.crop.blob)
        engines = engines or self.engines(selection)
        params = self.consensus_params
        if read_all:  # a threshold no answer can reach: the cascade then runs every step
            params = params.model_copy(update={"min_agree": 10**6})
        res = ConsensusCascade(engines, params).run(crop)
        new = {v.engine_id: v for v in res.votes}
        zone.readings = [r for r in zone.readings if r.tool not in new]
        zone.readings += [
            Reading(
                tool=v.engine_id, text=v.text or "", confidence=v.confidence, crossedOut=v.crossed_out, origin="engine",
                tier=v.tier, local=v.local, weight=v.weight, variant=v.variant, seconds=round(v.seconds, 3), error=v.error,
            )
            for v in res.votes
        ]
        zone.consensus = text_consensus(zone.readings, self.consensus_params)
        zone.consensus.details["skipped"] = res.skipped
        return self._save(zone)

    def select_text_zone(self, file_id: str, bbox: Iterable[float], engines: list[Any] | None = None, selection: str | list[str] | None = None, read_all: bool = False) -> TextZoneDoc:
        """What happens when you select a zone on the page: store the zone, then read its text.

        If no engine is available the zone is still stored (it can be read later) and
        :class:`NoEngineAvailable` is raised so the caller can show why nothing was read.
        """
        zone = self.add_text_zone(file_id, bbox)
        return self.process_text_zone(file_id, zone.id, engines, selection, read_all)

    def correct_text(self, file_id: str, zone_id: str, text: str) -> TextZoneDoc:
        """A person's reading of a zone: kept as a ``human`` reading, it confirms the consensus."""
        zone = self.get_zone(file_id, zone_id)
        zone.readings.append(Reading(tool="human", text=text.strip(), origin="human", weight=HUMAN_WEIGHT, confidence=1.0))
        zone.consensus = text_consensus(zone.readings, self.consensus_params)
        return self._save(zone)

    def delete_zone(self, file_id: str, zone_id: str) -> None:
        """Remove a text zone and its link from its diagram."""
        zone = self.get_zone(file_id, zone_id)
        if zone.diagramId:
            try:
                d = self.get_diagram(file_id, zone.diagramId)
                d.textZoneIds = [z for z in d.textZoneIds if z != zone_id]
                self._save(d)
            except KeyError:
                pass
        self.store.delete(zone_id, file_id)


__all__ = ["DrawingDB", "NoEngineAvailable", "Consensus", "page_to_original", "subgraph", "graph_in_box", "iou"]
