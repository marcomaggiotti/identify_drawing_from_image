"""Reading one diagram as each tool saw it, so the tools can be compared.

Every tool's view of a diagram (the pipeline's detections, each VLM's reading of the crop, each
VLM's check of our reading) ends up as a :class:`~.documents.Interpretation`: the same
existential-graph interpreter (``eg.py``) is applied to every tool's graph, so the
interpretations differ only by what each tool saw. :func:`~.consensus.diagram_consensus` then
compares them.

This module is shared by the analysis (the ``diagram_check`` step) and the database
(:class:`~.repository.DrawingDB`), so both compare the tools in exactly the same way.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable

from ..schema import BBox, DiagramGraph
from .consensus import interpretation_key, structure_signature, summarize_graph
from .documents import Interpretation

log = logging.getLogger(__name__)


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


def diagram_subgraph(g: DiagramGraph, d: dict[str, Any]) -> DiagramGraph:
    """The pipeline's own graph of one diagram (``d`` is an entry of ``g.diagrams``)."""
    return subgraph(g, d.get("shape_ids", []), d.get("text_ids", []), d.get("connection_ids", []))


def graph_in_box(g: DiagramGraph, box: list[float], pad: float = 0.05) -> DiagramGraph:
    """The shapes / texts / connections of ``g`` whose centre lies in ``box`` (grown by ``pad``).

    Used for a VLM's reading, whose ids do not match the analysis ids: what it drew inside the
    diagram's box is its view of that diagram.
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


def vlm_topology(g: DiagramGraph, sw: float) -> None:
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


def interpret_graph(g: DiagramGraph, tool: str, eg_config: Any, origin: str = "analysis", store_graph: bool = True) -> Interpretation:
    """Read one tool's graph of a diagram: existential graph (EGIF, first-order logic), structure, counts.

    The same interpreter (``eg.py``) is applied to every tool's graph, so the interpretations
    differ only by what each tool saw, which is exactly what the consensus compares. A graph the
    interpreter cannot read keeps its structure and counts, with the error noted.
    """
    from ..eg import interpret_with

    it = Interpretation(tool=tool, origin=origin)  # type: ignore[arg-type]
    try:
        eg = interpret_with(g, eg_config)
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
    if not g.shapes and not g.texts:  # the tool saw nothing in this diagram: no reading to vote with
        it.key, it.note = "", "saw nothing in this diagram"
    if store_graph:
        it.graph = summarize_graph(g)
    return it


def analysis_interpretations(g: DiagramGraph, d: dict[str, Any], eg_config: Any, store_graph: bool = True) -> list[Interpretation]:
    """The interpretations of one diagram that an analysis provides.

    ``pipeline``: the agents' fused graph restricted to the diagram's own shapes, texts and lines.
    ``vlm:<model>``: what each VLM that read the page (or the diagram crops) drew inside the
    diagram's box, with nesting recomputed so it reads as an existential graph the same way.
    ``vlm-check:<model>``: each VLM's check of the pipeline's reading (the ``diagram_check`` step),
    when it wrote its own EGIF of the diagram.
    """
    out = [interpret_graph(diagram_subgraph(g, d), "pipeline", eg_config, "analysis", store_graph)]
    box = [float(v) for v in d["bbox"]]
    for r in g.vlm_readings:
        tool = f"vlm:{r.get('model')}"
        if r.get("error") or not r.get("graph"):
            out.append(Interpretation(tool=tool, origin="analysis", error=r.get("error") or "no reading"))
            continue
        vg = DiagramGraph.model_validate(r["graph"])
        sub = graph_in_box(vg, box)
        vlm_topology(sub, g.image.stroke_width or 2.0)
        it = interpret_graph(sub, tool, eg_config, "analysis", store_graph)
        role = "merged into the detections" if r.get("merged") else "second opinion"
        it.note = f"{role}; {it.note}" if it.note else role
        out.append(it)
    out += check_interpretations(d)
    return out


def check_interpretations(d: dict[str, Any]) -> list[Interpretation]:
    """The interpretations the ``diagram_check`` step stored on a diagram (one per checking VLM)."""
    check = d.get("check") or {}
    out = []
    for raw in check.get("interpretations", []):
        if str(raw.get("tool", "")).startswith("vlm-check:"):
            out.append(Interpretation.model_validate(raw))
    return out
