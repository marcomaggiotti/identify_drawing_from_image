"""One card per diagram: the diagram's own picture and what is known about it, in bullet points.

Used by the Steps notebook (the ``diagrams``, ``vlm_analyst`` and ``diagram_check`` cells show a
gallery of cards instead of one page with boxes) and by the Analyse tab's Diagrams view.

A card is a plain dict: ``{"title": str, "image": BGR array, "sections": [{"title": str,
"points": [str, ...]}, ...]}``. The bullet points come from:

* the pipeline's own graph of the diagram (:func:`graph_points`): each shape and what it holds,
  each line and what its ends touch, the words outside every shape, the EGIF;
* each VLM's reading of the diagram crop (``vlm_analyst``), described the same way;
* each VLM's check (``diagram_check``, :func:`check_sections`): the kind of diagram, everything
  it says it sees, its verdict on the pipeline's reading, its words, its EGIF and the meaning.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from ..schema import DiagramGraph

CARD_SIDE = 520  # a card's picture is at most this many pixels on its longer side (click to zoom)
MAX_POINTS = 40  # bullet points per section at most
VERDICT_TEXT = {"correct": "✅ says the pipeline's reading is correct", "partly": "🟡 says the pipeline's reading is partly right",
                "wrong": "❌ says the pipeline's reading is wrong"}


def crop_image(image: np.ndarray, d: dict, max_side: int = CARD_SIDE) -> np.ndarray:
    """The diagram cut out of the page (BGR), shrunk to ``max_side`` when larger."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in d["bbox"])
    crop = image[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    s = max_side / max(1, max(crop.shape[:2]))
    if s < 1:
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return crop


def _word(t) -> str:
    """A text item as it reads: its words in quotes, or its id when it was not read."""
    return f"“{t.text}”" if t.text else f"{t.id} (not read)"


def graph_points(g: DiagramGraph) -> list[str]:
    """One diagram's graph in plain sentences: each shape with its nesting and words, each line with
    what its two ends touch, the words outside every shape."""
    texts = {t.id: t for t in g.texts}
    shapes = {s.id: s for s in g.shapes}
    inside: dict[str, list[str]] = {}
    for t in g.texts:
        if t.inside_shape_id:
            inside.setdefault(t.inside_shape_id, []).append(_word(t))
    out = []
    for s in g.shapes:
        where = f", inside {s.parent_id}" if s.parent_id in shapes else ""
        holds = f", holding {', '.join(inside[s.id])}" if inside.get(s.id) else ", empty"
        out.append(f"{s.id}: {s.type.value}{where}{holds}" + (" (crossed out)" if s.crossed_out else ""))
    for c in g.connections:
        ends = []
        for e in c.endpoints:
            if e.text_id in texts:
                ends.append(_word(texts[e.text_id]))
            elif e.shape_id in shapes:
                ends.append(f"{e.shape_id} ({shapes[e.shape_id].type.value})")
            else:
                ends.append("nothing")
        kind = "heavy line (line of identity)" if c.heavy else c.type.value
        out.append(f"{c.id}: {kind} from {' to '.join(ends) or 'nothing'}" + (f", crossing {', '.join(c.crosses)}" if c.crosses else ""))
    free = [_word(t) for t in g.texts if not t.inside_shape_id]
    if free:
        out.append(f"outside every shape: {', '.join(free)}")
    if not out:
        out.append("nothing found in this diagram")
    return out[:MAX_POINTS]


def _pipeline_section(g: DiagramGraph, d: dict, config: Any) -> dict:
    """What the agents found in the diagram, and its reading as an existential graph."""
    from ..db.interpret import diagram_subgraph, interpret_graph

    sub = diagram_subgraph(g, d)
    points = graph_points(sub)
    it = interpret_graph(sub, "pipeline", config.eg, store_graph=False) if config is not None else None
    if it is not None and it.egif:
        points.append(f"EGIF: {it.egif}")
    if it is not None and it.fol:
        points.append(f"logic: {it.fol}")
    return {"title": f"Found by the agents: {len(sub.shapes)} shape(s), {len(sub.connections)} line(s), {len(sub.texts)} text(s)", "points": points}


def _size(d: dict) -> str:
    """A diagram's size in pixels."""
    x0, y0, x1, y1 = d["bbox"]
    return f"{int(x1 - x0)}×{int(y1 - y0)} px"


# --------------------------------------------------------------------------- the cards of each step
def diagram_cards(ctx) -> list[dict]:
    """The ``diagrams`` step: each diagram on its own, with what the agents found in it."""
    return [
        {"title": f"{d['id']} · {_size(d)}", "image": crop_image(ctx.image, d), "sections": [_pipeline_section(ctx.graph, d, ctx.config)]}
        for d in ctx.graph.diagrams
    ]


def reading_cards(ctx) -> list[dict]:
    """The ``vlm_analyst`` step: each diagram with what each VLM drew when it read the diagram's crop."""
    from ..db.interpret import graph_in_box

    readings = [r for r in ctx.graph.vlm_readings if r.get("graph") or r.get("error")]
    if not readings:
        return []
    cards = []
    for d in ctx.graph.diagrams:
        sections = []
        for r in readings:
            role = "merged into the detections" if r.get("merged") else "second opinion"
            if r.get("error"):
                sections.append({"title": f"{r.get('model')} ({role})", "points": [f"⚠️ no usable answer: {r['error'][:160]}"]})
                continue
            sub = graph_in_box(DiagramGraph.model_validate(r["graph"]), [float(v) for v in d["bbox"]])
            points = graph_points(sub)
            summary = _summary_for(r, d["id"])
            if summary:
                points.insert(0, f"says: {summary}")
            sections.append({"title": f"{r.get('model')} ({role})", "points": points})
        cards.append({"title": f"{d['id']} · {_size(d)}", "image": crop_image(ctx.image, d), "sections": sections})
    return cards


def _summary_for(r: dict, diagram_id: str) -> str:
    """The VLM's one-line summary of this diagram, from its joined summaries ("D1: ... D2: ...")."""
    summary = (r.get("graph") or {}).get("summary") or ""
    marker = f"{diagram_id}: "
    if marker not in summary:
        return ""
    rest = summary.split(marker, 1)[1]
    cut = [rest.find(f" D{n}: ") for n in range(1, 100)]
    cut = [c for c in cut if c >= 0]
    return rest[: min(cut)] if cut else rest


def check_cards(ctx) -> list[dict]:
    """The ``diagram_check`` step: each diagram with everything each VLM sees in it, and how the readings compare."""
    return [
        {"title": f"{d['id']} · {_size(d)}", "image": crop_image(ctx.image, d), "sections": check_sections(d)}
        for d in ctx.graph.diagrams if d.get("check")
    ]


def check_sections(d: dict) -> list[dict]:
    """A checked diagram in bullet points: one section per VLM (what it sees, its verdict, words,
    EGIF, meaning, problems), then the comparison of all the readings."""
    check = d.get("check") or {}
    sections = []
    for a in check.get("checks", []):
        if a.get("error"):
            sections.append({"title": a["model"], "points": [f"⚠️ no usable answer: {a['error'][:160]}"]})
            continue
        points = []
        if a.get("kind"):
            points.append(f"kind: {a['kind']}")
        points += a.get("observations", [])
        if a.get("cuts") is not None:
            points.append(f"{a['cuts']} cut(s) (ovals / closed curves)")
        if a.get("words"):
            points.append(f"words: {', '.join(a['words'])}")
        if a.get("egif"):
            points.append(f"EGIF: {a['egif']}")
        if a.get("comment"):
            points.append(f"meaning: {a['comment']}")
        if a.get("verdict"):
            points.append(VERDICT_TEXT[a["verdict"]])
        points += [f"missed by the pipeline: {x}" for x in a.get("missing", [])]
        points += [f"wrong in the pipeline: {x}" for x in a.get("wrong", [])]
        points += [f"{t} reads “{w}”" for t, w in a.get("misread", {}).items()]
        sections.append({"title": a["model"], "points": points[:MAX_POINTS] or ["answered without details"]})
    c = check.get("consensus")
    if c:
        agree = f"{c['status']}" + (f", {c['agreement']:.0%} of the votes" if c.get("value") else "")
        points = [f"agreement: {agree}"]
        if c.get("value"):
            points.append(f"agreed reading: {c['value']}")
        if c.get("supporters"):
            points.append(f"backed by: {', '.join(c['supporters'])}")
        sections.append({"title": "All readings compared", "points": points})
    return sections


CARDS = {"diagrams": diagram_cards, "vlm_analyst": reading_cards, "diagram_check": check_cards}


def cards_for(agent: str, ctx) -> list[dict]:
    """The cards of one finished step (empty for steps that show a single picture)."""
    fn = CARDS.get(agent)
    return fn(ctx) if fn is not None else []
