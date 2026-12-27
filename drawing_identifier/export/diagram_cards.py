"""One card per diagram: the diagram's own picture and what is known about it, in bullet points.

Used by the Steps notebook (the ``separate``, ``diagrams``, ``vlm_analyst`` and ``diagram_check``
cells show a gallery of cards instead of one page with boxes) and by the Analyse tab's Diagrams view.
Every card shows the diagram's own picture, the one the ``separate`` step cut out for it.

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


def card_picture(crop: np.ndarray, max_side: int = CARD_SIDE) -> np.ndarray:
    """A diagram's picture for a card (BGR), shrunk to ``max_side`` when larger."""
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
    out = _shape_points(g) + _line_points(g) + _loose_words(g)
    return (out or ["nothing found in this diagram"])[:MAX_POINTS]


def _shape_points(g: DiagramGraph) -> list[str]:
    """Each shape: its kind, the shape it is inside, the words it holds (or that it is empty), and
    whether it is crossed out."""
    shapes = {s.id for s in g.shapes}
    inside: dict[str, list[str]] = {}
    for t in g.texts:
        if t.inside_shape_id:
            inside.setdefault(t.inside_shape_id, []).append(_word(t))
    out = []
    for s in g.shapes:
        where = f", inside {s.parent_id}" if s.parent_id in shapes else ""
        holds = f", holding {', '.join(inside[s.id])}" if inside.get(s.id) else ", empty"
        out.append(f"{s.id}: {s.type.value}{where}{holds}" + (" (crossed out)" if s.crossed_out else ""))
    return out


def _line_points(g: DiagramGraph) -> list[str]:
    """Each line: heavy (a line of identity) or of its kind, what its two ends touch, and the lines
    it crosses."""
    texts = {t.id: t for t in g.texts}
    shapes = {s.id: s for s in g.shapes}
    out = []
    for c in g.connections:
        ends = [_touched(e, texts, shapes) for e in c.endpoints]
        kind = "heavy line (line of identity)" if c.heavy else c.type.value
        crossing = f", crossing {', '.join(c.crosses)}" if c.crosses else ""
        out.append(f"{c.id}: {kind} from {' to '.join(ends) or 'nothing'}{crossing}")
    return out


def _touched(end, texts: dict, shapes: dict) -> str:
    """What one end of a line touches: words, a shape, or nothing."""
    if end.text_id in texts:
        return _word(texts[end.text_id])
    if end.shape_id in shapes:
        return f"{end.shape_id} ({shapes[end.shape_id].type.value})"
    return "nothing"


def _loose_words(g: DiagramGraph) -> list[str]:
    """The words outside every shape, as one sentence (none when there are none)."""
    free = [_word(t) for t in g.texts if not t.inside_shape_id]
    return [f"outside every shape: {', '.join(free)}"] if free else []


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
def separate_cards(ctx) -> list[dict]:
    """The ``separate`` step: each diagram cut out as its own picture, the one the next steps look at."""
    return [
        {"title": f"{p.id} · {p.size[0]}×{p.size[1]} px", "image": card_picture(p.image), "sections": [_part_section(p)]}
        for p in ctx.parts
    ]


def _part_section(part) -> dict:
    """Where a diagram's picture comes from and what it holds."""
    x0, y0, x1, y1 = part.box
    found = {"triage": "a region triage found", "loop": "a closed loop in the ink", "shape": "a shape"}
    seeds = sorted({found.get(s.split(":")[0], s) for s in part.seeds})
    return {"title": "Its own picture", "points": [
        f"cut out of the page at ({x0}, {y0})–({x1}, {y1})",
        f"only this diagram's ink, on white: {int(part.ink.sum())} ink pixels (its lines are never cut)",
        *([f"found from {', '.join(seeds)}"] if seeds else []),
        "the shapes, lines and words are looked for in this picture on its own",
    ]}


def diagram_cards(ctx) -> list[dict]:
    """The ``diagrams`` step: each diagram on its own, with what the agents found in it."""
    return [_card(ctx, d, [_pipeline_section(ctx.graph, d, ctx.config)]) for d in ctx.graph.diagrams]


def reading_cards(ctx) -> list[dict]:
    """The ``vlm_analyst`` step: each diagram with what each VLM drew when it read the diagram's crop."""
    readings = [r for r in ctx.graph.vlm_readings if r.get("graph") or r.get("error")]
    if not readings:
        return []
    return [_card(ctx, d, [_reading_section(r, d) for r in readings]) for d in ctx.graph.diagrams]


def _reading_section(r: dict, d: dict) -> dict:
    """What one VLM drew in the diagram ``d`` when it read the page, starting with what it said of
    the diagram; the VLM's error when it gave no usable answer."""
    from ..db.interpret import graph_in_box

    title = f"{r.get('model')} ({'merged into the detections' if r.get('merged') else 'second opinion'})"
    if r.get("error"):
        return _no_answer(title, r["error"])
    points = graph_points(graph_in_box(DiagramGraph.model_validate(r["graph"]), [float(v) for v in d["bbox"]]))
    summary = _summary_for(r, d["id"])
    return {"title": title, "points": ([f"says: {summary}"] if summary else []) + points}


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
    return [_card(ctx, d, check_sections(d)) for d in ctx.graph.diagrams if d.get("check")]


def check_sections(d: dict) -> list[dict]:
    """A checked diagram in bullet points: one section per VLM (what it sees, its verdict, words,
    EGIF, meaning, problems), then the comparison of all the readings."""
    check = d.get("check") or {}
    sections = [_check_section(a) for a in check.get("checks", [])]
    if check.get("consensus"):
        sections.append(_consensus_section(check["consensus"]))
    return sections


def _check_section(a: dict) -> dict:
    """One VLM's check of the diagram: what it sees, then what it says of the pipeline's reading."""
    if a.get("error"):
        return _no_answer(a["model"], a["error"])
    points = _seen_points(a) + _verdict_points(a)
    return {"title": a["model"], "points": points[:MAX_POINTS] or ["answered without details"]}


def _seen_points(a: dict) -> list[str]:
    """What a VLM sees in the diagram: its kind, its observations, how many cuts, its words, its
    EGIF and its meaning."""
    points = [f"kind: {a['kind']}"] if a.get("kind") else []
    points += a.get("observations", [])
    if a.get("cuts") is not None:
        points.append(f"{a['cuts']} cut(s) (ovals / closed curves)")
    if a.get("words"):
        points.append(f"words: {', '.join(a['words'])}")
    if a.get("egif"):
        points.append(f"EGIF: {a['egif']}")
    if a.get("comment"):
        points.append(f"meaning: {a['comment']}")
    return points


def _verdict_points(a: dict) -> list[str]:
    """What a VLM says of the pipeline's reading: its verdict, and what the pipeline missed, got
    wrong or misread."""
    points = [VERDICT_TEXT[a["verdict"]]] if a.get("verdict") else []
    points += [f"missed by the pipeline: {x}" for x in a.get("missing", [])]
    points += [f"wrong in the pipeline: {x}" for x in a.get("wrong", [])]
    points += [f"{t} reads “{w}”" for t, w in a.get("misread", {}).items()]
    return points


def _consensus_section(c: dict) -> dict:
    """How all the readings compare: how far they agree, the agreed reading and who backs it."""
    agree = f"{c['status']}" + (f", {c['agreement']:.0%} of the votes" if c.get("value") else "")
    points = [f"agreement: {agree}"]
    if c.get("value"):
        points.append(f"agreed reading: {c['value']}")
    if c.get("supporters"):
        points.append(f"backed by: {', '.join(c['supporters'])}")
    return {"title": "All readings compared", "points": points}


def _card(ctx, d: dict, sections: list[dict]) -> dict:
    """A diagram's card: its id and size, its own picture, and its sections."""
    return {"title": f"{d['id']} · {_size(d)}", "image": card_picture(ctx.diagram_picture(d)), "sections": sections}


def _no_answer(title: str, error: str) -> dict:
    """The section of a tool that gave no usable answer: the start of its error."""
    return {"title": title, "points": [f"⚠️ no usable answer: {error[:160]}"]}


CARDS = {"separate": separate_cards, "diagrams": diagram_cards, "vlm_analyst": reading_cards, "diagram_check": check_cards}


def cards_for(agent: str, ctx) -> list[dict]:
    """The cards of one finished step (empty for steps that show a single picture)."""
    fn = CARDS.get(agent)
    return fn(ctx) if fn is not None else []
