"""Consensus between tools: on the text of a zone, and on the interpretation of a diagram.

The final objective of the database is one agreed reading per text zone and per diagram. Every
tool's answer is kept (``readings`` / ``interpretations``) and the consensus is *recomputed* from
them whenever one is added, so a new engine or a person's correction can change the outcome, and
the decision can be audited later.

* Text: the same weighted vote as the transcription cascade (``transcription.consensus.decide``):
  readings are clustered by similarity, engines of one family (e.g. Tesseract modes) count once.
* Diagrams: each interpretation is reduced to a canonical form (its existential graph in EGIF with
  variable names and the order of items normalised, or else the outline of its shapes and words),
  the forms are clustered by similarity, and the heaviest cluster wins.
* A person's answer (origin ``human``) always wins and makes the status ``confirmed``.
"""

from __future__ import annotations

import re
from typing import Any

from ..config import ConsensusConfig
from ..schema import DiagramGraph
from ..transcription.consensus import Vote, decide
from ..transcription.metrics import similarity
from .documents import Consensus, Interpretation, Reading

HUMAN_WEIGHT = 3.0


# --------------------------------------------------------------------------- text
def text_consensus(readings: list[Reading], params: ConsensusConfig | None = None) -> Consensus:
    """The agreed text of a zone from all its readings.

    A person's latest correction wins outright (``confirmed``). Otherwise the engine readings become
    votes for the cascade's weighted vote: similar readings form clusters, the heaviest cluster
    wins, and the status is ``consensus`` only when enough independent engines back it with
    enough of the weight (``consensus.min_agree`` / ``consensus.agreement`` in the config).
    """
    params = params or ConsensusConfig()
    human = [r for r in readings if r.origin == "human" and r.text.strip()]
    if human:
        last = max(human, key=lambda r: r.at)
        return Consensus(value=last.text, status="confirmed", agreement=1.0, supporters=["human"], method="human correction")
    text, status, share, supporters, crossed = decide([_vote(r) for r in readings], params)
    answered = len({r.tool for r in readings if r.error is None and r.text.strip()})
    if status == "best_effort" and answered == 1:
        status = "single"  # one engine is not a disagreement, just not enough evidence
    return Consensus(
        value=text,
        status=status,
        agreement=round(share, 4),
        supporters=supporters,
        method="weighted vote (transcription consensus)",
        details={"crossedOut": crossed, "readings": len(readings), "answered": answered},
    )


def _vote(r: Reading) -> Vote:
    """A stored reading as a vote of the transcription cascade (the tool is its own family)."""
    return Vote(r.tool, r.tool, r.tier, r.local, r.weight, r.text, r.confidence, r.crossedOut, r.seconds, r.error, r.variant)


# --------------------------------------------------------------------------- diagrams: canonical forms
_TOKEN = re.compile(r'~\[|\[|\]|\(|\)|"(?:[^"\\]|\\.)*"|[^\s\[\]()]+')
_UNREAD = re.compile(r'^"?\?[A-Za-z]*\d*"?$')  # a spot whose word was not read: "?T12"


def _parse_area(tokens: list[str], i: int) -> tuple[list[tuple], int]:
    """Parse EGIF items until the closing ``]`` of the current area; returns (items, next index).

    Items: ("def", [vars]) for ``[*x]``, ("coref", [vars]) for ``[x y]``, ("spot", name, [args]) for
    ``(name args)`` and ("cut", items) for ``~[ ... ]``.
    """
    items: list[tuple] = []
    while i < len(tokens):
        if tokens[i] == "]":
            return items, i + 1
        item, i = _parse_item(tokens, i)
        if item is not None:
            items.append(item)
    return items, i


def _parse_item(tokens: list[str], i: int) -> tuple[tuple | None, int]:
    """The EGIF item that starts at ``tokens[i]`` and the index just after it; ``None`` for an
    empty spot or a stray token (ignored rather than failing the whole reading)."""
    t = tokens[i]
    if t == "~[":
        inner, i = _parse_area(tokens, i + 1)
        return ("cut", inner), i
    if t == "[":
        names, i = _until(tokens, i + 1, "]")
        return _bound_names(names), i
    if t == "(":
        words, i = _until(tokens, i + 1, ")")
        return (("spot", words[0], words[1:]) if words else None), i
    return None, i + 1


def _bound_names(names: list[str]) -> tuple:
    """``[*x *y]`` defines lines ("def"); ``[x y]`` says they are the same line ("coref")."""
    if names and all(n.startswith("*") for n in names):
        return ("def", [n[1:] for n in names])
    return ("coref", [n.lstrip("*") for n in names])


def _until(tokens: list[str], i: int, close: str) -> tuple[list[str], int]:
    """The tokens from ``i`` up to the ``close`` token, and the index just after it."""
    j = i
    while j < len(tokens) and tokens[j] != close:
        j += 1
    return tokens[i:j], j + 1


def _render(items: list[tuple], names: dict[str, str] | None) -> str:
    """Write items back as EGIF; with ``names`` variables are renamed, without them they are blanked.

    Blanked variables give an order key that does not depend on how a tool named its variables.
    """

    def var(v: str) -> str:
        """The canonical name of a variable: ``_`` while sorting, v1, v2... in reading order after."""
        if names is None:
            return "_"
        if v not in names:
            names[v] = f"v{len(names) + 1}"
        return names[v]

    out = []
    for it in items:
        if it[0] == "def":
            out.append("[" + " ".join("*" + var(v) for v in it[1]) + "]")
        elif it[0] == "coref":
            out.append("[" + " ".join(var(v) for v in it[1]) + "]")
        elif it[0] == "spot":
            name = "?" if _UNREAD.match(it[1]) else it[1]
            out.append("(" + " ".join([name] + [var(a) for a in it[2]]) + ")")
        else:
            out.append("~[ " + _render(it[1], names) + " ]" if it[1] else "~[ ]")
    return " ".join(out)


def _sort(items: list[tuple]) -> list[tuple]:
    """Order the items of every area the same way, whatever order a tool listed them in."""
    rank = {"def": 0, "coref": 1, "spot": 2, "cut": 3}
    done = [("cut", _sort(it[1])) if it[0] == "cut" else it for it in items]
    return sorted(done, key=lambda it: (rank[it[0]], _render([it], None)))


def canonical_egif(egif: str) -> str:
    """EGIF in a canonical form, so two tools that found the same graph give the same string.

    Items in each area are sorted, variables are renamed v1, v2... in order of appearance, and
    unread words ("?T12") become "?". Text that does not parse is returned with its spacing
    normalised, which still lets the similarity measure compare it.
    """
    egif = (egif or "").strip()
    if not egif:
        return ""
    try:
        items, _ = _parse_area(_TOKEN.findall(egif), 0)
        return _render(_sort(items), {})
    except Exception:
        return " ".join(egif.split())


FAMILY = {"circle": "oval", "ellipse": "oval", "rectangle": "box", "rounded_rectangle": "box"}


def structure_signature(g: DiagramGraph) -> str:
    """A tool-independent outline of a diagram: nested shapes with the words inside each.

    Example: ``oval(man)[oval(mortal)] | lines:1``. Shapes are reduced to families (circle and
    ellipse are both "oval"), children and words are sorted, unread words are "?". Used to compare
    tools when no existential-graph reading is available.
    """
    texts_in: dict[str | None, list[str]] = {}
    for t in g.texts:
        texts_in.setdefault(t.inside_shape_id, []).append((t.text or "?").strip() or "?")
    ids = {s.id for s in g.shapes}

    def node(sid: str | None) -> str:
        """The signature of one shape (or of the page when ``sid`` is None): its family, its own
        words and its children, each part sorted so the drawing order does not matter."""
        kids = sorted(node(s.id) for s in g.shapes if (s.parent_id if s.parent_id in ids else None) == sid)
        words = ",".join(sorted(texts_in.get(sid, [])))
        if sid is None:
            return " ".join(kids + ([f"text({words})"] if words else []))
        s = next(x for x in g.shapes if x.id == sid)
        kind = FAMILY.get(s.type.value, s.type.value)
        return f"{kind}({words})" + (f"[{' '.join(kids)}]" if kids else "")

    lines = sum(1 for c in g.connections)
    return f"{node(None)} | lines:{lines}".strip()


def interpretation_key(it: Interpretation) -> str:
    """What is compared between tools: the canonical EGIF, or the structure when there is none."""
    egif = canonical_egif(it.egif)
    return egif if egif else ("struct:" + it.structure if it.structure else "")


def tool_family(tool: str) -> str:
    """Tools that are really one source count once: ``vlm:claude``, ``vlm-crop:claude`` and
    ``vlm-check:claude`` (its check of the pipeline's reading) are all Claude, so one model cannot
    outvote the others by answering twice."""
    head, _, rest = tool.partition(":")
    if head in ("vlm", "vlm-crop", "vlm-check") and rest:
        return "vlm:" + rest
    return tool


# --------------------------------------------------------------------------- diagrams: vote
def diagram_consensus(interps: list[Interpretation], params: ConsensusConfig | None = None) -> Consensus:
    """The agreed interpretation of a diagram from every tool's interpretation.

    1. A person's latest interpretation wins outright (``confirmed``).
    2. Otherwise each usable interpretation (no error, non-empty key) votes with its weight; votes of
       one family (the same model on the page and on the crop) are merged, keeping the heaviest.
    3. Keys are clustered by similarity (``consensus.similarity``); the heaviest cluster wins and
       its value is the EGIF of its strongest member.
    4. ``consensus`` when at least ``consensus.min_agree`` families back it with at least
       ``consensus.agreement`` of the weight; ``single`` with one tool; ``disputed`` otherwise.
    """
    params = params or ConsensusConfig()
    human = [i for i in interps if i.origin == "human" and (i.egif.strip() or i.structure.strip())]
    if human:
        return _human_interpretation(max(human, key=lambda i: i.at))
    usable = _keyed(interps)
    if not usable:
        return Consensus(status="no_answer", method="no usable interpretation")
    return _voted(usable, params)


KeyedVote = tuple[Interpretation, str]  # an interpretation and its comparison key


def _keyed(interps: list[Interpretation]) -> list[KeyedVote]:
    """The interpretations that can vote (no error, a comparison key), each with its key."""
    keyed = [(i, interpretation_key(i)) for i in interps if i.error is None]
    return [(i, k) for i, k in keyed if k]


def _voted(usable: list[KeyedVote], params: ConsensusConfig) -> Consensus:
    """Steps 2 to 4 of :func:`diagram_consensus`: one vote per family, the votes clustered by
    similar keys, the heaviest cluster wins, and its status by how many back it and how much."""
    votes = _family_votes(usable)
    clusters = _clusters(votes, params)
    total = sum(i.weight for i, _ in votes)
    best = max(clusters, key=lambda c: (_weight(c), len(c)))
    share = _weight(best) / total if total else 0.0
    winner = best[0][0]
    return Consensus(
        value=winner.egif or winner.structure,
        status=_status(len(votes), len(best), share, params),
        agreement=round(share, 4),
        supporters=[i.tool for i, k in usable if any(_alike(k, bk, params) for _, bk in best)],
        method="clustered vote on canonical EGIF / structure",
        details={
            "key": best[0][1],
            "fol": winner.fol,
            "families": len(votes),
            "clusters": [{"key": c[0][1], "tools": [i.tool for i, _ in c], "weight": round(_weight(c), 3)} for c in clusters],
        },
    )


def _alike(a: str, b: str, params: ConsensusConfig) -> bool:
    """Whether two comparison keys are similar enough to be one reading (``consensus.similarity``)."""
    return similarity(a, b, params.case_sensitive) >= params.similarity


def _human_interpretation(last: Interpretation) -> Consensus:
    """A person's interpretation: it wins outright."""
    return Consensus(
        value=last.egif or last.structure, status="confirmed", agreement=1.0, supporters=["human"],
        method="human interpretation", details={"key": interpretation_key(last), "fol": last.fol},
    )


def _family_votes(usable: list[KeyedVote]) -> list[KeyedVote]:
    """One vote per tool family (its heaviest interpretation), heaviest first.

    Between equally heavy answers of one model, a logical reading (EGIF) beats a bare structure:
    a model's own EGIF of the diagram says more than the outline of what it drew.
    """
    best_of_family: dict[str, KeyedVote] = {}
    for i, k in usable:
        f = tool_family(i.tool)
        if f not in best_of_family or _rank(i, k) > _rank(*best_of_family[f]):
            best_of_family[f] = (i, k)
    return sorted(best_of_family.values(), key=lambda ik: -ik[0].weight)


def _rank(i: Interpretation, key: str) -> tuple[float, bool]:
    """How an interpretation ranks within its family: by weight, then a logical reading (EGIF)
    before a bare structure."""
    return i.weight, not key.startswith("struct:")


def _clusters(votes: list[KeyedVote], params: ConsensusConfig) -> list[list[KeyedVote]]:
    """Votes grouped by similar keys; each vote joins the first cluster whose leader it resembles."""
    clusters: list[list[KeyedVote]] = []
    for i, k in votes:
        for c in clusters:
            if _alike(c[0][1], k, params):
                c.append((i, k))
                break
        else:
            clusters.append([(i, k)])
    return clusters


def _weight(cluster: list[KeyedVote]) -> float:
    """The total weight of a cluster's votes."""
    return sum(i.weight for i, _ in cluster)


def _status(n_votes: int, n_backers: int, share: float, params: ConsensusConfig) -> str:
    """``single`` with one tool; ``consensus`` with enough backers and weight; else ``disputed``."""
    if n_votes == 1:
        return "single"
    if n_backers >= params.min_agree and share >= params.agreement:
        return "consensus"
    return "disputed"


def summarize_graph(g: DiagramGraph) -> dict[str, Any]:
    """A compact copy of a tool's graph for its interpretation: no outlines or paths, ids kept.

    Enough to show and compare what each tool found, and small enough for a Cosmos item.
    """
    return {
        "shapes": [{"id": s.id, "type": s.type.value, "bbox": [round(v, 1) for v in s.bbox.xyxy], "parent": s.parent_id} for s in g.shapes],
        "texts": [{"id": t.id, "text": t.text, "bbox": [round(v, 1) for v in t.bbox.xyxy], "inside": t.inside_shape_id} for t in g.texts],
        "connections": [{"id": c.id, "type": c.type.value, "heavy": c.heavy, "ends": [e.shape_id or e.text_id for e in c.endpoints]} for c in g.connections],
    }
