"""The ``diagram_check`` step: every available VLM checks each diagram's reading, and the readings are compared.

For each diagram the analysis found, every VLM in use (the step's own and, with ``auto``, the other
available ones) is shown the diagram twice, side by side: as drawn, and with what the pipeline
found drawn on it. It is told the pipeline's reading (shapes, lines, words, EGIF) and answers
with a verdict (correct / partly / wrong), what it counts (cuts, words), what is missing or wrong,
and its own EGIF of the diagram.

The comparison then puts side by side, for each diagram:

* ``pipeline``: the agents' fused graph of the diagram, read as an existential graph;
* ``vlm:<model>``: what each VLM drew when it read the diagram (the ``vlm_analyst`` step);
* ``vlm-check:<model>``: the EGIF each checking VLM wrote;

and computes their consensus (``db/consensus.py``, the same vote the database uses), the verdicts,
and the differences (cuts counted, words read). It is stored on the diagram as ``check``, shown in
the Diagrams tab and saved with the diagram in the database.

The VLMs' answers are kept apart from the comparison (``ctx.artifacts["diagram_checks"]``, keyed
by the diagram's box): the diagrams are found again at the end of the analysis (their ids change
when the graph is renumbered), and the comparison is then recomputed from the same answers.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

import cv2
import numpy as np

from .. import progress
from ..db.consensus import diagram_consensus, interpretation_key
from ..db.documents import Interpretation
from ..db.interpret import analysis_interpretations, diagram_subgraph, interpret_graph
from ..export.render import render_overlay
from ..prompts import SYSTEM_PROMPT, diagram_check_prompt
from ..schema import DiagramGraph
from ..transcription.metrics import similarity
from .base import Agent, AgentReport, AnalysisContext

log = logging.getLogger(__name__)

ANSWERS_KEY = "diagram_checks"  # ctx.artifacts key of the VLMs' raw answers
SAME_DIAGRAM_IOU = 0.5  # a diagram found again at the end is the checked one when the boxes overlap this much
VERDICTS = ("correct", "partly", "wrong")
SAME_WORD = 0.8  # two readings of a word are the same word (1 - normalised edit distance)
CHECK_MAX_TOKENS = 1800  # the observations list makes the answer longer
PANEL_MIN_SIDE = 360  # small crops are enlarged so the handwriting is legible to the VLM
HEADER = 34  # pixels of the label strip above each half of the picture


class DiagramCheckAgent(Agent):
    name = "diagram_check"
    description = (
        "Every available VLM checks each diagram: it sees the diagram as drawn and with the pipeline's detections, "
        "gives a verdict, counts the cuts, reads the words and writes its own EGIF. The readings of the pipeline, "
        "of each VLM and of each check are compared and voted on (consensus)."
    )
    # the diagrams list itself is checked in run(): later perception steps mark the "diagrams" fact stale
    # (their ids change), but the boxes stay, and the comparison is redone on the final list
    requires = ("topology",)
    provides = ("diagram_check",)
    uses_vlm = True
    needs_vlm = True

    others: list = []  # the other available VLMs that also check (set by the orchestrator)

    def run(self, ctx: AnalysisContext, **_: Any) -> AgentReport:
        """Ask every VLM about every diagram (largest first, at most ``diagram_check.max_diagrams``),
        keep the answers, and compare them with the other readings of each diagram."""
        cfg = self.config.diagram_check
        g = ctx.graph
        if not cfg.enabled:
            return AgentReport(self.name, "disabled in config", skipped=True)
        if not g.diagrams:
            return AgentReport(self.name, "no diagram to check", skipped=True)
        diagrams = _largest_first(g.diagrams)[: max(0, int(cfg.max_diagrams))]
        vlms = [v for v in [self.vlm, *self.others] if v is not None]
        answers = self._ask_all(ctx, diagrams, vlms)
        ctx.artifacts[ANSWERS_KEY] = answers
        attach_checks(g, answers, self.config)
        return self._report(g, vlms, answers)

    def compare_again(self, ctx: AnalysisContext) -> None:
        """The diagrams were found again (final renumbering): put the comparison back on them."""
        answers = ctx.artifacts.get(ANSWERS_KEY)
        if answers:
            attach_checks(ctx.graph, answers, self.config)

    # ------------------------------------------------------------ asking
    def _ask_all(self, ctx: AnalysisContext, diagrams: list[dict], vlms: list) -> list[dict]:
        """One entry per diagram: its box, its id and each VLM's answer (progress shown per call).

        Each VLM checks every diagram before the next VLM starts: a local model then loads once,
        and only one local model at a time needs the GPU's memory.
        """
        questions = []
        for d in diagrams:
            sub = diagram_subgraph(ctx.graph, d)
            pipeline = interpret_graph(sub, "pipeline", self.config.eg, store_graph=False)
            questions.append((d, check_picture(ctx.diagram_picture(d), ctx.graph, d), diagram_check_prompt(describe_reading(sub, pipeline))))
        out = [{"diagram": d["id"], "bbox": list(d["bbox"]), "answers": []} for d, _, _ in questions]
        total, n = len(diagrams) * len(vlms), 0
        for vlm in vlms:
            for entry, (d, picture, prompt) in zip(out, questions):
                n += 1
                progress.emit("detail", text=f"{d['id']} · {vlm.name} ({n}/{total})")
                entry["answers"].append(ask_vlm(vlm, picture, prompt))
        return out

    def _report(self, g: DiagramGraph, vlms: list, answers: list[dict]) -> AgentReport:
        """How many diagrams were checked, by which VLMs, the verdicts and the consensus reached."""
        verdicts, statuses, failed = _tally(g.diagrams)
        names = ", ".join(v.name for v in vlms)
        said = ", ".join(f"{k} {verdicts[k]}" for k in (*VERDICTS, "no verdict") if verdicts[k]) or "no usable answer"
        agreed = ", ".join(f"{k} {v}" for k, v in statuses.most_common())
        msg = f"{len(answers)} diagram(s) checked by {names}; verdicts: {said}; consensus: {agreed or 'none'}"
        if failed:
            msg += f"; {failed} answer(s) unusable"
        return AgentReport(
            self.name, msg,
            {"diagrams": len(answers), "vlms": len(vlms), "failed": failed, **{f"verdict_{k}": verdicts[k] for k in VERDICTS},
             **{f"consensus_{k}": v for k, v in statuses.items()}},
        )


def _tally(diagrams: list[dict]) -> tuple[Counter, Counter, int]:
    """Over the diagrams that were checked: the verdicts given, the consensus statuses reached,
    and how many answers could not be used."""
    verdicts: Counter = Counter()
    statuses: Counter = Counter()
    failed = 0
    for d in diagrams:
        check = d.get("check")
        if not check:
            continue
        statuses[check["consensus"]["status"]] += 1
        for a in check["checks"]:
            if a.get("error"):
                failed += 1
            else:
                verdicts[a.get("verdict") or "no verdict"] += 1
    return verdicts, statuses, failed


# --------------------------------------------------------------------------- the question
def check_picture(picture: np.ndarray, g: DiagramGraph, d: dict) -> np.ndarray:
    """The diagram as drawn (left) and with the pipeline's detections drawn and labelled (right).

    ``picture`` is the diagram's own picture (its box on the page, see
    :meth:`~drawing_identifier.agents.base.AnalysisContext.diagram_picture`); the detections are
    moved onto it. One picture rather than two, so models that take a single image per call can
    check too. Small diagrams are enlarged so their handwriting stays legible.
    """
    x0, y0 = (max(0, int(round(v))) for v in d["bbox"][:2])
    ids = set(d.get("shape_ids", [])) | set(d.get("text_ids", [])) | set(d.get("connection_ids", []))
    local = g.model_copy(deep=True)
    local.shift(-x0, -y0)
    left = _bgr(picture)
    right = _bgr(render_overlay(left, local, only=ids, fade=0.3))
    k = max(1.0, PANEL_MIN_SIDE / max(1, min(left.shape[:2])))
    if k > 1:
        size = (int(left.shape[1] * k), int(left.shape[0] * k))
        left, right = cv2.resize(left, size, interpolation=cv2.INTER_CUBIC), cv2.resize(right, size, interpolation=cv2.INTER_CUBIC)
    gap = np.full((left.shape[0], 12, 3), 255, np.uint8)
    body = np.hstack([left, gap, right])
    header = np.full((HEADER, body.shape[1], 3), 255, np.uint8)
    cv2.putText(header, "LEFT: as drawn", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(header, "RIGHT: what the program found", (left.shape[1] + 18, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return np.vstack([header, body])


def _bgr(img: np.ndarray) -> np.ndarray:
    """A 3-channel copy of an image (grey pages become BGR)."""
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()


def describe_reading(sub: DiagramGraph, pipeline: Interpretation) -> str:
    """The pipeline's reading of one diagram in a few lines the VLM can check item by item."""
    lines = _shape_lines(sub) + _connection_lines(sub) + _word_lines(sub)
    if not lines:
        lines.append("- nothing")
    lines.append(f"EGIF: {pipeline.egif or '(none)'}")
    if pipeline.fol:
        lines.append(f"Logic: {pipeline.fol}")
    return "\n".join(lines)


def _shape_lines(sub: DiagramGraph) -> list[str]:
    """One line per shape: its kind, the shape it is inside and the words it holds."""
    texts_in: dict[str, list[str]] = {}
    for t in sub.texts:
        if t.inside_shape_id:
            texts_in.setdefault(t.inside_shape_id, []).append(t.id)
    lines = []
    for s in sub.shapes:
        where = f", inside {s.parent_id}" if s.parent_id else ""
        holds = f", holds {', '.join(texts_in.get(s.id, []))}" if texts_in.get(s.id) else ""
        lines.append(f"- {s.id}: {s.type.value}{where}{holds}")
    return lines


def _connection_lines(sub: DiagramGraph) -> list[str]:
    """One line per connection: its kind (heavy or not) and what its ends are on."""
    lines = []
    for c in sub.connections:
        ends = [e.shape_id or e.text_id or "nothing" for e in c.endpoints]
        lines.append(f"- {c.id}: {'heavy ' if c.heavy else ''}{c.type.value} between {' and '.join(ends) or 'nothing'}")
    return lines


def _word_lines(sub: DiagramGraph) -> list[str]:
    """One line per word: as read, or that it was not read."""
    return [f"- {t.id}: word {t.text!r}" if t.text else f"- {t.id}: word not read" for t in sub.texts]


def ask_vlm(vlm, picture: np.ndarray, prompt: str) -> dict[str, Any]:
    """One VLM's check of one diagram, cleaned up; an unusable answer gives ``error`` instead."""
    try:
        data = vlm.generate_json(prompt, [picture], system=SYSTEM_PROMPT, max_tokens=min(CHECK_MAX_TOKENS, vlm.profile.max_tokens))
        return {"model": vlm.name, **parse_check(data)}
    except progress.Stopped:
        raise
    except Exception as e:  # one model's failure never hides the others' answers
        log.warning("diagram_check (%s) failed: %s", vlm.name, e)
        return {"model": vlm.name, "error": f"{e.__class__.__name__}: {e}"[:300]}


def parse_check(data: Any) -> dict[str, Any]:
    """The useful part of a check answer, whatever small mistakes the model made in its JSON.

    The verdict is mapped to correct / partly / wrong; ``cuts`` becomes a number (or None);
    lists of strings stay lists of strings; ``misread`` accepts a dict or a list of pairs.
    """
    if not isinstance(data, dict):
        raise ValueError("the answer is not a JSON object")
    return {
        "kind": str(data.get("kind") or "").strip()[:60],
        "observations": _strings(data.get("observations")),
        "verdict": _verdict(data.get("verdict")),
        "cuts": _number(data.get("cuts")),
        "words": _strings(data.get("words")),
        "missing": _strings(data.get("missing")),
        "wrong": _strings(data.get("wrong")),
        "misread": _misread(data.get("misread")),
        "egif": str(data.get("egif") or "").strip(),
        "comment": str(data.get("comment") or "").strip()[:400],
    }


def _verdict(v: Any) -> str | None:
    """``correct`` / ``partly`` / ``wrong`` from what the model wrote (``partially correct`` -> partly)."""
    s = str(v or "").strip().lower()
    if s.startswith("part") or "partial" in s:
        return "partly"
    if s.startswith(("correct", "right", "yes", "ok")):
        return "correct"
    if s.startswith(("wrong", "incorrect", "no")):
        return "wrong"
    return None


def _number(v: Any) -> int | None:
    """A count, or None when the model wrote no number."""
    try:
        return int(round(float(v)))
    except (TypeError, ValueError):
        return None


def _strings(v: Any) -> list[str]:
    """A list of non-empty strings (a single string becomes a list of one)."""
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list):
        return []
    return [str(x).strip() for x in v if str(x).strip()][:30]


def _misread(v: Any) -> dict[str, str]:
    """Text id -> the word the model reads there."""
    if isinstance(v, dict):
        return {str(k): str(x) for k, x in v.items() if str(x).strip()}
    if isinstance(v, list):
        out = {}
        for item in v:
            if isinstance(item, dict) and item.get("id"):
                out[str(item["id"])] = str(item.get("text", ""))
        return out
    return {}


# --------------------------------------------------------------------------- the comparison
def attach_checks(g: DiagramGraph, answers: list[dict], config: Any) -> None:
    """Put each diagram's comparison on it (``d["check"]``), matching the checked diagrams by box."""
    for d in g.diagrams:
        d.pop("check", None)
        entry = _same_diagram(d, answers)
        if entry is not None:
            d["check"] = compare_diagram(g, d, entry["answers"], config)


def _same_diagram(d: dict, answers: list[dict]) -> dict | None:
    """The checked diagram with the same box (the diagrams may have been found again since)."""
    from ..db.repository import iou

    best = max(answers, key=lambda a: iou(a["bbox"], d["bbox"]), default=None)
    if best is None or iou(best["bbox"], d["bbox"]) < SAME_DIAGRAM_IOU:
        return None
    return best


def compare_diagram(g: DiagramGraph, d: dict, answers: list[dict], config: Any) -> dict[str, Any]:
    """Every reading of one diagram side by side, their consensus and their differences.

    The readings are the pipeline's, each VLM reading's (``vlm_analyst``) and each check's EGIF.
    The consensus is the same vote the database uses. The differences list where the checks
    disagree with the pipeline: cuts counted, words read, and what they say is missing or wrong.
    """
    interps = analysis_interpretations(g, d, config.eg, store_graph=True)  # the graphs give each reading's words
    interps += [check_interpretation(a) for a in answers]
    consensus = diagram_consensus(interps, config.consensus)
    pipeline = interps[0]
    words = [t.text for t in diagram_subgraph(g, d).texts if t.text]
    verdicts = Counter(a.get("verdict") or "no verdict" for a in answers if not a.get("error"))
    return {
        "checked_by": [a["model"] for a in answers],
        "pipeline": {"egif": pipeline.egif, "fol": pipeline.fol, "cuts": pipeline.counts.get("cuts"), "words": words},
        "checks": answers,
        "verdicts": dict(verdicts),
        "rows": comparison_rows(interps, answers, consensus.supporters),
        # no ids or times: the same page analysed twice gives the same result (the database adds its own)
        "interpretations": [it.model_dump(mode="json", exclude={"graph", "id", "at"}) for it in interps],
        "consensus": consensus.model_dump(mode="json", exclude={"at"}),
        "differences": differences(pipeline, words, answers),
    }


def comparison_rows(interps: list[Interpretation], answers: list[dict], supporters: list[str]) -> list[dict[str, Any]]:
    """One row per reading for the comparison table: its EGIF, cuts, words, verdict, and whether it
    backs the consensus."""
    verdict = {f"vlm-check:{a['model']}": a.get("verdict") for a in answers}
    words = {f"vlm-check:{a['model']}": a.get("words", []) for a in answers}
    rows = []
    for it in interps:
        texts = (it.graph or {}).get("texts", [])
        rows.append({
            "tool": it.tool,
            "note": it.note,
            "egif": it.egif,
            "cuts": it.counts.get("cuts"),
            "words": words.get(it.tool, [t["text"] for t in texts if t.get("text")]),
            "verdict": verdict.get(it.tool),
            "error": it.error,
            "agrees": it.tool in supporters,
        })
    return rows


def _check_note(a: dict) -> str:
    """The note kept with a check's interpretation: its verdict, the kind of diagram the model saw and
    the meaning it gave ("Every man is mortal."). The kind and meaning are what the search index
    (``drawing_identifier/search``) uses to find a diagram by what it says, so they are stored, not
    only shown on the diagram card."""
    parts = [f"verdict: {a.get('verdict') or 'none'}"]
    if a.get("kind"):
        parts.append(f"kind: {a['kind']}")
    if a.get("comment"):
        parts.append(f"meaning: {a['comment']}")
    return "; ".join(parts)


def check_interpretation(a: dict) -> Interpretation:
    """A check's EGIF as an interpretation (``vlm-check:<model>``), weighed like any VLM reading."""
    tool = f"vlm-check:{a['model']}"
    if a.get("error"):
        return Interpretation(tool=tool, origin="vlm", error=a["error"])
    it = Interpretation(tool=tool, origin="vlm", egif=a.get("egif", ""), note=_check_note(a))
    if a.get("cuts") is not None:
        it.counts = {"cuts": int(a["cuts"]), "texts": len(a.get("words", []))}
    it.key = interpretation_key(it)
    if not it.key:
        it.note += "; wrote no EGIF"
    return it


def differences(pipeline: Interpretation, words: list[str], answers: list[dict]) -> list[str]:
    """Where each check disagrees with the pipeline, one short sentence each."""
    out: list[str] = []
    for a in answers:
        if not a.get("error"):
            out += _cuts_difference(a, pipeline) + _word_differences(a, words) + _noted_mistakes(a)
    return out


def _cuts_difference(a: dict, pipeline: Interpretation) -> list[str]:
    """That the check counts another number of cuts than the pipeline, when both counted."""
    if a.get("cuts") is not None and pipeline.counts.get("cuts") is not None and a["cuts"] != pipeline.counts["cuts"]:
        return [f"{a['model']} counts {a['cuts']} cut(s), the pipeline {pipeline.counts['cuts']}"]
    return []


def _word_differences(a: dict, words: list[str]) -> list[str]:
    """The words the check reads that the pipeline did not, and (when the check reads any word)
    the pipeline's words it does not see."""
    m = a["model"]
    only_vlm = [w for w in a.get("words", []) if not _has_word(words, w)]
    only_pipeline = [w for w in words if not _has_word(a.get("words", []), w)]
    out = []
    if only_vlm:
        out.append(f"{m} reads words the pipeline did not: {', '.join(only_vlm[:8])}")
    if only_pipeline and a.get("words"):
        out.append(f"{m} does not see these pipeline words: {', '.join(only_pipeline[:8])}")
    return out


def _noted_mistakes(a: dict) -> list[str]:
    """What the check says the pipeline misread, missed or got wrong (the first few of each)."""
    m = a["model"]
    out = [f"{m} reads {t} as {w!r}" for t, w in list(a.get("misread", {}).items())[:6]]
    out += [f"{m}: missing {x}" for x in a.get("missing", [])[:4]]
    out += [f"{m}: {x}" for x in a.get("wrong", [])[:4]]
    return out


def _has_word(words: list[str], w: str) -> bool:
    """``w`` is among ``words``, allowing small reading differences and ignoring case."""
    return any(similarity(x, w, False) >= SAME_WORD for x in words)


def _largest_first(diagrams: list[dict]) -> list[dict]:
    """The diagrams by area, largest first (the most informative ones are checked first)."""
    return sorted(diagrams, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]), reverse=True)
