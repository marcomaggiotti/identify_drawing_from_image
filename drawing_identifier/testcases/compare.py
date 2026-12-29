"""Comparing the app's diagrams with the diagrams a person marked, and running the cases.

The diagrams are paired one to one by box overlap (IoU) and each marked diagram ends ``found``,
``similar``, ``merged`` or ``missed`` (see :mod:`drawing_identifier.testcases`); its words, EGIF,
lines, ovals and texts are compared where the person gave them.
"""

from __future__ import annotations

import json
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from pydantic import BaseModel, Field

from ..config import AppConfig, TestCasesConfig
from .found import FoundDiagram, FoundLine, FoundShape, FoundText, found_diagrams
from .model import ExpectedDiagram, ExpectedLine, TestCase, box_iou, inside_share
from .store import TestCaseStore


MERGED_INSIDE = 0.7  # share of a marked box inside an already-paired app diagram that counts as "merged"
HIT = {"found": 1.0, "similar": 0.5}  # how much a marked diagram counts towards the case's score, by its status


class DiagramResult(BaseModel):
    """How one marked diagram fared: which diagram of the app it was paired with, and how well."""

    label: str
    status: str  # found | similar | merged | missed
    found_id: str | None = None
    iou: float = 0.0
    expected_bbox: list[float]
    found_bbox: list[float] | None = None
    egif_expected: str = ""
    egif_found: str = ""
    egif_same: bool | None = None  # None when the person gave no EGIF
    egif_similarity: float | None = None
    text_expected: str = ""
    text_found: str = ""
    text_similarity: float | None = None  # 1 - character error rate, None when no text was given
    lines_expected: int = 0
    lines_matched: int = 0  # expected lines with an app line at both ends (within the tolerance)
    lines_found: int = 0  # the app's lines in the paired diagram
    lines_wrong_weight: int = 0  # matched, but heavy where the person said thin or the other way round
    lines_missing: list[int] = Field(default_factory=list)  # 1-based numbers of the expected lines not found
    line_score: float | None = None  # F1 of the lines, None when the person drew none
    ovals_expected: int = 0
    ovals_matched: int = 0  # expected ovals with a shape of the app overlapping by oval_iou or more
    ovals_found: int = 0  # the app's closed shapes in the paired diagram
    ovals_missing: list[int] = Field(default_factory=list)  # 1-based numbers of the expected ovals not found
    oval_score: float | None = None  # F1 of the ovals, None when the person drew none
    texts_expected: int = 0
    texts_matched: int = 0  # expected texts with a text of the app overlapping by text_iou or more
    texts_found: int = 0  # the app's texts in the paired diagram
    texts_missing: list[int] = Field(default_factory=list)  # 1-based numbers of the expected texts not found
    text_score: float | None = None  # F1 of the texts' boxes, None when the person marked none
    text_words: float | None = None  # how alike the words of the matched texts are (mean 1 - CER), None when no words were given


class CaseResult(BaseModel):
    """The outcome of one test case."""

    name: str
    diagrams: list[DiagramResult] = Field(default_factory=list)
    extra: list[FoundDiagram] = Field(default_factory=list)  # diagrams of the app no marked diagram matched
    precision: float = 0.0
    recall: float = 0.0
    score: float = 0.0  # F1, a similar diagram counting half
    mean_iou: float = 0.0  # over the found and similar ones
    passed: bool = False
    reasons: list[str] = Field(default_factory=list)  # why the case failed, one short sentence each
    seconds: float = 0.0
    error: str = ""

    def counts(self) -> dict[str, int]:
        """How many marked diagrams ended in each status, plus the extras."""
        out = {s: 0 for s in ("found", "similar", "merged", "missed")}
        for d in self.diagrams:
            out[d.status] += 1
        out["extra"] = len(self.extra)
        return out


def compare(case: TestCase, found: list[FoundDiagram], params: TestCasesConfig | None = None) -> CaseResult:
    """Score the app's diagrams against the diagrams the person marked (see the module docstring):
    pair them, place each marked diagram, compare what it holds, then score the case."""
    p = params or TestCasesConfig()
    pairs = _pairs(case.diagrams, found, p.similar_iou)
    used = {j for j, _ in pairs.values()}
    paired = [f for j, f in enumerate(found) if j in used]
    results = []
    for i, e in enumerate(case.diagrams):
        r, host = _placed(e, found, pairs.get(i), paired, p.found_iou)
        _compare_contents(r, e, host, p)
        results.append(r)
    extra = [f for j, f in enumerate(found) if j not in used]
    return _scored(case.name, results, extra, len(found), p)


def _pairs(expected: list[ExpectedDiagram], found: list[FoundDiagram], min_iou: float) -> dict[int, tuple[int, float]]:
    """The best one-to-one pairing by box overlap: each marked diagram's index to the index of the
    app's diagram paired with it and their IoU, keeping pairs with at least ``min_iou``."""
    if not expected or not found:
        return {}
    iou = np.array([[box_iou(e.bbox, f.bbox) for f in found] for e in expected])
    return {i: (j, float(iou[i, j])) for i, j in _one_to_one(-iou) if iou[i, j] >= min_iou}


def _one_to_one(cost: np.ndarray) -> list[tuple[int, int]]:
    """The pairing of the rows of ``cost`` with its columns, one to one, of least total cost (the
    Hungarian method): the diagrams, the lines and the ovals are all paired this way."""
    from scipy.optimize import linear_sum_assignment

    rows, cols = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(rows, cols)]


def _placed(
    e: ExpectedDiagram, found: list[FoundDiagram], pair: tuple[int, float] | None, paired: list[FoundDiagram], found_iou: float,
) -> tuple[DiagramResult, FoundDiagram | None]:
    """Where a marked diagram went, and the app's diagram it went to.

    It went to the app's diagram ``pair`` names (``found``, or ``similar`` when they overlap less
    than ``found_iou``); else to the ``paired`` diagram it lies most inside, when that is at least
    :data:`MERGED_INSIDE` of it (``merged``: the app drew it together with another one; the
    earlier diagram of the app wins a tie); else nowhere (``missed``).
    """
    r = DiagramResult(label=e.label, status="missed", expected_bbox=e.bbox, egif_expected=e.egif, text_expected=e.text)
    if pair is not None:
        j, iou = pair
        host = found[j]
        r.status = "found" if iou >= found_iou else "similar"
        r.found_id, r.iou, r.found_bbox = host.id, round(iou, 3), host.bbox
        r.egif_found, r.text_found = host.egif, host.text
        return r, host
    host = max(paired, key=lambda f: inside_share(e.bbox, f.bbox), default=None)
    if host is None or inside_share(e.bbox, host.bbox) < MERGED_INSIDE:
        return r, None
    r.status, r.found_id, r.found_bbox = "merged", host.id, host.bbox
    r.iou = round(box_iou(e.bbox, host.bbox), 3)
    return r, host


def _compare_contents(r: DiagramResult, e: ExpectedDiagram, host: FoundDiagram | None, p: TestCasesConfig) -> None:
    """Compare what the person said the diagram holds with the app's diagram it went to (none when
    it was missed): its reading (:func:`_compare_reading`), its lines and its ovals. Only what the
    person gave is compared."""
    if host is not None:
        _compare_reading(r, e)
    if e.lines:
        compare_lines(r, e, host.lines if host else [], p.line_tolerance)
    if e.ovals:
        compare_ovals(r, e, host.shapes if host else [], p.oval_iou)
    if e.texts:
        compare_texts(r, e, host.texts if host else [], p.text_iou)


def _compare_reading(r: DiagramResult, e: ExpectedDiagram) -> None:
    """Compare the EGIF and the words the person gave with the app's reading (``r.egif_found`` and
    ``r.text_found``): whether the EGIFs are the same once both are put in canonical form, how alike
    they are, and how alike the words are (1 − the character error rate). A merged diagram has no
    reading of its own, so it compares as an empty one."""
    from ..db.consensus import canonical_egif
    from ..evaluation import cer

    if e.egif:
        a, b = canonical_egif(e.egif), canonical_egif(r.egif_found)
        r.egif_same = bool(a) and a == b
        r.egif_similarity = round(SequenceMatcher(None, a, b).ratio(), 3)
    if e.text:
        r.text_similarity = round(max(0.0, 1.0 - cer(e.text.lower(), r.text_found.lower())), 3)


def line_distance(e: ExpectedLine, f: FoundLine) -> float:
    """How far a line of the app is from an expected one: the farther of the two ends, taking the
    ends in whichever order fits better (a line has no direction)."""
    def d(p, q):
        return float(np.hypot(p[0] - q[0], p[1] - q[1]))

    return min(max(d(e.a, f.a), d(e.b, f.b)), max(d(e.a, f.b), d(e.b, f.a)))


def compare_lines(r: DiagramResult, e: ExpectedDiagram, found: list[FoundLine], tolerance: float) -> None:
    """Pair the expected lines of a diagram with the app's lines, one to one (Hungarian on the end
    distance), and fill the line counts and score of ``r``.

    A pair counts when both ends are within ``tolerance`` times the diagram's longer side (at
    least 8 px): the person draws the lines roughly, so only where they start and end matters.
    """
    side = max(e.bbox[2] - e.bbox[0], e.bbox[3] - e.bbox[1])
    limit = max(8.0, tolerance * side)
    r.lines_expected, r.lines_found = len(e.lines), len(found)
    matched: dict[int, int] = {}
    if found:
        cost = np.array([[line_distance(x, f) for f in found] for x in e.lines])
        matched = {i: j for i, j in _one_to_one(cost) if cost[i, j] <= limit}
    r.lines_matched = len(matched)
    r.lines_missing = [i + 1 for i in range(len(e.lines)) if i not in matched]
    r.lines_wrong_weight = sum(1 for i, j in matched.items() if e.lines[i].heavy is not None and e.lines[i].heavy != found[j].heavy)
    hits = r.lines_matched - 0.5 * r.lines_wrong_weight
    r.line_score = round(_f1(hits / len(found) if found else 0.0, hits / len(e.lines)), 3)


def compare_ovals(r: DiagramResult, e: ExpectedDiagram, found: list[FoundShape], min_iou: float) -> None:
    """Pair the expected ovals of a diagram with the app's closed shapes, one to one (Hungarian on
    the box overlap), and fill the oval counts and score of ``r``.

    A pair counts when the boxes overlap by ``min_iou`` or more: the person draws the oval roughly
    and the app's outline is never exactly the drawn one, so only where it is and how big matters.
    """
    r.ovals_expected, r.ovals_found = len(e.ovals), len(found)
    matched: set[int] = set()
    if found:
        iou = np.array([[box_iou(o.bbox, f.bbox) for f in found] for o in e.ovals])
        matched = {i for i, j in _one_to_one(-iou) if iou[i, j] >= min_iou}
    r.ovals_matched = len(matched)
    r.ovals_missing = [i + 1 for i in range(len(e.ovals)) if i not in matched]
    r.oval_score = round(_f1(len(matched) / len(found) if found else 0.0, len(matched) / len(e.ovals)), 3)


def compare_texts(r: DiagramResult, e: ExpectedDiagram, found: list[FoundText], min_iou: float) -> None:
    """Pair the expected texts of a diagram with the app's texts, one to one (Hungarian on the box
    overlap), and fill the text counts, the score and how alike the words of the pairs are.

    A pair counts when the boxes overlap by ``min_iou`` or more (a word's box is small, and drawn
    roughly, so less than an oval's). The words are compared only where the person wrote them.
    """
    from ..evaluation import cer

    r.texts_expected, r.texts_found = len(e.texts), len(found)
    matched: dict[int, int] = {}
    if found:
        iou = np.array([[box_iou(t.bbox, f.bbox) for f in found] for t in e.texts])
        matched = {i: j for i, j in _one_to_one(-iou) if iou[i, j] >= min_iou}
    r.texts_matched = len(matched)
    r.texts_missing = [i + 1 for i in range(len(e.texts)) if i not in matched]
    r.text_score = round(_f1(len(matched) / len(found) if found else 0.0, len(matched) / len(e.texts)), 3)
    words = [
        max(0.0, 1.0 - cer(t.text.lower(), found[matched[i]].text.lower()) if i in matched else 0.0)
        for i, t in enumerate(e.texts) if t.text
    ]
    r.text_words = round(float(np.mean(words)), 3) if words else None


def _f1(precision: float, recall: float) -> float:
    """The harmonic mean of precision and recall (0 when both are 0)."""
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _scored(name: str, results: list[DiagramResult], extra: list[FoundDiagram], n_found: int, p: TestCasesConfig) -> CaseResult:
    """Precision, recall, F1 score (a similar diagram counts half), mean IoU and pass/fail."""
    hits = sum(HIT.get(r.status, 0.0) for r in results)
    precision = hits / n_found if n_found else (1.0 if not results else 0.0)
    recall = hits / len(results) if results else (1.0 if not n_found else 0.0)
    score = _f1(precision, recall)
    ious = [r.iou for r in results if r.status in ("found", "similar")]
    reasons = _reasons(results, score, p)
    return CaseResult(
        name=name, diagrams=results, extra=extra,
        precision=round(precision, 3), recall=round(recall, 3), score=round(score, 3),
        mean_iou=round(float(np.mean(ious)), 3) if ious else 0.0,
        passed=not reasons, reasons=reasons,
    )


def _reasons(results: list[DiagramResult], score: float, p: TestCasesConfig) -> list[str]:
    """Why a case fails, one short sentence each; empty when it passes.

    The boxes come first (a missed or merged diagram, a low score); then, for each diagram the
    person described, the words read too differently and the lines not found.
    """
    out = [f"{r.label} {r.status}" for r in results if r.status in ("missed", "merged")]
    if score < p.min_score:
        out.append(f"score {score:.2f} below {p.min_score:.2f}")
    for r in results:
        out += _diagram_reasons(r, p)
    return out


def _diagram_reasons(r: DiagramResult, p: TestCasesConfig) -> list[str]:
    """Why one diagram the person described fails: its words read too differently, its lines, ovals
    or texts not found, or its texts' words read too differently (the parts of a missed diagram are not counted again)."""
    out = []
    if r.text_similarity is not None and r.text_similarity < p.min_text_similarity:
        out.append(f"{r.label}: words read {r.text_similarity:.2f} alike, below {p.min_text_similarity:.2f}")
    if r.status == "missed":
        return out
    if r.line_score is not None and r.line_score < p.min_line_score:
        out.append(f"{r.label}: lines {r.lines_matched}/{r.lines_expected} found (score {r.line_score:.2f}, below {p.min_line_score:.2f})")
    if r.oval_score is not None and r.oval_score < p.min_oval_score:
        out.append(f"{r.label}: ovals {r.ovals_matched}/{r.ovals_expected} found (score {r.oval_score:.2f}, below {p.min_oval_score:.2f})")
    if r.text_score is not None and r.text_score < p.min_text_score:
        out.append(f"{r.label}: texts {r.texts_matched}/{r.texts_expected} found (score {r.text_score:.2f}, below {p.min_text_score:.2f})")
    if r.text_words is not None and r.text_words < p.min_text_similarity:
        out.append(f"{r.label}: the texts' words read {r.text_words:.2f} alike, below {p.min_text_similarity:.2f}")
    return out


def run_case(store: TestCaseStore, case: TestCase, config: AppConfig, orchestrator=None) -> tuple[CaseResult, Any]:
    """Analyse the case's page and compare; returns the result and the analysis (``None`` on error).

    An analysis that fails does not stop a run of many cases: the case fails with the error.
    """
    import time

    from ..agents import Orchestrator

    t0 = time.time()
    try:
        res = (orchestrator or Orchestrator(config)).analyze(str(store.image_path(case)))
    except Exception as e:  # one broken page must not hide the other cases' results
        out = compare(case, [], config.testcases)
        out.passed, out.error = False, f"{type(e).__name__}: {e}"
        return out, None
    out = compare(case, found_diagrams(res.graph, config), config.testcases)
    out.seconds = round(time.time() - t0, 2)
    return out, res


def run_cases(store: TestCaseStore, config: AppConfig, names: Iterable[str] | None = None, progress=None) -> list[CaseResult]:
    """Run several cases (all of them by default) with one orchestrator; ``progress(i, n, name)`` is told each step."""
    from ..agents import Orchestrator

    cases = [store.load(n) for n in names] if names else store.all()
    orch = Orchestrator(config)
    out = []
    for i, case in enumerate(cases):
        if progress:
            progress(i, len(cases), case.name)
        out.append(run_case(store, case, config, orch)[0])
    return out


def save_results(path: str | Path, results: list[CaseResult]) -> None:
    """Write the results as JSON (for a script or a CI job to read)."""
    Path(path).write_text(json.dumps([r.model_dump() for r in results], indent=2), encoding="utf-8")
