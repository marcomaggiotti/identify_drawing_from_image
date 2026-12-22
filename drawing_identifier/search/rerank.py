"""Reranking: putting the candidates of the vector search in the order a person expects.

The vector index is good at *recall* (a few dozen candidates that are roughly about the query) but
its order is rough. A reranker looks at the query and each candidate together and scores them again:

* :class:`HeuristicReranker` (always available) mixes four signals, each in [0, 1]:

  - **vector**: the similarity the index gave;
  - **words**: how many of the query's words the diagram really contains (in its words, meaning,
    kind or formulas), allowing small spelling differences ("mortals" ~ "mortal");
  - **logic**: when the query is written as a graph (EGIF such as ``~[ (man x) ~[ (mortal x) ] ]``),
    how close it is to the diagram's agreed reading once both are put in canonical form, so the
    same graph written with other variable names or in another order still matches exactly;
  - **trust**: how sure the tools are about the diagram (a person confirmed it > the tools agree >
    one tool only > they disagree), a small tie-breaker.

* :class:`CrossEncoderReranker`: a sentence-transformers cross-encoder that reads query and
  diagram text together (much finer than comparing two separate vectors), blended with the
  heuristic so the logic and trust signals still count.

:func:`make_reranker` picks one from the ``search.reranker`` setting.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any

from ..db.consensus import canonical_egif
from ..transcription.metrics import similarity
from .records import DiagramRecord

log = logging.getLogger(__name__)

WORD = re.compile(r"[^\W_]+", re.UNICODE)
STOP_WORDS = frozenset("a an the of and or not no is are be to in on at with for by every some all any".split())
FUZZY_WORD = 0.8  # two words this similar (1 - edit distance share) count as the same word
LOGIC_HINT = re.compile(r"~\[|\[\*|\(\s*\w+\s+\w+")  # "~[", "[*x", "(man x)": the query is EGIF

WEIGHTS = {"vector": 0.35, "words": 0.45, "logic": 0.6, "trust": 0.1}
TRUST = {"confirmed": 1.0, "consensus": 0.8, "single": 0.5, "best_effort": 0.4, "disputed": 0.3, "no_answer": 0.0}
CROSS_ENCODER_SHARE = 0.6  # the rest of a cross-encoder score is the heuristic's


@dataclass
class Hit:
    """One search result: the diagram, its final score and the signals behind it (shown in the UI,
    so a person can see why a diagram came first)."""

    record: DiagramRecord
    score: float
    signals: dict[str, float] = field(default_factory=dict)


@dataclass
class Query:
    """A query prepared once for all candidates: its content words, and its canonical EGIF when it
    is written as a graph."""

    text: str
    words: list[str]
    canonical: str

    @classmethod
    def parse(cls, text: str) -> "Query":
        """Split ``text`` into content words (stop words dropped) and detect a graph query."""
        words = [w for w in WORD.findall(text.lower()) if w not in STOP_WORDS]
        canonical = canonical_egif(text) if LOGIC_HINT.search(text) else ""
        return cls(text=text, words=words, canonical=canonical)


class HeuristicReranker:
    """The built-in reranker: a weighted mix of vector, words, logic and trust (see the module doc)."""

    name = "heuristic"

    def rerank(self, query: Query, candidates: list[tuple[DiagramRecord, float]]) -> list[Hit]:
        """Score every (record, vector score) candidate again; best first."""
        hits = [self.score(query, record, vector) for record, vector in candidates]
        return sorted(hits, key=lambda h: h.score, reverse=True)

    def score(self, query: Query, record: DiagramRecord, vector: float) -> Hit:
        """One candidate's hit. The logic signal only counts when the query is a graph, so a
        plain-words query is not penalised for having no formula."""
        signals = {
            "vector": max(0.0, vector),
            "words": word_overlap(query.words, record),
            "trust": TRUST.get(record.status, 0.0),
        }
        if query.canonical:
            signals["logic"] = logic_match(query.canonical, record.canonical)
        total = sum(WEIGHTS[k] for k in signals)
        score = sum(WEIGHTS[k] * v for k, v in signals.items()) / total
        return Hit(record=record, score=round(score, 4), signals={k: round(v, 3) for k, v in signals.items()})


class CrossEncoderReranker(HeuristicReranker):
    """A cross-encoder model blended with the heuristic (``CROSS_ENCODER_SHARE`` of the score)."""

    def __init__(self, model_id: str):
        """Load ``model_id``; raises ImportError when sentence-transformers is not installed."""
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_id)
        self.name = "cross-encoder:" + model_id.rsplit("/", 1)[-1]

    def rerank(self, query: Query, candidates: list[tuple[DiagramRecord, float]]) -> list[Hit]:
        """Score all candidates in one batch with the model, then blend with the heuristic."""
        if not candidates:
            return []
        logits = self.model.predict([(query.text, record.text()) for record, _ in candidates])
        hits = []
        for (record, vector), logit in zip(candidates, logits):
            hit = self.score(query, record, vector)
            relevance = _sigmoid(float(logit))
            hit.signals["cross_encoder"] = round(relevance, 3)
            hit.score = round(CROSS_ENCODER_SHARE * relevance + (1 - CROSS_ENCODER_SHARE) * hit.score, 4)
            hits.append(hit)
        return sorted(hits, key=lambda h: h.score, reverse=True)


def word_overlap(query_words: list[str], record: DiagramRecord) -> float:
    """The share of the query's words found in the diagram's text (exactly, or nearly: see
    ``FUZZY_WORD``). 0 when the query has no content words."""
    if not query_words:
        return 0.0
    vocabulary = set(WORD.findall(record.text().lower()))
    found = sum(1 for w in query_words if w in vocabulary or _near(w, vocabulary))
    return found / len(query_words)


def logic_match(query_canonical: str, record_canonical: str) -> float:
    """1 when both graphs are the same in canonical form, else how similar the canonical strings
    are (edit distance), so a graph with one extra or misread word still ranks high."""
    if not query_canonical or not record_canonical:
        return 0.0
    if query_canonical == record_canonical:
        return 1.0
    return similarity(query_canonical, record_canonical)


def make_reranker(settings: Any) -> HeuristicReranker:
    """The reranker named by ``settings.reranker``: ``heuristic``; ``auto`` (the cross-encoder
    ``settings.cross_encoder`` when it can be loaded, else the heuristic); or a cross-encoder id."""
    choice = (settings.reranker or "auto").strip()
    if choice == "heuristic":
        return HeuristicReranker()
    if choice == "auto":
        try:
            return CrossEncoderReranker(settings.cross_encoder)
        except Exception as exc:  # ImportError, or no network / no cache for the model
            log.info("search: using the heuristic reranker (%s could not be loaded: %s)", settings.cross_encoder, exc)
            return HeuristicReranker()
    return CrossEncoderReranker(choice)


def _near(word: str, vocabulary: set[str]) -> bool:
    """Whether a word of at least 4 letters is nearly equal to one in ``vocabulary`` (short words
    must match exactly: "man" is not "can")."""
    return len(word) >= 4 and any(similarity(word, v) >= FUZZY_WORD for v in vocabulary if abs(len(v) - len(word)) <= 2)


def _sigmoid(x: float) -> float:
    """Logistic function: turns a cross-encoder logit into a relevance in (0, 1)."""
    return 1.0 / (1.0 + math.exp(-x))
