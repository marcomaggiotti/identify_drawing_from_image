"""Escalating consensus between transcription engines.

Engines are ordered **local first**, then by size and price, and grouped in
tiers (0 local OCR, 1 small local VLMs, 2 large local VLMs, 3 cheap cloud,
4 mid cloud, 5 top cloud). The cascade runs the cheapest tier, votes, and only
escalates to the next (bigger / more expensive) tier when the answers so far
do not agree. On a batch of segments, only the still-disputed segments are
sent up, so expensive models see just the hard cases.

Voting: readings are clustered by normalised edit-distance similarity. A cluster
wins when it is backed by at least ``min_agree`` independent engine families
and holds at least ``agreement`` of the weighted vote (weights grow with the
tier: a large model's reading counts more than Tesseract's). Several modes of
one engine (e.g. four Tesseract page modes) collapse into one family vote, so an
engine cannot agree with itself.
"""

from __future__ import annotations

import difflib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .. import progress
from ..config import ConsensusConfig
from .engines import TIER_NAMES, Reading, Transcriber, make_variants
from .metrics import medoid, normalize, similarity


def family_of(engine_id: str) -> str:
    """Engines sharing a family are not independent witnesses (tesseract:psm7 / tesseract:psm6...)."""
    if engine_id.startswith("vlm:"):
        return engine_id
    return engine_id.split(":", 1)[0]


def rank_engines(engines: list[Transcriber]) -> list[Transcriber]:
    """Local before remote, then smaller tier, cheaper, smaller model."""
    return sorted(engines, key=lambda e: (not e.local, e.tier, e.cost_rank, e.params_b))  # stable: catalogue order on ties


@dataclass
class Vote:
    """One engine's reading of one segment, with what it costs and how much it counts."""

    engine_id: str
    label: str
    tier: int
    local: bool
    weight: float
    text: str = ""
    confidence: float | None = None
    crossed_out: bool = False
    seconds: float = 0.0
    error: str | None = None
    variant: str = "original"
    agrees: bool = False  # set after the decision: supports the final reading

    @property
    def family(self) -> str:
        """The engine family (its modes count as one witness)."""
        return family_of(self.engine_id)

    def to_dict(self) -> dict[str, Any]:
        """The vote as plain JSON-ready data."""
        return {
            "engine": self.engine_id,
            "tier": self.tier,
            "local": self.local,
            "weight": self.weight,
            "variant": self.variant,
            "text": self.text,
            "confidence": self.confidence,
            "agrees": self.agrees,
            "seconds": self.seconds,
            "error": self.error,
        }

    def score(self) -> float:
        """The vote's weight, scaled by the engine's confidence (0.7 when it gives none)."""
        c = 0.7 if self.confidence is None else self.confidence
        return self.weight * (0.5 + 0.5 * c)


@dataclass
class ConsensusResult:
    """The decision on one segment, every vote behind it, and what the cascade spent."""

    text: str = ""
    status: str = "no_answer"  # consensus | best_effort | no_answer
    agreement: float = 0.0  # weighted share of the votes behind ``text``
    supporters: list[str] = field(default_factory=list)  # engine ids that agree
    votes: list[Vote] = field(default_factory=list)
    tiers_run: list[int] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # engines never called (consensus came first)
    crossed_out: bool = False
    seconds: float = 0.0

    @property
    def calls(self) -> int:
        """Engine calls made for this segment."""
        return len(self.votes)

    @property
    def independent(self) -> int:
        """Distinct engine families behind the answer (Tesseract modes count once)."""
        return len({family_of(s) for s in self.supporters})

    @property
    def remote_calls(self) -> int:
        """Calls that left the computer."""
        return sum(1 for v in self.votes if not v.local)

    def summary(self) -> str:
        """One line on the decision and its cost."""
        tiers = ", ".join(TIER_NAMES[t] for t in self.tiers_run) or "none"
        return (
            f"{self.status}: {self.text!r} (agreement {self.agreement:.0%}, {self.independent} independent engine(s) agree; "
            f"{self.calls} call(s), {self.remote_calls} remote; tiers run: {tiers}; {len(self.skipped)} engine(s) not needed)"
        )

    def to_dict(self) -> dict[str, Any]:
        """The result as plain JSON-ready data, one entry per vote."""
        return {
            "text": self.text,
            "status": self.status,
            "agreement": round(self.agreement, 4),
            "supporters": self.supporters,
            "independent_engines": self.independent,
            "tiers_run": self.tiers_run,
            "skipped": self.skipped,
            "calls": self.calls,
            "remote_calls": self.remote_calls,
            "seconds": round(self.seconds, 3),
            "votes": [v.to_dict() for v in self.votes],
        }


def _family_votes(votes: list[Vote], cs: bool) -> list[Vote]:
    """One vote per engine family: its most central reading, at the family's best weight."""
    fams: dict[str, list[Vote]] = {}
    for v in votes:
        fams.setdefault(v.family, []).append(v)
    out = []
    for members in fams.values():
        if len(members) == 1:
            out.append(members[0])
            continue
        i = medoid([m.text for m in members], [m.weight for m in members], cs)
        rep = members[i]
        confs = [m.confidence for m in members if m.confidence is not None]
        out.append(
            Vote(
                engine_id=rep.engine_id,
                label=rep.label,
                tier=rep.tier,
                local=rep.local,
                weight=max(m.weight for m in members),
                text=rep.text,
                confidence=float(np.mean(confs)) if confs else None,
                variant=rep.variant,
            )
        )
    return out


def fuse_words(readings: list[tuple[str, float]]) -> str:
    """Word-level weighted vote (ROVER-style) of readings aligned on the strongest one."""
    readings = sorted(readings, key=lambda r: -r[1])
    pivot = readings[0][0].split()
    votes: list[dict[str, float]] = [{w: readings[0][1]} for w in pivot]
    for text, weight in readings[1:]:
        _vote_aligned(votes, pivot, text.split(), weight)
    words = [max(v.items(), key=lambda kv: kv[1])[0] for v in votes]
    return " ".join(w for w in words if w)


def _vote_aligned(votes: list[dict[str, float]], pivot: list[str], other: list[str], weight: float) -> None:
    """Add one reading's votes to the pivot's word slots, the two aligned word by word (difflib).

    A word read alike, or read differently with as many words on both sides, votes in its slot;
    n words read as m words ("heis" vs "he is") vote for the span as a whole in the first slot and
    for nothing in the others; a pivot word the reading lacks gets a vote for nothing. Words the
    reading has in addition are not voted for."""
    for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, pivot, other, autojunk=False).get_opcodes():
        if op == "equal" or (op == "replace" and i1 - i0 == j1 - j0):
            for k in range(i1 - i0):
                _add_vote(votes[i0 + k], other[j0 + k], weight)
        elif op == "replace":
            _add_vote(votes[i0], " ".join(other[j0:j1]), weight)
            for k in range(i0 + 1, i1):
                _add_vote(votes[k], "", weight)
        elif op == "delete":
            for k in range(i0, i1):
                _add_vote(votes[k], "", weight)


def _add_vote(slot: dict[str, float], word: str, weight: float) -> None:
    """Add ``weight`` to the votes for ``word`` in one slot ("" votes for no word there)."""
    slot[word] = slot.get(word, 0.0) + weight


def decide(votes: list[Vote], params: ConsensusConfig) -> tuple[str, str, float, list[str], bool]:
    """Weighted clustering vote -> (text, status, agreement share, supporting engine ids, crossed_out)."""
    cs = params.case_sensitive
    valid = [v for v in votes if v.error is None and normalize(v.text, cs)]
    if not valid:
        return "", "no_answer", 0.0, [], False
    fam = _family_votes(valid, cs)
    fam.sort(key=lambda v: -v.score())
    clusters = _clusters(fam, params)
    total = sum(v.score() for v in fam)
    best = max(clusters, key=lambda c: (_score(c), len(c)))
    share = _score(best) / total if total else 0.0
    text = _spelling(best)
    best_fams = {v.family for v in best}
    supporters = _supporters(valid, best_fams, text, params)
    crossed = _crossed_out(valid, supporters)
    status = "consensus" if (len(best_fams) >= params.min_agree and share >= params.agreement) else "best_effort"
    return text, status, share, supporters, crossed


def _clusters(votes: list[Vote], params: ConsensusConfig) -> list[list[Vote]]:
    """Votes grouped by similar text; each vote joins the first cluster whose leader it resembles."""
    clusters: list[list[Vote]] = []
    for v in votes:
        for c in clusters:
            if similarity(c[0].text, v.text, params.case_sensitive) >= params.similarity:
                c.append(v)
                break
        else:
            clusters.append([v])
    return clusters


def _score(cluster: list[Vote]) -> float:
    """The total score of a cluster's votes."""
    return sum(v.score() for v in cluster)


FUSE_MIN_ENGINES = 3  # this many agreeing engines correct each other's slips word by word


def _spelling(best: list[Vote]) -> str:
    """The winning cluster's final spelling: its strongest engine's, or a word-level vote of three or more."""
    text = max(best, key=lambda v: (v.weight, v.confidence or 0.0)).text
    if len(best) >= FUSE_MIN_ENGINES:
        text = fuse_words([(v.text, v.score()) for v in best]) or text
    return text


def _supporters(valid: list[Vote], best_fams: set[str], text: str, params: ConsensusConfig) -> list[str]:
    """Engines behind the answer: those of a winning family, or whose reading resembles it."""
    supporters: list[str] = []
    for v in valid:
        if (v.family in best_fams or similarity(v.text, text, params.case_sensitive) >= params.similarity) and v.engine_id not in supporters:
            supporters.append(v.engine_id)
    return supporters


def _crossed_out(valid: list[Vote], supporters: list[str]) -> bool:
    """Crossed out when supporters holding more than half of their weight say so."""
    backing = [v for v in valid if v.engine_id in supporters]
    return sum(v.weight for v in backing if v.crossed_out) > 0.5 * sum(v.weight for v in backing)


def plan(engines: list[Transcriber], params: ConsensusConfig) -> list[list[Transcriber]]:
    """Escalation steps: cheapest tier first; remote tiers only if allowed."""
    ranked = [e for e in rank_engines(engines) if e.tier <= params.max_tier and (params.allow_remote or e.local)]
    if params.per_engine:
        return [[e] for e in ranked]
    steps: list[list[Transcriber]] = []
    for e in ranked:
        if steps and steps[-1][0].tier == e.tier and steps[-1][0].local == e.local:
            steps[-1].append(e)
        else:
            steps.append([e])
    return steps


class ConsensusCascade:
    """Runs the engines tier by tier, sending up only the segments the cheaper tiers disagree on."""

    def __init__(self, engines: list[Transcriber], params: ConsensusConfig | None = None, workers: int = 4):
        """Plan the escalation steps for ``engines``; engines of one step run ``workers`` at a time."""
        self.engines = engines
        self.params = params or ConsensusConfig()
        self.workers = max(1, workers)
        self.steps = plan(engines, self.params)

    def describe(self) -> list[str]:
        """One line per step: its tier and engines."""
        return [f"step {i + 1} [{TIER_NAMES[s[0].tier]}]: " + ", ".join(e.id for e in s) for i, s in enumerate(self.steps)]

    def run(self, image: np.ndarray) -> ConsensusResult:
        """The decision on one segment."""
        return self.run_batch({"segment": image})["segment"]

    def run_batch(self, images: dict[str, np.ndarray]) -> dict[str, ConsensusResult]:
        """Decisions on many segments; after each step, segments with a consensus stop escalating."""
        t0 = time.time()
        variants = {k: make_variants(v) for k, v in images.items()}
        results = {k: ConsensusResult() for k in images}
        pending = set(images)
        for step in self.steps:
            for k in images:
                if k not in pending:
                    results[k].skipped.extend(e.id for e in step)
            if not pending:
                continue
            ids = sorted(pending)
            self._run_step(step, ids, variants, results)
            pending -= self._settled(step[0].tier, ids, results)
        for res in results.values():
            self._decide(res)
            res.seconds = time.time() - t0
        return results

    def _settled(self, tier: int, ids: list[str], results: dict[str, ConsensusResult]) -> set[str]:
        """Note that ``tier`` ran on the segments ``ids``; returns those that now have a consensus."""
        settled = set()
        for k in ids:
            if tier not in results[k].tiers_run:
                results[k].tiers_run.append(tier)
            if decide(results[k].votes, self.params)[1] == "consensus":
                settled.add(k)
        return settled

    def _decide(self, res: ConsensusResult) -> None:
        """The final decision on one segment, and which of its votes agree with it."""
        res.text, res.status, res.agreement, res.supporters, res.crossed_out = decide(res.votes, self.params)
        for v in res.votes:
            v.agrees = v.engine_id in res.supporters

    def _run_step(self, step: list[Transcriber], ids: list[str], variants: dict, results: dict[str, ConsensusResult]) -> None:
        """Run one step's engines in parallel on the pending segments and add their votes."""

        def run_engine(e: Transcriber) -> tuple[Transcriber, dict[str, Reading]]:
            """One engine on every pending segment, in the image variant it prefers."""
            t0 = time.time()
            progress.emit("engine_start", engine=e.label, crops=len(ids))
            try:
                return e, e.read_batch({k: variants[k][e.preferred_variant] for k in ids})
            finally:
                progress.emit("engine_end", engine=e.label, seconds=time.time() - t0)

        with ThreadPoolExecutor(max_workers=min(self.workers, len(step))) as ex:
            outs = list(ex.map(progress.in_context(run_engine), step))
        for e, readings in outs:
            for k in ids:
                r = readings.get(k) or Reading(error="no answer")
                results[k].votes.append(
                    Vote(e.id, e.label, e.tier, e.local, e.weight, r.text, r.confidence, r.crossed_out, r.seconds, r.error, e.preferred_variant)
                )
