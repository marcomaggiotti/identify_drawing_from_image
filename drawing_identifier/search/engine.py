"""The diagram search: keep an index of the database's diagrams up to date and answer queries.

How a query is answered (:meth:`DiagramSearch.search`):

1. **Refresh** (:meth:`DiagramSearch.refresh`): every diagram of the database becomes a
   :class:`~.records.DiagramRecord`; records whose diagram changed since they were indexed (new
   VLM interpretation, a person's correction, a new consensus) are embedded again, records of
   deleted diagrams are removed. Only what changed is embedded, so refreshing before every search
   is cheap.
2. **Recall**: the query is embedded with the same embedder and the ``recall`` nearest diagrams
   are taken from the vector index, keeping only those that pass the filters.
3. **Rerank**: the reranker (:mod:`.rerank`) scores the candidates again with the query and
   orders them; hits under ``min_score`` are dropped.

The index lives in ``search.folder/<embedder name>`` (vectors of different embedders have
different sizes, so each has its own folder) as the dependency-free ``index.LocalStore``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..index import Embedder, LocalStore
from .embedders import make_embedder
from .records import DiagramRecord, records_from_db
from .rerank import TRUST, HeuristicReranker, Hit, Query, make_reranker


@dataclass
class SearchFilter:
    """Conditions a diagram must meet to be a result (empty fields do not filter).

    ``statuses``: consensus statuses to keep (e.g. only ``confirmed`` and ``consensus``);
    ``file_id``: one page; ``kind``: a word of the diagram kind ("existential", "flowchart");
    ``min_cuts``: at least this many cuts (ovals) in the agreed reading.
    """

    statuses: list[str] = field(default_factory=list)
    file_id: str | None = None
    kind: str | None = None
    min_cuts: int | None = None

    def accepts(self, payload: dict[str, Any]) -> bool:
        """Whether a stored record passes every condition."""
        if self.statuses and payload.get("status") not in self.statuses:
            return False
        if self.file_id and payload.get("file_id") != self.file_id:
            return False
        if self.kind and not any(self.kind.lower() in k for k in payload.get("kinds", [])):
            return False
        if self.min_cuts is not None and (payload.get("counts") or {}).get("cuts", 0) < self.min_cuts:
            return False
        return True


@dataclass
class RefreshReport:
    """What :meth:`DiagramSearch.refresh` changed in the index."""

    added: int = 0
    updated: int = 0
    removed: int = 0
    total: int = 0

    def summary(self) -> str:
        """One line for the UI and the CLI."""
        return f"{self.total} diagrams indexed ({self.added} new, {self.updated} updated, {self.removed} removed)"


class DiagramSearch:
    """Semantic search over the diagrams of the drawings database."""

    def __init__(self, store: LocalStore, embedder: Embedder, reranker: HeuristicReranker, recall: int = 50, min_score: float = 0.05):
        """Use ``store`` for the vectors, ``embedder`` for records and queries, ``reranker`` to order hits."""
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.recall = recall
        self.min_score = min_score

    @classmethod
    def open(cls, settings: Any, embedder: Embedder | None = None, reranker: HeuristicReranker | None = None) -> "DiagramSearch":
        """The search configured by ``settings`` (a :class:`~drawing_identifier.config.SearchConfig`);
        ``embedder`` / ``reranker`` replace the configured ones (tests, or a model already loaded)."""
        embedder = embedder or make_embedder(settings)
        folder = Path(settings.folder) / _folder_name(embedder.name)
        return cls(
            store=LocalStore(folder, embedder.dim),
            embedder=embedder,
            reranker=reranker or make_reranker(settings),
            recall=settings.recall,
            min_score=settings.min_score,
        )

    def describe(self) -> str:
        """Which embedder and reranker are in use, e.g. ``"st:all-MiniLM-L6-v2 + heuristic"``."""
        return f"{self.embedder.name} + {self.reranker.name}"

    def refresh(self, db: Any) -> RefreshReport:
        """Bring the index in line with the database: embed new and changed diagrams, drop deleted ones."""
        report = RefreshReport()
        current = {r.id: r for r in records_from_db(db)}
        for record in current.values():
            stored = self.store.retrieve(record.id)
            if stored is not None and stored == record.payload():
                continue
            self.store.upsert(record.id, self.embedder.embed(record.text()), record.payload())
            report.added += stored is None
            report.updated += stored is not None
        for pid, _ in self.store.scroll(lambda p: p.get("id") not in current):
            self.store.delete(pid)
            report.removed += 1
        if report.added or report.updated or report.removed:
            self.store.flush()
        report.total = len(current)
        return report

    def search(self, text: str, filters: SearchFilter | None = None, limit: int = 10) -> list[Hit]:
        """The best ``limit`` diagrams for ``text`` (see the module doc for the three steps).

        An empty query lists the diagrams that pass the filters, the most trusted first, so the
        filters alone can be used to browse (e.g. every disputed diagram).
        """
        where = filters.accepts if filters else None
        if not text.strip():
            return self._browse(where, limit)
        query = Query.parse(text)
        found = self.store.query(self.embedder.embed(text), self.recall, where)
        candidates = [(DiagramRecord.from_payload(payload), score) for _, score, payload in found]
        hits = self.reranker.rerank(query, candidates)
        return [h for h in hits if h.score >= self.min_score][:limit]

    def _browse(self, where: Callable[[dict], bool] | None, limit: int) -> list[Hit]:
        """The filtered diagrams ordered by trust, then agreement (a listing, not a ranking)."""
        records = [DiagramRecord.from_payload(p) for _, p in self.store.scroll(where)]
        records.sort(key=lambda r: (TRUST.get(r.status, 0.0), r.agreement), reverse=True)
        return [Hit(record=r, score=TRUST.get(r.status, 0.0), signals={"trust": TRUST.get(r.status, 0.0)}) for r in records[:limit]]


def _folder_name(embedder_name: str) -> str:
    """The embedder's name made safe as a folder name (``st:all-MiniLM-L6-v2`` -> ``st_all-MiniLM-L6-v2``)."""
    return re.sub(r"[^\w.-]+", "_", embedder_name)
