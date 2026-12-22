"""The Search tab: find diagrams of the database by their words, their meaning or their graph.

A query goes through :class:`~drawing_identifier.search.DiagramSearch`: the index is refreshed
from the database (only new or changed diagrams are embedded), the nearest diagrams are recalled
from the vector index, and the reranker orders them. The results are shown twice: as a gallery
of the diagram crops (best first) and as a list that says, for each one, its page, its words, its
agreed reading, what it means and the signals that put it there.
"""

from __future__ import annotations

import threading
from typing import Any

import cv2
import numpy as np

from .config import load_config
from .db import DrawingDB
from .search import DiagramSearch, Hit, SearchFilter

STATUSES = ["confirmed", "consensus", "single", "best_effort", "disputed", "no_answer"]
GALLERY_COLUMNS = 5
GALLERY_HEIGHT = 360
DEFAULT_LIMIT = 10

_searches: dict[str | None, DiagramSearch] = {}
_lock = threading.Lock()


def search_for(config_path: str | None) -> DiagramSearch:
    """The search of this config, made once and kept: loading a semantic model takes seconds, so
    it is not repeated for every query (the index itself is refreshed on every search)."""
    with _lock:
        if config_path not in _searches:
            _searches[config_path] = DiagramSearch.open(load_config(config_path).search)
        return _searches[config_path]


def build_search_tab(gr, config_path: str | None = None) -> Any:
    """The Search tab: a query box, filters, the result gallery and the result list."""
    with gr.Tab("Search") as tab:
        gr.Markdown(
            "### Search the diagrams\n"
            "Type **words** (`mortal man`), a **sentence** (`every human dies`) or a **graph** in EGIF "
            "(`~[ (man x) ~[ (mortal x) ] ]`). Leave it empty to list the diagrams that pass the filters. "
            "Diagrams come from the **Database** tab: every saved analysis, VLM interpretation and correction "
            "is indexed before the search runs."
        )
        with gr.Row():
            query = gr.Textbox(label="Query", placeholder="every man is mortal", scale=4)
            run = gr.Button("Search", variant="primary", scale=1)
        with gr.Accordion("Filters", open=False):
            with gr.Row():
                statuses = gr.CheckboxGroup(STATUSES, label="Consensus status (none = all)")
                kind = gr.Textbox(label="Kind of diagram contains", placeholder="existential")
                min_cuts = gr.Number(label="At least this many cuts", value=None, precision=0)
                limit = gr.Slider(1, 50, value=DEFAULT_LIMIT, step=1, label="Results")
        status = gr.Markdown()
        gallery = gr.Gallery(
            label="Results, best first", columns=GALLERY_COLUMNS, height=GALLERY_HEIGHT,
            object_fit="contain", interactive=False, elem_id="search-gallery",  # thumbnail grid: CSS in ui.py
        )
        results = gr.Markdown()
        inputs, outputs = [query, statuses, kind, min_cuts, limit], [status, gallery, results]
        handler = _search_handler(config_path)
        run.click(handler, inputs, outputs)
        query.submit(handler, inputs, outputs)
    return tab


def _search_handler(config_path: str | None):
    """The function the Search button and Enter call: refresh, search, and render the results."""

    def on_search(text, statuses, kind, min_cuts, limit):
        db = DrawingDB.open(load_config(config_path))
        search = search_for(config_path)
        refreshed = search.refresh(db)
        filters = SearchFilter(statuses=list(statuses or []), kind=(kind or "").strip() or None, min_cuts=_whole(min_cuts))
        hits = search.search(text or "", filters, int(limit or DEFAULT_LIMIT))
        status = f"{refreshed.summary()} · {search.describe()} · **{len(hits)}** result(s)"
        return status, gallery_items(db, hits), results_markdown(hits, bool((text or "").strip()))

    return on_search


def gallery_items(db: DrawingDB, hits: list[Hit]) -> list[tuple[np.ndarray, str]]:
    """(crop picture, caption) per hit that has a crop; the caption gives rank, score, page and status."""
    items = []
    for rank, hit in enumerate(hits, 1):
        picture = _crop(db, hit.record.crop_blob)
        if picture is not None:
            r = hit.record
            items.append((picture, f"{rank}. {hit.score:.2f} · {r.file_name} {r.label} · {r.status}"))
    return items


def results_markdown(hits: list[Hit], ranked: bool) -> str:
    """One block per hit: page and label, status, words, agreed graph and formula, meaning, signals.

    ``ranked`` is False for a listing (empty query): the score is then only the trust."""
    if not hits:
        return "_No diagram matches. Analyse and save pages in the Analyse tab, or loosen the filters._"
    return "\n\n".join(_hit_markdown(rank, hit, ranked) for rank, hit in enumerate(hits, 1))


def _hit_markdown(rank: int, hit: Hit, ranked: bool) -> str:
    """The Markdown block of one hit, as bullet points."""
    r = hit.record
    head = f"**{rank}. {r.file_name} · {r.label}** — {r.status} ({r.agreement:.0%} agreement)"
    if ranked:
        head += f" · score **{hit.score:.2f}**"
    lines = [head, f"- words: {', '.join(r.words) or '—'}"]
    if r.egif:
        lines.append(f"- graph: `{r.egif}`")
    if r.fol:
        lines.append(f"- logic: `{r.fol}`")
    lines += [f"- meaning: {m}" for m in r.meanings]
    if r.kinds:
        lines.append(f"- kind: {', '.join(r.kinds)}")
    if ranked:
        lines.append("- why here: " + ", ".join(f"{k} {v:.2f}" for k, v in hit.signals.items()))
    lines.append(f"- ids: file `{r.file_id}`, diagram `{r.id}`")
    return "\n".join(lines)


def _crop(db: DrawingDB, blob: str | None) -> np.ndarray | None:
    """The diagram crop as RGB for Gradio, or None when it is missing from the blob store."""
    if not blob or not db.blobs.exists(blob):
        return None
    return cv2.cvtColor(db.blobs.get_image(blob), cv2.COLOR_BGR2RGB)


def _whole(value: Any) -> int | None:
    """A Gradio number as an int, or None when the box is empty."""
    return None if value in (None, "") else int(value)
