"""What the search index stores about one diagram: a flat, searchable record built from the database.

A diagram document (``db/documents.py``) holds every tool's interpretation and the consensus between
them. Search does not need all of that; it needs what a person would type to find the diagram:

* its **words** (the agreed reading of each of its text zones),
* its **agreed logical reading** (the consensus EGIF, and the first-order formula of an
  interpretation that supports it),
* **what it means** in plain words and the **kind** of diagram, as the VLMs described it,
* how **sure** the tools are (consensus status and agreement), and its **structure** (counts).

:class:`DiagramRecord` is that record; :func:`records_from_db` builds one per diagram of the
database. The record is stored as the payload of its vector, so a hit can be shown (and reranked)
without opening the database again.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from ..db.consensus import canonical_egif

MEANING = re.compile(r"meaning:\s*(.+?)(?:;\s*\w+:|$)")
KIND = re.compile(r"kind:\s*([^;]+)")
RECORD_VERSION = 1  # raise when text() changes, so an older index is embedded again
UNREAD = re.compile(r'"\?T\d+"')  # a word the tools could not read, e.g. ("?T12" x)


@dataclass
class DiagramRecord:
    """One diagram as the search index sees it. ``updated_at`` is the diagram document's
    ``updatedAt``: when it changes, the record is rebuilt and embedded again."""

    id: str
    file_id: str
    file_name: str
    label: str
    words: list[str] = field(default_factory=list)
    egif: str = ""
    canonical: str = ""
    fol: str = ""
    meanings: list[str] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    status: str = "no_answer"
    agreement: float = 0.0
    tools: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    crop_blob: str | None = None
    updated_at: str = ""
    version: int = RECORD_VERSION

    def text(self) -> str:
        """The text that is embedded: everything a query could match, labelled, one part per line.

        Words and meanings come first because they are what people search with; the formulas
        follow so a query written as logic ("man x", "∀x") also lands near the right diagram.
        """
        parts = [
            "words: " + ", ".join(self.words) if self.words else "",
            "meaning: " + " ".join(self.meanings) if self.meanings else "",
            "kind: " + ", ".join(self.kinds) if self.kinds else "",
            "logic: " + UNREAD.sub("?", self.fol) if self.fol else "",
            "graph: " + UNREAD.sub("?", self.egif) if self.egif else "",
        ]
        return "\n".join(p for p in parts if p)

    def payload(self) -> dict[str, Any]:
        """The record as a JSON-ready dict, stored next to its vector."""
        return asdict(self)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "DiagramRecord":
        """The record back from a stored payload; unknown keys (an older index) are ignored."""
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in payload.items() if k in known})


def records_from_db(db: Any) -> list[DiagramRecord]:
    """One record per diagram of every file in the database (the drawings DB, ``db.DrawingDB``)."""
    out: list[DiagramRecord] = []
    for file in db.list_files():
        zones = {z.id: z for z in db.zones(file.id)}
        out += [diagram_record(file, d, zones) for d in db.diagrams(file.id)]
    return out


def diagram_record(file: Any, diagram: Any, zones: dict[str, Any]) -> DiagramRecord:
    """The record of one diagram document, with the words of its own text zones."""
    consensus = diagram.consensus
    agreed_egif = _agreed_egif(diagram)
    return DiagramRecord(
        id=diagram.id,
        file_id=file.id,
        file_name=file.name,
        label=diagram.label,
        words=_words(diagram, zones),
        egif=agreed_egif,
        canonical=canonical_egif(agreed_egif),
        fol=_agreed_fol(diagram),
        meanings=_unique(_human_notes(diagram) + _notes(diagram, MEANING)),
        kinds=_unique(k.lower() for k in _notes(diagram, KIND)),
        status=consensus.status,
        agreement=float(consensus.agreement),
        tools=[i.tool for i in diagram.interpretations if not i.error],
        counts=_counts(diagram),
        crop_blob=diagram.crop.blob if diagram.crop else None,
        updated_at=diagram.updatedAt,
    )


def _agreed_key(diagram: Any) -> str:
    """The canonical key the tools agreed on (``consensus.details["key"]``): a canonical EGIF, or
    ``struct:...`` when the agreement is only on the shapes. Empty when there is no answer."""
    return str((diagram.consensus.details or {}).get("key") or "")


def _supporting(diagram: Any) -> list[Any]:
    """The interpretations that support the consensus (same canonical key), best first: a person's,
    then the others in the order they were added. Empty when there is no consensus."""
    key = _agreed_key(diagram)
    if not key:
        return []
    same = [i for i in diagram.interpretations if i.key == key and not i.error]
    return sorted(same, key=lambda i: i.origin != "human")


def _agreed_egif(diagram: Any) -> str:
    """The agreed EGIF as the tools wrote it (``consensus.value``, more readable than the canonical
    key whose variables are renamed v1, v2...). Empty when the agreement is only a structure."""
    key = _agreed_key(diagram)
    if key.startswith("struct:"):
        return ""
    return diagram.consensus.value if key else ""


def _agreed_fol(diagram: Any) -> str:
    """The first-order formula of the agreed reading: the consensus's own, else a supporter's."""
    fol = str((diagram.consensus.details or {}).get("fol") or "")
    return fol or next((i.fol for i in _supporting(diagram) if i.fol), "")


def _words(diagram: Any, zones: dict[str, Any]) -> list[str]:
    """The agreed text of each of the diagram's zones, in the order they are listed, without blanks."""
    texts = (zones[z].consensus.value.strip() for z in diagram.textZoneIds if z in zones)
    return _unique(t for t in texts if t)


def _notes(diagram: Any, pattern: re.Pattern) -> list[str]:
    """What ``pattern`` captures in every interpretation's note (the meaning or the kind a VLM gave)."""
    found = (pattern.search(i.note or "") for i in diagram.interpretations)
    return [m.group(1).strip() for m in found if m]


def _human_notes(diagram: Any) -> list[str]:
    """What people wrote with their own interpretation ("Every man is mortal"): the best meaning
    there is, so it comes before the VLMs' ones."""
    return [i.note.strip() for i in diagram.interpretations if i.origin == "human" and (i.note or "").strip()]


def _counts(diagram: Any) -> dict[str, int]:
    """The counts (cuts, texts, lines...) of the best supporting interpretation, else of the pipeline's."""
    for it in _supporting(diagram) + [i for i in diagram.interpretations if i.tool == "pipeline"]:
        if it.counts:
            return dict(it.counts)
    return {}


def _unique(items: Iterable[str]) -> list[str]:
    """The items in their first order, each once (case and spacing ignored when comparing)."""
    seen: set[str] = set()
    out = []
    for item in items:
        key = " ".join(item.lower().split())
        if key and key not in seen:
            seen.add(key)
            out.append(item)
    return out
