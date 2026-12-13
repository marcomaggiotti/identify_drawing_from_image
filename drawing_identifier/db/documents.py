"""The documents of the drawings database, shaped for Azure Cosmos DB (NoSQL API).

One Cosmos *container* holds every document; each document has an ``id`` and the partition key
``fileId``, so everything that belongs to one scanned file (the file itself, its diagrams, its text
zones) lives in one logical partition: reading a whole file is a single-partition query and its
documents can be written together in one transactional batch.

Document types (field ``type``):

* ``file``      the scanned page: its original image, the upright "page" image every box refers
                to, and a summary of the last analysis.
* ``diagram``   one diagram on the page: its box, the ids of its own text zones, the
                **interpretations** made by different tools (the agent pipeline, each VLM, a person)
                and the **consensus** reached between them.
* ``textZone``  one zone of writing (found by the analysis or selected by hand): the **readings**
                of different engines (OCR, VLMs, a person) and their **consensus**.

Images are not stored in the documents (Cosmos items are limited to 2 MB): a document keeps a
``blob`` key, a path relative to the blob store (``db/blobs.py``), which maps one to one onto an
Azure Blob Storage container later. Field names are camelCase, the usual JSON / Cosmos convention.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = 1
PARTITION_KEY_PATH = "/fileId"

Box = list[float]  # [x0, y0, x1, y1] in pixels


def new_id(prefix: str) -> str:
    """A unique document id such as ``tz-3f9c...``.

    The prefix tells the type at a glance; the random part avoids collisions between machines
    (no counter to synchronise before uploading to Cosmos). Only letters, digits and ``-`` are
    used, because Cosmos ids may not contain ``/ \\ ? #``.
    """
    return f"{prefix}-{uuid.uuid4().hex[:20]}"


def now() -> str:
    """The current time as an ISO-8601 UTC string, the form Cosmos queries sort and compare well."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ImageRef(BaseModel):
    """An image kept in the blob store: its key there and its size in pixels."""

    blob: str
    width: int
    height: int
    mediaType: str = "image/png"


class PageRef(ImageRef):
    """The upright working image of a file, and how it was made from the original.

    Every box in the database is in the coordinates of this page image. ``rotation`` (clockwise,
    applied after the crop), ``crop`` ([x, y, w, h] in the original) and ``scale`` (page /
    cropped original) are kept so a box can always be mapped back onto the original scan.
    """

    rotation: int = 0
    crop: list[float] | None = None
    scale: float = 1.0


class Reading(BaseModel):
    """One engine's (or one person's) reading of a text zone."""

    tool: str  # engine id, e.g. "tesseract:psm7", "vlm:claude", "human", "analysis:consensus"
    text: str = ""
    confidence: float | None = None
    crossedOut: bool = False
    origin: Literal["engine", "analysis", "human"] = "engine"
    tier: int = 0  # 0 local OCR ... 5 top cloud model (see transcription.engines.TIER_NAMES)
    local: bool = True
    weight: float = 1.0
    variant: str = "original"  # how the crop was prepared for this engine
    seconds: float = 0.0
    error: str | None = None
    at: str = Field(default_factory=now)


class Interpretation(BaseModel):
    """One tool's interpretation of a diagram: what it found and how it reads as logic.

    ``egif`` / ``fol`` are the existential-graph reading (Peirce) of what the tool found;
    ``structure`` is a tool-independent outline of the shapes, their nesting and their words, used
    when there is no logical reading. ``key`` is the canonical form compared to reach consensus.
    """

    id: str = Field(default_factory=lambda: new_id("in"))
    tool: str  # "pipeline", "vlm:<model>", "vlm-crop:<model>", "human"
    origin: Literal["analysis", "vlm", "human"] = "analysis"
    egif: str = ""
    fol: str = ""
    structure: str = ""
    key: str = ""
    counts: dict[str, int] = Field(default_factory=dict)  # shapes, cuts, texts, lines, unread
    issues: list[str] = Field(default_factory=list)
    graph: dict[str, Any] | None = None  # compact copy of what the tool found (shapes, texts, connections)
    note: str = ""
    error: str | None = None
    weight: float = 1.0
    at: str = Field(default_factory=now)


class Consensus(BaseModel):
    """The agreed value of a text zone or a diagram, and how strongly the tools agree on it.

    status: ``confirmed`` (a person said so), ``consensus`` (enough independent tools agree),
    ``best_effort`` / ``disputed`` (an answer, but not enough agreement), ``single`` (only one
    tool answered), ``no_answer``.
    """

    value: str = ""
    status: str = "no_answer"
    agreement: float = 0.0
    supporters: list[str] = Field(default_factory=list)
    method: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    at: str = Field(default_factory=now)


class Document(BaseModel):
    """Fields every document has: Cosmos ``id``, the partition key ``fileId``, the type and timestamps."""

    model_config = {"extra": "ignore"}  # Cosmos system fields (_ts, _etag, _rid...) are not part of the model

    id: str
    fileId: str
    type: str
    schemaVersion: int = SCHEMA_VERSION
    createdAt: str = Field(default_factory=now)
    updatedAt: str = Field(default_factory=now)

    def to_item(self) -> dict[str, Any]:
        """The document as a JSON-ready dict, exactly what is written to SQLite or Cosmos."""
        return self.model_dump(mode="json")

    def touch(self) -> None:
        """Mark the document as changed now (``updatedAt``)."""
        self.updatedAt = now()


class FileDoc(Document):
    """One page image. Its id is derived from the image's SHA-256, so adding the same scan twice
    finds the existing document instead of creating a second one. ``original`` is the scan as
    uploaded; ``page`` is the upright working image all boxes refer to, with the rotation, crop and
    scale needed to map them back to the scan."""

    type: Literal["file"] = "file"
    name: str
    sha256: str
    original: ImageRef
    page: PageRef
    status: Literal["new", "analysed"] = "new"
    analysis: dict[str, Any] | None = None  # summary of the last analysis: when, summary, counts, page EGIF


class TextZoneDoc(Document):
    """A rectangle of writing on a page: found by the analysis or selected by a person. It keeps
    every engine's reading (one per tool, replaced when that tool reads it again) and the consensus
    computed from them; ``diagramId`` links a label to the diagram it is written in."""

    type: Literal["textZone"] = "textZone"
    bbox: Box
    bboxOriginal: Box | None = None
    origin: Literal["analysis", "user"] = "user"
    kind: Literal["label", "text"] = "text"  # label = written in or next to a diagram
    diagramId: str | None = None
    crop: ImageRef | None = None
    analysisTextId: str | None = None  # the text id in the analysis graph (T12...)
    readings: list[Reading] = Field(default_factory=list)
    consensus: Consensus = Field(default_factory=Consensus)


class DiagramDoc(Document):
    """One diagram on a page (D1, D2... as cropped by the analysis). It lists its own text zones
    and the interpretation of every tool that read it (the analysis, each VLM, a person); the
    consensus between those interpretations is the diagram's agreed reading."""

    type: Literal["diagram"] = "diagram"
    label: str = ""  # D1, D2... as on the analysis overlay
    bbox: Box
    bboxOriginal: Box | None = None
    origin: Literal["analysis", "user"] = "analysis"
    crop: ImageRef | None = None
    textZoneIds: list[str] = Field(default_factory=list)
    interpretations: list[Interpretation] = Field(default_factory=list)
    consensus: Consensus = Field(default_factory=Consensus)


MODELS: dict[str, type[Document]] = {"file": FileDoc, "diagram": DiagramDoc, "textZone": TextZoneDoc}


def from_item(item: dict[str, Any]) -> Document:
    """Turn a stored item back into its document class, chosen by its ``type`` field."""
    return MODELS[item["type"]].model_validate(item)
