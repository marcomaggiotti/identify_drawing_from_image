"""A local database of analysed drawings, shaped to move to Azure Cosmos DB later.

* :mod:`.documents`  the JSON documents (file, diagram, textZone), partitioned by ``fileId``
* :mod:`.store`      where they are kept: SQLite file now, Cosmos DB later (same interface)
* :mod:`.blobs`      where the images are kept: a folder now, Azure Blob Storage later
* :mod:`.consensus`  agreement between tools on a zone's text and a diagram's interpretation
* :mod:`.repository` :class:`DrawingDB`, what the UI and the command line call
"""

from .documents import Consensus, DiagramDoc, FileDoc, Interpretation, Reading, TextZoneDoc
from .repository import DrawingDB, NoEngineAvailable
from .store import CosmosStore, DocumentStore, SQLiteStore, export_jsonl, import_jsonl, open_store

__all__ = [
    "Consensus",
    "CosmosStore",
    "DiagramDoc",
    "DocumentStore",
    "DrawingDB",
    "FileDoc",
    "Interpretation",
    "NoEngineAvailable",
    "Reading",
    "SQLiteStore",
    "TextZoneDoc",
    "export_jsonl",
    "import_jsonl",
    "open_store",
]
