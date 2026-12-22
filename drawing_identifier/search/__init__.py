"""Search over the diagrams of the drawings database: embeddings, reranking and the search itself.

* :mod:`.records`   one flat record per diagram (words, agreed reading, meaning, trust).
* :mod:`.embedders` record or query -> vector (sentence-transformers, or hashed n-grams).
* :mod:`.rerank`    candidates -> final order (heuristic, or a cross-encoder blended with it).
* :mod:`.engine`    the index kept in line with the database, and :meth:`DiagramSearch.search`.

The older ``drawing_identifier.index`` indexes single *shapes* of one analysis; this package
indexes whole *diagrams* with the consensus between tools, which is what a person looks for.
"""

from .engine import DiagramSearch, RefreshReport, SearchFilter
from .records import DiagramRecord, records_from_db
from .rerank import CrossEncoderReranker, HeuristicReranker, Hit, Query

__all__ = [
    "CrossEncoderReranker",
    "DiagramRecord",
    "DiagramSearch",
    "HeuristicReranker",
    "Hit",
    "Query",
    "RefreshReport",
    "SearchFilter",
    "records_from_db",
]
