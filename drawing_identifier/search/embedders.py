"""Turning a diagram's record (or a query) into a vector.

Two embedders share the small interface of ``drawing_identifier.index.Embedder`` (``name``, ``dim``,
``embed(text)`` returning a unit vector):

* :class:`~drawing_identifier.index.HashNgramEmbedder`: hashed character 3-grams. No model and no
  download; it matches spellings ("mortal" finds "mortals") but not meanings ("dies" does not
  find "mortal"). It is the fallback, and what the tests use.
* :class:`SentenceEmbedder`: a sentence-transformers model (``all-MiniLM-L6-v2`` by default) that
  places texts with the same meaning close together, so "every human dies" finds the diagram whose
  meaning is "Every man is mortal". It runs locally, on the GPU when there is one.

:func:`make_embedder` picks one from the ``search.embedder`` setting.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ..index import Embedder, HashNgramEmbedder

log = logging.getLogger(__name__)

HASH = "hash"
AUTO = "auto"


class SentenceEmbedder(Embedder):
    """A sentence-transformers model as an embedder. The model is loaded once, when created
    (downloaded from Hugging Face the first time, then read from the local cache)."""

    def __init__(self, model_id: str):
        """Load ``model_id``; raises ImportError when sentence-transformers is not installed."""
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_id)
        self.name = "st:" + model_id.rsplit("/", 1)[-1]
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def embed(self, text: str) -> np.ndarray:
        """The normalised embedding of ``text`` (cosine similarity is then a dot product)."""
        vec = self.model.encode(text or "", normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vec, np.float32)


def make_embedder(settings: Any) -> Embedder:
    """The embedder named by ``settings.embedder`` (a :class:`~drawing_identifier.config.SearchConfig`).

    ``hash`` is the built-in one; ``auto`` tries ``settings.semantic_model`` and falls back to
    ``hash`` when sentence-transformers is missing or the model cannot be loaded (no network the
    first time); any other value is a sentence-transformers model id, and a failure to load it is
    an error, because the person asked for that model.
    """
    choice = (settings.embedder or AUTO).strip()
    if choice == HASH:
        return HashNgramEmbedder()
    if choice == AUTO:
        return _semantic_or_hash(settings.semantic_model)
    return SentenceEmbedder(choice)


def _semantic_or_hash(model_id: str) -> Embedder:
    """The semantic embedder when it can be loaded, else the hash embedder (logged once)."""
    try:
        return SentenceEmbedder(model_id)
    except Exception as exc:  # ImportError, or no network / no cache for the model
        log.info("search: using hashed n-grams (%s could not be loaded: %s)", model_id, exc)
        return HashNgramEmbedder()
