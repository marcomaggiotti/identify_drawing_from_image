"""A line of identity always ends at a word: the word at its free end belongs to the diagram."""

import cv2
import numpy as np

from drawing_identifier.agents.orchestrator import Orchestrator
from drawing_identifier.config import load_config
from drawing_identifier.vlm import backends

INK = (25, 25, 25)
F = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX


def _page():
    """'man', a gap, then a heavy line running into an oval round 'disgraced', 'wounded' above it, prose around."""
    img = np.full((500, 900, 3), 248, np.uint8)
    cv2.putText(img, "Then the following", (40, 80), F, 1.3, INK, 2)
    cv2.putText(img, "man", (60, 190), F, 1.3, INK, 2)
    cv2.line(img, (150, 180), (240, 180), INK, 9)
    cv2.ellipse(img, (370, 180), (130, 34), 0, 0, 360, INK, 3)
    cv2.putText(img, "disgraced", (265, 192), F, 1.2, INK, 2)
    cv2.putText(img, "wounded", (330, 138), F, 1.2, INK, 2)
    cv2.putText(img, "that is to say, if a man is wounded he is disgraced", (40, 290), F, 1.3, INK, 2)
    return img


def test_the_word_at_the_free_end_of_a_line_is_in_the_diagram_and_attached():
    cfg = load_config(overrides={"default_vlm": "none", "preprocess": {"orientation_use_vlm": "never"}})
    g = Orchestrator(cfg).analyze(_page()).graph
    man = next(t for t in g.texts if t.bbox.x < 100 and 160 < t.bbox.center[1] < 200)
    assert man.bbox.x <= 64 and man.bbox.x + man.bbox.w >= 125  # the whole word, not cut at the 'a'
    d = next(d for d in g.diagrams if man.id in d["text_ids"])
    assert d["bbox"][0] <= 60
    line = next(c for c in g.connections if c.heavy)
    assert line.id in d["connection_ids"]
    assert {ep.text_id for ep in line.endpoints} >= {man.id}  # the line's free end takes the word ahead of it


class _FakeLocal(backends.HuggingFaceBackend):
    """A local model whose loading only records that it is in memory."""

    def _load(self):
        if self._model is None:
            backends._unload_other_local_models(self)
            self._model = object()
            backends._RESIDENT.append(self)


def test_only_one_local_model_stays_loaded():
    from drawing_identifier.vlm.base import VLMProfile

    a = _FakeLocal(VLMProfile(provider="hf", model="a"), name="a")
    b = _FakeLocal(VLMProfile(provider="hf", model="b"), name="b")
    keep = _FakeLocal(VLMProfile(provider="hf", model="k", extra={"keep_loaded": True}), name="k")
    try:
        keep._load(); a._load()
        assert a._model is not None and keep._model is not None
        b._load()  # loading b frees a's memory; the model asked to stay keeps its place
        assert a._model is None and b._model is not None and keep._model is not None
    finally:
        for m in (a, b, keep):
            m.unload()
    assert not backends._RESIDENT
