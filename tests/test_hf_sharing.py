"""A local HuggingFace model is loaded once per process, and a generation can be stopped or time out."""

import threading
import time

import pytest

from drawing_identifier import progress
from drawing_identifier.config import VLMProfile
from drawing_identifier.vlm import backends
from drawing_identifier.vlm.base import VLMError


def _hf(name="hf-x", **extra):
    return backends.HuggingFaceBackend(VLMProfile(provider="hf", model="some/model", extra=extra), name)


def test_a_new_backend_of_the_same_model_reuses_the_loaded_weights(monkeypatch):
    monkeypatch.setattr(backends, "_SHARED", {})
    monkeypatch.setattr(backends, "_RESIDENT", [])
    first, again = _hf(), _hf("hf-x-again")  # e.g. the page analysis's and a re-run's
    weights = ("processor", "model")
    backends._SHARED[first._weights_key()] = weights
    again._load()  # no second copy is loaded: it would fill the GPU
    assert (again._processor, again._model) == weights and again in backends._RESIDENT
    other = _hf(adapter_path="lora/")  # another adapter: other weights
    assert other._weights_key() != first._weights_key()
    first._model = "model"
    backends._RESIDENT.append(first)
    again.unload()  # every backend sharing the weights lets them go
    assert first._model is None and again._model is None and not backends._SHARED and not backends._RESIDENT


def test_a_generation_ends_when_stopped_or_out_of_time():
    ev = threading.Event()
    with progress.stopping(ev):
        limit = backends._StopOrTimeLimit(100)
    assert not limit.cut()
    ev.set()
    assert limit.cut()
    with pytest.raises(progress.Stopped):
        limit.raise_if_cut("hf-x", 3)
    slow = backends._StopOrTimeLimit(0.01)
    time.sleep(0.02)
    assert slow.cut()
    with pytest.raises(VLMError, match="longer than"):
        slow.raise_if_cut("hf-x", 40)
    assert not backends._StopOrTimeLimit(0).cut()  # no limit
    kw = backends._StopOrTimeLimit(5).generate_kwargs()
    assert set(kw) <= {"stopping_criteria"}  # empty only without PyTorch
