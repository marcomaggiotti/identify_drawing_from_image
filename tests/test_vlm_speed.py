"""Keeping local VLMs from making the user wait for nothing."""

import types


from drawing_identifier.agents.perception import _ask_vlm_orientation, _upright_choice
from drawing_identifier.config import VLMProfile
from drawing_identifier.prompts import PAGE_SURVEY_PROMPT, analysis_prompt
from drawing_identifier.vlm import backends
from drawing_identifier.vlm.base import extract_json


def test_orientation_answer_shapes():
    assert _upright_choice({"upright": 2}) == 2
    assert _upright_choice(2) == 2
    assert _upright_choice("1") == 1
    assert _upright_choice([{"upright": 2}]) == 2
    assert _upright_choice("image 2 is upright") == 2
    assert _upright_choice({}) == 1


def test_orientation_vlm_only_when_needed():
    upright = types.SimpleNamespace(rotation=0)
    turned = types.SimpleNamespace(rotation=90)
    assert not _ask_vlm_orientation("vertical", upright)
    assert _ask_vlm_orientation("vertical", turned)
    assert _ask_vlm_orientation(True, upright)
    assert not _ask_vlm_orientation(False, turned)
    assert not _ask_vlm_orientation("never", turned)


def test_prompt_examples_are_valid_json():
    """Small models copy the example verbatim; it must at least parse."""
    survey = PAGE_SURVEY_PROMPT[PAGE_SURVEY_PROMPT.index("{"):]
    assert extract_json(survey)["contents"]["prose"] == 0.6
    a = analysis_prompt()
    assert "0.0-1.0" not in PAGE_SURVEY_PROMPT
    ex = a[a.index("Return ONLY this JSON:") + len("Return ONLY this JSON:"):]
    assert "x0" not in ex
    assert extract_json(ex)["shapes"][0]["bbox"] == [120, 80, 460, 300]


def test_auto_skips_in_process_models_without_gpu(monkeypatch):
    hf = backends.HuggingFaceBackend(VLMProfile(provider="hf", model="some/model"), "hf-x")
    monkeypatch.setattr(hf, "is_available", lambda: (True, "ok"))
    monkeypatch.setattr(backends, "hf_cached", lambda m: True)
    monkeypatch.setattr(backends, "has_gpu", lambda: False)
    assert hf.auto_usable()[0] is False
    monkeypatch.setattr(backends, "has_gpu", lambda: True)
    assert hf.auto_usable()[0] is True
    monkeypatch.setattr(backends, "hf_cached", lambda m: False)
    assert hf.auto_usable()[0] is False  # never start a multi-GB download unasked
    cpu_ok = backends.HuggingFaceBackend(VLMProfile(provider="hf", model="m", extra={"auto_on_cpu": True}), "c")
    monkeypatch.setattr(cpu_ok, "is_available", lambda: (True, "ok"))
    monkeypatch.setattr(backends, "hf_cached", lambda m: True)
    monkeypatch.setattr(backends, "has_gpu", lambda: False)
    assert cpu_ok.auto_usable()[0] is True


def test_no_compile_without_triton(monkeypatch):
    """On Windows there is no Triton: transformers must not try to torch.compile the model."""
    import pytest

    pytest.importorskip("transformers")
    hf = backends.HuggingFaceBackend(VLMProfile(provider="hf", model="m"), "hf-x")
    monkeypatch.setattr(backends, "triton_available", lambda: False)
    assert hf._compile_kwargs() == {"disable_compile": True}
    monkeypatch.setattr(backends, "triton_available", lambda: True)
    assert hf._compile_kwargs() == {}
    forced = backends.HuggingFaceBackend(VLMProfile(provider="hf", model="m", extra={"compile": False}), "f")
    assert forced._compile_kwargs() == {"disable_compile": True}


def test_hf_retries_uncompiled_when_triton_is_missing(monkeypatch):
    """A compile that still reaches Triton (Windows): the answer is generated again without compiling."""
    import sys
    import types

    calls = []

    class FakeModel:
        device = "cpu"

        def generate(self, **kw):
            calls.append(kw)
            if len(calls) == 1:
                try:
                    raise ModuleNotFoundError("No module named 'triton'", name="triton")
                except ModuleNotFoundError as e:
                    raise RuntimeError("backend compiler failed") from e
            return FakeTensor()

    class FakeTensor:
        shape = (1, 7)

        def __getitem__(self, _):
            return self

        def to(self, _):
            return self

    class FakeProc:
        def apply_chat_template(self, *a, **k):
            return "t"

        def __call__(self, **k):
            return _To(input_ids=FakeTensor())

        def batch_decode(self, *a, **k):
            return ["{}"]

    class _To(dict):
        def to(self, _):
            return self

    fake_torch = types.ModuleType("torch")
    fake_torch.no_grad = lambda: __import__("contextlib").nullcontext()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(backends, "triton_available", lambda: False)
    monkeypatch.setattr(backends, "disable_torch_compile", lambda: calls.append("disabled"))
    hf = backends.HuggingFaceBackend(VLMProfile(provider="hf", model="m", extra={"compile": True}), "hf-x")
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    hf._model, hf._processor = FakeModel(), FakeProc()
    loads = []
    # the retry drops the model and loads it again without hub kernels: count the reloads
    monkeypatch.setattr(hf, "_load", lambda: hf._model or (loads.append(1), setattr(hf, "_model", FakeModel())))
    monkeypatch.setattr(hf, "_compile_kwargs", lambda: {} if not getattr(hf, "_eager", False) else {"disable_compile": True})
    out = hf._generate("p", [], None, 10, False)
    assert out.text == "{}" and "disabled" in calls and calls[-1].get("disable_compile") is True
    assert loads == [1] and __import__("os").environ["USE_HUB_KERNELS"] == "NO"
    assert backends.is_triton_error(RuntimeError("x")) is False


def test_no_hub_kernels_without_triton(monkeypatch):
    """transformers 5 swaps layers for Triton "hub kernels" on a GPU: without Triton they must stay off."""
    import os

    monkeypatch.setattr(backends, "disable_torch_compile", lambda: None)
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    monkeypatch.setattr(backends, "triton_available", lambda: True)
    backends.safe_hf_runtime()
    assert "USE_HUB_KERNELS" not in os.environ  # Triton installed: kernels stay allowed
    monkeypatch.setattr(backends, "triton_available", lambda: False)
    backends.safe_hf_runtime()
    assert os.environ["USE_HUB_KERNELS"] == "NO"
