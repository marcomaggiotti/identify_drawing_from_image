"""LangGraph orchestration, the LangChain VLM provider and the text-only parts."""

import cv2
import numpy as np
import pytest

from drawing_identifier import Orchestrator, load_config
from drawing_identifier.config import VLMProfile
from drawing_identifier.vlm import MockBackend

pytest.importorskip("langgraph")


class FussyVerifier:
    """Asks for one repair round (re-scan shapes), then is satisfied."""

    def __init__(self):
        self.verifier_calls = 0

    def __call__(self, prompt, images):
        if "checking an automatic analysis" in prompt:
            self.verifier_calls += 1
            if self.verifier_calls == 1:
                return {"is_complete": False, "rerun": ["shapes"], "issues": ["missed an outline"]}
            return {"is_complete": True, "summary": "ok"}
        if "upright" in prompt:
            return {"upright": 1, "confidence": 0.9}
        return {}


def _run(mode, drawing):
    cfg = load_config(overrides={"default_vlm": "none", "orchestrator": {"mode": mode}, "verifier": {"max_rounds": 3}})
    script = FussyVerifier()
    res = Orchestrator(cfg, vlm=MockBackend(VLMProfile(provider="mock", model="m"), responder=script)).analyze(drawing)
    return res, script


def test_langgraph_runs_the_workflow_like_the_pipeline(simple_drawing):
    a, sa = _run("pipeline", simple_drawing)
    b, sb = _run("langgraph", simple_drawing)
    trace = lambda r: [(e.agent, e.message) for e in r.graph.trace if e.agent != "orchestrator"]  # noqa: E731
    assert trace(a) == trace(b)
    assert sa.verifier_calls == sb.verifier_calls == 2  # one repair round through the conditional edge
    assert a.graph.to_json(include_trace=False) == b.graph.to_json(include_trace=False)


def test_langgraph_mermaid_shows_the_verifier_loop():
    from drawing_identifier.agents import lc_graph

    orc = Orchestrator(load_config(overrides={"default_vlm": "none"}))
    mm = lc_graph.mermaid(orc, orc.workflow)
    assert "verifier_repair --> verifier" in mm and "text_blocks" in mm


def test_langchain_vlm_provider_sends_image_blocks():
    from langchain_core.messages import AIMessage

    from drawing_identifier.vlm import LangChainBackend, build_backend

    class Chat:  # any LangChain chat model: only .invoke(messages) is used
        def __init__(self):
            self.seen = None

        def invoke(self, messages):
            self.seen = messages
            return AIMessage(content='{"answer": 42}', usage_metadata={"input_tokens": 10, "output_tokens": 3, "total_tokens": 13})

    chat = Chat()
    b = LangChainBackend(VLMProfile(provider="langchain", model="fake:model"), chat_model=chat)
    out = b.generate_json("what is it?", [np.full((20, 30, 3), 255, np.uint8)], system="be brief")
    assert out == {"answer": 42}
    system, human = chat.seen
    assert system.content == "be brief"
    assert human.content[0]["type"] == "image" and human.content[0]["base64"] and human.content[-1]["text"] == "what is it?"
    # a provider LangChain does not know is reported, not raised
    ok, why = build_backend(VLMProfile(provider="langchain", model="nope:model")).is_available()
    assert not ok and why


def test_text_only_parts_exclude_the_drawing():
    from drawing_identifier.vision.preprocess import preprocess
    from drawing_identifier.vision.text_blocks import find_text_only, text_only_view

    img = np.full((700, 1000, 3), 255, np.uint8)
    for i, line in enumerate(["Every body loves somebody", "unless he is scorned by her", "and so on and so forth"]):
        cv2.putText(img, line, (40, 80 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    # a diagram: an oval with a word inside, a heavy line to a second oval
    cv2.ellipse(img, (300, 450), (150, 80), 0, 0, 360, (0, 0, 0), 3)
    cv2.putText(img, "loves", (250, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    cv2.line(img, (450, 450), (600, 450), (0, 0, 0), 9)
    cv2.ellipse(img, (750, 450), (150, 80), 0, 0, 360, (0, 0, 0), 3)
    cv2.putText(img, "rejects", (690, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    p = preprocess(img, rotation=0)
    res = find_text_only(p.image, p.ink, p.stroke_width)
    assert res.blocks, "the prose should be found"
    top = max(b.bbox[3] for b in res.blocks)
    assert top < 300, f"a block reaches into the diagram: {[b.bbox for b in res.blocks]}"
    assert res.mask[:200].sum() > 0.8 * p.ink[:200].sum()  # most of the prose ink is kept
    assert res.mask[350:].sum() == 0  # nothing of the diagram
    view = text_only_view(p.image, res.mask, [b.to_dict() for b in res.blocks], frame=False)
    assert (view[350:] == 255).all()


def test_text_blocks_agent_in_the_analysis(simple_drawing):
    res = Orchestrator(load_config(overrides={"default_vlm": "none"})).analyze(simple_drawing)
    assert any(e.agent == "text_blocks" for e in res.graph.trace)
    ids = {t.id for t in res.graph.texts}
    assert all(set(b["text_ids"]) <= ids for b in res.graph.text_blocks)  # refreshed after renumbering
    assert res.text_only().shape == res.context.image.shape
