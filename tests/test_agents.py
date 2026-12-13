"""The agentic loop with a scripted VLM (no network)."""

import re

from drawing_identifier import Orchestrator, load_config
from drawing_identifier.config import VLMProfile
from drawing_identifier.schema import ShapeType
from drawing_identifier.vlm import MockBackend


class ScriptedVLM:
    """Answers like a cooperative VLM would, based on which agent is asking."""

    def __init__(self, planner_actions=None):
        self.planner_actions = list(planner_actions or [])
        self.seen = []

    def __call__(self, prompt, images):
        if "upright" in prompt:
            self.seen.append("orientation")
            return {"upright": 1, "confidence": 0.9}
        if "Survey what it contains" in prompt:
            self.seen.append("triage")
            return {"contents": {"prose": 1, "diagram": 3}, "diagram_kinds": ["existential graph"], "n_diagrams": 1, "description": "logic diagram"}
        if prompt.startswith("Analyse the hand drawing"):
            self.seen.append("analyst")
            return {
                "is_drawing": True,
                "shapes": [{"id": "S1", "type": "ellipse", "bbox": [57, 120, 367, 410], "parent": None}],
                # a label the geometry could not see (far away from any ink)
                "texts": [{"id": "T1", "text": "extra", "bbox": [900, 900, 960, 940], "inside": None, "near": []}],
                "connections": [],
                "summary": "Nested ovals with letters and a heavy line.",
            }
        if "Transcribe each crop" in prompt or "sheet of" in prompt:
            self.seen.append("reader")
            ids = re.search(r"crop ids: ([^)]*)\)", prompt).group(1).split(", ")
            return {"items": [{"id": i, "text": f"w{i}", "confidence": 0.9} for i in ids]}
        if "checking an automatic analysis" in prompt:
            self.seen.append("verifier")
            ids = re.findall(r'"id":"(S\d+)","type":"rectangle"', prompt)
            return {
                "retype_shapes": {ids[0]: "rounded_rectangle"} if ids else {},
                "text_corrections": {"T1": "loves"},
                "is_complete": True,
                "issues": ["rectangle corners are rounded"],
                "summary": "Verified diagram.",
            }
        if "You coordinate a team of agents" in prompt:
            self.seen.append("planner")
            if self.planner_actions:
                return {"action": self.planner_actions.pop(0), "params": {}, "reason": "scripted"}
            return {"action": "finish", "reason": "done"}
        return {}


def _orc(responder, **over):
    cfg = load_config(overrides={"default_vlm": "none", **over})
    mock = MockBackend(VLMProfile(provider="mock", model="scripted"), responder=responder)
    return Orchestrator(cfg, vlm=mock), mock


def test_pipeline_with_vlm(simple_drawing):
    script = ScriptedVLM()
    orc, mock = _orc(script, preprocess={"orientation_use_vlm": "always"})
    res = orc.analyze(simple_drawing)
    g = res.graph
    assert {"orientation", "triage", "analyst", "reader", "verifier"} <= set(script.seen)
    assert g.is_drawing is True
    assert g.page["method"] == "vlm" and g.page["contents"]["diagram"] == 0.75 and g.page["diagram_kinds"] == ["existential graph"]
    assert g.summary == "Verified diagram."
    # the VLM-only text was fused in, then everything got transcribed
    assert any("vlm" in t.source for t in g.texts)
    assert sum(1 for t in g.texts if t.text) >= len(g.texts) - 1
    # verifier corrections applied
    assert any(s.type == ShapeType.ROUNDED_RECTANGLE and s.attributes.get("previous_type") == "rectangle" for s in g.shapes)
    assert any(t.text == "loves" for t in g.texts)
    assert any("verifier" in e.agent for e in g.trace)
    assert any("VLMs used: mock:scripted" in n for n in g.notes)


def test_planner_mode_with_fallbacks(simple_drawing):
    # the planner asks for an agent that is not ready yet, then a bogus one, then finishes early
    script = ScriptedVLM(planner_actions=["topology", "does_not_exist", "preprocess", "shapes", "finish"])
    orc, _ = _orc(script, orchestrator={"mode": "planner", "max_steps": 25})
    res = orc.analyze(simple_drawing)
    agents = [e.agent for e in res.graph.trace]
    assert "planner" in script.seen
    assert agents.index("preprocess") < agents.index("shapes")
    assert "topology" in agents
    assert res.graph.shapes


def test_cv_only_still_works(simple_drawing, cv_config):
    res = Orchestrator(cv_config).analyze(simple_drawing)
    assert res.graph.shapes and res.graph.texts
    assert any("none (classical CV only)" in n for n in res.graph.notes)
    assert all(t.text is None for t in res.graph.texts)


def test_broken_vlm_does_not_break_pipeline(simple_drawing):
    def bad(prompt, images):
        return "I cannot comply."

    orc, _ = _orc(bad)
    res = orc.analyze(simple_drawing)
    assert res.graph.shapes


def test_vlm_reading_kept_for_the_ui(simple_drawing):
    from drawing_identifier.schema import DiagramGraph
    from drawing_identifier.ui_vlm import NO_VLM, vlm_markdown, vlm_overlays

    orc, _ = _orc(ScriptedVLM())
    res = orc.analyze(simple_drawing)
    (r,) = res.graph.vlm_readings  # a model was given explicitly: no second opinions
    assert r["model"] == "mock:scripted" and r["merged"] and r["graph"]["shapes"] and "added_texts" in r["fusion"]
    md = vlm_markdown(res.graph)
    assert "mock:scripted" in md and "Merged into the detections" in md
    ((img, cap),) = vlm_overlays(res.context.image[:, :, ::-1], res.graph)
    assert img.shape == res.context.image.shape and cap == "mock:scripted (merged)"
    assert DiagramGraph.from_json(res.graph.to_json()).vlm_readings == res.graph.vlm_readings

    cv = Orchestrator(load_config(overrides={"default_vlm": "none"})).analyze(simple_drawing)
    assert cv.graph.vlm_readings == [] and vlm_markdown(cv.graph) == NO_VLM
    assert vlm_overlays(cv.context.image, cv.graph) == []


def test_auto_asks_every_available_vlm(simple_drawing):
    from drawing_identifier.ui_vlm import vlm_markdown

    vlms = {"m1": {"provider": "mock", "model": "one"}, "m2": {"provider": "mock", "model": "two"}, "gone": {"provider": "ollama", "model": "x", "base_url": "http://127.0.0.1:9"}}
    base = {"default_vlm": "auto", "auto_preference": ["gone", "m1", "m2"], "vlms": vlms, "verifier": {"enabled": False}}
    res = Orchestrator(load_config(overrides=base)).analyze(simple_drawing)
    readings = res.graph.vlm_readings
    assert [r["merged"] for r in readings] == [True, False] and len({r["model"] for r in readings}) == 2
    assert "2 VLMs read the diagrams" in vlm_markdown(res.graph)  # text.scope diagrams: each crop on its own
    # a model chosen, or compare: none -> only that one
    for over in ({"default_vlm": "m2"}, {"vlm_analyst": {"compare": "none"}}):
        res = Orchestrator(load_config(overrides={**base, **over})).analyze(simple_drawing)
        assert len(res.graph.vlm_readings) == 1


def test_agents_tab_tables():
    from drawing_identifier.ui_agents import agent_detail, agent_rows, run_positions
    from drawing_identifier.workflow import agent_catalog, default_workflow

    cfg = load_config(overrides={"default_vlm": "none"})
    catalog = agent_catalog()
    rows = agent_rows(cfg, None, catalog)
    assert {r[1] for r in rows} == set(catalog)
    assert rows[0][:2] == ["1", "preprocess"]
    assert dict((r[1], r[5]) for r in rows)["shapes"] == "not used"
    assert dict((r[1], r[5]) for r in rows)["verifier"].startswith("required: none")
    wf = default_workflow()
    wf.node("eg").enabled = False
    assert run_positions(wf.to_json())["eg"] == "off"
    assert run_positions('{"nodes": "broken"}') == {}
    d = agent_detail("shapes", cfg)
    assert "used by connections" in d and "min_shape_scale" in d and "```yaml" in d
    assert agent_detail(None, cfg).startswith("Pick")
