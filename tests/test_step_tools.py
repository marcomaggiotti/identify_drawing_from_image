"""Workflow tab -> Tools: each step's tools, their settings, and settings applied per step."""

import json

import numpy as np

from drawing_identifier.agents.orchestrator import Orchestrator
from drawing_identifier.config import config_with, load_config
from drawing_identifier.step_tools import STEP_TOOLS, duplicate_settings, known_settings, step_tools
from drawing_identifier.vision.image_utils import OrientationParams, estimate_rotation
from drawing_identifier.workflow import agent_catalog, default_workflow


def test_every_step_lists_tools_that_exist():
    tools = step_tools()
    assert set(tools) == set(agent_catalog())  # no step without its tools
    for agent, items in tools.items():
        for t in items:
            assert t["summary"], (agent, t["name"])
            for s in t["settings"]:
                assert s["kind"] in ("bool", "int", "float", "str", "json", "choice"), s
                config_with(load_config(), {s["key"]: s["default"] if s["kind"] != "choice" else s["choices"][0]})
    names = [t["name"] for t in tools["preprocess"]]
    for n in ("load_image", "ImagePolisher", "PolishParams", "estimate_rotation", "rotate", "ROTATIONS", "text_direction_ratio", "_small_components"):
        assert n in names
    assert "def load_image" in next(t for t in tools["preprocess"] if t["name"] == "load_image")["source"]
    assert not duplicate_settings()
    json.dumps(tools)


def test_settings_have_defaults_and_help_from_the_code():
    pol = {s["name"]: s for t in step_tools()["preprocess"] for s in t["settings"]}
    assert pol["speck_area"]["default"] == 6 and "dust" in pol["speck_area"]["help"]
    assert pol["threshold_range"]["kind"] == "json" and pol["threshold_range"]["default"] == [140.0, 215.0]
    assert pol["orientation"]["kind"] == "choice"
    assert pol["vertical_ratio"]["default"] == 2.0


def test_orientation_params_change_the_estimate():
    ink = np.zeros((300, 300), bool)
    for y in range(20, 280, 30):  # upright "words": 6 px wide, 20 px tall
        for x in range(20, 280, 30):
            ink[y : y + 20, x : x + 6] = True
    assert estimate_rotation(ink, 2.0)[0] == 90
    assert estimate_rotation(ink, 2.0, OrientationParams(vertical_ratio=1e9))[0] == 0


def _page():
    img = np.full((500, 700, 3), 255, np.uint8)
    import cv2

    cv2.ellipse(img, (350, 250), (200, 120), 0, 0, 360, (0, 0, 0), 3)
    cv2.putText(img, "loves", (300, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    return img


def test_settings_apply_to_that_step_only():
    wf = default_workflow()
    wf.node("preprocess").params["settings"] = {"preprocess.max_side": 400, "preprocess.polish.min_side": 300}
    assert not [p for p in wf.validate() if p[0] in ("error", "warning")]
    cfg = load_config(overrides={"default_vlm": "none", "orchestrator": {"workflow": json.loads(wf.to_json())}})
    orc = Orchestrator(cfg)
    res = orc.analyze(_page())
    assert max(res.graph.image.width, res.graph.image.height) == 400
    assert orc.agents["preprocess"].config.preprocess.max_side == 1800  # back to the shared config afterwards
    base = Orchestrator(load_config(overrides={"default_vlm": "none"})).analyze(_page())
    assert max(base.graph.image.width, base.graph.image.height) != 400


def test_unknown_or_invalid_settings_are_reported():
    wf = default_workflow()
    wf.node("shapes").params["settings"] = {"preprocess.max_side": 500}
    assert any(s == "warning" and "does not use" in m for s, m in wf.validate())
    wf.node("shapes").params["settings"] = {"shapes.fit_threshold": "very"}
    assert any(s == "error" and "invalid setting" in m for s, m in wf.validate())
    assert "preprocess.polish.speck_area" in known_settings("preprocess")
    assert set(STEP_TOOLS) >= {"preprocess", "verifier", "eg"}
