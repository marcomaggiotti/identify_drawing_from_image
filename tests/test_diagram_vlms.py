"""The VLMs that read each diagram can be chosen (``diagram_vlms``, the Analyse tab's picker)."""

from drawing_identifier.agents import Orchestrator
from drawing_identifier.config import load_config


def _config(diagram_vlms):
    """Two offline profiles and one that cannot be reached, with the given diagram VLMs."""
    return load_config(overrides={
        "default_vlm": "none",
        "vlms": {
            "mock-a": {"provider": "mock", "model": "a"},
            "mock-b": {"provider": "mock", "model": "b"},
            "nowhere": {"provider": "ollama", "model": "x", "base_url": "http://127.0.0.1:9"},
        },
        "diagram_vlms": diagram_vlms,
    })


def test_the_picked_vlms_read_each_diagram_in_the_order_picked():
    orch = Orchestrator(_config(["mock-b", "nowhere", "mock-a", "mock-b"]))
    for agent in ("vlm_analyst", "diagram_check"):
        a = orch.agents[agent]
        assert a.vlm.name == "mock-b"  # the first picked: merged into the detections
        assert [o.name for o in a.others] == ["mock-a"]  # the one not running is left out, no repeats
    assert orch.agents["text_reader"].vlm is None  # the other agents keep the VLM for all agents


def test_nothing_picked_or_nothing_usable_keeps_the_vlm_for_all_agents():
    for picked in ([], ["nowhere"]):
        orch = Orchestrator(_config(picked))
        assert orch.agents["vlm_analyst"].vlm is None and orch.agents["diagram_check"].vlm is None


def test_the_analyse_tab_passes_the_picked_vlms():
    from drawing_identifier.ui import _AnalyseChoices, _AnalyseControls

    values = {k: None for k in _AnalyseControls.SETTINGS} | {"vlm": "auto", "custom": "", "reach": 0.5, "diagram_vlms": ["mock-b", "mock-a"]}
    choices = _AnalyseChoices(**values, workflow=None)
    assert choices.overrides(None)["diagram_vlms"] == ["mock-b", "mock-a"]
