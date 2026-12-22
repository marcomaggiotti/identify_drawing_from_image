"""The agents as LangChain tools, and the planner that calls them."""

from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from drawing_identifier import Orchestrator, load_config
from drawing_identifier.agents.lc_tools import FINISH, AgentToolkit
from drawing_identifier.agents.planner import NO_CHOICE, PlannerChoice, _read_choice
from drawing_identifier.config import VLMProfile
from drawing_identifier.vlm import MockBackend


def _toolkit(simple_drawing, cv_config):
    orc = Orchestrator(cv_config)
    return orc, AgentToolkit(orc, orc.new_context(simple_drawing))


def test_every_agent_is_a_standard_langchain_tool(simple_drawing, cv_config):
    orc, kit = _toolkit(simple_drawing, cv_config)
    assert [t.name for t in kit.tools] == [*orc.agents, FINISH]
    assert all(isinstance(t, BaseTool) and t.description for t in kit.tools)
    for tool in kit.tools:  # any LangChain chat model that calls tools can be given them
        assert convert_to_openai_tool(tool)["function"]["name"] == tool.name
    shapes = kit._by_name["shapes"].args
    assert shapes["mode"]["anyOf"][0]["enum"] == ["replace", "merge"] and "relax" in shapes
    assert kit._by_name["preprocess"].args == {}


def test_a_tool_refuses_until_its_inputs_are_there(simple_drawing, cv_config):
    _, kit = _toolkit(simple_drawing, cv_config)
    out = kit.call("shapes")
    assert not out.ran and out.report is None and "needs preprocessed first: run preprocess" in out.text
    assert kit.state("shapes") == "waiting" and kit.state("preprocess") == "ready"
    out = kit.call("preprocess")
    assert out.ran and out.report.agent == "preprocess" and out.text == out.report.summary
    assert kit.state("preprocess") == "done" and kit.state("shapes") == "ready"
    assert "- shapes [ready]:" in kit.catalogue() and "settings: mode, relax" in kit.catalogue()
    assert not kit.call("vlm_analyst").ran and kit.state("vlm_analyst") == "unavailable"  # no VLM
    assert "unknown" in kit.call("nothing").text


def test_settings_are_checked_by_the_schema(simple_drawing, cv_config):
    orc, kit = _toolkit(simple_drawing, cv_config)
    kit.call("preprocess")
    seen = []
    run_step = orc.run_step
    orc.run_step = lambda ctx, name, **kw: seen.append(kw) or run_step(ctx, name, **kw)
    assert kit.call("shapes", {"relax": True, "colour": "red"}).ran  # unknown setting dropped
    assert kit.call("shapes", {"mode": "bogus", "relax": True}).ran  # invalid: the step runs with its defaults
    assert seen == [{"relax": True}, {}]


def test_finish_only_once_the_topology_is_known(simple_drawing, cv_config):
    _, kit = _toolkit(simple_drawing, cv_config)
    assert "too early" in kit.call(FINISH).text
    for step in ("preprocess", "shapes", "topology"):
        kit.call(step)
    assert kit.call(FINISH).text == "finished"


def test_the_planner_reads_any_answer_safely():
    assert _read_choice("not json") is NO_CHOICE
    assert _read_choice({"action": " shapes ", "params": None}) == PlannerChoice(action="shapes")
    assert _read_choice({"action": "shapes", "params": "relax"}) is NO_CHOICE


def test_the_planner_calls_the_tools_with_its_settings(simple_drawing):
    script = iter([
        {"action": "preprocess"},
        {"action": "shapes", "params": {"relax": True, "colour": "red"}, "reason": "faint ovals"},
        {"action": "topology"},
        {"action": "finish", "reason": "done"},
    ])

    def responder(prompt, images):
        if "You coordinate a team of agents" in prompt:
            assert "as tools" in prompt and "- shapes [" in prompt
            return next(script, {"action": "finish"})
        return {}

    cfg = load_config(overrides={"default_vlm": "none", "orchestrator": {"mode": "planner", "max_steps": 10}})
    orc = Orchestrator(cfg, vlm=MockBackend(VLMProfile(provider="mock", model="m"), responder=responder))
    seen = []
    run_step = orc.run_step
    orc.run_step = lambda ctx, name, **kw: seen.append((name, kw)) or run_step(ctx, name, **kw)
    res = orc.analyze(simple_drawing)
    assert seen[:3] == [("preprocess", {}), ("shapes", {"relax": True}), ("topology", {})]
    assert any(e.agent == "planner" and "faint ovals" in e.message for e in res.graph.trace)
    assert any(e.agent == "planner" and e.message == "finish: done" for e in res.graph.trace)
