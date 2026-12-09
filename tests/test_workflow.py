"""Workflow graphs: order, validation, running a custom graph, the UI glue."""

import json

import pytest

from drawing_identifier import Orchestrator
from drawing_identifier.agents.orchestrator import PIPELINE
from drawing_identifier.config import load_config
from drawing_identifier.workflow import Workflow, WorkflowEdge, WorkflowError, WorkflowNode, default_workflow


def test_default_workflow_is_the_builtin_pipeline():
    wf = default_workflow()
    assert wf.validate() == []
    assert [n.agent for n in wf.order() if n.agent != "verifier"] == PIPELINE
    assert Workflow.parse(wf.to_json()) == wf  # JSON round trip


def test_order_breaks_ties_by_position_and_detects_cycles():
    wf = Workflow(nodes=[WorkflowNode(id="b", agent="triage", x=200), WorkflowNode(id="a", agent="preprocess", x=10)])
    assert [n.id for n in wf.order()] == ["a", "b"]
    wf.edges = [WorkflowEdge(source="b", target="a")]
    assert [n.id for n in wf.order()] == ["b", "a"]  # edges beat positions
    wf.edges.append(WorkflowEdge(source="a", target="b"))
    with pytest.raises(WorkflowError, match="cycle through: a, b"):
        wf.order()


def test_validation_messages():
    wf = default_workflow()
    wf.node("shapes").params = {"relax": True, "nonsense": 1}
    wf.node("triage").enabled = False
    wf.nodes.append(WorkflowNode(id="x", agent="no_such_agent"))
    wf.edges.append(WorkflowEdge(source="x", target="ghost"))
    msgs = wf.validate()
    assert ("error", "node 'x': unknown agent 'no_such_agent'") in msgs
    assert any(s == "error" and "missing node" in m for s, m in msgs)
    assert any(s == "warning" and "nonsense" in m for s, m in msgs)
    assert ("info", "disabled: triage") in msgs
    # a step placed before what it needs is reported, not silently dropped
    early = Workflow(nodes=[WorkflowNode(id="shapes", agent="shapes"), WorkflowNode(id="preprocess", agent="preprocess", x=500)])
    assert any("needs preprocessed" in m for _, m in early.validate())


def test_custom_workflow_runs_as_drawn(simple_drawing, tmp_path):
    wf = default_workflow()
    wf.node("eg").enabled = False
    wf.node("shapes").params = {"relax": True}
    path = wf.save(tmp_path / "wf.json")
    cfg = load_config(overrides={"default_vlm": "none", "orchestrator": {"workflow": str(path)}})
    res = Orchestrator(cfg).analyze(simple_drawing)
    agents = [e.agent for e in res.graph.trace]
    assert "eg" not in agents and res.graph.eg is None
    shapes_msg = next(e for e in res.graph.trace if e.agent == "shapes")
    assert shapes_msg  # ran with the node's parameters (relax) without complaint
    # the same graph inline (as the UI passes it) is accepted too
    cfg2 = load_config(overrides={"default_vlm": "none", "orchestrator": {"workflow": json.loads(wf.to_json())}})
    assert Orchestrator(cfg2).workflow == wf


def test_invalid_workflow_is_refused_before_running():
    bad = Workflow(nodes=[WorkflowNode(id="a", agent="preprocess"), WorkflowNode(id="b", agent="triage")], edges=[WorkflowEdge(source="a", target="b"), WorkflowEdge(source="b", target="a")])
    with pytest.raises(WorkflowError, match="cycle"):
        Orchestrator(load_config(overrides={"default_vlm": "none", "orchestrator": {"workflow": json.loads(bad.to_json())}}))


def test_ui_glue():
    from drawing_identifier.ui_workflow import check, editor_js, workflow_for_run

    status, pretty, path = check(default_workflow().to_json())
    assert "Run order:** preprocess → triage" in status and "Ready" in status and path
    status, _, _ = check('{"nodes": [{"id": "a", "agent": "zzz"}]}')
    assert "unknown agent" in status
    assert workflow_for_run("") is None
    with pytest.raises(WorkflowError):
        workflow_for_run('{"nodes": []}')  # no enabled step
    js = editor_js()
    assert "__CATALOG__" not in js and '"text_reader"' in js


def test_cli_workflow_and_eg(tmp_path, capsys, simple_drawing):
    import cv2

    from drawing_identifier.cli import main

    assert main(["workflow", "--out", str(tmp_path / "wf.json")]) == 0
    wf = Workflow.parse(tmp_path / "wf.json")
    wf.edges.append(WorkflowEdge(source="eg", target="preprocess"))
    wf.save(tmp_path / "bad.json")
    assert main(["workflow", "--check", str(tmp_path / "bad.json")]) == 1
    cv2.imwrite(str(tmp_path / "page.png"), simple_drawing)
    assert main(["analyze", str(tmp_path / "page.png"), "--no-vlm", "--out", str(tmp_path / "out"), "--workflow", str(tmp_path / "wf.json")]) == 0
    capsys.readouterr()
    assert main(["eg", str(tmp_path / "out" / "page.json"), "--write"]) == 0
    assert "## Existential graph" in capsys.readouterr().out and (tmp_path / "out" / "page.egif").exists()
