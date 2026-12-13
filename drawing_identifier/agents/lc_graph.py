"""Run the agent workflow with LangGraph (``orchestrator.mode: langgraph``).

Why LangGraph (LangChain's graph runtime) here, and only here:

* The workflow is already a graph (nodes = agents, edges = "runs after"), edited in the
  Workflow tab. LangGraph executes such a graph directly, so the drawn workflow *is* the
  program instead of being flattened into a Python loop.
* The verifier's "check -> repair -> check again" loop becomes an explicit conditional
  edge with a cycle, which is LangGraph's core feature, visible in ``draw_mermaid()``.
* For free: step-by-step streaming (``stream()``), checkpointing / resume and tracing in
  LangSmith (set ``LANGSMITH_TRACING=true`` and an API key) without writing that plumbing.

What stays outside LangChain, on purpose:

* The agents themselves: classical computer vision and our own VLM calls. They exchange
  numpy images and one shared blackboard (``AnalysisContext``), not chat messages.
* The steps run one after another, in the workflow's topological order. LangGraph would run
  parallel branches concurrently, and all agents write to the same blackboard, so parallel
  edges are serialised rather than raced.
* ``pipeline`` mode stays the default and needs no extra package; LangGraph is optional
  (``pip install 'drawing-identifier[langchain]'``).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, TypedDict

if TYPE_CHECKING:  # pragma: no cover
    from ..workflow import Workflow
    from .base import AnalysisContext
    from .orchestrator import Orchestrator

log = logging.getLogger(__name__)


class StepState(TypedDict, total=False):
    """What flows along the LangGraph edges. The analysis itself lives on the blackboard."""

    rounds: int  # verification rounds done by the current verifier node
    verified: bool  # the verifier is satisfied, out of rounds, or cannot run
    steps: int  # workflow steps executed


def available() -> tuple[bool, str]:
    """Whether LangGraph is installed, and how to install it when it is not."""
    try:
        import langgraph  # noqa: F401
    except ImportError:
        return False, "pip install 'drawing-identifier[langchain]'"
    return True, "ok"


def build_graph(orc: "Orchestrator", ctx: "AnalysisContext", workflow: "Workflow"):
    """Compile ``workflow`` into a LangGraph ``StateGraph`` acting on ``ctx``."""
    return _GraphBuilder(orc, ctx).build([n for n in workflow.order() if n.enabled])


class _GraphBuilder:
    """Turns the enabled workflow steps, in run order, into LangGraph nodes and edges.

    Every step becomes one node and runs after the previous one. A verifier step becomes two
    nodes: the check, and a repair node that runs what the verifier asked for and loops back.
    """

    def __init__(self, orc: "Orchestrator", ctx: "AnalysisContext"):
        """Build nodes that run ``orc``'s agents on the blackboard ``ctx``."""
        from langgraph.graph import StateGraph

        self.orc, self.ctx = orc, ctx
        self.sg = StateGraph(StepState)

    def build(self, order: list):
        """Add a node per step, chain them start to end, and compile the graph."""
        from langgraph.graph import END, START

        if not order:
            self.sg.add_node("nothing", lambda s: {})
            self.sg.add_edge(START, "nothing")
            self.sg.add_edge("nothing", END)
            return self.sg.compile()
        for node in order:
            self._add_node(node)
        self.sg.add_edge(START, order[0].id)
        for i, node in enumerate(order):
            self._add_edges(node, order[i + 1].id if i + 1 < len(order) else END)
        return self.sg.compile()

    def _add_node(self, node) -> None:
        """One node for a step; a verifier gets a second node for its repairs."""
        if node.agent == "verifier":
            self.sg.add_node(node.id, self._verify(node))
            self.sg.add_node(f"{node.id}_repair", self._repair)
        else:
            self.sg.add_node(node.id, self._step(node))

    def _add_edges(self, node, nxt: str) -> None:
        """Edge to the next step; a verifier instead loops repair -> verify until it is satisfied."""
        if node.agent == "verifier":
            self.sg.add_conditional_edges(node.id, _after_verify, {"repair": f"{node.id}_repair", "next": nxt})
            self.sg.add_edge(f"{node.id}_repair", node.id)
        else:
            self.sg.add_edge(node.id, nxt)

    def _step(self, node):
        """The node function of an ordinary step: run its agent when it can, count the step."""

        def run(state: StepState) -> StepState:
            """Run the step unless the analysis was stopped or the step cannot run."""
            if "stop" in self.ctx.facts or not self.orc.run_node(self.ctx, node):
                return {}
            return {"steps": state.get("steps", 0) + 1}

        return run

    def _verify(self, node):
        """The node function of a verifier step: one verification round, then the topology again."""
        settings = node.params.get("settings")
        cfg = self.orc.verifier_config(settings)
        max_rounds = cfg.max_rounds if node.params.get("max_rounds") is None else int(node.params["max_rounds"])

        def run(state: StepState) -> StepState:
            """Verify once; ``verified`` ends the loop when satisfied or out of rounds."""
            ctx, verifier = self.ctx, self.orc.agents["verifier"]
            rounds = state.get("rounds", 0)
            if "stop" in ctx.facts or not verifier.can_run() or not cfg.enabled or not verifier.ready(ctx) or rounds >= max_rounds:
                return {"verified": True, "rounds": 0}
            self.orc.run_step(ctx, "verifier", settings=settings)
            self.orc.rerun(ctx, "topology")
            rounds += 1
            done = "verified" in ctx.facts or rounds >= max_rounds
            return {"verified": done, "rounds": 0 if done else rounds, "steps": state.get("steps", 0) + 1}

        return run

    def _repair(self, state: StepState) -> StepState:
        """Run what the verifier asked for, then hand back to the verifier."""
        self.orc.run_requests(self.ctx)
        return {"verified": False}


def _after_verify(state: StepState) -> str:
    """Where a verifier node goes next: on to the next step, or to its repairs."""
    return "next" if state.get("verified") else "repair"


def run(orc: "Orchestrator", ctx: "AnalysisContext", workflow: "Workflow") -> dict[str, Any]:
    """Run the workflow through LangGraph, streaming each node's update; returns the final state."""
    graph = build_graph(orc, ctx, workflow)
    rounds = max(1, orc.config.verifier.max_rounds)
    limit = 10 + len(workflow.nodes) * (3 * rounds + 2)
    final: dict[str, Any] = {}
    for update in graph.stream({"steps": 0}, config={"recursion_limit": limit}, stream_mode="updates"):
        for node_id, delta in update.items():
            log.debug("langgraph: %s -> %s", node_id, delta)
            final.update(delta or {})
    return final


def mermaid(orc: "Orchestrator", workflow: "Workflow") -> str:
    """The compiled LangGraph as a Mermaid diagram (no analysis is run)."""
    from .base import AnalysisContext

    import numpy as np

    ctx = AnalysisContext(config=orc.config, original=np.zeros((8, 8, 3), np.uint8))
    return build_graph(orc, ctx, workflow).get_graph().draw_mermaid()
