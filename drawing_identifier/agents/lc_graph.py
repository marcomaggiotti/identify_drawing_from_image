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
    try:
        import langgraph  # noqa: F401
    except ImportError:
        return False, "pip install 'drawing-identifier[langchain]'"
    return True, "ok"


def build_graph(orc: "Orchestrator", ctx: "AnalysisContext", workflow: "Workflow"):
    """Compile ``workflow`` into a LangGraph ``StateGraph`` acting on ``ctx``."""
    from langgraph.graph import END, START, StateGraph

    from ..config import config_with

    order = [n for n in workflow.order() if n.enabled]
    sg = StateGraph(StepState)

    def step(node):
        def run(state: StepState) -> StepState:
            if "stop" in ctx.facts:
                return {}
            agent = orc.agents[node.agent]
            if not agent.ready(ctx):
                return {}
            if not agent.can_run():
                ctx.log(node.agent, "skipped: no VLM configured" if agent.needs_vlm or agent.uses_vlm else "skipped")
                return {}
            orc._run(ctx, node.agent, **node.params)
            return {"steps": state.get("steps", 0) + 1}

        return run

    def verify(node):
        settings = node.params.get("settings")
        cfg = config_with(orc.config, settings).verifier if settings else orc.config.verifier
        max_rounds = cfg.max_rounds if node.params.get("max_rounds") is None else int(node.params["max_rounds"])

        def run(state: StepState) -> StepState:
            v = orc.agents["verifier"]
            rounds = state.get("rounds", 0)
            if "stop" in ctx.facts or not v.can_run() or not cfg.enabled or not v.ready(ctx) or rounds >= max_rounds:
                return {"verified": True, "rounds": 0}
            orc._run(ctx, "verifier", settings=settings)
            orc._again(ctx, "topology")
            rounds += 1
            done = "verified" in ctx.facts or rounds >= max_rounds
            return {"verified": done, "rounds": 0 if done else rounds, "steps": state.get("steps", 0) + 1}

        return run

    def repair(state: StepState) -> StepState:
        requests, ctx.requests = ctx.requests, []
        for r in requests:
            orc._handle_request(ctx, r)
        return {"verified": False}

    if not order:
        sg.add_node("nothing", lambda s: {})
        sg.add_edge(START, "nothing")
        sg.add_edge("nothing", END)
        return sg.compile()

    for node in order:
        if node.agent == "verifier":
            sg.add_node(node.id, verify(node))
            sg.add_node(f"{node.id}_repair", repair)
        else:
            sg.add_node(node.id, step(node))
    sg.add_edge(START, order[0].id)
    for i, node in enumerate(order):
        nxt = order[i + 1].id if i + 1 < len(order) else END
        if node.agent == "verifier":
            # the verification loop: not satisfied yet -> repair what it asked for -> verify again
            sg.add_conditional_edges(node.id, lambda s: "next" if s.get("verified") else "repair", {"repair": f"{node.id}_repair", "next": nxt})
            sg.add_edge(f"{node.id}_repair", node.id)
        else:
            sg.add_edge(node.id, nxt)
    return sg.compile()


def run(orc: "Orchestrator", ctx: "AnalysisContext", workflow: "Workflow") -> dict[str, Any]:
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
