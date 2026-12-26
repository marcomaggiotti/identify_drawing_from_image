"""Orchestrator: makes the agents and runs them on a page.

Three ways to run them (``orchestrator.mode``):

* ``pipeline``: the workflow graph (Workflow tab) step by step, with the verification loop;
* ``langgraph``: the same graph executed by LangGraph (:mod:`.lc_graph`);
* ``planner``: a VLM chooses every next step among the agents exposed as LangChain tools
  (:mod:`.planner`, :mod:`.lc_tools`).

Whatever the mode, the analysis ends the same way (:meth:`Orchestrator._finalize`) and returns an
:class:`~drawing_identifier.agents.result.AnalysisResult`.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from .. import progress
from ..config import AppConfig, config_with, load_config
from ..export.formats import describe
from ..vision.image_utils import load_image, normalize_array
from ..vlm.base import VLMBackend
from ..vlm.registry import VLMRegistry
from ..workflow import Workflow, WorkflowError, agent_catalog, default_workflow
from . import lc_graph
from .base import Agent, AgentReport, AnalysisContext
from .check import DiagramCheckAgent
from .logic import ExistentialGraphAgent
from .perception import (
    ConnectionAgent,
    DiagramsAgent,
    PreprocessAgent,
    SeparateAgent,
    ShapeDetectionAgent,
    TextBlocksAgent,
    TextLayoutAgent,
    TopologyAgent,
    TriageAgent,
)
from .reasoning import TextReaderAgent, VerifierAgent, VLMAnalystAgent
from .planner import Planner
from .result import AnalysisResult
from .scope import diagrams_ran

__all__ = ["AGENT_CLASSES", "PIPELINE", "AnalysisResult", "Orchestrator", "analyze", "normalize_array"]

log = logging.getLogger(__name__)

AGENT_CLASSES: list[type[Agent]] = [
    PreprocessAgent,
    TriageAgent,
    SeparateAgent,
    ShapeDetectionAgent,
    ConnectionAgent,
    TextLayoutAgent,
    TopologyAgent,
    VLMAnalystAgent,
    TextReaderAgent,
    VerifierAgent,
    ExistentialGraphAgent,
    TextBlocksAgent,
    DiagramsAgent,
    DiagramCheckAgent,
]

# the built-in analysis order (the default workflow without the verification loop)
PIPELINE = [n.agent for n in default_workflow().order() if n.agent != "verifier"]

CLOUD_PROVIDERS = ("anthropic", "openai", "gemini")


class Orchestrator:
    """Runs the agents on a page: as a fixed workflow, with a VLM planner choosing each step, or as a
    LangGraph graph; then verifies the result and tidies its ids."""

    def __init__(
        self,
        config: AppConfig | None = None,
        registry: VLMRegistry | None = None,
        vlm: VLMBackend | None = None,
        agent_vlms: dict[str, VLMBackend] | None = None,
    ):
        """``vlm`` forces one backend for every agent; ``agent_vlms`` overrides per agent."""
        self.config = config or load_config()
        overrides: dict[str, VLMBackend] = dict(agent_vlms or {})
        if vlm is not None:
            overrides.setdefault("*", vlm)
        self.registry = registry or VLMRegistry(self.config, overrides)
        if registry is not None and overrides:
            self.registry.add_overrides(overrides)
        self.agents = self._make_agents()
        self.planner_vlm = self.registry.for_agent("planner")
        self.agents["vlm_analyst"].others = self._comparison_vlms("vlm_analyst", self.config.vlm_analyst.compare)
        self.agents["diagram_check"].others = self._comparison_vlms("diagram_check", self.config.diagram_check.compare)
        self._use_diagram_vlms()
        self.workflow = self._load_workflow()
        self._settings_used: dict[str, dict[str, Any]] = {}  # the tool settings each step last ran with

    def _make_agents(self) -> dict[str, Agent]:
        """One instance of every agent, each with the VLM the config gives it."""
        agents: dict[str, Agent] = {}
        for cls in AGENT_CLASSES:
            backend = self.registry.for_agent(cls.name) if cls.uses_vlm else None
            agents[cls.name] = cls(self.config, backend)
        return agents

    def _load_workflow(self) -> Workflow:
        """The workflow from the config (or the default one); an invalid workflow is an error."""
        wf = self.config.orchestrator.workflow
        workflow = Workflow.parse(wf) if wf else default_workflow()
        errors = [m for sev, m in workflow.validate(agent_catalog()) if sev == "error"]
        if errors:
            raise WorkflowError("invalid workflow: " + "; ".join(errors))
        return workflow

    def _use_diagram_vlms(self) -> None:
        """When ``diagram_vlms`` names the VLMs that read each diagram, give them to the two agents
        that read the diagrams one at a time: the VLM analyst (its first VLM's reading is merged into
        the detections, the others are second opinions) and the diagram check (every one checks).

        A profile that is unknown or cannot be used now is left out, with a warning, so one model
        that is not running does not stop the others. A backend forced in code wins over the config.
        """
        names = [n.strip() for n in self.config.diagram_vlms if n and n.strip()]
        if not names or self.registry.has_overrides:
            return
        chosen = self._usable_vlms(names)
        if not chosen:
            log.warning("none of the diagram VLMs %s can be used: the diagrams are read as default_vlm says", names)
            return
        for agent in ("vlm_analyst", "diagram_check"):
            self.agents[agent].vlm, self.agents[agent].others = chosen[0], chosen[1:]

    def _usable_vlms(self, names: list[str]) -> list[VLMBackend]:
        """The VLMs of ``names`` that can be used now, in order and each once; the others are left
        out with a warning."""
        chosen: list[VLMBackend] = []
        for name in names:
            b = self.registry.get(name)
            ok, why = (False, "unknown profile") if b is None else b.is_available()
            if not ok:
                log.warning("diagram VLM %s left out: %s", name, why)
                continue
            if all(b.name != c.name for c in chosen):
                chosen.append(b)
        return chosen

    def _comparison_vlms(self, agent: str, compare: str | None) -> list[VLMBackend]:
        """No model chosen for ``agent`` (auto) -> the other available VLMs also answer, so the
        answers can be compared: ``all`` of them, only the ``local`` ones, or ``none``."""
        mode = (compare or "none").lower()
        reg = self.registry
        if mode not in ("all", "local") or reg.has_overrides or self.config.vlm_for(agent).lower() != "auto":
            return []
        main = self.agents[agent].vlm
        out = []
        for name in reg.available_auto():
            b = reg.get(name)
            if b is None or (main is not None and b.name == main.name):
                continue
            if mode == "local" and b.provider in CLOUD_PROVIDERS:
                continue
            out.append(b)
        return out

    # ------------------------------------------------------------------ public
    def describe_agents(self) -> list[str]:
        """One line per agent: what it does, needs and gives."""
        return [a.describe() for a in self.agents.values()]

    def analyze(self, image: str | Path | np.ndarray, source: str | None = None, mode: str | None = None) -> AnalysisResult:
        """Analyse a page (a path or an image array) in the given mode (``orchestrator.mode`` by default)."""
        started = time.time()
        ctx = self.new_context(image, source)
        self._announce_plan()
        self._run_in_mode(ctx, (mode or self.config.orchestrator.mode).lower())
        result = self.finish(ctx)
        ctx.log("orchestrator", f"done in {time.time() - started:.1f}s", time.time() - started)
        return result

    def new_context(self, image: str | Path | np.ndarray, source: str | None = None) -> AnalysisContext:
        """A fresh blackboard for one page (a path or an image array), ready for the first step;
        it collects the step pictures when ``orchestrator.step_images`` is on."""
        self._settings_used = {}
        if isinstance(image, (str, Path)):
            source = source or str(image)
            picture = load_image(str(image))
        else:
            picture = normalize_array(image)
        ctx = AnalysisContext(config=self.config, original=picture, source=source)
        if self.config.orchestrator.step_images:
            ctx.snapshots = []
        return ctx

    def finish(self, ctx: AnalysisContext) -> AnalysisResult:
        """End an analysis however its steps were run (a mode, or one by one): final topology,
        tidy ids, the readings built on them; returns the result."""
        self._finalize(ctx)
        return AnalysisResult(ctx.graph, ctx)

    def _announce_plan(self) -> None:
        """Tell progress listeners how many steps to expect and which agents use a VLM."""
        planned = [n for n in self.workflow.order() if n.enabled]
        rounds = self.config.verifier.max_rounds if self.config.verifier.enabled and self.agents["verifier"].can_run() else 0
        progress.emit(
            "plan",
            total=len(planned) + 2 + max(0, rounds - 1) * 2,  # + final topology / renumbered readings; extra verifier rounds
            vlm_agents=sorted(a.name for a in self.agents.values() if a.vlm is not None),
        )

    def _run_in_mode(self, ctx: AnalysisContext, mode: str) -> None:
        """LangGraph, planner or fixed pipeline; falls back to the pipeline when the mode cannot run."""
        if mode == "langgraph":
            ok, why = lc_graph.available()
            if ok:
                lc_graph.run(self, ctx, self.workflow)
                return
            ctx.graph.notes.append(f"langgraph mode requested but LangGraph is not installed ({why}): used the fixed pipeline")
        elif mode == "planner":
            if self.planner_vlm is not None:
                Planner(self, self.planner_vlm).run(ctx)
                return
            ctx.graph.notes.append("planner mode requested but no VLM is available: used the fixed pipeline")
        self._run_pipeline(ctx)

    # ---------------------------------------------------------------- helpers
    def run_step(self, ctx: AnalysisContext, name: str, settings: dict[str, Any] | None = None, **params: Any) -> AgentReport:
        """Run one agent. ``settings`` ({"preprocess.max_side": 1200, ...}) change the config for this run only:
        a workflow node keeps its own tool settings (Workflow tab -> Tools)."""
        ctx.step += 1
        agent = self.agents[name]
        log.info("[%d] %s %s%s", ctx.step, name, params or "", f" settings={settings}" if settings else "")
        base = agent.config
        if settings:
            agent.config = config_with(base, settings)
            self._settings_used[name] = settings
        try:
            rep = agent(ctx, **params)
        finally:
            agent.config = base
        log.info("     -> %s", rep.summary)
        return rep

    def _run_pipeline(self, ctx: AnalysisContext) -> None:
        """Run the workflow graph (the default one unless orchestrator.workflow is set)."""
        for node in self.workflow.order():
            if "stop" in ctx.facts:
                break
            if not node.enabled:
                continue
            if node.agent == "verifier":
                self._verification_loop(ctx, node.params.get("max_rounds"), node.params.get("settings"))
                continue
            self.run_node(ctx, node)

    def run_node(self, ctx: AnalysisContext, node) -> bool:
        """Run one workflow step when its inputs are ready; logs a skip when it cannot run (no VLM).

        Returns whether the step ran."""
        agent = self.agents[node.agent]
        if not agent.ready(ctx):
            return False
        if not agent.can_run():
            ctx.log(node.agent, "skipped: no VLM configured" if agent.needs_vlm or agent.uses_vlm else "skipped")
            return False
        self.run_step(ctx, node.agent, **node.params)
        return True

    def verifier_config(self, settings: dict | None):
        """The verifier's config, with a workflow step's own settings applied."""
        return config_with(self.config, settings).verifier if settings else self.config.verifier

    def run_requests(self, ctx: AnalysisContext) -> None:
        """Run, once, every re-run the verifier asked for."""
        requests, ctx.requests = ctx.requests, []
        for r in requests:
            self.handle_request(ctx, r)

    def rerun(self, ctx: AnalysisContext, name: str, **params: Any) -> AgentReport:
        """Re-run an agent with the tool settings its workflow step last used."""
        return self.run_step(ctx, name, settings=self._settings_used.get(name), **params)

    def _verification_loop(self, ctx: AnalysisContext, max_rounds: int | None = None, settings: dict | None = None) -> None:
        """Verify, recompute the topology, and run what the verifier asked for, until it is satisfied
        or the rounds run out."""
        verifier = self.agents["verifier"]
        cfg = self.verifier_config(settings)
        if "stop" in ctx.facts or not verifier.can_run() or not cfg.enabled:
            return
        rounds = cfg.max_rounds if max_rounds is None else int(max_rounds)
        for _ in range(max(0, rounds)):
            if not verifier.ready(ctx):
                return
            self.run_step(ctx, "verifier", settings=settings)
            self.rerun(ctx, "topology")
            if "verified" in ctx.facts:
                return
            self.run_requests(ctx)

    def handle_request(self, ctx: AnalysisContext, r: str) -> None:
        """Run what the verifier asked for again (shapes merged and relaxed, connections with the
        text layout, a forced re-read), then the topology."""
        if r == "shapes":
            self.rerun(ctx, "shapes", mode="merge", relax=True)
        elif r == "connections":
            self.rerun(ctx, "connections")
            self.rerun(ctx, "text_layout")  # connectors and text share the leftover ink
        elif r == "text_reader" and self.agents["text_reader"].can_run():
            self.rerun(ctx, "text_reader", force=True)
        self.rerun(ctx, "topology")

    # ---------------------------------------------------------------- the fixed order
    def next_pipeline_step(self, ctx: AnalysisContext) -> str | None:
        """What the fixed pipeline would run next: the first step that can run and has not given
        its results yet (a step that was skipped or failed is not retried), then the topology, then
        the verifier while it has rounds left. None when nothing is left. The planner falls back on it."""
        gave_up = ctx.given_up()
        for name in PIPELINE:
            agent = self.agents[name]
            if name not in gave_up and agent.ready(ctx) and agent.can_run() and not set(agent.provides) <= ctx.facts:
                return name
        if "topology" not in ctx.facts and self.agents["topology"].ready(ctx):
            return "topology"
        return "verifier" if "verifier" not in gave_up and self._verifier_due(ctx) else None

    def _verifier_due(self, ctx: AnalysisContext) -> bool:
        """The verifier can run, is enabled, has not verified the analysis and has rounds left."""
        v = self.agents["verifier"]
        runs = sum(1 for r in ctx.reports if r.agent == "verifier")
        return bool(v.ready(ctx) and v.can_run() and self.config.verifier.enabled and "verified" not in ctx.facts and runs < self.config.verifier.max_rounds)

    # ---------------------------------------------------------------- final
    def _finalize(self, ctx: AnalysisContext) -> None:
        """Final topology, compact ids, then redo the steps whose results refer to ids; note the VLMs used."""
        g = ctx.graph
        if "stop" not in ctx.facts and "shapes" in ctx.facts and self.agents["topology"].ready(ctx):
            self.rerun(ctx, "topology")
        g.renumber()
        self._redo_id_dependent_steps(ctx)
        if not g.summary and (g.shapes or g.texts):
            g.summary = describe(g).splitlines()[0]
        g.notes.append(f"VLMs used: {', '.join(self._vlms_used()) or 'none (classical CV only)'}")

    def _redo_id_dependent_steps(self, ctx: AnalysisContext) -> None:
        """The existential-graph reading, the text blocks and the diagrams list shape and text ids,
        which renumbering changed (and the reading may predate the verifier).

        The diagrams are found early (before the readers) in the default workflow, so they are found
        again whenever that step ran: the VLM and the verifier may have changed the graph since.
        """
        g = ctx.graph
        if g.eg is not None:
            self.rerun(ctx, "eg", force=True)
        if "text_blocks" in ctx.facts or g.text_blocks:
            self.rerun(ctx, "text_blocks")
        if "diagrams" in ctx.facts or g.diagrams or diagrams_ran(ctx):
            self.rerun(ctx, "diagrams")
            self.agents["diagram_check"].compare_again(ctx)  # the VLMs' checks, back on the new diagram list

    def _vlms_used(self) -> list[str]:
        """The names of the VLMs the agents (and the planner, in planner mode) use."""
        vlms = {a.vlm.name for a in self.agents.values() if a.vlm is not None}
        if self.planner_vlm is not None and self.config.orchestrator.mode == "planner":
            vlms.add(self.planner_vlm.name)
        return sorted(vlms)


def analyze(image: str | Path | np.ndarray, config: AppConfig | None = None, vlm: str | VLMBackend | None = None, **kw: Any) -> AnalysisResult:
    """One-call convenience API: ``analyze("page.jpg", vlm="ollama:qwen2.5vl:7b")``."""
    config = config or load_config()
    if isinstance(vlm, str):
        config = config.model_copy(update={"default_vlm": vlm})
        return Orchestrator(config, **kw).analyze(image)
    return Orchestrator(config, vlm=vlm, **kw).analyze(image)
