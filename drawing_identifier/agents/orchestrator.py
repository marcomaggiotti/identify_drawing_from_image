"""Orchestrator: runs the agents either as a fixed plan with a verification loop
("pipeline") or lets a VLM planner choose the next agent at every step ("planner")."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import AppConfig, config_with, load_config
from ..export.formats import describe, to_dot, to_mermaid
from ..export.render import render_overlay
from ..prompts import PLANNER_PROMPT, SYSTEM_PROMPT
from ..schema import DiagramGraph
from ..vision.image_utils import load_image
from ..vlm.base import VLMBackend
from ..vlm.registry import VLMRegistry
from ..workflow import Workflow, WorkflowError, agent_catalog, default_workflow
from ..eg import egif_file
from .. import progress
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
from .scope import diagrams_ran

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

PLANNER_PARAMS = {
    "preprocess": {"rotation"},
    "shapes": {"relax", "mode", "min_shape_scale", "fit_threshold", "gap_close_scale"},
    "text_reader": {"force", "ids"},
}


@dataclass
class AnalysisResult:
    """The analysed graph with the context it was made in, and the views and files made from them."""

    graph: DiagramGraph
    context: AnalysisContext

    @property
    def image(self) -> np.ndarray:
        """The upright working image."""
        return self.context.image

    def overlay(self) -> np.ndarray:
        """The working image with the detections drawn on it."""
        return render_overlay(self.context.image, self.graph)

    def description(self, collapsible: bool = False) -> str:
        """The graph described in plain text (``collapsible``: long problem lists folded, for Markdown views)."""
        return describe(self.graph, collapsible=collapsible)

    def text_only(self, frame: bool = True) -> np.ndarray:
        """The prose of the page cut out onto blank paper (BGR, the corrected page geometry)."""
        from ..vision.text_blocks import find_text_only, text_only_view

        mask = self.context.artifacts.get("text_only_mask")
        if mask is None:
            prep = self.context.prep
            if prep is None:
                return np.full_like(self.context.image, 255)
            ink = prep.page_ink
            mask = find_text_only(prep.page_image, ink, prep.stroke_width, self.graph).mask
        return text_only_view(self.context.page_image, mask, self.graph.text_blocks, frame=frame)

    def diagram_crops(self) -> list[tuple[dict, np.ndarray]]:
        """Each diagram found on the page with its crop of the (upright) working image."""
        from ..vision.diagrams import crop

        return [(d, crop(self.context.image, d)) for d in self.graph.diagrams]

    def drawings_only(self) -> np.ndarray | None:
        """The page with only the diagrams on white paper, or None when nothing was cut out.

        After ``separate`` it is the diagram channel itself, cut out cleanly; after the older
        ``preprocess.clean_prose`` cut, the text is wiped with the surrounding paper.
        """
        mask = self.context.artifacts.get("far_text_mask")
        if mask is None:
            return None
        if "separated" in self.context.facts:
            return self.context.image  # after separate the working image is the diagrams only
        sw = self.context.sw
        grow = max(3, int(round(3 * sw)) | 1)
        cut = cv2.dilate(mask.astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0
        img = self.context.page_image
        # the paper around the strokes: a max filter wipes out dark ink, a blur smooths it
        k = max(9, int(round(8 * sw)) | 1)
        paper = cv2.GaussianBlur(cv2.dilate(img, np.ones((k, k), np.uint8)), (k, k), 0)
        out = img.copy()
        out[cut] = paper[cut]
        return out

    def save(self, out_dir: str | Path, stem: str | None = None, include_trace: bool = True) -> dict[str, str]:
        """Write the result's files (JSON, overlay, working image, DOT, Mermaid, description, and the
        optional views) to ``out_dir``; returns {kind: path}."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = stem or (Path(self.context.source).stem if self.context.source else "drawing")
        paths = {
            "json": out / f"{stem}.json",
            "overlay": out / f"{stem}_overlay.png",
            "working": out / f"{stem}_working.png",
            "dot": out / f"{stem}.dot",
            "mermaid": out / f"{stem}.mmd",
            "description": out / f"{stem}.md",
        }
        paths["json"].write_text(self.graph.to_json(include_trace=include_trace), encoding="utf-8")
        cv2.imwrite(str(paths["overlay"]), self.overlay())
        cv2.imwrite(str(paths["working"]), self.context.page_image)
        paths["dot"].write_text(to_dot(self.graph), encoding="utf-8")
        paths["mermaid"].write_text(to_mermaid(self.graph), encoding="utf-8")
        self._save_optional_views(out, stem, paths)
        paths["description"].write_text(self._markdown(stem), encoding="utf-8")
        return {k: str(v) for k, v in paths.items()}

    def _save_optional_views(self, out: Path, stem: str, paths: dict[str, Path]) -> None:
        """The views that exist only for some analyses: text only, diagram crops, drawings only,
        the step-by-step notebook and the existential-graph reading."""

        def write_image(key: str, name: str, image: np.ndarray) -> None:
            paths[key] = out / f"{stem}{name}.png"
            cv2.imwrite(str(paths[key]), image)

        if self.graph.text_blocks:
            write_image("text_only", "_text_only", self.text_only())
        for d, img in self.diagram_crops():
            write_image(f"diagram_{d['id']}", f"_diagram_{d['id']}", img)
        drawings = self.drawings_only()
        if drawings is not None:
            write_image("drawings_only", "_drawings_only", drawings)
        if self.context.snapshots:
            from ..export.steps import steps_page

            paths["steps"] = out / f"{stem}_steps.html"
            paths["steps"].write_text(steps_page(self.context.snapshots, f"{stem}: step by step"), encoding="utf-8")
        if self.graph.eg:
            paths["egif"] = out / f"{stem}.egif"
            paths["egif"].write_text(egif_file(self.graph.eg["egif"], self.graph.eg["fol"]), encoding="utf-8")

    def _markdown(self, stem: str) -> str:
        """The description file: summary, description, agent trace and the Mermaid diagram."""
        md = [f"# {stem}", ""]
        if self.graph.summary:
            md += [f"> {self.graph.summary}", ""]
        md += [self.description(collapsible=True), "", "## Agent trace", ""]
        md += [f"{e.step}. **{e.agent}** ({e.seconds:.1f}s): {e.message}" for e in self.graph.trace]
        md += ["", "```mermaid", to_mermaid(self.graph), "```"]
        return "\n".join(md)


def normalize_array(image: np.ndarray) -> np.ndarray:
    """Any numpy image (gray, (H,W,1), BGRA, float 0..1 / 0..255, uint16) -> uint8 BGR."""
    img = np.asarray(image)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.dtype != np.uint8:
        f = img.astype(np.float64)
        if np.issubdtype(img.dtype, np.floating) and f.size and np.nanmax(f) <= 1.0:
            f = f * 255.0
        elif img.dtype == np.uint16:
            f = f / 257.0
        img = np.clip(np.nan_to_num(f), 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        return (img[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a)).astype(np.uint8)
    return np.ascontiguousarray(img[:, :, :3])


PLANNER_IMAGE_SIDE = 768.0  # the planner sees the page at most this many pixels across
PLANNER_HISTORY = 8  # steps of history shown to the planner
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
        chosen: list[VLMBackend] = []
        for name in names:
            b = self.registry.get(name)
            ok, why = (False, "unknown profile") if b is None else b.is_available()
            if not ok:
                log.warning("diagram VLM %s left out: %s", name, why)
                continue
            if all(b.name != c.name for c in chosen):
                chosen.append(b)
        if not chosen:
            log.warning("none of the diagram VLMs %s can be used: the diagrams are read as default_vlm says", names)
            return
        for agent in ("vlm_analyst", "diagram_check"):
            self.agents[agent].vlm, self.agents[agent].others = chosen[0], chosen[1:]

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
        t0 = time.time()
        self._settings_used: dict[str, dict[str, Any]] = {}
        if isinstance(image, (str, Path)):
            source = source or str(image)
            img = load_image(str(image))
        else:
            img = normalize_array(image)
        ctx = AnalysisContext(config=self.config, original=img, source=source)
        if self.config.orchestrator.step_images:
            ctx.snapshots = []
        self._announce_plan()
        self._run_in_mode(ctx, (mode or self.config.orchestrator.mode).lower())
        self._finalize(ctx)
        ctx.log("orchestrator", f"done in {time.time() - t0:.1f}s", time.time() - t0)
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
                self._run_planner(ctx)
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

    # ---------------------------------------------------------------- planner
    def _default_next(self, ctx: AnalysisContext) -> str | None:
        """What the fixed pipeline would run next (agents that were skipped or failed are not retried)."""
        gave_up = _gave_up(ctx)
        for name in PIPELINE:
            a = self.agents[name]
            if name in gave_up:
                continue
            if a.ready(ctx) and a.can_run() and not all(p in ctx.facts for p in a.provides):
                return name
        if "topology" not in ctx.facts and self.agents["topology"].ready(ctx):
            return "topology"
        return "verifier" if "verifier" not in gave_up and self._verifier_due(ctx) else None

    def _verifier_due(self, ctx: AnalysisContext) -> bool:
        """The verifier can run, is enabled, has not verified the analysis and has rounds left."""
        v = self.agents["verifier"]
        runs = sum(1 for r in ctx.reports if r.agent == "verifier")
        return bool(v.ready(ctx) and v.can_run() and self.config.verifier.enabled and "verified" not in ctx.facts and runs < self.config.verifier.max_rounds)

    def _run_planner(self, ctx: AnalysisContext) -> None:
        """Let the planner VLM choose each step; an impossible or repeated choice falls back to the
        fixed pipeline's next step, and it may finish once the topology is known."""
        history: list[str] = []
        last: list[str] = []
        for _ in range(self.config.orchestrator.max_steps):
            if "stop" in ctx.facts:
                break
            action, params, reason = self._ask_planner(ctx, history)
            if action == "finish":
                if "topology" in ctx.facts:
                    ctx.log("planner", f"finish: {reason}")
                    break
                action = None
            if not self._can_take(ctx, action, last):
                fallback = self._default_next(ctx)
                if action:
                    ctx.log("planner", f"rejected action {action!r}; falling back to {fallback!r}")
                action, params = fallback, {}
                if action is None:
                    break
            params = _allowed_params(action, params)
            if reason:
                ctx.log("planner", f"-> {action} {params or ''}: {reason}")
            rep = self.run_step(ctx, action, **params)
            history.append(f"{action}: {rep.summary}")
            last.append(action)
            if action in ctx.requests:
                ctx.requests.remove(action)

    def _ask_planner(self, ctx: AnalysisContext, history: list[str]) -> tuple[str | None, Any, str]:
        """(action, params, reason) from the planner; nothing when its call fails."""
        prompt = PLANNER_PROMPT.format(
            agents="\n".join(self._agent_lines(ctx)),
            state=ctx.state_summary(),
            history="\n".join(history[-PLANNER_HISTORY:]) or "(nothing yet)",
        )
        try:
            ans = self.planner_vlm.generate_json(prompt, _planner_images(ctx), system=SYSTEM_PROMPT, max_tokens=400)
            return str(ans.get("action", "")).strip(), ans.get("params") or {}, str(ans.get("reason", ""))
        except Exception as e:
            log.warning("planner call failed: %s", e)
            return None, {}, ""

    def _agent_lines(self, ctx: AnalysisContext) -> list[str]:
        """One line per agent for the planner: ready, unavailable or what it still needs, and done."""
        lines = []
        for a in self.agents.values():
            status = "ready" if (a.ready(ctx) and a.can_run()) else ("unavailable" if not a.can_run() else f"needs {list(a.requires)}")
            done = " (done)" if a.provides and all(p in ctx.facts for p in a.provides) else ""
            lines.append(f"- {a.name} [{status}]{done}: {a.description}")
        return lines

    def _can_take(self, ctx: AnalysisContext, action: str | None, last: list[str]) -> bool:
        """The planner's choice is an agent that can run now, has not given up, and was not just run twice."""
        agent = self.agents.get(action or "")
        return not (agent is None or not agent.ready(ctx) or not agent.can_run() or action in _gave_up(ctx) or last[-2:] == [action, action])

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


def _gave_up(ctx: AnalysisContext) -> set[str]:
    """Agents that were skipped or failed once: the planner does not insist on them."""
    return {r.agent for r in ctx.reports if r.skipped}


def _planner_images(ctx: AnalysisContext) -> list[np.ndarray]:
    """The working page, shrunk for the planner (none before preprocessing)."""
    if ctx.prep is None:
        return []
    img = ctx.prep.image
    s = PLANNER_IMAGE_SIDE / max(img.shape[:2])
    if s >= 1:
        return [img]
    return [cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)]


def _allowed_params(action: str, params: Any) -> dict:
    """Only the parameters the planner may set for that agent."""
    allowed = PLANNER_PARAMS.get(action, set())
    return {k: v for k, v in (params or {}).items() if k in allowed} if isinstance(params, dict) else {}


def analyze(image: str | Path | np.ndarray, config: AppConfig | None = None, vlm: str | VLMBackend | None = None, **kw: Any) -> AnalysisResult:
    """One-call convenience API: ``analyze("page.jpg", vlm="ollama:qwen2.5vl:7b")``."""
    config = config or load_config()
    if isinstance(vlm, str):
        config = config.model_copy(update={"default_vlm": vlm})
        return Orchestrator(config, **kw).analyze(image)
    return Orchestrator(config, vlm=vlm, **kw).analyze(image)
