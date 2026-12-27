"""Agent abstraction and the shared blackboard (AnalysisContext)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from .. import progress
from ..config import AppConfig
from ..schema import DiagramGraph, TraceEvent
from ..vision.preprocess import Preprocessed
from ..vlm.base import VLMBackend

log = logging.getLogger(__name__)


@dataclass
class AgentReport:
    """What one run of an agent says about itself: a line for people (``summary``), the key numbers
    for the code (``data``), whether it really ran (``skipped``: no VLM, a failure, nothing to do)
    and how long it took. The results themselves are on the blackboard."""

    agent: str
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    skipped: bool = False
    seconds: float = 0.0


@dataclass
class AnalysisContext:
    """Blackboard shared by all agents for one image."""

    config: AppConfig
    original: np.ndarray
    source: str | None = None
    prep: Preprocessed | None = None
    graph: DiagramGraph = field(default_factory=DiagramGraph)
    facts: set[str] = field(default_factory=set)
    text_height: float | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)
    feedback: list[dict] = field(default_factory=list)
    reports: list[AgentReport] = field(default_factory=list)
    requests: list[str] = field(default_factory=list)  # agents another agent asked to re-run
    step: int = 0
    snapshots: list[dict] | None = None  # pictures after every step (orchestrator.step_images); None = off
    parts: list[Any] = field(default_factory=list)  # one picture per diagram, cut out by `separate` (agents/parts.py)

    @property
    def image(self) -> np.ndarray:
        """The working image the steps see: after ``separate``, the diagrams only on white paper."""
        return self.prep.image if self.prep is not None else self.original

    @property
    def page_image(self) -> np.ndarray:
        """The whole working page, prose included (the text steps and the page views)."""
        return self.prep.page_image if self.prep is not None else self.original

    @property
    def sw(self) -> float:
        """The pen's stroke width in pixels (2 before preprocessing measured it); most thresholds scale with it."""
        return self.prep.stroke_width if self.prep is not None else 2.0

    @property
    def th(self) -> float:
        """The typical height of a line of writing: measured by the text layout, else six stroke widths."""
        return self.text_height or max(10.0, 6 * self.sw)

    def diagram_picture(self, d: dict) -> np.ndarray:
        """The picture of the diagram ``d`` (an entry of ``graph.diagrams``): the one ``separate`` cut
        out for it (only its own ink), else the working image inside its box."""
        part = next((p for p in self.parts if p.id == d["id"] and list(p.box) == [int(v) for v in d["bbox"]]), None)
        if part is not None:
            return part.image
        h, w = self.image.shape[:2]
        x0, y0, x1, y1 = (int(round(v)) for v in d["bbox"])
        return self.image[max(0, y0):min(h, y1), max(0, x0):min(w, x1)].copy()

    def diagram_pictures(self) -> dict[str, np.ndarray]:
        """Every diagram's picture by its id (:meth:`diagram_picture`)."""
        return {d["id"]: self.diagram_picture(d) for d in self.graph.diagrams}

    def given_up(self) -> set[str]:
        """The agents that were skipped or failed in this analysis (not worth asking again)."""
        return {r.agent for r in self.reports if r.skipped}

    def log(self, agent: str, message: str, seconds: float = 0.0, **data: Any) -> None:
        """Add a line to the trace (the agent trace under the result and ``graph.trace``)."""
        self.graph.trace.append(TraceEvent(step=self.step, agent=agent, message=message, data=data, seconds=round(seconds, 3)))

    def state_summary(self) -> str:
        """A few lines on what the analysis has found so far, for the planner VLM's prompt."""
        g = self.graph
        st = g.stats()
        lines = [
            f"facts: {sorted(self.facts)}",
            f"image: {g.image.width}x{g.image.height}, rotation {g.image.rotation}",
            f"shapes: {st['shapes']} {st['shape_types']}, max depth {st['max_depth']}",
            f"connections: {st['connections']}, texts: {st['texts']} ({st['texts_read']} transcribed), relations: {st['relations']}",
        ]
        if g.page:
            mix = ", ".join(f"{k} {v:.0%}" for k, v in g.page["contents"].items() if v >= 0.01)
            lines.insert(2, f"page: {mix}; {len(g.page.get('diagram_regions', []))} diagram region(s)")
        low = [s.id for s in g.shapes if s.confidence < 0.6]
        if low:
            lines.append(f"low-confidence shapes: {low[:15]}")
        if self.feedback:
            last = self.feedback[-1]
            lines.append(f"last verifier: complete={last.get('is_complete')} issues={last.get('issues', [])[:5]}")
        if self.requests:
            lines.append(f"re-run requested: {self.requests}")
        return "\n".join(lines)


class Agent:
    """One specialised step. Agents read and write the blackboard; they never call each other."""

    name: ClassVar[str] = "agent"
    description: ClassVar[str] = ""
    requires: ClassVar[tuple[str, ...]] = ()
    provides: ClassVar[tuple[str, ...]] = ()
    uses_vlm: ClassVar[bool] = False
    needs_vlm: ClassVar[bool] = False  # cannot do anything useful without one
    # facts produced by later agents that become stale when this agent changes the blackboard
    invalidates: ClassVar[tuple[str, ...]] = ()

    def __init__(self, config: AppConfig, vlm: VLMBackend | None = None):
        """An agent working with ``config``'s settings and ``vlm`` (None: classical methods only)."""
        self.config = config
        self.vlm = vlm

    def ready(self, ctx: AnalysisContext) -> bool:
        """Everything this agent needs is on the blackboard, and the analysis was not stopped."""
        return all(r in ctx.facts for r in self.requires) and "stop" not in ctx.facts

    def can_run(self) -> bool:
        """False for an agent that needs a VLM when it has none."""
        return not (self.needs_vlm and self.vlm is None)

    def __call__(self, ctx: AnalysisContext, **params: Any) -> AgentReport:
        """Run the agent on the shared context and record what happened. Emits the start/end progress events,
        skips a VLM agent when no VLM is configured, turns an exception into a 'failed' report so one agent
        cannot stop the analysis, then stores the report, the trace entry and (when asked) the picture of the
        page after this step."""
        t0 = time.time()
        progress.emit("agent_start", agent=self.name, uses_vlm=self.vlm is not None)
        if not self.can_run():
            rep = AgentReport(self.name, "skipped: no VLM configured", skipped=True)
        else:
            try:
                rep = self.run(ctx, **params)
            except Exception as e:  # one misbehaving agent (or VLM answer) must not abort the analysis
                log.exception("agent %s failed", self.name)
                rep = AgentReport(self.name, f"failed: {e.__class__.__name__}: {e}"[:300], skipped=True)
        rep.seconds = time.time() - t0
        progress.emit("agent_end", agent=self.name, seconds=rep.seconds, summary=rep.summary)
        ctx.reports.append(rep)
        ctx.log(self.name, rep.summary, rep.seconds, **{k: v for k, v in rep.data.items() if _jsonable(v)})
        if ctx.snapshots is not None:
            self._snapshot(ctx, rep)
        if not rep.skipped:
            stale = rep.data.get("invalidates")
            ctx.facts -= set(self.invalidates if stale is None else stale)
            ctx.facts.update(self.provides)
        return rep

    def _snapshot(self, ctx: AnalysisContext, rep: AgentReport) -> None:
        """Record the page after this step for the notebook view (never breaks the analysis)."""
        from ..export.steps import snapshot

        from ..export.diagram_cards import cards_for

        img, cards = None, []
        if not rep.skipped:
            try:
                img = snapshot(self.name, ctx)
                cards = cards_for(self.name, ctx)  # one card per diagram: its own picture and bullet points
            except Exception:
                log.debug("no snapshot for %s", self.name, exc_info=True)
        data = {k: v for k, v in rep.data.items() if k in ("egif", "fol")}
        from ..export.step_notes import step_points

        cell = {
            "agent": self.name, "summary": rep.summary, "points": step_points(self.name, ctx, rep),  # what the step did, as bullets
            "seconds": rep.seconds, "skipped": rep.skipped, "data": data, "image": img, "cards": cards,
        }
        ctx.snapshots.append(cell)
        # the UI's live notebook shows the cell right away (and its Diagrams tab the diagrams found so far)
        progress.emit("step_done", cell=cell, context=ctx)

    def run(self, ctx: AnalysisContext, **params: Any) -> AgentReport:  # pragma: no cover - abstract
        """The agent's own work on the blackboard; each agent implements it and returns its report."""
        raise NotImplementedError

    def describe(self) -> str:
        """One line for people: the agent, what it does, and the VLM it uses."""
        vlm = f" [VLM: {self.vlm.name}]" if self.vlm else (" [no VLM]" if self.uses_vlm else "")
        return f"{self.name}: {self.description}{vlm}"


def _jsonable(v: Any) -> bool:
    """Whether a report value can go into the JSON trace as it is."""
    return isinstance(v, (str, int, float, bool, type(None), list, dict, tuple))
