"""Every agent as a LangChain tool, so a model (the planner) or a person (the Step by step buttons)
runs the steps through one interface.

Why LangChain here:

* A LangChain ``StructuredTool`` is a step with a name, a description and a **typed argument
  schema** (pydantic). The schema is what a model is shown to choose a step and its settings, and
  what checks the settings before the step runs: an unknown value (``mode: "bogus"``) is refused
  instead of reaching the image code.
* The tools are standard: the same list can be bound to any LangChain chat model that calls tools
  natively (``model.bind_tools(toolkit.tools)``), shown in LangSmith traces, or used by a LangGraph
  ``ToolNode``, without writing that plumbing.
* Each call returns a ``ToolMessage``: the text the model reads (the agent's summary) and, as its
  artifact, the :class:`~drawing_identifier.agents.base.AgentReport` the code reads.

What stays outside LangChain: the agents' own work (computer vision and the VLM calls) and the
shared blackboard (:class:`~drawing_identifier.agents.base.AnalysisContext`). A tool only decides
*whether* its agent may run now and *with which settings*, then hands over to
``Orchestrator.run_step``.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.tools import StructuredTool, ToolException
from pydantic import BaseModel, Field, ValidationError, create_model

if TYPE_CHECKING:  # pragma: no cover
    from .base import AgentReport, AnalysisContext
    from .orchestrator import Orchestrator

log = logging.getLogger(__name__)

FINISH = "finish"

# The settings each agent accepts when it is called as a tool, typed for the schema. A model only
# ever sees and sets these; anything else stays with the config and the workflow's node settings.
TOOL_ARGS: dict[str, dict[str, tuple[Any, Any]]] = {
    "shapes": {
        "mode": (Literal["replace", "merge"] | None, Field(None, description="replace the shapes, or merge with the ones found earlier")),
        "relax": (bool | None, Field(None, description="true: lower thresholds, finds more shapes, less precisely")),
        "min_shape_scale": (float | None, Field(None, gt=0, description="smallest shape, in stroke widths")),
        "fit_threshold": (float | None, Field(None, gt=0, le=1, description="how well an outline must fit a regular shape (0-1)")),
        "gap_close_scale": (float | None, Field(None, ge=0, description="pen gaps to close, in stroke widths")),
    },
    "triage": {
        "regions": (list[list[float]] | None, Field(None, description="diagram rectangles [x0, y0, x1, y1] in page pixels, used instead of finding them")),
    },
    "text_reader": {
        "force": (bool | None, Field(None, description="re-read texts that already have a reading")),
        "ids": (list[str] | None, Field(None, description="read only these text ids, e.g. ['T3', 'T7']")),
    },
    "eg": {"force": (bool | None, Field(None, description="read the page as an existential graph even without a cut"))},
}


@dataclass(frozen=True)
class ToolOutcome:
    """What one tool call gave: whether its agent ran, the text a model reads, and the agent's
    report (None when the call was refused before the agent ran)."""

    ran: bool
    text: str
    report: "AgentReport | None" = None


class AgentToolkit:
    """The agents of an orchestrator as LangChain tools working on one analysis (``context``).

    ``tools`` lists them (one per agent, plus ``finish`` for a planner), ``call`` runs one by name
    with its arguments, ``refusal`` says why a tool cannot run now, ``catalogue`` describes them all
    with their state for a model's prompt.
    """

    def __init__(self, orchestrator: "Orchestrator", context: "AnalysisContext"):
        """Make the tools of ``orchestrator``'s agents, for the analysis on ``context``."""
        self.orchestrator, self.context = orchestrator, context
        self._call_ids = itertools.count(1)
        self.tools: list[StructuredTool] = [self._agent_tool(name) for name in orchestrator.agents]
        self.tools.append(self._finish_tool())
        self._by_name = {t.name: t for t in self.tools}

    # ------------------------------------------------------------ using the tools
    def call(self, name: str, args: dict[str, Any] | None = None) -> ToolOutcome:
        """Run the tool ``name`` the way a LangChain agent does (a tool call in, a ``ToolMessage``
        out). Settings the tool does not know are dropped; settings it cannot accept are reported
        and the step runs with its defaults, so one wrong value does not cost the step."""
        tool = self._by_name.get(name)
        if tool is None:
            return ToolOutcome(False, f"unknown tool {name!r}")
        message = tool.invoke({"name": name, "args": self._usable_args(tool, args or {}), "id": f"call-{next(self._call_ids)}", "type": "tool_call"})
        report = message.artifact
        return ToolOutcome(message.status != "error" and report is not None, str(message.content), report)

    def refusal(self, name: str) -> str | None:
        """Why the agent ``name`` cannot run now (what it needs first, no VLM, unknown), or None."""
        agent = self.orchestrator.agents.get(name)
        if agent is None:
            return f"unknown step {name!r}"
        if not agent.can_run():
            return f"{name} needs a VLM, and none is configured"
        missing = [fact for fact in agent.requires if fact not in self.context.facts]
        if missing:
            return f"{name} needs {', '.join(missing)} first: run {', '.join(self._providers_of(missing))}"
        if "stop" in self.context.facts:
            return "the analysis was stopped"
        return None

    def state(self, name: str) -> str:
        """``done`` (its results are on the blackboard), ``ready``, ``waiting`` or ``unavailable``."""
        agent = self.orchestrator.agents[name]
        if not agent.can_run():
            return "unavailable"
        if agent.provides and set(agent.provides) <= self.context.facts:
            return "done"
        return "ready" if agent.ready(self.context) else "waiting"

    def catalogue(self) -> str:
        """One line per tool for a model's prompt: its name, state, settings and what it does."""
        lines = []
        for tool in self.tools:
            state = "ready" if tool.name == FINISH else self.state(tool.name)
            settings = f" settings: {', '.join(tool.args)}." if tool.args else ""
            lines.append(f"- {tool.name} [{state}]: {tool.description}{settings}")
        return "\n".join(lines)

    # ------------------------------------------------------------ making the tools
    def _agent_tool(self, name: str) -> StructuredTool:
        """The tool of one agent: its description, typed settings, and a function that runs it."""
        agent = self.orchestrator.agents[name]

        def run_agent(**settings: Any) -> tuple[str, "AgentReport"]:
            """Run the agent when it can run now; the summary for the model, the report as artifact."""
            why_not = self.refusal(name)
            if why_not:
                raise ToolException(why_not)
            report = self.orchestrator.run_step(self.context, name, **{k: v for k, v in settings.items() if v is not None})
            return report.summary, report

        return StructuredTool.from_function(
            func=run_agent,
            name=name,
            description=agent.description or name,
            args_schema=_args_schema(name),
            response_format="content_and_artifact",
            handle_tool_error=True,  # a refusal becomes an error message the model reads, not an exception
        )

    def _finish_tool(self) -> StructuredTool:
        """The planner's way to say the analysis is complete (allowed once the nesting is known)."""

        def finish() -> tuple[str, None]:
            """Accept the end only when the topology (what is inside what) has been computed."""
            if "topology" not in self.context.facts:
                raise ToolException("too early to finish: the topology is not known yet")
            return "finished", None

        return StructuredTool.from_function(
            func=finish, name=FINISH, description="End the analysis: everything is found and checked.",
            args_schema=_args_schema(FINISH), response_format="content_and_artifact", handle_tool_error=True,
        )

    # ------------------------------------------------------------ helpers
    def _usable_args(self, tool: StructuredTool, args: dict[str, Any]) -> dict[str, Any]:
        """The arguments the tool knows and accepts; all dropped (defaults) when any is invalid."""
        known = {k: v for k, v in args.items() if k in tool.args}
        try:
            tool.args_schema.model_validate(known)
        except ValidationError as e:
            log.info("tool %s: settings %s refused (%s); running with its defaults", tool.name, known, e.errors()[0]["msg"])
            return {}
        return known

    def _providers_of(self, facts: list[str]) -> list[str]:
        """The agents that put these facts on the blackboard (to say which step to run first)."""
        names = [n for n, a in self.orchestrator.agents.items() if set(a.provides) & set(facts)]
        return names or facts


def _args_schema(name: str) -> type[BaseModel]:
    """The pydantic schema of a tool's settings (an empty one for an agent that takes none)."""
    fields = TOOL_ARGS.get(name, {})
    return create_model(f"{name.title().replace('_', '')}Settings", **fields)
