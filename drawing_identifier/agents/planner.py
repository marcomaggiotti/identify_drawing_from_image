"""The planner: a VLM chooses which agent runs next (``orchestrator.mode: planner``).

It is a LangChain tool-using loop over :class:`~drawing_identifier.agents.lc_tools.AgentToolkit`:

1. a LangChain chain asks the VLM for the next step: the prompt template is filled with the tools
   (name, state, settings, description), the analysis so far and the recent history, and sent with
   a small picture of the page; the answer is read into a :class:`PlannerChoice`;
2. the chosen tool is called with the chosen settings (its schema checks them);
3. its result goes into the history the VLM sees next time, until it calls ``finish`` or the
   step budget (``orchestrator.max_steps``) is spent.

Why not a LangChain chat model with native tool calling: the local VLMs (Qwen, SmolVLM through
Transformers or Ollama) answer JSON reliably but do not all support tool calling, so the choice
is asked as JSON and the tools are called here. The tools are the same ones a tool-calling model
would be given.

A choice that cannot be taken (unknown, not ready, a step that already failed, or the same step a
third time in a row) is replaced by the next step of the fixed pipeline, so a confused model
never stalls the analysis.
"""

from __future__ import annotations

import logging
from operator import itemgetter
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnableParallel
from pydantic import BaseModel, Field, ValidationError

from ..prompts import PLANNER_PROMPT, SYSTEM_PROMPT
from .lc_tools import FINISH, AgentToolkit

if TYPE_CHECKING:  # pragma: no cover
    from ..vlm.base import VLMBackend
    from .base import AnalysisContext
    from .orchestrator import Orchestrator

log = logging.getLogger(__name__)

PAGE_SIDE = 768.0  # the planner sees the page at most this many pixels across
HISTORY_LENGTH = 8  # steps of history shown to the planner
SAME_STEP_LIMIT = 2  # the same step at most this many times in a row


class PlannerChoice(BaseModel):
    """The planner's answer: the tool to call, its settings and why."""

    action: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""


NO_CHOICE = PlannerChoice()


class Planner:
    """Runs one analysis by asking ``vlm`` for each next step and calling it as a tool."""

    def __init__(self, orchestrator: "Orchestrator", vlm: "VLMBackend"):
        """Plan the steps of ``orchestrator``'s agents with ``vlm``."""
        self.orchestrator, self.vlm = orchestrator, vlm
        self.chain = self._choice_chain()

    def run(self, ctx: "AnalysisContext") -> None:
        """Choose and run steps until the VLM finishes, nothing is left to run, or the budget is spent."""
        toolkit = AgentToolkit(self.orchestrator, ctx)
        history: list[str] = []
        for _ in range(self.orchestrator.config.orchestrator.max_steps):
            if "stop" in ctx.facts:
                return
            choice = self._ask(toolkit, ctx, history)
            if choice.action == FINISH and toolkit.call(FINISH).text == "finished":
                ctx.log("planner", f"finish: {choice.reason}")
                return
            choice = self._takeable(toolkit, ctx, choice, history)
            if choice is None:
                return
            outcome = toolkit.call(choice.action, choice.params)
            history.append(f"{choice.action}: {outcome.text}")
            _forget_request(ctx, choice.action)

    # ------------------------------------------------------------ asking the VLM
    def _choice_chain(self) -> Runnable:
        """prompt template + page pictures -> VLM (JSON) -> :class:`PlannerChoice`."""
        prompt = PromptTemplate.from_template(PLANNER_PROMPT)
        return (
            RunnableParallel(prompt=prompt, images=itemgetter("images"))
            | RunnableLambda(self._ask_vlm)
            | RunnableLambda(_read_choice)
        )

    def _ask(self, toolkit: AgentToolkit, ctx: "AnalysisContext", history: list[str]) -> PlannerChoice:
        """The VLM's next choice; no choice when the call fails (the pipeline's next step is used)."""
        inputs = {
            "agents": toolkit.catalogue(),
            "state": ctx.state_summary(),
            "history": "\n".join(history[-HISTORY_LENGTH:]) or "(nothing yet)",
            "images": _page_pictures(ctx),
        }
        try:
            return self.chain.invoke(inputs)
        except Exception as e:  # a model that cannot answer must not stop the analysis
            log.warning("planner call failed: %s", e)
            return NO_CHOICE

    def _ask_vlm(self, request: dict[str, Any]) -> Any:
        """Send the filled prompt and the page to the VLM; its JSON answer."""
        return self.vlm.generate_json(request["prompt"].to_string(), request["images"], system=SYSTEM_PROMPT, max_tokens=400)

    # ------------------------------------------------------------ checking the choice
    def _takeable(self, toolkit: AgentToolkit, ctx: "AnalysisContext", choice: PlannerChoice, history: list[str]) -> PlannerChoice | None:
        """The choice when it can be taken now, else the fixed pipeline's next step (logged); None
        when nothing is left to run."""
        if self._can_take(toolkit, ctx, choice.action, history):
            if choice.reason:
                ctx.log("planner", f"-> {choice.action} {choice.params or ''}: {choice.reason}")
            return choice
        fallback = self.orchestrator.next_pipeline_step(ctx)
        if choice.action:
            ctx.log("planner", f"rejected action {choice.action!r}; falling back to {fallback!r}")
        return None if fallback is None else PlannerChoice(action=fallback)

    @staticmethod
    def _can_take(toolkit: AgentToolkit, ctx: "AnalysisContext", action: str, history: list[str]) -> bool:
        """An agent that can run now, did not fail before, and is not asked a third time in a row."""
        recent = [h.split(":", 1)[0] for h in history[-SAME_STEP_LIMIT:]]
        repeated = len(recent) == SAME_STEP_LIMIT and all(a == action for a in recent)
        return action != FINISH and toolkit.refusal(action) is None and action not in ctx.given_up() and not repeated


def _read_choice(answer: Any) -> PlannerChoice:
    """The VLM's JSON as a choice; an answer that is not one is no choice."""
    if not isinstance(answer, dict):
        return NO_CHOICE
    try:
        choice = PlannerChoice.model_validate({k: answer.get(k) or default for k, default in (("action", ""), ("params", {}), ("reason", ""))})
    except ValidationError:
        return NO_CHOICE
    return choice.model_copy(update={"action": choice.action.strip()})


def _page_pictures(ctx: "AnalysisContext") -> list[np.ndarray]:
    """The working page, shrunk for the planner (none before preprocessing)."""
    if ctx.prep is None:
        return []
    image = ctx.prep.image
    scale = PAGE_SIDE / max(image.shape[:2])
    if scale >= 1:
        return [image]
    size = (int(image.shape[1] * scale), int(image.shape[0] * scale))
    return [cv2.resize(image, size, interpolation=cv2.INTER_AREA)]


def _forget_request(ctx: "AnalysisContext", action: str) -> None:
    """A step the verifier asked to re-run has now run: the request is met."""
    if action in ctx.requests:
        ctx.requests.remove(action)
