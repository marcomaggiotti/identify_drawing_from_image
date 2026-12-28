"""Step by step: under the Analyse button, one button per step of the analysis, run in the order
the person clicks, to try sequences empirically.

How it works:

- The first click starts a *step session* for the uploaded image: an
  :class:`~drawing_identifier.agents.base.AnalysisContext` (the blackboard every step reads and
  writes) and an :class:`~drawing_identifier.agents.Orchestrator` built with the Analyse tab's
  current settings. The session is kept in a ``gr.State`` of the browser tab, so the next click
  goes on from where the last one ended.
- Each step button calls that agent's LangChain tool
  (:class:`~drawing_identifier.agents.lc_tools.AgentToolkit`, the same tools the planner calls) on
  the session's context. A step whose inputs are not there yet (e.g. *shapes* before *preprocess*)
  is refused with the tool's message naming what to run first; a step already done can be run
  again (preprocessing is done once).
- While the step runs, the Steps notebook shows the steps done so far and the running one; the
  Stop button stops it. After it, every result view shows the analysis as it is now.
- The buttons show the state of each step: ✓ done, ▶ ready, · waiting for another step,
  ⊘ unavailable (it needs a VLM and none is chosen).
- **Finish** does what the full analysis does at the end (final nesting, tidy ids, the readings
  built on them). **Start over** forgets the session; so does uploading another image or
  changing a setting that rebuilds the agents (the next click then starts a new session).
- **The diagram rectangles**: after any analysis (full or step by step) the table lists the
  rectangles triage found, D1, D2… with their top-left corner, width and height in pixels of the
  working page (the page the Steps notebook shows). Change a value, add a row or delete one, then
  **Re-run triage with these rectangles**: triage takes them as they are instead of looking for
  the diagrams, and (when ticked) the steps after it run again on the new rectangles: the ones
  this session had run, or the whole analysis after triage when there was no session yet.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

# the steps, in the default workflow's order (each once), then the verifier
STEPS = tuple(dict.fromkeys(
    ["preprocess", "triage", "separate", "shapes", "connections", "text_layout", "topology", "diagrams",
     "vlm_analyst", "text_reader", "eg", "diagram_check", "text_blocks", "verifier"]
))
PER_ROW = 3

REGION_HEADERS = ["diagram", "x", "y", "width", "height"]
REGIONS_HELP = (
    "**Diagram rectangles found by triage** (pixels of the working page, top-left corner, then size). Edit a "
    "value, add a row for a diagram triage missed or delete a wrong one, then re-run triage with them."
)

HELP = (
    "Run the analysis **one step at a time, in the order you choose**: each click runs that step on the "
    "result of the steps before. ✓ done · ▶ ready · · needs another step first · ⊘ needs a VLM. "
    "**Finish** tidies the result as the full analysis does at the end; **Start over** begins again "
    "(also automatic for a new image or new settings)."
)


@dataclass
class StepSession:
    """The step-by-step analysis of one image: its blackboard, the orchestrator that made the
    agents, their LangChain tools, and what it was made from (to know when a click must start a
    new session)."""

    orchestrator: Any
    context: Any
    toolkit: Any
    image: str
    settings_key: str
    finished: bool = False
    order: list[str] = field(default_factory=list)  # the steps run, in the order clicked
    id: str = field(default_factory=lambda: uuid4().hex)  # tells this analysis from the others, as LiveRun.id does


def build_stepwise(gr) -> Any:
    """Lay out the panel (inside the Analyse tab's left column, under Analyse); returns its components."""
    from .ui_components import Components

    with gr.Accordion("Step by step (choose the order yourself)", open=True):
        gr.Markdown(HELP)
        buttons = []
        for i in range(0, len(STEPS), PER_ROW):
            with gr.Row():
                for name in STEPS[i : i + PER_ROW]:
                    buttons.append(gr.Button(_label(name, None), size="sm", variant="secondary", min_width=60))
        with gr.Row():
            finish = gr.Button("✔ Finish", size="sm", variant="primary")
            reset = gr.Button("↺ Start over", size="sm", variant="stop")
        status = gr.Markdown("*No step run yet.*")
        gr.Markdown(REGIONS_HELP)
        regions = gr.Dataframe(
            headers=REGION_HEADERS, datatype=["str", "number", "number", "number", "number"], type="array",
            row_count=(1, "dynamic"), col_count=(len(REGION_HEADERS), "fixed"), interactive=True, label="Diagram rectangles",
        )
        with gr.Row():
            rerun = gr.Button("↻ Re-run triage with these rectangles", size="sm", variant="primary")
            rerun_next = gr.Checkbox(True, label="then re-run the steps after triage")
    return Components(buttons=buttons, finish=finish, reset=reset, status=status, session=gr.State(None),
                      regions=regions, rerun=rerun, rerun_next=rerun_next)


def connect_stepwise(gr, config_path: str | None, panel, controls, views, workflow) -> None:
    """Wire the step buttons, Finish and Start over. Each reads the same inputs as Analyse."""
    inputs = [panel.session, *controls.settings(), workflow, *controls.agent_dd]
    outputs = [panel.session, *panel.buttons, panel.status, *views.outputs(), views.tabs]
    busy = [controls.go, controls.stop, *panel.buttons, panel.finish]

    def buttons(running: bool):
        """While a step runs: Stop on, Analyse and the step buttons off (one thing at a time)."""
        return lambda: (gr.update(interactive=not running), gr.update(interactive=running),
                        *[gr.update(interactive=not running) for _ in range(len(STEPS) + 1)])

    for name, button in zip(STEPS, panel.buttons):
        button.click(buttons(True), None, busy, queue=False).then(
            _step_handler(gr, config_path, name), inputs, outputs, show_progress_on=[views.overlay, views.text_img]
        ).then(buttons(False), None, busy, queue=False)
    rerun_inputs = [panel.session, panel.regions, panel.rerun_next, *controls.settings(), workflow, *controls.agent_dd]
    panel.rerun.click(buttons(True), None, busy, queue=False).then(
        _rerun_handler(gr, config_path), rerun_inputs, outputs, show_progress_on=[views.overlay, views.text_img]
    ).then(buttons(False), None, busy, queue=False)
    # every analysis on screen (full or step by step) fills the table with its triage rectangles
    views.shown.change(lambda shown: region_rows(None if shown is None else shown.graph), views.shown, panel.regions, queue=False)
    panel.finish.click(_finish_handler(gr, config_path), inputs, outputs)
    panel.reset.click(lambda: (None, *[gr.update(value=_label(n, None)) for n in STEPS], "*Started over: no step run yet.*"),
                      None, [panel.session, *panel.buttons, panel.status], queue=False)


# ---------------------------------------------------------------------------- handlers
def _step_handler(gr, config_path: str | None, name: str):
    """The handler of one step button: run step ``name`` on the session (made first when needed),
    showing the notebook while it runs, then every view."""

    def run(request, session, *values, progress=gr.Progress()):
        """Run the step; a generator so the notebook shows the running step and Stop can end it."""
        from .ui import _AnalyseChoices, _InvalidWorkflow, _registered
        from .ui_live import LiveRun
        from .ui_progress import ProgressTracker

        choices = _AnalyseChoices.from_values(values)
        if choices.image is None:
            gr.Warning("Upload an image first.")
            yield _unchanged(gr, session)
            return
        try:
            session, fresh = _session_for(config_path, session, choices)
        except _InvalidWorkflow as e:
            gr.Warning(f"The workflow in the Workflow tab is invalid: {e}")
            yield _unchanged(gr, session)
            return
        refusal = session.toolkit.refusal(name)
        if refusal:
            gr.Warning(f"{refusal}.")  # e.g. "shapes needs preprocessed first: run preprocess."
            yield _unchanged(gr, session)
            return
        live = LiveRun(ProgressTracker(progress, f"Step {name}")).start(lambda: session.toolkit.call(name))
        with _registered(request, live):
            yield _running(gr, session, live, fresh)
            for _ in live.changes():
                yield _running(gr, session, live, fresh)
        session.order.append(name)
        session.finished = False
        if live.error is not None:
            gr.Warning(f"{name} failed: {live.error}")
        note = "⏹ Stopped: the step was abandoned, its result may be partial." if (live.stopped or not live.done) else ""
        yield _after(gr, session, note)

    run.__annotations__["request"] = gr.Request
    return run


def _finish_handler(gr, config_path: str | None):
    """The Finish button's handler: the full analysis's last stage on the session, then every view."""

    def finish(session, *values):
        """Final nesting, tidy ids, the readings built on them; save to the database when asked."""
        from .ui import _AnalyseChoices, _save_to_database

        if session is None or session.context.prep is None:
            gr.Warning("Run at least the preprocess step first.")
            return _unchanged(gr, session)
        result = session.orchestrator.finish(session.context)
        session.finished = True
        choices = _AnalyseChoices.from_values(values)
        note = _save_to_database(session.orchestrator.config, result, choices.image) if choices.save_db else ""
        return _after(gr, session, note + "✔ Finished: the result is tidied as at the end of a full analysis.")

    return finish


def _rerun_handler(gr, config_path: str | None):
    """The handler of **Re-run triage with these rectangles**: triage with the table's rectangles,
    then (when asked) the steps after it, all in one run the Stop button can end."""

    def rerun(request, session, rows, then_next, *values, progress=gr.Progress()):
        """A generator, as a step button's handler: the notebook while it runs, every view after."""
        from .ui import _AnalyseChoices, _InvalidWorkflow, _registered
        from .ui_live import LiveRun
        from .ui_progress import ProgressTracker

        choices = _AnalyseChoices.from_values(values)
        if choices.image is None:
            gr.Warning("Upload an image first.")
            yield _unchanged(gr, session)
            return
        rects, bad = regions_from_rows(rows)
        if bad:
            gr.Warning(f"Row(s) {', '.join(map(str, bad))} left out: x, y, width and height must be numbers, the size above 0.")
        try:
            session, fresh = _session_for(config_path, session, choices)
        except _InvalidWorkflow as e:
            gr.Warning(f"The workflow in the Workflow tab is invalid: {e}")
            yield _unchanged(gr, session)
            return
        plan = rerun_plan(session, bool(then_next))
        before = len(session.order)
        live = LiveRun(ProgressTracker(progress, "Re-run from triage")).start(lambda: _run_plan(session, plan, rects))
        with _registered(request, live):
            yield _running(gr, session, live, fresh)
            for _ in live.changes():
                yield _running(gr, session, live, fresh)
        session.finished = False
        if live.error is not None:
            gr.Warning(f"The re-run failed: {live.error}")
        yield _after(gr, session, _rerun_note(len(rects), session.order[before:], live.stopped or not live.done))

    rerun.__annotations__["request"] = gr.Request
    return rerun


def _rerun_note(n_rects: int, ran: list[str], stopped: bool) -> str:
    """What the re-run did, for the status line: the rectangles used and the steps run after triage
    (those that could not run, e.g. without a VLM, are not named)."""
    if stopped:
        return "⏹ Stopped: the re-run was abandoned, its result may be partial."
    after = ran[ran.index("triage") + 1 :] if "triage" in ran else []
    return f"↻ Triage re-run with {n_rects} rectangle(s) of yours" + (f", then {', '.join(after)}" if after else "") + "."


def rerun_plan(session: StepSession, then_next: bool) -> list[str]:
    """The steps to run for a re-run of triage: preprocess first when the session has not done it,
    triage, then (``then_next``) the steps after triage again: those the session had done, in the
    usual order, or, when it had done none of them, the whole analysis after triage (without the
    verifier, which only checks)."""
    done = [n for n in STEPS[STEPS.index("triage") + 1 :] if session.toolkit.state(n) == "done"]
    after = done or [n for n in STEPS[STEPS.index("triage") + 1 :] if n != "verifier"]
    first = [] if "preprocessed" in session.context.facts else ["preprocess"]
    return [*first, "triage", *(after if then_next else [])]


def _run_plan(session: StepSession, plan: list[str], rects: list[list[int]]) -> None:
    """Run the plan's steps in turn on the session; a step that cannot run (no VLM, the run was
    stopped) is passed over."""
    for name in plan:
        if session.toolkit.refusal(name):
            continue
        session.toolkit.call(name, {"regions": rects} if name == "triage" else None)
        session.order.append(name)


def region_rows(graph) -> list[list]:
    """The table's rows for a graph: one per triage rectangle (diagram, x, y, width, height)."""
    from .agents.perception import region_table

    regions = ((graph.page or {}).get("diagram_regions") or []) if graph is not None else []
    return [[r["id"], r["x"], r["y"], r["width"], r["height"]] for r in region_table(regions)] or [["", None, None, None, None]]


def regions_from_rows(rows) -> tuple[list[list[int]], list[int]]:
    """The rectangles ``[x0, y0, x1, y1]`` of the table's rows, and the numbers (from 1) of the
    rows left out because a value is missing or not a number, or the size is not positive. Empty
    rows are ignored without a word."""
    rects, bad = [], []
    for i, row in enumerate(rows or [], 1):
        cells = list(row)[1:5] if row is not None else []
        if all(c in (None, "") for c in cells):
            continue
        try:
            x, y, w, h = (float(c) for c in cells)
        except (TypeError, ValueError):
            bad.append(i)
            continue
        if w <= 0 or h <= 0:
            bad.append(i)
            continue
        rects.append([int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))])
    return rects, bad


# ---------------------------------------------------------------------------- the session
def _session_for(config_path: str | None, session: StepSession | None, choices) -> tuple[StepSession, bool]:
    """The session to run on: the current one, or a new one when there is none, the image changed
    or the settings changed (the agents are built from them). Returns it and whether it is new."""
    from pathlib import Path

    from .agents import Orchestrator
    from .agents.lc_tools import AgentToolkit
    from .ui import _analysis_config, _upload_bgr

    cfg = _analysis_config(config_path, choices)
    key = json.dumps(choices.overrides(None) | {"workflow": choices.workflow}, sort_keys=True, default=str)
    if session is not None and session.image == choices.image and session.settings_key == key:
        return session, False
    orchestrator = Orchestrator(cfg)
    ctx = orchestrator.new_context(_upload_bgr(choices.image), source=Path(str(choices.image)).name)
    return StepSession(orchestrator, ctx, AgentToolkit(orchestrator, ctx), choices.image, key), True


STATE_MARKS = {"done": "✓ ", "ready": "▶ ", "waiting": "· ", "unavailable": "⊘ "}


def _state(session: StepSession | None, name: str) -> str | None:
    """``done``, ``ready``, ``waiting`` or ``unavailable`` for a step of the session (None without one)."""
    return None if session is None else session.toolkit.state(name)


def _label(name: str, state: str | None) -> str:
    """A step button's text: the step with its state's mark."""
    return f"{STATE_MARKS.get(state, '')}{name}"


def _buttons(gr, session: StepSession | None) -> list:
    """The step buttons' labels and colours for the session."""
    out = []
    for n in STEPS:
        s = _state(session, n)
        out.append(gr.update(value=_label(n, s), variant="primary" if s == "ready" else "secondary"))
    return out


def _status(session: StepSession | None, note: str = "") -> str:
    """What has been run, in order, and the facts on the blackboard."""
    if session is None:
        return "*No step run yet.*"
    order = " → ".join(f"`{n}`" for n in session.order) or "nothing yet"
    facts = ", ".join(sorted(session.context.facts)) or "none"
    done = " (finished)" if session.finished else ""
    return (f"{note}\n\n" if note else "") + f"**Steps run{done}:** {order}\n\n**Available:** {facts}"


def _result(session: StepSession):
    """The session as an analysis result (what the full analysis returns)."""
    from .agents.result import AnalysisResult

    return AnalysisResult(session.context.graph, session.context)


# ---------------------------------------------------------------------------- what the handlers show
def _unchanged(gr, session) -> tuple:
    """Outputs that change nothing but the session (kept as it was)."""
    from .ui import _ResultViews

    return (session, *[gr.skip()] * len(STEPS), gr.skip(), *[gr.skip()] * len(_ResultViews.OUTPUTS), gr.skip())


def _running(gr, session: StepSession, live, fresh: bool) -> tuple:
    """While a step runs: the notebook with the steps done so far and the running one; the Steps
    tab is brought to the front when a new session starts."""
    from .export.steps import steps_html
    from .ui import _ResultViews
    from .ui_pictures import pictures_of

    out = [gr.skip()] * len(_ResultViews.OUTPUTS)
    _, running, detail = live.snapshot()
    out[_ResultViews.OUTPUTS.index("steps")] = steps_html(
        list(session.context.snapshots or []), "The page after every step (step by step)", running=running or True, detail=detail,
        pictures=pictures_of(session.id),
    )
    return (session, *_buttons(gr, session), _status(session), *out, gr.Tabs(selected="steps") if fresh else gr.skip())


def _after(gr, session: StepSession, note: str = "") -> tuple:
    """After a step: every view as the analysis is now (only the notebook when the views cannot be
    made yet, e.g. right after preprocessing)."""
    from .export.steps import steps_html
    from .ui import _ResultViews, _analysis_markdown, _views_of
    from .ui_pictures import pictures_of

    title, pictures = "The page after every step (step by step)", pictures_of(session.id)
    try:
        res = _result(session)
        views = list(_views_of(
            gr, res, _analysis_markdown(res), bool(session.orchestrator.config.diagrams.enabled), session.image, session.id,
        ))
        views[_ResultViews.OUTPUTS.index("steps")] = steps_html(session.context.snapshots or [], title, note=note or None, pictures=pictures)
    except Exception:  # an early state some view cannot show yet: the notebook is enough
        views = [gr.skip()] * len(_ResultViews.OUTPUTS)
        views[_ResultViews.OUTPUTS.index("steps")] = steps_html(session.context.snapshots or [], title, note=note or None, pictures=pictures)
    return (session, *_buttons(gr, session), _status(session, note), *views, gr.skip())
