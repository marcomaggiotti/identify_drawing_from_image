"""Step by step: under the Analyse button, one button per step of the analysis, run in the order
the person clicks, to try sequences empirically.

How it works:

- The first click starts a *step session* for the uploaded image: an
  :class:`~drawing_identifier.agents.base.AnalysisContext` (the blackboard every step reads and
  writes) and an :class:`~drawing_identifier.agents.Orchestrator` built with the Analyse tab's
  current settings. The session is kept in a ``gr.State`` of the browser tab, so the next click
  goes on from where the last one ended.
- Each step button runs that one agent (``Orchestrator.run_step``) on the session's context. A
  step whose inputs are not there yet (e.g. *shapes* before *preprocess*) is refused with a
  message naming what it needs; a step already done can be run again (preprocessing is done once).
- While the step runs, the Steps notebook shows the steps done so far and the running one; the
  Stop button stops it. After it, every result view shows the analysis as it is now.
- The buttons show the state of each step: ✓ done, ▶ ready, · waiting for another step.
- **Finish** does what the full analysis does at the end (final nesting, tidy ids, the readings
  built on them). **Start over** forgets the session; so does uploading another image or
  changing a setting that rebuilds the agents (the next click then starts a new session).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

# the steps, in the default workflow's order (each once), then the verifier
STEPS = tuple(dict.fromkeys(
    ["preprocess", "triage", "separate", "shapes", "connections", "text_layout", "topology", "diagrams",
     "vlm_analyst", "text_reader", "eg", "diagram_check", "text_blocks", "verifier"]
))
PER_ROW = 3

HELP = (
    "Run the analysis **one step at a time, in the order you choose**: each click runs that step on the "
    "result of the steps before. ✓ done · ▶ ready · · needs another step first. "
    "**Finish** tidies the result as the full analysis does at the end; **Start over** begins again "
    "(also automatic for a new image or new settings)."
)


@dataclass
class StepSession:
    """The step-by-step analysis of one image: its blackboard, the orchestrator that runs the steps,
    and what it was made from (to know when a click must start a new session)."""

    orchestrator: Any
    context: Any
    image: str
    settings_key: str
    finished: bool = False
    order: list[str] = field(default_factory=list)  # the steps run, in the order clicked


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
    return Components(buttons=buttons, finish=finish, reset=reset, status=status, session=gr.State(None))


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
        agent = session.orchestrator.agents[name]
        missing = [f for f in agent.requires if f not in session.context.facts]
        if missing:
            gr.Warning(f"{name} needs {', '.join(missing)} first: run {', '.join(_providers(session, missing))}.")
            yield _unchanged(gr, session, fresh)
            return
        live = LiveRun(ProgressTracker(progress, f"Step {name}")).start(lambda: session.orchestrator.run_step(session.context, name))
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
        session.orchestrator._finalize(session.context)
        session.finished = True
        choices = _AnalyseChoices.from_values(values)
        note = _save_to_database(session.orchestrator.config, _result(session), choices.image) if choices.save_db else ""
        return _after(gr, session, note + "✔ Finished: the result is tidied as at the end of a full analysis.")

    return finish


# ---------------------------------------------------------------------------- the session
def _session_for(config_path: str | None, session: StepSession | None, choices) -> tuple[StepSession, bool]:
    """The session to run on: the current one, or a new one when there is none, the image changed
    or the settings changed (the agents are built from them). Returns it and whether it is new."""
    from .agents import Orchestrator
    from .agents.base import AnalysisContext
    from .ui import _analysis_config, _upload_bgr

    cfg = _analysis_config(config_path, choices)
    key = json.dumps(choices.overrides(None) | {"workflow": choices.workflow}, sort_keys=True, default=str)
    if session is not None and session.image == choices.image and session.settings_key == key:
        return session, False
    from pathlib import Path

    from .agents.orchestrator import normalize_array

    ctx = AnalysisContext(config=cfg, original=normalize_array(_upload_bgr(choices.image)), source=Path(str(choices.image)).name)
    ctx.snapshots = []
    orc = Orchestrator(cfg)
    orc._settings_used = {}  # what each step's workflow settings were (analyze() starts it the same way)
    return StepSession(orc, ctx, choices.image, key), True


def _providers(session: StepSession, facts: list[str]) -> list[str]:
    """The steps that make these facts (for the message of a refused step)."""
    names = [n for n in STEPS if set(session.orchestrator.agents[n].provides) & set(facts)]
    return names or facts


def _state(session: StepSession | None, name: str) -> str | None:
    """``done``, ``ready`` or ``waiting`` for a step of the session (None without a session)."""
    if session is None:
        return None
    agent = session.orchestrator.agents[name]
    if name in session.order and set(agent.provides) <= session.context.facts:
        return "done"
    return "ready" if all(f in session.context.facts for f in agent.requires) else "waiting"


def _label(name: str, state: str | None) -> str:
    """A step button's text: the step with its state's mark."""
    mark = {"done": "✓ ", "ready": "▶ ", "waiting": "· "}.get(state, "")
    return f"{mark}{name}"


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
    from .agents.orchestrator import AnalysisResult

    return AnalysisResult(session.context.graph, session.context)


# ---------------------------------------------------------------------------- what the handlers show
def _unchanged(gr, session, fresh: bool = False) -> tuple:
    """Outputs that change nothing but the session (kept as it was)."""
    from .ui import _ResultViews

    return (session, *[gr.skip()] * len(STEPS), gr.skip(), *[gr.skip()] * len(_ResultViews.OUTPUTS), gr.skip())


def _running(gr, session: StepSession, live, fresh: bool) -> tuple:
    """While a step runs: the notebook with the steps done so far and the running one; the Steps
    tab is brought to the front when a new session starts."""
    from .export.steps import steps_html
    from .ui import _ResultViews

    out = [gr.skip()] * len(_ResultViews.OUTPUTS)
    _, running, detail = live.snapshot()
    out[_ResultViews.OUTPUTS.index("steps")] = steps_html(
        list(session.context.snapshots or []), "The page after every step (step by step)", running=running or True, detail=detail
    )
    return (session, *_buttons(gr, session), _status(session), *out, gr.Tabs(selected="steps") if fresh else gr.skip())


def _after(gr, session: StepSession, note: str = "") -> tuple:
    """After a step: every view as the analysis is now (only the notebook when the views cannot be
    made yet, e.g. right after preprocessing)."""
    from .export.steps import steps_html
    from .ui import _ResultViews, _analysis_markdown, _views_of

    title = "The page after every step (step by step)"
    try:
        res = _result(session)
        views = list(_views_of(gr, res, _analysis_markdown(res), bool(session.orchestrator.config.diagrams.enabled), session.image))
        views[_ResultViews.OUTPUTS.index("steps")] = steps_html(session.context.snapshots or [], title, note=note or None)
    except Exception:  # an early state some view cannot show yet: the notebook is enough
        views = [gr.skip()] * len(_ResultViews.OUTPUTS)
        views[_ResultViews.OUTPUTS.index("steps")] = steps_html(session.context.snapshots or [], title, note=note or None)
    return (session, *_buttons(gr, session), _status(session, note), *views, gr.skip())
