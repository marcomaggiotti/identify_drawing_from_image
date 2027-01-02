"""What the Analyse tab *does*, apart from how it is laid out (:mod:`drawing_identifier.ui`).

The layout module only places components; this one knows what the analysis reads from them
(:class:`AnalyseChoices`), turns that into a config, runs the analysis in the background and fills
every result view. The step-by-step panel (:mod:`drawing_identifier.ui_stepwise`) runs the same
analysis one step at a time and shows it with the same functions, so both read the choices and fill
the views in one way.

The public interface is small on purpose:

* :data:`SETTINGS` / :data:`OUTPUTS`: the order in which the handlers take the settings and
  return the views (the layout lists its components in these orders);
* :class:`AnalyseChoices` and :func:`analysis_config`: the values Gradio passes, as a config;
* :func:`analysis_handler`: the Analyse button;
* :func:`views_of`, :func:`views_with`: every view for a result, or only some of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .ui_agent_edit import DEFAULT_VLM as DEFAULT  # one meaning of "(default)" for the Analyse and Agents tabs
from .ui_diagram_view import DiagramSegments, Shown
from .ui_live import run_in_tab

AGENT_SLOTS = ("preprocess", "triage", "vlm_analyst", "text_reader", "verifier", "planner")

# the settings the analysis reads, in the order the handlers receive them
SETTINGS = ("image", "vlm", "custom", "diagram_vlms", "mode", "detector", "weights", "ocr", "read_page", "verify",
            "cut_far", "reach", "crop_diagrams", "save_db")

# the result views, in the order the handlers return their values
OUTPUTS = (
    "overlay", "desc", "js", "mm", "vlm_img", "vlm_md", "text_img", "text_md", "drawings_img", "steps", "diagrams_gal", "diagrams_md",
    *DiagramSegments.ANALYSIS_OUTPUTS,
)

# the views of the Diagrams tab, filled while the analysis runs as soon as the diagrams are found
DIAGRAM_VIEWS = ("diagrams_gal", "diagrams_md", *DiagramSegments.ANALYSIS_OUTPUTS)

STEPS_TITLE = "The page after every step"


class InvalidWorkflow(Exception):
    """The workflow drawn in the Workflow tab cannot run."""


@dataclass
class AnalyseChoices:
    """What the person chose in the Analyse tab, in :data:`SETTINGS` order, then the Workflow tab's
    graph and one VLM per agent slot."""

    image: Any
    vlm: str
    custom: str
    diagram_vlms: list
    mode: str
    detector: str
    weights: str
    ocr: str
    read_page: bool
    verify: bool
    cut_far: bool
    reach: float
    crop_diagrams: bool
    save_db: bool
    workflow: str | None
    agent_choices: tuple = ()

    @classmethod
    def from_values(cls, values: tuple) -> "AnalyseChoices":
        """Read the values Gradio passes: the settings and the workflow, then the per-agent VLMs."""
        n = len(SETTINGS) + 1
        return cls(*values[:n], agent_choices=tuple(values[n:]))

    def vlm_selector(self) -> str:
        """The VLM for all agents: the typed spec when "custom" is picked; "auto" when nothing is."""
        sel = self.custom.strip() if self.vlm == "custom" else self.vlm
        return sel or "auto"

    def overrides(self, workflow: dict | None) -> dict:
        """These choices as config overrides (the step pictures are always on in the UI)."""
        return {
            "default_vlm": self.vlm_selector(),
            "diagram_vlms": list(self.diagram_vlms or []),
            "orchestrator": {"mode": self.mode, "workflow": workflow, "step_images": True},
            "separate": {"enabled": bool(self.cut_far), "margin_lines": float(self.reach)},
            "diagrams": {"enabled": bool(self.crop_diagrams)},
            "shapes": {"detector": self.detector, "weights": self.weights or None},
            "text": {"ocr": self.ocr, "scope": "page" if self.read_page else "diagrams"},
            "verifier": {"enabled": bool(self.verify)},
            "agent_vlms": {a: c for a, c in zip(AGENT_SLOTS, self.agent_choices) if c and c != DEFAULT},
        }

    @property
    def page_path(self) -> str | None:
        """The uploaded file's path (kept so a diagram can be saved in a test case), or None for pixels."""
        return self.image if isinstance(self.image, str) else None


def analysis_config(config_path: str | None, choices: AnalyseChoices):
    """The config for one analysis: the file's settings with the Analyse tab's choices on top.

    The Workflow tab's graph only applies to the modes that run a workflow (pipeline, LangGraph);
    the planner chooses its own steps. Raises :class:`InvalidWorkflow` when the graph cannot run.
    """
    from .ui_workflow import workflow_for_run
    from .workflow import WorkflowError

    try:
        wf = workflow_for_run(choices.workflow) if choices.mode in ("pipeline", "langgraph") else None
    except WorkflowError as e:
        raise InvalidWorkflow(str(e)) from e
    return load_config(config_path, choices.overrides(wf))


def upload_bgr(image) -> np.ndarray:
    """The upload as a BGR array: read from its file (the original scan), or flipped from RGB."""
    from .vision.image_utils import load_image

    return load_image(image) if isinstance(image, str) else np.asarray(image)[:, :, ::-1].copy()


def save_to_database(cfg, res, image) -> str:
    """Save the analysis to the drawings database; returns a line saying where (or why not).
    A failure never hides the result: it is reported in the line instead."""
    try:
        from .db import DrawingDB

        db = DrawingDB.open(cfg)
        f = db.save_analysis(res, image if isinstance(image, str) else upload_bgr(image))
        return (f"💾 Saved to the database as **{f.name}** (`{f.id}`): {len(db.diagrams(f.id))} diagram(s), "
                f"{len(db.zones(f.id))} text zone(s); open it in the **Database** tab.\n\n")
    except Exception as e:
        return f"⚠️ Not saved to the database: {e}\n\n"


def analysis_markdown(res) -> str:
    """The summary, the description of what was found, and the agents' trace."""
    md = (f"> {res.graph.summary}\n\n" if res.graph.summary else "") + res.description(collapsible=True)
    return md + "\n\n**Agent trace**\n\n" + "\n".join(f"{e.step}. `{e.agent}` ({e.seconds:.1f}s): {e.message}" for e in res.graph.trace)


# ---------------------------------------------------------------------------- the views
def views_with(gr, **values) -> list:
    """Every result view left as it is (``gr.skip()``) except the ones named, in :data:`OUTPUTS` order.
    E.g. ``views_with(gr, steps=html)`` changes only the Steps notebook."""
    unknown = set(values) - set(OUTPUTS)
    if unknown:
        raise KeyError(f"not a result view: {sorted(unknown)}")
    return [values[name] if name in values else gr.skip() for name in OUTPUTS]


def steps_view(snapshots, title: str, run: str, **shown) -> str:
    """The Steps notebook for the analysis ``run`` (its pictures are served by link, not carried)."""
    from .export.steps import steps_html
    from .ui_pictures import pictures_of

    return steps_html(list(snapshots or []), title, pictures=pictures_of(run), **shown)


def views_of(gr, res, md: str, crop_diagrams: bool, page_path: str | None, run: str) -> tuple:
    """The value of every result view (:data:`OUTPUTS` order) for a finished analysis; numpy
    images flipped to RGB. ``page_path`` is the analysed file, kept so a diagram can be added to a
    test case; ``run`` is the analysis the result belongs to."""
    from .export.formats import to_mermaid
    from .ui_vlm import diagram_caption, diagrams_markdown, text_blocks_markdown, vlm_markdown, vlm_overlays

    g, ctx = res.graph, res.context
    vimgs = vlm_overlays(ctx.image[:, :, ::-1], g)
    drawings = res.drawings_only()
    return (
        res.overlay()[:, :, ::-1],
        md,
        g.to_json(include_trace=False),
        to_mermaid(g),
        gr.update(value=vimgs, visible=bool(vimgs)),
        vlm_markdown(g),
        res.text_only()[:, :, ::-1] if g.text_blocks else None,
        text_blocks_markdown(g),
        None if drawings is None else drawings[:, :, ::-1],
        steps_view(ctx.snapshots, STEPS_TITLE, run),
        [(img[:, :, ::-1], diagram_caption(d)) for d, img in res.diagram_crops()],
        diagrams_markdown(g, crop_diagrams),
        *DiagramSegments(gr).after_analysis(ctx.image, g, page_path if isinstance(page_path, str) else None,
                                            ctx.diagram_pictures(), run=run, page=ctx.page_image),
    )


def empty_views(gr, msg: str) -> tuple:
    """Every result view emptied, with ``msg`` where the description goes."""
    from .export.steps import steps_html
    from .ui_vlm import DIAGRAMS_HINT

    return (
        None, msg, "{}", "", gr.update(visible=False), "", None, "", None, steps_html([]), [], DIAGRAMS_HINT,
        *DiagramSegments(gr).after_analysis(None, None),
    )


def live_views(gr, live, page_path: str | None = None) -> list:
    """While the analysis runs: the notebook so far (with the running step) and, as soon as the
    diagrams are found (and whenever they change), the Diagrams tab: the gallery, the list and what
    was read, which opens a diagram. Nothing else changes until the end."""
    cells, running, detail = live.snapshot()
    values = {"steps": steps_view(cells, f"{STEPS_TITLE} (running…)", live.id, running=running or True, detail=detail)}
    found = live.diagrams_to_show()
    if found is not None:
        values |= dict(zip(DIAGRAM_VIEWS, _diagram_views(gr, found, page_path, live.id)))
    return views_with(gr, **values)


def _diagram_views(gr, found, page_path: str | None, run: str) -> tuple:
    """The Diagrams tab's views (:data:`DIAGRAM_VIEWS` order) for the diagrams found so far while
    the analysis ``run`` goes on (``found``: the working image, its graph and each diagram's own
    picture): each diagram's picture with its caption, the list under them, and what was read."""
    from .ui_vlm import diagram_caption, diagrams_markdown

    image, graph, pictures, page = found
    shown = Shown(image, graph, pictures=pictures)
    gallery = [(shown.picture(d)[:, :, ::-1], diagram_caption(d)) for d in graph.diagrams]
    return (gallery, diagrams_markdown(graph, True),
            *DiagramSegments(gr).after_analysis(image, graph, page_path, pictures, run=run, running=True, page=page))


def stopped_views(gr, live) -> list:
    """After Stop: every view emptied except the notebook, which keeps the steps done so far."""
    cells, running, _ = live.snapshot()
    left = f" The step that was running ({running}) was abandoned." if running else ""
    note = f"⏹ Stopped by you after {len(cells)} step(s).{left} Press Analyse to start again."
    views = list(empty_views(gr, f"**{note}** The steps done so far are in the **Steps** tab."))
    views[OUTPUTS.index("steps")] = steps_view(cells, f"{STEPS_TITLE} (stopped)", live.id, note=note)
    return views


# ---------------------------------------------------------------------------- the Analyse button
def analysis_handler(gr, config_path: str | None):
    """The Analyse button's handler; Gradio passes the values in :class:`AnalyseChoices` order.

    A generator: every value it yields fills the result views (:data:`OUTPUTS`) and then the
    result tabs. While the analysis runs it yields only the Steps notebook, one cell more each time
    a step is done (and the Diagrams tab once diagrams are found); at the end it yields every view.
    """

    def run(request, *values, progress=gr.Progress()):
        """Analyse the uploaded drawing with the chosen settings, showing the notebook as it grows.
        ``request`` comes first because Gradio passes the request only to a positional parameter."""
        choices = AnalyseChoices.from_values(values)
        if choices.image is None:
            yield (*empty_views(gr, "Upload an image first."), gr.skip())
            return
        try:
            cfg = analysis_config(config_path, choices)
        except InvalidWorkflow as e:
            yield (*empty_views(gr, f"**The workflow in the Workflow tab is invalid:** {e}"), gr.skip())
            return

        def show(live, first: bool) -> tuple:
            """The views while it runs; the first one also brings the Steps tab to the front."""
            return (*live_views(gr, live, choices.page_path), gr.Tabs(selected="steps") if first else gr.skip())

        live = yield from run_in_tab(request, progress, "Analysing", _analysis_of(cfg, choices.image), show)
        if not live.done or live.stopped:  # Stop pressed: show what is done, do not wait for the running call
            yield (*stopped_views(gr, live), gr.skip())
            return
        if live.error is not None:
            raise live.error
        res = live.result
        md = (save_to_database(cfg, res, choices.image) if choices.save_db else "") + analysis_markdown(res)
        yield (*views_of(gr, res, md, bool(choices.crop_diagrams), choices.page_path, live.id), gr.skip())

    run.__annotations__["request"] = gr.Request  # Gradio passes the request: its session hash names the tab for Stop
    return run


def _analysis_of(cfg, image):
    """The work of one analysis of the uploaded file, to run in the background."""
    from .agents import Orchestrator

    bgr = upload_bgr(image)
    source = Path(image).name if isinstance(image, str) else "upload"
    return lambda: Orchestrator(cfg).analyze(bgr, source=source)
