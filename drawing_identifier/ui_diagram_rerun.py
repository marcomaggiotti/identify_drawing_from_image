"""Re-process one diagram alone, with settings of your own (the Diagrams tab).

The diagram picked in the Diagrams tab is analysed again **on its own**: its own picture (the one
``separate`` cut out for it, or its crop of the page) is put on blank paper the size of the working
page, at its own place, and the whole workflow runs on that. So the diagram is seen at the page's
scale, with the page's pen width (most thresholds scale with it), and triage is told where the
diagram is; but nothing else of the page is there, so a setting changed here shows its effect on
that diagram only, in seconds. (Without the rest of the page a run may find a little more or less
than the page analysis did: the table starts with the page analysis's own counts, to compare.)

- **The settings** are the ones that change what is found in a diagram (the shapes, the lines, the
  text reading, the reading as an existential graph, the VLM), each set to the page analysis's
  value. Under *More settings* any other setting of the config can be given, one per row, as
  ``key = value`` (``shapes.fit_threshold = 0.8``, ``preprocess.polish.speck_area = 8``).
- **Re-process** runs the analysis of the diagram's picture with them; **■ Stop** ends it.
- **Every run is kept** in a table (the settings it changed, what it found, its EGIF), so runs with
  different settings can be compared; the last run is shown with its detections, its segments, its
  words and its EGIF, and its steps in a notebook.

The page's own analysis is not changed by any of this.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .ui_components import Components

MARGIN = 24  # page pixels shown round the diagram in the result's picture
RUN_HEADERS = ["run", "diagram", "settings changed", "shapes", "lines", "texts", "EGIF", "seconds"]
# what every run on a diagram alone sets: the page is already cropped and upright, and the steps
# run as a pipeline (triage is given the diagram's rectangle through the workflow)
FIXED = {
    "preprocess": {"crop_page": False, "orientation": 0},
    "orchestrator": {"mode": "pipeline", "step_images": True},
}
PAGE_PEN = 0  # the pen-width setting's value that means "the page's measured pen width"
INTRO = (
    "Analyse the picked diagram **on its own picture**, with the settings below, as often as you like: "
    "each run is added to the table, to compare. The page's analysis is not changed."
)
HELP_MORE = "One setting per row, `key = value`, e.g. `shapes.gap_close_scale = 3` or `preprocess.polish.speck_area = 8`."


# ----------------------------------------------------------------------------- the settings
class Setting:
    """One setting offered as a control: its dotted key in the config, its label, and how it is shown
    (``choices`` for a choice, ``(low, high, step)`` for a slider, nothing for a checkbox)."""

    def __init__(self, key: str, label: str, choices: list | None = None, slider: tuple | None = None):
        """Remember the key, the label and the kind of control."""
        self.key, self.label, self.choices, self.slider = key, label, choices, slider

    def value_in(self, config) -> Any:
        """The setting's value in ``config`` (the pen width: :data:`PAGE_PEN` when it is measured)."""
        value: Any = config
        for part in self.key.split("."):
            value = getattr(value, part)
        return PAGE_PEN if value is None and self.key == "preprocess.stroke_width" else value

    def control(self, gr, config):
        """The Gradio control for this setting, set to its value in ``config``."""
        value = self.value_in(config)
        if self.choices is not None:
            choices = list(self.choices) + ([value] if value not in self.choices else [])
            return gr.Dropdown(choices, value=value, label=self.label)
        if self.slider is not None:
            low, high, step = self.slider
            return gr.Slider(low, max(high, float(value)), value=float(value), step=step, label=self.label)
        return gr.Checkbox(value=bool(value), label=self.label)


def settings_for(config) -> list[Setting]:
    """The settings offered, the VLM choices taken from ``config``'s profiles."""
    return [
        Setting("default_vlm", "VLM (none = only the classical steps, fastest)", ["none", "auto", *config.vlms]),
        Setting("text.ocr", "Text reading", ["vlm", "consensus", "tesseract", "easyocr", "trocr", "none"]),
        Setting("shapes.detector", "Shape detector", ["cv", "cv+spiral", "cv+yolo", "cv+yolo+spiral", "yolo"]),
        Setting("shapes.min_shape_scale", "Smallest shape (stroke widths)", slider=(1, 30, 0.5)),
        Setting("shapes.gap_close_scale", "Close gaps in outlines up to (stroke widths)", slider=(0, 10, 0.25)),
        Setting("shapes.fit_threshold", "How well an outline must fit an ellipse", slider=(0.3, 1.0, 0.01)),
        Setting("connections.min_line_scale", "Shortest line (stroke widths)", slider=(1, 40, 0.5)),
        Setting("connections.heavy_ratio", "Heavy line: this many times the normal stroke", slider=(1.0, 4.0, 0.05)),
        Setting("connections.max_bulge", "A line may bulge (share of its length; 0 = no check)", slider=(0, 1.5, 0.05)),
        Setting("connections.oval_band", "Ink this near an oval is not a line (stroke widths)", slider=(0, 10, 0.25)),
        Setting("eg.line_mode", "Lines of identity", ["auto", "heavy", "all"]),
        Setting("eg.join_scale", "Line ends this near are one ligature (stroke widths)", slider=(0, 15, 0.25)),
        Setting("preprocess.remove_rules", "Remove ruled lines of the paper"),
        Setting("preprocess.stroke_width", "Pen width in pixels (0 = the page's, as measured)", slider=(0, 12, 0.1)),
    ]


def overrides(
    settings: list[Setting], values: list, more: str, config, *, region: list[int] | None = None, pen: float | None = None,
) -> tuple[dict, dict[str, Any]]:
    """The config overrides of one run, and the settings it changed from the page analysis's
    ``config`` (key to value), to list in the table.

    The overrides are the fixed ones, the controls, the typed rows, and two that put the diagram
    back in its page's conditions: the page's pen width ``pen`` (unless a width is set) and a
    workflow whose triage is given the diagram's rectangle ``region``.

    Raises ``ValueError`` naming a typed row that is not ``key = value``."""
    from .config import set_dotted

    data: dict = {k: dict(v) for k, v in FIXED.items()}
    changed: dict[str, Any] = {}
    for s, v in zip(settings, values):
        v = _plain(v, s.value_in(config))
        if v != s.value_in(config):
            changed[s.key] = v
        if s.key == "preprocess.stroke_width" and v == PAGE_PEN:
            v = pen  # the page's measured width (None: measure it here)
        set_dotted(data, s.key, v)
    for key, v in parse_more(more).items():
        set_dotted(data, key, v)
        changed[key] = v
    if region is not None:
        set_dotted(data, "orchestrator.workflow", triage_given(region, config))
    return data, changed


def triage_given(region: list[int], config) -> dict:
    """The page analysis's workflow (the default one unless the config names another) with triage
    given the diagram's rectangle, as a config value."""
    from .workflow import Workflow, default_workflow

    wf = Workflow.parse(config.orchestrator.workflow) if config.orchestrator.workflow else default_workflow()
    for node in wf.nodes:
        if node.agent == "triage":
            node.params = {**node.params, "regions": [list(region)]}
    return wf.model_dump()


def parse_more(text: str) -> dict[str, Any]:
    """The rows ``key = value`` (``#`` comments and empty rows skipped), each value read as YAML
    (``8`` a number, ``true`` a yes, ``[1, 2]`` a list, anything else text)."""
    import yaml

    out = {}
    for n, row in enumerate((text or "").splitlines(), 1):
        row = row.split("#", 1)[0].strip()
        if not row:
            continue
        key, sep, value = row.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"row {n} is not 'key = value': {row!r}")
        out[key.strip()] = yaml.safe_load(value.strip()) if value.strip() else ""
    return out


def _plain(value: Any, like: Any) -> Any:
    """A control's value as the config holds it: a whole number stays whole when the setting is one."""
    if isinstance(like, bool) or not isinstance(value, float):
        return value
    return int(value) if isinstance(like, int) and value.is_integer() else round(value, 4)


# ----------------------------------------------------------------------------- the layout
def build_diagram_rerun(gr, config) -> Components:
    """Lay out the panel (an accordion of the Diagrams tab); returns its components."""
    settings = settings_for(config)
    with gr.Accordion("🔁 Re-process this diagram alone, with your own settings", open=False):
        gr.Markdown(INTRO)
        title = gr.Markdown("*Pick a diagram above first.*")
        with gr.Row(equal_height=False):
            with gr.Column(scale=2, min_width=320):
                controls = [s.control(gr, config) for s in settings]
                more = gr.Textbox(label="More settings", info=HELP_MORE, lines=3, placeholder="shapes.keep_subregions = true")
                with gr.Row():
                    go = gr.Button("▶ Re-process this diagram alone", variant="primary", scale=3)
                    stop = gr.Button("■ Stop", variant="stop", scale=1)
                    reset = gr.Button("↺ Settings of the page analysis", scale=2)
            with gr.Column(scale=3, min_width=360):
                from .ui_downloads import CORNER, download_row

                image = gr.Image(label="The diagram analysed alone: its detections", interactive=False, buttons=CORNER)
                files = download_row(gr)
                result = gr.Markdown("")
        runs_table = gr.Dataframe(headers=RUN_HEADERS, value=[], interactive=False, wrap=True, label="Every run, to compare")
        with gr.Accordion("Steps of the last run", open=False):
            steps = gr.HTML("")
    return Components(
        settings=settings, controls=controls, more=more, go=go, stop=stop, reset=reset, title=title, image=image,
        result=result, runs_table=runs_table, steps=steps, runs=gr.State([]), files=files,
    )


def connect_diagram_rerun(gr, panel: Components, shown, picked, config_path: str | None, config) -> None:
    """Wire the panel: the title follows the picked diagram; Re-process, Stop and the settings reset."""
    from .ui import _stop_handler

    picked.change(lambda s, p: diagram_title(s, p), [shown, picked], panel.title, queue=False, show_progress="hidden")
    outputs = [panel.image, panel.result, panel.runs_table, panel.steps, panel.runs]
    panel.go.click(
        _rerun_handler(gr, panel.settings, config_path, config), [shown, picked, panel.runs, panel.more, *panel.controls], outputs,
        show_progress_on=[panel.image],
    )
    panel.stop.click(_stop_handler(gr), None, None, queue=False)
    from .ui_downloads import connect_downloads, diagram_name

    connect_downloads(gr, panel.image, panel.files, lambda s, p, runs: diagram_name(s, p, f"_alone_run{len(runs or []) - 1}"),
                      [shown, picked, panel.runs])
    panel.reset.click(lambda: [s.value_in(config) for s in panel.settings] + [""], None, [*panel.controls, panel.more], queue=False)


def diagram_title(shown, picked) -> str:
    """Which diagram the panel works on."""
    d = picked_diagram(shown, picked)
    if d is None:
        return "*Pick a diagram above first.*"
    x0, y0, x1, y1 = (int(round(v)) for v in d["bbox"])
    return f"Working on **{d['id']}** ({x1 - x0}×{y1 - y0} px of the page)."


def picked_diagram(shown, picked) -> dict | None:
    """The diagram picked in the Diagrams tab, or None."""
    if shown is None or not picked or picked.get("diagram") is None:
        return None
    diagrams = shown.graph.diagrams
    i = picked["diagram"]
    return diagrams[i] if 0 <= i < len(diagrams) else None


# ----------------------------------------------------------------------------- the run
def _rerun_handler(gr, settings: list[Setting], config_path: str | None, page_config):
    """The handler of **Re-process**: the picked diagram's picture analysed alone with the settings,
    on a background thread the Stop button can end; the views while it runs, then its result."""

    def rerun(request, shown, picked, runs, more, *values, progress=gr.Progress()):
        """A generator: the steps notebook while it runs, then the result and the table of runs."""
        from .config import load_config
        from .ui import _registered
        from .ui_live import LiveRun
        from .ui_progress import ProgressTracker

        runs = list(runs or [])
        d = picked_diagram(shown, picked)
        if d is None:
            gr.Warning("Pick a diagram in the gallery first.")
            yield gr.skip(), gr.skip(), gr.skip(), gr.skip(), runs
            return
        region = diagram_box(d)
        try:
            data, changed = overrides(settings, list(values), more, page_config, region=region, pen=shown.graph.image.stroke_width)
            cfg = load_config(config_path, data)
        except (ValueError, TypeError, KeyError) as e:
            gr.Warning(f"A setting cannot be used: {e}")
            yield gr.skip(), gr.skip(), gr.skip(), gr.skip(), runs
            return
        if not runs or runs[0][1] != d["id"]:  # another diagram: its table starts again, from the page's own counts
            runs = [page_row(d, shown.graph)]
        picture = alone_page(shown, d)
        started = time.time()
        live = LiveRun(ProgressTracker(progress, f"{d['id']} alone")).start(lambda: _analyse(cfg, picture, d["id"]))
        with _registered(request, live):
            yield gr.skip(), f"⏳ Analysing **{d['id']}** alone…", gr.skip(), _steps(live), runs
            for _ in live.changes():
                yield gr.skip(), gr.skip(), gr.skip(), _steps(live), runs
        seconds = round(time.time() - started, 1)
        if live.result is None:
            why = "stopped" if live.stop_event.is_set() else f"failed: {live.error}"
            yield gr.skip(), f"**{d['id']}** alone {why}.", gr.skip(), _steps(live), runs
            return
        res = live.result
        runs.append(run_row(len(runs), d["id"], changed, res.graph, seconds))
        yield around(res.overlay(), region)[:, :, ::-1], result_markdown(d["id"], res.graph, changed, seconds), runs, _steps(live), runs

    rerun.__annotations__["request"] = gr.Request
    return rerun


def _analyse(cfg, picture: np.ndarray, name: str):
    """The whole workflow on the diagram's picture, as on a page of its own."""
    from .agents import Orchestrator

    return Orchestrator(cfg).analyze(picture, source=f"{name}-alone")


def diagram_box(d: dict) -> list[int]:
    """The diagram's rectangle on the working page, in whole pixels."""
    return [int(round(v)) for v in d["bbox"]]


def alone_page(shown, d: dict) -> np.ndarray:
    """Blank paper the size of the working page with only the diagram's picture on it, at its place."""
    page = np.full_like(shown.image, 255)
    picture = shown.picture(d)
    h, w = page.shape[:2]
    x0, y0, _, _ = diagram_box(d)
    x0, y0 = max(0, x0), max(0, y0)
    ph, pw = min(picture.shape[0], h - y0), min(picture.shape[1], w - x0)
    page[y0:y0 + ph, x0:x0 + pw] = picture[:ph, :pw]
    return page


def around(image: np.ndarray, region: list[int]) -> np.ndarray:
    """The part of a page picture round the diagram (:data:`MARGIN` px more on every side)."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = region
    return image[max(0, y0 - MARGIN):min(h, y1 + MARGIN), max(0, x0 - MARGIN):min(w, x1 + MARGIN)]


def _steps(live) -> str:
    """The notebook of the run so far: each finished step with the picture after it."""
    from .export.steps import steps_html
    from .ui_pictures import pictures_of

    cells, running, detail = live.snapshot()
    title = "The diagram after every step" + ("" if live.done else " (running)")
    return steps_html(cells, title, running=None if live.done else (running or True), detail=detail, pictures=pictures_of(live.id))


# ----------------------------------------------------------------------------- what a run found
def counts(g) -> tuple[int, int, int]:
    """The shapes (scribbles left out), lines and texts the run found."""
    shapes = sum(1 for s in g.shapes if s.type.value != "scribble")
    return shapes, len(g.connections), len(g.texts)


def egif_of(g) -> str:
    """The run's reading as an existential graph (EGIF), or empty."""
    return str((g.eg or {}).get("egif") or "")


def page_row(d: dict, g) -> list:
    """The first row of a diagram's table: what the page analysis found in it, to compare the runs with."""
    return ["page", d["id"], "the page analysis (the whole page)", len([i for i in d.get("shape_ids", []) if _not_scribble(g, i)]),
            len(d.get("connection_ids", [])), len(d.get("text_ids", [])), "—", "—"]


def _not_scribble(g, shape_id: str) -> bool:
    """Whether the page's shape ``shape_id`` is a shape (a scribble is a crossing-out)."""
    s = g.shape(shape_id)
    return s is not None and s.type.value != "scribble"


def run_row(number: int, name: str, changed: dict[str, Any], g, seconds: float) -> list:
    """One row of the table of runs (:data:`RUN_HEADERS`)."""
    shapes, lines, texts = counts(g)
    settings = ", ".join(f"{k} = {v}" for k, v in changed.items()) or "as the page analysis"
    return [number, name, settings, shapes, lines, texts, egif_of(g) or "—", seconds]


def result_markdown(name: str, g, changed: dict[str, Any], seconds: float) -> str:
    """The last run in words: what it found (each segment), the words, the EGIF and the logic."""
    shapes, lines, texts = counts(g)
    rows = [f"**{name} alone** · {shapes} shape(s), {lines} line(s), {texts} text(s) · {seconds} s  "]  # two spaces: a line break
    rows.append("Settings changed: " + (", ".join(f"`{k} = {v}`" for k, v in changed.items()) or "none (as the page analysis)"))
    segments = [f"- **{s.id}** · {s.type.value}" for s in g.shapes if s.type.value != "scribble"]
    segments += [f"- **{c.id}** · {'heavy ' if c.heavy else ''}{c.type.value.replace('_', ' ')}" for c in g.connections]
    segments += [f"- **{t.id}** · text “{t.text}”" if t.text else f"- **{t.id}** · text (not read)" for t in g.texts]
    if segments:
        rows += ["", "**Segments**", *segments]
    eg = g.eg or {}
    if eg.get("egif"):
        rows += ["", f"**EGIF** `{eg['egif']}`"]
    if eg.get("fol"):
        rows.append(f"**Logic** `{eg['fol']}`")
    return "\n".join(rows)
