"""Gradio web UI.

* **Analyse**: upload a drawing, pick the VLM (globally or per agent), inspect the result and
  the VLM's own interpretation of the whole picture (see :mod:`drawing_identifier.ui_vlm`).
* **Benchmark**: select a segment and compare every transcription engine on it, or run the
  local-first consensus cascade (see :mod:`drawing_identifier.ui_bench`).
* **Workflow**: the agent pipeline as a graph edited with the mouse; Analyse runs it
  (see :mod:`drawing_identifier.ui_workflow`).
* **Agents**: every agent, what it needs and gives, its VLM and settings (:mod:`drawing_identifier.ui_agents`).
"""

from __future__ import annotations

from .config import load_config
from .ui_analysis import AGENT_SLOTS, DEFAULT, OUTPUTS, SETTINGS, analysis_handler
from .ui_components import Components
from .ui_diagram_view import DiagramSegments
from .ui_live import stop_handler

# The diagram gallery is only a picker, so its thumbnails stay small however few diagrams there are
# (Gradio gives each picture a whole column when there are fewer pictures than columns).
CSS = (
    "#diagram-gallery .grid-container, #search-gallery .grid-container "
    "{ grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)) !important; }"
)


def build_app(config_path: str | None = None):
    """The whole web UI: the Analyse tab, then the Benchmark, Workflow, Agents and Database tabs."""
    try:
        import gradio as gr
    except ImportError as e:  # pragma: no cover - optional dependency
        raise RuntimeError("the UI needs gradio: pip install 'drawing-identifier[ui]'") from e
    from .ui_agents import build_agents_tab
    from .ui_bench import build_benchmark_tab
    from .ui_database import build_database_tab
    from .ui_search import build_search_tab
    from .ui_testcases import build_testcases_tab
    from .ui_element_pad import serve_element_pad
    from .ui_pictures import serve_pictures
    from .ui_uploads import keep_uploaded_files
    from .ui_workflow import build_workflow_tab

    keep_uploaded_files()
    serve_pictures(gr)  # the Steps notebook links to its pictures instead of carrying them
    serve_element_pad(gr)  # the test case editors' drawing pad (React)
    base_cfg = load_config(config_path)
    with gr.Blocks(title="Hand drawing identifier") as app:
        gr.Markdown("## Hand drawing identifier\nShapes, how they are nested and connected, and the text inside/near them.")
        with gr.Tab("Analyse"):
            with gr.Row():
                with gr.Column(scale=1) as settings_column:
                    controls = _analyse_controls(gr, base_cfg)
                with gr.Column(scale=2):
                    wide = gr.Button(WIDE_OFF, size="sm")
                    views = _result_views(gr, config_path, base_cfg)
            _connect_wide_view(gr, wide, settings_column)
        build_benchmark_tab(gr, config_path)
        workflow = build_workflow_tab(gr)
        build_agents_tab(gr, config_path, workflow, dict(zip(AGENT_SLOTS, controls.agent_dd)))
        build_database_tab(gr, config_path)
        build_search_tab(gr, config_path)
        build_testcases_tab(gr, config_path, workflow)
        _connect_analysis(gr, config_path, controls, views, workflow)
        _connect_diagrams_tab(gr, views, config_path, base_cfg)
    return app


def _connect_diagrams_tab(gr, views, config_path: str | None, base_cfg) -> None:
    """Wire the Diagrams tab's sections: the picked diagram's segments, the editor and its test case,
    applying the corrections (and the training set), re-processing it alone, and its downloads."""
    from .ui_diagram_rerun import connect_diagram_rerun
    from .ui_downloads import connect_downloads, diagram_name
    from .ui_segment_edit import DiagramCorrections

    segments = DiagramSegments(gr, views)
    segments.connect()
    views.to_case.connect(views, segments)
    DiagramCorrections(gr, views.to_case, views.apply_row, views.training).connect(views)
    connect_diagram_rerun(gr, views.rerun, views.shown, views.picked, config_path, base_cfg)
    connect_downloads(gr, views.diagram_img, views.diagram_files, diagram_name, [views.shown, views.picked])


WIDE_OFF = "⇔ Wider results: hide the settings (the Steps notebook and the pictures get the whole width)"
WIDE_ON = "⇔ Show the settings again"


def _connect_wide_view(gr, button, settings_column) -> None:
    """The button over the results hides the settings column, so the results (the Steps notebook
    above all) take the whole width of the page; pressed again, it brings the settings back."""
    wide = gr.State(False)

    def toggle(on: bool):
        """Switch: the new state, the settings column shown or hidden, the button's new text."""
        on = not on
        return on, gr.update(visible=not on), gr.update(value=WIDE_ON if on else WIDE_OFF)

    button.click(toggle, wide, [wide, settings_column, button], queue=False)


def _connect_analysis(gr, config_path: str | None, controls, views, workflow) -> None:
    """Wire Analyse and Stop, and the step-by-step panel under them. While an analysis runs,
    Analyse is disabled (one run per tab at a time) and Stop enabled; the analysis fills the Steps
    notebook as it goes (a generator handler), and the buttons are put back however it ends."""
    from .ui_stepwise import connect_stepwise

    def buttons(running: bool):
        """Analyse / Stop as they should be while running or idle."""
        return lambda: (gr.update(interactive=not running), gr.update(interactive=running))

    pair = [controls.go, controls.stop]
    controls.go.click(buttons(True), None, pair, queue=False).then(
        analysis_handler(gr, config_path),
        [*controls.settings(), workflow, *controls.agent_dd],
        [*views.outputs(), views.tabs],
        show_progress_on=[views.overlay, views.text_img],
    ).then(buttons(False), None, pair, queue=False)
    controls.stop.click(stop_handler(gr), None, None, queue=False)
    connect_stepwise(gr, config_path, controls.stepwise, controls, views, workflow)


class AnalyseControls(Components):
    """The Analyse tab's left column: the upload, the VLM and detector choices, the options."""

    SETTINGS = SETTINGS

    def settings(self) -> list:
        """The components whose values the analysis reads, in the handler's argument order."""
        return self.pick(*self.SETTINGS)


def _analyse_controls(gr, base_cfg) -> AnalyseControls:
    """Lay out the Analyse tab's controls, set to the config's values."""
    from .vlm import VLMRegistry

    profiles = list(base_cfg.vlms)
    choices = ["auto", "none"] + profiles + ["custom"]
    status = VLMRegistry(base_cfg).describe()  # each profile, whether it can be used now (checked once, at start)
    # filepath + image_mode None: the uploaded file as it is (name, bytes, colour mode) for the database
    image = gr.Image(type="filepath", image_mode=None, label="Drawing", sources=["upload", "clipboard"])  # no webcam
    with gr.Row():  # right under the drawing, before the options
        go = gr.Button("Analyse", variant="primary", scale=3)
        stop = gr.Button("■ Stop", variant="stop", scale=1, interactive=False)  # enabled while an analysis runs
    from .ui_stepwise import build_stepwise

    stepwise = build_stepwise(gr)  # under Analyse: run the steps one by one, in the order clicked
    c = AnalyseControls(
        image=image,
        go=go,
        stop=stop,
        stepwise=stepwise,
        vlm=gr.Dropdown(choices, value=base_cfg.default_vlm if base_cfg.default_vlm in choices else "auto", label="VLM for all agents (auto = every available VLM reads the picture)"),
        custom=gr.Textbox(label="custom VLM spec", placeholder="ollama:qwen2.5vl:7b  |  openai_compatible:Qwen/Qwen2.5-VL-7B-Instruct@http://localhost:8000/v1"),
        diagram_vlms=_diagram_vlms_picker(gr, base_cfg, status),
    )
    with gr.Accordion("Per-agent VLM", open=False):
        c.agent_dd = [gr.Dropdown([DEFAULT, "none"] + profiles, value=DEFAULT, label=a) for a in AGENT_SLOTS]
    _analysis_options(gr, c, base_cfg)
    with gr.Accordion("VLM availability", open=False):
        rows = [[r["name"], r["provider"], r["model"], r["available"], r["status"]] for r in status]
        gr.Dataframe(rows, headers=["profile", "provider", "model", "available", "status"], interactive=False)
    return c


def _analysis_options(gr, c: AnalyseControls, base_cfg) -> None:
    """The options under the VLM choices (orchestration, detector, text reading, what to keep), added to ``c``."""
    c.mode = gr.Radio(["pipeline", "langgraph", "planner"], value=base_cfg.orchestrator.mode, label="Orchestration (pipeline / langgraph = the graph in the Workflow tab)")
    c.detector = gr.Radio(["cv", "cv+spiral", "cv+yolo", "cv+yolo+spiral", "yolo"], value=base_cfg.shapes.detector, label="Shape detector")
    c.weights = gr.Textbox(value=base_cfg.shapes.weights or "", label="Local detector weights")
    c.ocr = gr.Radio(["vlm", "consensus", "tesseract", "easyocr", "trocr", "none"], value=base_cfg.text.ocr, label="Text reading (consensus = local-first cascade)")
    # text.scope: by default only the text in the diagrams is read (and the VLM sees each diagram's crop)
    c.read_page = gr.Checkbox(
        value=base_cfg.text.scope == "page",
        label="Read the text outside the diagrams too (the prose; slower. Off: only the diagrams' text is read)",
    )
    c.verify = gr.Checkbox(value=base_cfg.verifier.enabled, label="VLM verification loop")
    c.cut_far = gr.Checkbox(  # the `separate` step: diagram channel first, the text set aside
        value=base_cfg.separate.enabled,
        label="Remove the text not related to the diagrams (shapes and lines are looked for only in the diagrams; the rest is in 'Text only')",
    )
    c.crop_diagrams = gr.Checkbox(value=base_cfg.diagrams.enabled, label="Crop each diagram (shown one by one in the Diagrams tab)")
    c.reach = gr.Slider(
        0.0, 2.0, value=base_cfg.separate.margin_lines, step=0.1,
        label="Margin round each diagram that stays with it (text lines; larger keeps more nearby words)",
    )
    c.save_db = gr.Checkbox(
        value=base_cfg.database.save_analyses,
        label="Save to the drawings database (file, diagrams, text zones; see the Database tab)",
    )


def _diagram_vlms_picker(gr, base_cfg, status: list[dict]):
    """Which VLMs read each diagram, one diagram at a time (the config's ``diagram_vlms``).

    A multiple choice that keeps the order the models are picked in: the first one's reading is
    merged into the detections, the others are second opinions compared with it. Each profile says
    whether it could be used when the UI started; one that cannot is left out of the analysis.
    Nothing picked: the diagrams are read as *VLM for all agents* says.
    """
    def label(r: dict) -> str:
        """The profile, its model and whether it can be used now."""
        return f"{r['name']} ({r['model']})" + ("" if r["available"] == "yes" else " · not available")

    known = {r["name"] for r in status}
    return gr.Dropdown(
        [(label(r), r["name"]) for r in status],
        value=[n for n in base_cfg.diagram_vlms if n in known],
        multiselect=True,
        label="VLMs that read each diagram, one at a time (in the order picked: the first is merged into the detections, "
              "the others compared with it; empty = the VLM above)",
    )


class ResultViews(Components):
    """The Analyse tab's right column: one view per kind of result."""

    OUTPUTS = OUTPUTS

    def outputs(self) -> list:
        """The views in the order the analysis handler returns their values."""
        return self.pick(*self.OUTPUTS)


def _diagrams_tab(gr, v, cfg) -> None:
    """The Diagrams tab, one named section after the other: the diagrams found, the picked one's
    segments, the editor that corrects it (and applies the corrections to the analysis), saving it in
    a test case, reusing it for fine-tuning, re-processing it alone, and how the VLMs read it."""
    from .ui_diagram_rerun import build_diagram_rerun
    from .ui_downloads import CORNER, download_row
    from .ui_segment_edit import build_apply_row, build_training_section
    from .ui_vlm import DIAGRAMS_HINT

    gr.Markdown("### 1 · Diagrams found")
    # thumbnails only pick the diagram: its own picture with the segments is shown large below
    v.diagrams_gal = gr.Gallery(
        label="Each diagram on its own picture (cut out by the separate step): click one to open it", columns=6,
        height=210, object_fit="contain", allow_preview=False, elem_id="diagram-gallery",
    )
    gr.Markdown("### 2 · Segments of the picked diagram")
    with gr.Row():
        with gr.Column(scale=3):
            v.diagram_img = gr.Image(
                label="Its segments: click a shape, line or text to point it out and see its values", interactive=False,
                elem_id="diagram-view", buttons=CORNER,  # no share; downloads in PNG or JPG under it
            )
            v.diagram_files = download_row(gr)
        with gr.Column(scale=1):
            v.segments = gr.Radio([], label="Segments of this diagram")
            v.segment_info = gr.HTML("", elem_id="segment-values")  # the picked segment's values
    gr.Markdown("### 3 · Correct the diagram")
    v.to_case.layout_editor(v)  # the React pad: the one editor of the diagram
    v.apply_row = build_apply_row(gr)  # the corrections into the analysis, and back
    gr.Markdown("### 4 · Save it as a test case")
    v.to_case.layout_fields(v)
    gr.Markdown("### 5 · Reuse it to fine-tune the models")
    with gr.Accordion("Add the corrected diagram to the training set, or download it", open=False):
        v.training = build_training_section(gr)
    gr.Markdown("### 6 · Re-process it alone, with your own settings")
    v.rerun = build_diagram_rerun(gr, cfg)
    gr.Markdown("### 7 · How the VLMs read it")
    v.check_md = gr.Markdown("")  # how every VLM checked the picked diagram, readings compared
    v.diagrams_md = gr.Markdown(DIAGRAMS_HINT)


def _result_views(gr, config_path: str | None = None, base_cfg=None) -> ResultViews:
    """Lay out the result tabs (detections, text only, diagrams, drawings only, steps) and panels.
    ``base_cfg``: the config the settings of *Re-process this diagram alone* start from."""
    from .export.steps import ZOOM_JS as STEPS_ZOOM_JS
    from .export.steps import steps_html
    from .ui_diagram_case import DiagramToCase

    v = ResultViews()
    v.to_case = DiagramToCase(gr, config_path)
    with gr.Tabs() as v.tabs:  # named, so the run can bring the Steps notebook to the front
        with gr.Tab("Detections", id="detections"):
            v.overlay = gr.Image(label="Detections (all agents, fused)")
        with gr.Tab("Text only", id="text_only"):
            v.text_img = gr.Image(label="Only the parts of the page that are text, cut out (no drawings)", interactive=False)
            v.text_md = gr.Markdown("Run an analysis to see the text-only parts of the page.")
        with gr.Tab("Diagrams", id="diagrams"):
            _diagrams_tab(gr, v, base_cfg or load_config(config_path))
        with gr.Tab("Drawings only", id="drawings_only"):
            v.drawings_img = gr.Image(
                label="Only the diagrams: everything not recognised as diagram is cut out",
                interactive=False,
            )
        with gr.Tab("Steps (notebook)", id="steps"):  # fills in step by step while the analysis runs
            from .ui_regions import build_region_editor

            v.regions = build_region_editor(gr)  # the triage rectangles on the page, corrected by hand, beside their table
            v.steps = gr.HTML(steps_html([]), js_on_load=STEPS_ZOOM_JS)  # click a picture to zoom
    v.shown = gr.State(None)  # the last analysis (page and graph), for the diagram view
    v.picked = gr.State(None)  # the diagram (and segment) picked in the Diagrams tab
    with gr.Accordion("VLM interpretation", open=True):
        v.vlm_img = gr.Gallery(label="What each VLM sees", columns=3, height=320, object_fit="contain", visible=False)
        v.vlm_md = gr.Markdown(
            "Run an analysis to see how each available VLM reads the diagrams, each crop on its own "
            "(the whole page with *Read the text outside the diagrams too*; VLM `auto` = every available model)."
        )
    gr.Markdown("#### Detections")
    v.desc = gr.Markdown()
    with gr.Accordion("Raw result: JSON and Mermaid", open=False):  # long: folded until asked for
        with gr.Tab("JSON"):
            v.js = gr.Code(language="json")
        with gr.Tab("Mermaid"):
            v.mm = gr.Code()
    return v


def launch(config_path: str | None = None, host: str = "127.0.0.1", port: int = 7860, share: bool = False, open_browser: bool = False) -> None:
    """Start the web UI (optionally opening the browser, or with a public Gradio link). Ctrl+C ends it at once."""
    app = build_app(config_path)
    quit_on_ctrl_c()
    app.launch(server_name=host, server_port=port, share=share, inbrowser=open_browser, css=CSS)
    _quit()  # the server stopped in another way: do not wait for the analysis threads either


def quit_on_ctrl_c() -> None:
    """Make Ctrl+C (and Ctrl+Break, or closing the window, on Windows) end the app at once.

    Python would first shut down cleanly: it waits for running work and frees every object, the
    loaded VLMs too. With a model on the GPU, or a thread inside a CUDA call (an analysis still
    running in the background), that can take minutes or never end, so the terminal could not be
    left. Nothing has to be saved at that point (the database and test cases are written as they
    change), so the process ends right away.
    """
    import signal

    for name in ("SIGINT", "SIGBREAK", "SIGTERM"):  # SIGBREAK: Ctrl+Break and closing the console, Windows only
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: _quit())


def _quit() -> None:
    """End the process now, without Python's shutdown (see :func:`quit_on_ctrl_c`)."""
    import os
    import sys

    print("\nStopping the UI.", flush=True)
    sys.stderr.flush()
    os._exit(0)


