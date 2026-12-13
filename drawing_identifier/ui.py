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

from pathlib import Path

import numpy as np

from .config import load_config

AGENT_SLOTS = ["preprocess", "triage", "vlm_analyst", "text_reader", "verifier", "planner"]
DEFAULT = "(default)"


def build_app(config_path: str | None = None):
    try:
        import gradio as gr
    except ImportError as e:  # pragma: no cover - optional dependency
        raise RuntimeError("the UI needs gradio: pip install 'drawing-identifier[ui]'") from e
    from .agents import Orchestrator
    from .export.formats import to_mermaid
    from .vlm import VLMRegistry

    base_cfg = load_config(config_path)
    profiles = list(base_cfg.vlms)
    choices = ["auto", "none"] + profiles + ["custom"]

    def availability():
        rows = VLMRegistry(base_cfg).describe()
        return [[r["name"], r["provider"], r["model"], r["available"], r["status"]] for r in rows]

    def nothing(msg: str):
        return None, msg, "{}", "", gr.update(visible=False), "", None, "", None, steps_html([]), [], DIAGRAMS_HINT

    def run(image, vlm, custom, mode, detector, weights, ocr, verify, cut_far, reach, crop_diagrams, save_db, workflow, *agent_choices, progress=gr.Progress()):
        if image is None:
            return nothing("Upload an image first.")
        try:
            wf = workflow_for_run(workflow) if mode in ("pipeline", "langgraph") else None
        except WorkflowError as e:
            return nothing(f"**The workflow in the Workflow tab is invalid:** {e}")
        sel = custom.strip() if vlm == "custom" else vlm
        overrides: dict = {
            "default_vlm": sel or "auto",
            "orchestrator": {"mode": mode, "workflow": wf, "step_images": True},
            "preprocess": {"clean_prose": bool(cut_far), "clean_reach": float(reach)},
            "diagrams": {"enabled": bool(crop_diagrams)},
            "shapes": {"detector": detector, "weights": weights or None},
            "text": {"ocr": ocr},
            "verifier": {"enabled": bool(verify)},
            "agent_vlms": {a: c for a, c in zip(AGENT_SLOTS, agent_choices) if c and c != DEFAULT},
        }
        cfg = load_config(config_path, overrides)
        # the uploaded file itself (original bytes and name), so the database keeps the real scan
        bgr = load_image(image) if isinstance(image, str) else np.asarray(image)[:, :, ::-1].copy()
        tracker = ProgressTracker(progress, "Analysing")
        with tracker, listening(tracker):
            res = Orchestrator(cfg).analyze(bgr, source=Path(image).name if isinstance(image, str) else "upload")
        overlay = res.overlay()[:, :, ::-1]
        md = (f"> {res.graph.summary}\n\n" if res.graph.summary else "") + res.description()
        if save_db:
            try:
                from .db import DrawingDB

                db = DrawingDB.open(cfg)
                f = db.save_analysis(res, image if isinstance(image, str) else bgr)
                md = f"💾 Saved to the database as **{f.name}** (`{f.id}`): {len(db.diagrams(f.id))} diagram(s), {len(db.zones(f.id))} text zone(s); open it in the **Database** tab.\n\n" + md
            except Exception as e:  # the analysis result is still shown
                md = f"⚠️ Not saved to the database: {e}\n\n" + md
        md += "\n\n**Agent trace**\n\n" + "\n".join(f"{e.step}. `{e.agent}` ({e.seconds:.1f}s): {e.message}" for e in res.graph.trace)
        vimgs = vlm_overlays(res.context.image[:, :, ::-1], res.graph)
        text_img = res.text_only()[:, :, ::-1] if res.graph.text_blocks else None
        return (
            overlay,
            md,
            res.graph.to_json(include_trace=False),
            to_mermaid(res.graph),
            gr.update(value=vimgs, visible=bool(vimgs)),
            vlm_markdown(res.graph),
            text_img,
            text_blocks_markdown(res.graph),
            None if (drawings := res.drawings_only()) is None else drawings[:, :, ::-1],
            steps_html(res.context.snapshots or [], "The page after every step"),
            [(img[:, :, ::-1], diagram_caption(d)) for d, img in res.diagram_crops()],
            diagrams_markdown(res.graph, bool(crop_diagrams)),
        )

    from .export.steps import ZOOM_JS as STEPS_ZOOM_JS
    from .export.steps import steps_html
    from .ui_agents import build_agents_tab
    from .ui_database import build_database_tab
    from .vision.image_utils import load_image
    from .progress import listening
    from .ui_bench import build_benchmark_tab
    from .ui_progress import ProgressTracker
    from .ui_vlm import DIAGRAMS_HINT, diagram_caption, diagrams_markdown, text_blocks_markdown, vlm_markdown, vlm_overlays
    from .ui_workflow import build_workflow_tab, workflow_for_run
    from .workflow import WorkflowError

    with gr.Blocks(title="Hand drawing identifier") as app:
        gr.Markdown("## Hand drawing identifier\nShapes, how they are nested and connected, and the text inside/near them.")
        with gr.Tab("Analyse"):
            with gr.Row():
                with gr.Column(scale=1):
                    # filepath + image_mode None: the uploaded file as it is (name, bytes, colour mode) for the database
                    image = gr.Image(type="filepath", image_mode=None, label="Drawing", sources=["upload", "clipboard"])  # no webcam
                    vlm = gr.Dropdown(choices, value=base_cfg.default_vlm if base_cfg.default_vlm in choices else "auto", label="VLM for all agents (auto = every available VLM reads the picture)")
                    custom = gr.Textbox(label="custom VLM spec", placeholder="ollama:qwen2.5vl:7b  |  openai_compatible:Qwen/Qwen2.5-VL-7B-Instruct@http://localhost:8000/v1")
                    with gr.Accordion("Per-agent VLM", open=False):
                        agent_dd = [gr.Dropdown([DEFAULT, "none"] + profiles, value=DEFAULT, label=a) for a in AGENT_SLOTS]
                    mode = gr.Radio(["pipeline", "langgraph", "planner"], value=base_cfg.orchestrator.mode, label="Orchestration (pipeline / langgraph = the graph in the Workflow tab)")
                    detector = gr.Radio(["cv", "cv+spiral", "cv+yolo", "cv+yolo+spiral", "yolo"], value=base_cfg.shapes.detector, label="Shape detector")
                    weights = gr.Textbox(value=base_cfg.shapes.weights or "", label="Local detector weights")
                    ocr = gr.Radio(["vlm", "consensus", "tesseract", "easyocr", "trocr", "none"], value=base_cfg.text.ocr, label="Text reading (consensus = local-first cascade)")
                    verify = gr.Checkbox(value=base_cfg.verifier.enabled, label="VLM verification loop")
                    cut_far = gr.Checkbox(
                        value=base_cfg.preprocess.clean_prose,
                        label="Cut out text far from the drawings (find shapes only in the drawings; the cut text is in 'Text only')",
                    )
                    crop_diagrams = gr.Checkbox(
                        value=base_cfg.diagrams.enabled, label="Crop each diagram (shown one by one in the Diagrams tab)"
                    )
                    reach = gr.Slider(
                        0.004, 0.04, value=base_cfg.preprocess.clean_reach, step=0.002,
                        label="How close text must be to a drawing to stay (x page diagonal; larger keeps more words)",
                    )
                    save_db = gr.Checkbox(
                        value=base_cfg.database.save_analyses,
                        label="Save to the drawings database (file, diagrams, text zones; see the Database tab)",
                    )
                    go = gr.Button("Analyse", variant="primary")
                    with gr.Accordion("VLM availability", open=False):
                        gr.Dataframe(availability(), headers=["profile", "provider", "model", "available", "status"], interactive=False)
                with gr.Column(scale=2):
                    with gr.Tab("Detections"):
                        overlay = gr.Image(label="Detections (all agents, fused)")
                    with gr.Tab("Text only"):
                        text_img = gr.Image(label="Only the parts of the page that are text, cut out (no drawings)", interactive=False)
                        text_md = gr.Markdown("Run an analysis to see the text-only parts of the page.")
                    with gr.Tab("Diagrams"):
                        diagrams_gal = gr.Gallery(label="Each diagram on the page, cropped", columns=2, height="auto", object_fit="contain")
                        diagrams_md = gr.Markdown(DIAGRAMS_HINT)
                    with gr.Tab("Drawings only"):
                        drawings_img = gr.Image(
                            label="The page without the text far from the drawings (tick 'Cut out text far from the drawings')",
                            interactive=False,
                        )
                    with gr.Tab("Steps"):
                        steps = gr.HTML(steps_html([]), js_on_load=STEPS_ZOOM_JS)  # click a picture to zoom
                    with gr.Accordion("VLM interpretation of the whole picture", open=True):
                        vlm_img = gr.Gallery(label="What each VLM sees", columns=3, height=320, object_fit="contain", visible=False)
                        vlm_md = gr.Markdown("Run an analysis to see how each available VLM reads the full drawing (VLM `auto` = every available model).")
                    gr.Markdown("#### Detections")
                    desc = gr.Markdown()
                    with gr.Tab("JSON"):
                        js = gr.Code(language="json")
                    with gr.Tab("Mermaid"):
                        mm = gr.Code()
        build_benchmark_tab(gr, config_path)
        workflow = build_workflow_tab(gr)
        build_agents_tab(gr, config_path, workflow)
        build_database_tab(gr, config_path)
        go.click(
            run,
            [image, vlm, custom, mode, detector, weights, ocr, verify, cut_far, reach, crop_diagrams, save_db, workflow, *agent_dd],
            [overlay, desc, js, mm, vlm_img, vlm_md, text_img, text_md, drawings_img, steps, diagrams_gal, diagrams_md],
            show_progress_on=[overlay, text_img],
        )
    return app


def launch(config_path: str | None = None, host: str = "127.0.0.1", port: int = 7860, share: bool = False, open_browser: bool = False) -> None:
    build_app(config_path).launch(server_name=host, server_port=port, share=share, inbrowser=open_browser)


