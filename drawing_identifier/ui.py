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

    def run(image, vlm, custom, mode, detector, weights, ocr, verify, workflow, *agent_choices, progress=gr.Progress()):
        if image is None:
            return None, "Upload an image first.", "{}", "", gr.update(visible=False), "", None, ""
        try:
            wf = workflow_for_run(workflow) if mode in ("pipeline", "langgraph") else None
        except WorkflowError as e:
            return None, f"**The workflow in the Workflow tab is invalid:** {e}", "{}", "", gr.update(visible=False), "", None, ""
        sel = custom.strip() if vlm == "custom" else vlm
        overrides: dict = {
            "default_vlm": sel or "auto",
            "orchestrator": {"mode": mode, "workflow": wf},
            "shapes": {"detector": detector, "weights": weights or None},
            "text": {"ocr": ocr},
            "verifier": {"enabled": bool(verify)},
            "agent_vlms": {a: c for a, c in zip(AGENT_SLOTS, agent_choices) if c and c != DEFAULT},
        }
        cfg = load_config(config_path, overrides)
        bgr = np.asarray(image)[:, :, ::-1].copy()
        tracker = ProgressTracker(progress, "Analysing")
        with tracker, listening(tracker):
            res = Orchestrator(cfg).analyze(bgr, source="upload")
        overlay = res.overlay()[:, :, ::-1]
        md = (f"> {res.graph.summary}\n\n" if res.graph.summary else "") + res.description()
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
        )

    from .ui_agents import build_agents_tab
    from .progress import listening
    from .ui_bench import build_benchmark_tab
    from .ui_progress import ProgressTracker
    from .ui_vlm import text_blocks_markdown, vlm_markdown, vlm_overlays
    from .ui_workflow import build_workflow_tab, workflow_for_run
    from .workflow import WorkflowError

    with gr.Blocks(title="Hand drawing identifier") as app:
        gr.Markdown("## Hand drawing identifier\nShapes, how they are nested and connected, and the text inside/near them.")
        with gr.Tab("Analyse"):
            with gr.Row():
                with gr.Column(scale=1):
                    image = gr.Image(type="numpy", label="Drawing")
                    vlm = gr.Dropdown(choices, value=base_cfg.default_vlm if base_cfg.default_vlm in choices else "auto", label="VLM for all agents (auto = every available VLM reads the picture)")
                    custom = gr.Textbox(label="custom VLM spec", placeholder="ollama:qwen2.5vl:7b  |  openai_compatible:Qwen/Qwen2.5-VL-7B-Instruct@http://localhost:8000/v1")
                    with gr.Accordion("Per-agent VLM", open=False):
                        agent_dd = [gr.Dropdown([DEFAULT, "none"] + profiles, value=DEFAULT, label=a) for a in AGENT_SLOTS]
                    mode = gr.Radio(["pipeline", "langgraph", "planner"], value=base_cfg.orchestrator.mode, label="Orchestration (pipeline / langgraph = the graph in the Workflow tab)")
                    detector = gr.Radio(["cv", "cv+spiral", "cv+yolo", "cv+yolo+spiral", "yolo"], value=base_cfg.shapes.detector, label="Shape detector")
                    weights = gr.Textbox(value=base_cfg.shapes.weights or "", label="Local detector weights")
                    ocr = gr.Radio(["vlm", "consensus", "tesseract", "easyocr", "trocr", "none"], value=base_cfg.text.ocr, label="Text reading (consensus = local-first cascade)")
                    verify = gr.Checkbox(value=base_cfg.verifier.enabled, label="VLM verification loop")
                    go = gr.Button("Analyse", variant="primary")
                    with gr.Accordion("VLM availability", open=False):
                        gr.Dataframe(availability(), headers=["profile", "provider", "model", "available", "status"], interactive=False)
                with gr.Column(scale=2):
                    with gr.Tab("Detections"):
                        overlay = gr.Image(label="Detections (all agents, fused)")
                    with gr.Tab("Text only"):
                        text_img = gr.Image(label="Only the parts of the page that are text, cut out (no drawings)", interactive=False)
                        text_md = gr.Markdown("Run an analysis to see the text-only parts of the page.")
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
        go.click(run, [image, vlm, custom, mode, detector, weights, ocr, verify, workflow, *agent_dd], [overlay, desc, js, mm, vlm_img, vlm_md, text_img, text_md], show_progress_on=[overlay, text_img])
    return app


def launch(config_path: str | None = None, host: str = "127.0.0.1", port: int = 7860, share: bool = False, open_browser: bool = False) -> None:
    build_app(config_path).launch(server_name=host, server_port=port, share=share, inbrowser=open_browser)


