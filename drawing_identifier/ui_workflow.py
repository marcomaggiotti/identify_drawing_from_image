"""Workflow tab: the analysis pipeline as a graph you edit with the mouse.

The editor itself is plain JavaScript (``resources/workflow_editor.js``) inside a
``gr.HTML`` component whose value is the workflow JSON; Python validates every
change, shows the run order and offers load / download. The Analyse tab runs
whatever graph is here (in pipeline mode).
"""

from __future__ import annotations

import json
import tempfile
from importlib import resources
from pathlib import Path

from .workflow import Workflow, WorkflowError, agent_catalog, default_workflow


def _resource(name: str) -> str:
    return resources.files("drawing_identifier").joinpath(f"resources/{name}").read_text(encoding="utf-8")


def editor_js(catalog: dict | None = None, tools: dict | None = None) -> str:
    from .step_tools import step_tools

    js = _resource("workflow_editor.js").replace("__CATALOG__", json.dumps(catalog or agent_catalog()))
    # "</" inside the source code must not close an inline <script>
    return js.replace("__TOOLS__", json.dumps(tools if tools is not None else step_tools()).replace("</", "<\\/"))


def check(value: str) -> tuple[str, str, str | None]:
    """Editor value -> (status markdown, pretty JSON, downloadable file)."""
    try:
        wf = Workflow.parse(value or "{}")
    except (ValueError, WorkflowError) as e:
        return f"**Invalid workflow JSON:** {e}", value or "", None
    problems = wf.validate()
    icon = {"error": "⛔", "warning": "⚠️", "info": "ℹ️"}
    lines = [f"**Run order:** {wf.run_order_text()}"]
    lines += [f"- {icon[s]} {m}" for s, m in problems]
    if not any(s == "error" for s, _ in problems):
        lines.append("\n✅ Ready: **Analyse** (pipeline mode) runs this graph.")
    path = Path(tempfile.gettempdir()) / "drawid_workflow.json"
    path.write_text(wf.to_json(), encoding="utf-8")
    return "\n".join(lines), wf.to_json(), str(path)


def workflow_for_run(value: str | None) -> dict | None:
    """The editor value as a config override; None means the built-in default."""
    if not value:
        return None
    wf = Workflow.parse(value)
    errors = [m for s, m in wf.validate() if s == "error"]
    if errors:
        raise WorkflowError("; ".join(errors))
    return json.loads(wf.to_json())


def build_workflow_tab(gr):
    default_json = default_workflow().to_json(indent=None)
    with gr.Tab("Workflow"):
        gr.Markdown(
            "### Analysis workflow\n"
            "Each box is one agent; an arrow means *runs after*. Move, connect, add, switch off or re-configure steps: "
            "the **Analyse** tab runs this graph. `verifier` runs the whole verify-and-fix loop."
        )
        editor = gr.HTML(
            value=default_json,
            html_template='<div class="wf-root"></div>',
            css_template=_resource("workflow_editor.css"),
            js_on_load=editor_js(),
            elem_id="wf-editor",
            apply_default_css=False,
        )
        status = gr.Markdown(check(default_json)[0])
        with gr.Row():
            reset = gr.Button("Reset to the default workflow")
            download = gr.DownloadButton("Download workflow JSON", value=check(default_json)[2])
            upload = gr.UploadButton("Load workflow JSON", file_types=[".json"])
        with gr.Accordion("Workflow as JSON", open=False):
            code = gr.Code(value=default_workflow().to_json(), language="json", interactive=True)
            apply = gr.Button("Apply this JSON")

        def on_change(v):
            return check(v)

        def on_upload(f):
            return Path(f if isinstance(f, str) else f.name).read_text(encoding="utf-8")

        def on_apply(text):
            try:
                return Workflow.parse(text).to_json(indent=None)
            except Exception as e:  # keep the editor as it was, show why
                raise gr.Error(f"not a valid workflow: {e}")

        editor.change(on_change, editor, [status, code, download])
        reset.click(lambda: default_json, None, editor)
        upload.upload(on_upload, upload, editor)
        apply.click(on_apply, code, editor)
    return editor
