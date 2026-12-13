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


PROBLEM_ICONS = {"error": "⛔", "warning": "⚠️", "info": "ℹ️"}
INTRO = (
    "### Analysis workflow\n"
    "Each box is one agent; an arrow means *runs after*. Move, connect, add, switch off or re-configure steps: "
    "the **Analyse** tab runs this graph. `verifier` runs the whole verify-and-fix loop."
)


def _resource(name: str) -> str:
    """A file shipped in ``drawing_identifier/resources`` (the editor's script and style)."""
    return resources.files("drawing_identifier").joinpath(f"resources/{name}").read_text(encoding="utf-8")


def editor_js(catalog: dict | None = None, tools: dict | None = None) -> str:
    """The editor's script with the agent catalogue and each step's tools filled in as JSON."""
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
    return _status(wf), wf.to_json(), _save_for_download(wf)


def _status(wf: Workflow) -> str:
    """The run order, then every problem found, then "Ready" when none of them is an error."""
    problems = wf.validate()
    lines = [f"**Run order:** {wf.run_order_text()}"]
    lines += [f"- {PROBLEM_ICONS[s]} {m}" for s, m in problems]
    if not any(s == "error" for s, _ in problems):
        lines.append("\n✅ Ready: **Analyse** (pipeline mode) runs this graph.")
    return "\n".join(lines)


def _save_for_download(wf: Workflow) -> str:
    """Write the workflow where the download button can serve it; returns the path."""
    path = Path(tempfile.gettempdir()) / "drawid_workflow.json"
    path.write_text(wf.to_json(), encoding="utf-8")
    return str(path)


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
    """Create the Workflow tab; returns the editor, whose value is the workflow the Analyse tab runs."""
    default_json = default_workflow().to_json(indent=None)
    status, _, download_path = check(default_json)
    with gr.Tab("Workflow"):
        gr.Markdown(INTRO)
        editor = gr.HTML(
            value=default_json,
            html_template='<div class="wf-root"></div>',
            css_template=_resource("workflow_editor.css"),
            js_on_load=editor_js(),
            elem_id="wf-editor",
            apply_default_css=False,
        )
        status_md = gr.Markdown(status)
        with gr.Row():
            reset = gr.Button("Reset to the default workflow")
            download = gr.DownloadButton("Download workflow JSON", value=download_path)
            upload = gr.UploadButton("Load workflow JSON", file_types=[".json"])
        with gr.Accordion("Workflow as JSON", open=False):
            code = gr.Code(value=default_workflow().to_json(), language="json", interactive=True)
            apply = gr.Button("Apply this JSON")

        def on_apply(text):
            """Put the JSON typed in the code box into the editor (an invalid one leaves the editor as it was)."""
            try:
                return Workflow.parse(text).to_json(indent=None)
            except Exception as e:  # keep the editor as it was, show why
                raise gr.Error(f"not a valid workflow: {e}")

        editor.change(check, editor, [status_md, code, download])
        reset.click(lambda: default_json, None, editor)
        upload.upload(_read_upload, upload, editor)
        apply.click(on_apply, code, editor)
    return editor


def _read_upload(f) -> str:
    """The text of an uploaded workflow file (Gradio gives a path, or a file object in older versions)."""
    return Path(f if isinstance(f, str) else f.name).read_text(encoding="utf-8")
