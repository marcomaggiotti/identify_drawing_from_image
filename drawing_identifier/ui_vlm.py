"""The VLM's interpretation of the whole picture, shown in the Analyse tab.

The ``vlm_analyst`` agent asks the VLM to read the full drawing at once; its answer is
merged into the geometric detections, and kept unmerged in ``graph.vlm_reading``.
"""

from __future__ import annotations

import numpy as np

from .export.formats import describe
from .export.render import render_overlay
from .schema import DiagramGraph

NO_VLM = (
    "**No VLM interpretation.** No vision-language model was available, so only the classical pipeline ran. "
    "Pick a model in *VLM for all agents*, set an API key (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`) "
    "in `.env`, or run a local model with Ollama (`ollama pull qwen2.5vl:3b`)."
)


def vlm_graph(g: DiagramGraph) -> DiagramGraph | None:
    data = (g.vlm_reading or {}).get("graph")
    return DiagramGraph.model_validate(data) if data else None


def vlm_markdown(g: DiagramGraph) -> str:
    r = g.vlm_reading
    if not r:
        why = next((e.message for e in reversed(g.trace) if e.agent == "vlm_analyst"), None)
        return NO_VLM if not why or "VLM" in why or "no VLM" in why else f"**No VLM interpretation:** {why}"
    if r.get("error"):
        return f"**{r['model']}** answered, but its answer could not be used: `{r['error']}`"
    vg = vlm_graph(g)
    md = [f"**Model:** `{r['model']}`"]
    if vg.is_drawing is not None:
        md[0] += f" · **is a drawing:** {'yes' if vg.is_drawing else 'no'}"
    if vg.summary:
        md.append(f"> {vg.summary}")
    md.append(f"It saw **{len(vg.shapes)}** shapes, **{len(vg.texts)}** texts and **{len(vg.connections)}** connections.")
    body = describe(vg)
    if body.strip():
        md.append(body)
    f = r.get("fusion") or {}
    if f:
        md.append(
            "**Merged into the detections:** "
            f"{f.get('matched_shapes', 0)} shapes confirmed, {f.get('retyped', 0)} retyped, {f.get('added_shapes', 0)} added; "
            f"{f.get('texts_filled', 0)} texts transcribed, {f.get('added_texts', 0)} added; {f.get('added_conns', 0)} connections added."
        )
    return "\n\n".join(md)


def vlm_overlay(image_rgb: np.ndarray, g: DiagramGraph) -> np.ndarray | None:
    """The VLM's own shapes / texts / connections drawn on the page (RGB)."""
    vg = vlm_graph(g)
    if vg is None or image_rgb is None:
        return None
    return render_overlay(np.ascontiguousarray(image_rgb[:, :, ::-1]), vg)[:, :, ::-1]
