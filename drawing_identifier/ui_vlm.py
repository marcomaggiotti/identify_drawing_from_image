"""Each VLM's interpretation of the whole picture, and the text-only blocks, shown in the Analyse tab.

The ``vlm_analyst`` agent asks the VLM to read the full drawing at once; that answer is merged
into the geometric detections. With ``default_vlm: auto`` (no model chosen) every other available
VLM reads the page too (``vlm_analyst.compare``). All answers are kept unmerged in
``graph.vlm_readings``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .export.formats import describe
from .export.render import render_overlay
from .schema import DiagramGraph

NO_VLM = (
    "**No VLM interpretation.** No vision-language model was available, so only the classical pipeline ran. "
    "Pick a model in *VLM for all agents*, set an API key (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`) "
    "in `.env`, or run a local model: Ollama (`ollama pull qwen2.5vl:3b`) or SmolVLM (`start.bat full`). "
    "The Agents tab shows which models are reachable."
)


def reading_graph(r: dict[str, Any]) -> DiagramGraph | None:
    return DiagramGraph.model_validate(r["graph"]) if r.get("graph") else None


def reading_markdown(r: dict[str, Any]) -> str:
    role = "merged into the detections" if r.get("merged") else "second opinion, not merged"
    head = f"### `{r['model']}` · {role}"
    if r.get("error"):
        return f"{head}\n\nIts answer could not be used: `{r['error']}`"
    vg = reading_graph(r)
    md = [head]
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


def vlm_markdown(g: DiagramGraph) -> str:
    if not g.vlm_readings:
        why = next((e.message for e in reversed(g.trace) if e.agent == "vlm_analyst"), None)
        return NO_VLM if not why or "VLM" in why or "no VLM" in why else f"**No VLM interpretation:** {why}"
    n = len(g.vlm_readings)
    intro = f"{n} VLMs read the whole picture; the first one was merged into the detections.\n\n" if n > 1 else ""
    return intro + "\n\n---\n\n".join(reading_markdown(r) for r in g.vlm_readings)


def vlm_overlays(image_rgb: np.ndarray | None, g: DiagramGraph) -> list[tuple[np.ndarray, str]]:
    """What each VLM saw, drawn on the page (RGB), with the model as caption."""
    if image_rgb is None:
        return []
    bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])
    out = []
    for r in g.vlm_readings:
        vg = reading_graph(r)
        if vg is not None:
            out.append((render_overlay(bgr, vg)[:, :, ::-1], r["model"] + (" (merged)" if r.get("merged") else "")))
    return out


def text_blocks_markdown(g: DiagramGraph) -> str:
    """The text-only blocks (``text_blocks`` agent) with what was read in them."""
    if not g.text_blocks:
        return "No text-only part found (or the `text_blocks` step is switched off in the Workflow tab)."
    lines = [f"**{len(g.text_blocks)} text-only block(s)**: writing with no drawing in it (prose, formulas)."]
    for b in g.text_blocks:
        x0, y0, x1, y1 = b["bbox"]
        read = f": {b['text']}" if b.get("text") else (" (not read yet: choose a text reader)" if b.get("text_ids") else "")
        lines.append(f"- **{b['id']}** at ({x0}, {y0})–({x1}, {y1}){read}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- diagrams
DIAGRAMS_HINT = "Run an analysis to see each diagram on the page cropped on its own."


def diagram_caption(d: dict) -> str:
    parts = [d["id"]]
    if d.get("shape_ids"):
        parts.append(f"{len(d['shape_ids'])} shape(s)")
    if d.get("text_ids"):
        parts.append(f"{len(d['text_ids'])} text(s)")
    return " · ".join(parts)


def diagrams_markdown(g, enabled: bool = True) -> str:
    if not enabled:
        return "Tick **Crop each diagram** to find the diagrams on the page and show each one here."
    if not g.diagrams:
        return "No diagram found on this page: no closed outline clearly taller than a line of text."
    texts = {t.id: t.text for t in g.texts}
    rows = [f"**{len(g.diagrams)} diagram(s)**, top to bottom. Each crop is saved as `<name>_diagram_<id>.png`.", ""]
    for d in g.diagrams:
        x0, y0, x1, y1 = d["bbox"]
        words = [texts[t] for t in d.get("text_ids", []) if texts.get(t)]
        line = f"- **{d['id']}** {x1 - x0}×{y1 - y0}px at ({x0}, {y0}): {len(d.get('shape_ids', []))} shape(s), {len(d.get('text_ids', []))} text(s)"
        if words:
            line += ": " + ", ".join(f"“{w}”" for w in words[:8])
        rows.append(line)
    return "\n".join(rows)
