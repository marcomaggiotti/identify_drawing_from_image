"""Each VLM's interpretation of the drawing, and the text-only blocks, shown in the Analyse tab.

The ``vlm_analyst`` agent asks the VLM to read each diagram's crop (``text.scope: diagrams``, the
default) or the whole page (``text.scope: page``); that answer is merged into the geometric
detections. With ``default_vlm: auto`` (no model chosen) every other available
VLM reads the page too (``vlm_analyst.compare``). All answers are kept unmerged in
``graph.vlm_readings``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .agents.scope import UNREAD_KEY
from .export.formats import describe
from .export.render import render_overlay
from .schema import DiagramGraph

NO_VLM = (
    "**No VLM interpretation.** No vision-language model was available, so only the classical pipeline ran. "
    "Pick a model in *VLM for all agents*, set an API key (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`) "
    "in `.env`, or run a local model: Ollama (`ollama pull qwen2.5vl:3b`) or SmolVLM (`start.bat full`). "
    "The Agents tab shows which models are reachable."
)


MAX_WORDS_SHOWN = 8  # words listed per diagram in the Diagrams tab


def reading_graph(r: dict[str, Any]) -> DiagramGraph | None:
    """The graph one VLM saw, rebuilt from its stored reading (None when it failed)."""
    return DiagramGraph.model_validate(r["graph"]) if r.get("graph") else None


def reading_markdown(r: dict[str, Any]) -> str:
    """One VLM's reading: its summary, what it saw and, for the merged one, what it changed."""
    role = "merged into the detections" if r.get("merged") else "second opinion, not merged"
    head = f"### `{r['model']}` · {role}"
    if r.get("error"):
        return f"{head}\n\nIts answer could not be used: `{r['error']}`"
    vg = reading_graph(r)
    md = [head]
    if r.get("scope") == "diagrams":
        md.append(_crops_line(r))
    if vg.summary:
        md.append(f"> {vg.summary}")
    md.append(f"It saw **{len(vg.shapes)}** shapes, **{len(vg.texts)}** texts and **{len(vg.connections)}** connections.")
    body = describe(vg)
    if body.strip():
        md.append(body)
    if r.get("fusion"):
        md.append(_fusion_line(r["fusion"]))
    return "\n\n".join(md)


def _crops_line(r: dict[str, Any]) -> str:
    """Which diagram crops the VLM was shown, and those whose answer could not be used."""
    shown = ", ".join(r.get("diagrams", [])) or "none"
    line = f"Shown each diagram's crop on its own: {shown}."
    for f in r.get("failed", []):
        line += f"\n\n{f['diagram']}: its answer could not be used: `{f['error']}`"
    return line


def _fusion_line(f: dict[str, int]) -> str:
    """How much of the merged VLM's answer changed the detections."""
    return (
        "**Merged into the detections:** "
        f"{f.get('matched_shapes', 0)} shapes confirmed, {f.get('retyped', 0)} retyped, {f.get('added_shapes', 0)} added; "
        f"{f.get('texts_filled', 0)} texts transcribed, {f.get('added_texts', 0)} added; {f.get('added_conns', 0)} connections added."
    )


def vlm_markdown(g: DiagramGraph) -> str:
    """Every VLM's reading of the diagrams (or of the whole picture), or why there is none."""
    if not g.vlm_readings:
        return _no_reading(g)
    n = len(g.vlm_readings)
    what = "the diagrams (each crop on its own)" if any(r.get("scope") == "diagrams" for r in g.vlm_readings) else "the whole picture"
    intro = f"{n} VLMs read {what}; the first one was merged into the detections.\n\n" if n > 1 else ""
    return intro + "\n\n---\n\n".join(reading_markdown(r) for r in g.vlm_readings)


def _no_reading(g: DiagramGraph) -> str:
    """Why no VLM read the page: the analyst's own message, or how to make a VLM available."""
    why = next((e.message for e in reversed(g.trace) if e.agent == "vlm_analyst"), None)
    if why and why.startswith("no diagram on the page"):
        return f"**No VLM interpretation:** {why}. Tick *Read the text outside the diagrams too* to show it the whole page."
    if not why or "VLM" in why:  # "no VLM available" and the like: explain how to get one
        return NO_VLM
    return f"**No VLM interpretation:** {why}"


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
        lines.append(f"- **{b['id']}** at ({x0}, {y0})–({x1}, {y1}){_block_reading(g, b)}")
    return "\n".join(lines)


def _block_reading(g: DiagramGraph, b: dict) -> str:
    """What was read in a text-only block, or why nothing was."""
    if b.get("text"):
        return f": {b['text']}"
    if not b.get("text_ids"):
        return ""
    texts = [g.text(t) for t in b["text_ids"]]
    if any(t is not None and t.attributes.get(UNREAD_KEY) for t in texts):
        return " (not read: outside the diagrams; tick *Read the text outside the diagrams too*)"
    return " (not read yet: choose a text reader)"


# ----------------------------------------------------------------------------- diagrams
DIAGRAMS_HINT = "Run an analysis to see each diagram on the page cropped on its own."


def diagram_caption(d: dict) -> str:
    """A diagram crop's caption: its id and how many shapes and texts it holds."""
    parts = [d["id"]]
    if d.get("shape_ids"):
        parts.append(f"{len(d['shape_ids'])} shape(s)")
    if d.get("text_ids"):
        parts.append(f"{len(d['text_ids'])} text(s)")
    if d.get("check"):
        parts.append(CHECK_BADGE.get(d["check"]["consensus"]["status"], "checked"))
    return " · ".join(parts)


def diagrams_markdown(g, enabled: bool = True) -> str:
    """The list under the diagram crops: size, place, counts and the first words of each diagram."""
    if not enabled:
        return "Tick **Crop each diagram** to find the diagrams on the page and show each one here."
    if not g.diagrams:
        return "No diagram found on this page: no closed outline clearly taller than a line of text."
    texts = {t.id: t.text for t in g.texts}
    rows = [f"**{len(g.diagrams)} diagram(s)**, top to bottom. Each crop is saved as `<name>_diagram_<id>.png`.", ""]
    rows += [_diagram_line(d, texts) for d in g.diagrams]
    return "\n".join(rows)


def _diagram_line(d: dict, texts: dict[str, str]) -> str:
    """One diagram as a list item, with the words read inside it."""
    x0, y0, x1, y1 = d["bbox"]
    words = [texts[t] for t in d.get("text_ids", []) if texts.get(t)]
    line = f"- **{d['id']}** {x1 - x0}×{y1 - y0}px at ({x0}, {y0}): {len(d.get('shape_ids', []))} shape(s), {len(d.get('text_ids', []))} text(s)"
    if words:
        line += ": " + ", ".join(f"“{w}”" for w in words[:MAX_WORDS_SHOWN])
    if d.get("check"):
        line += f" · VLM check: {CHECK_BADGE.get(d['check']['consensus']['status'], 'checked')}"
    return line


# --------------------------------------------------------------------------- the VLM check of a diagram
CHECK_BADGE = {  # short form of the consensus status, for captions
    "confirmed": "✅ confirmed",
    "consensus": "✅ readings agree",
    "single": "⚠️ one reading",
    "disputed": "⚠️ readings disagree",
    "best_effort": "⚠️ weak agreement",
    "no_answer": "— no usable reading",
}
VERDICT_ICON = {"correct": "✅ correct", "partly": "🟡 partly", "wrong": "❌ wrong"}
TOOL_LABEL = {"pipeline": "pipeline (the agents' detections)", "vlm": "VLM reading", "vlm-check": "VLM check"}
NO_CHECK = (
    "No VLM check for this diagram: the `diagram_check` step needs a VLM (choose one, or keep `auto` with a "
    "local model such as Ollama `qwen2.5vl:3b`). With `auto` every available VLM checks every diagram."
)


def diagram_check_markdown(d: dict | None) -> str:
    """How every reading of one diagram compares: the consensus, a table of the readings (pipeline,
    each VLM reading, each VLM check), the differences, and each VLM's comments."""
    if d is None:
        return ""
    check = d.get("check")
    if not check:
        return NO_CHECK
    from .ui_database import STATUS_TEXT

    c = check["consensus"]
    out = [f"#### VLM check of {d['id']}: checked by {', '.join(check['checked_by']) or 'no VLM'}", ""]
    status = STATUS_TEXT.get(c["status"], c["status"])
    out.append(f"**Readings compared:** {status}" + (f" ({c['agreement']:.0%} of the votes)" if c.get("value") else ""))
    if c.get("value"):
        out += ["", f"**Agreed reading:** `{c['value']}`"]
        if c.get("details", {}).get("fol"):
            out += ["", f"**Logic:** {c['details']['fol']}"]
    from .export.diagram_cards import check_sections

    for sec in check_sections(d)[:-1]:  # what each VLM sees in the diagram (the comparison is below)
        out += ["", f"**What {sec['title']} sees**", *[f"- {_md(p)}" for p in sec["points"]]]
    if check["differences"]:
        out += ["", "**Where the VLMs disagree with the pipeline**", *[f"- {_md(x)}" for x in check["differences"][:20]]]
    out += ["", "<details><summary>Every reading side by side</summary>", ""]
    out += ["| reading | EGIF | cuts | words | verdict | backs the agreed reading |", "|---|---|---|---|---|---|"]
    out += [_check_row(r) for r in check.get("rows", [])]
    out += ["", "</details>"]
    return "\n".join(out)


def _md(s: str) -> str:
    """A VLM's sentence safe in a Markdown list item (no markup taken from it)."""
    return str(s).replace("*", "\\*").replace("_", "\\_").replace("<", "&lt;").replace("\n", " ")


def _check_row(r: dict) -> str:
    """One reading as a table row; a failed one shows its error instead."""
    head, _, model = r["tool"].partition(":")
    name = f"{TOOL_LABEL.get(head, head)}{f' · {model}' if model else ''}"
    if r.get("error"):
        return f"| {name} | ⚠️ {_cell(r['error'])[:120]} | | | | |"
    egif = f"`{_cell(r['egif'])}`" if r.get("egif") else ("*saw nothing*" if "saw nothing" in (r.get("note") or "") else "—")
    cuts = "—" if r.get("cuts") is None else str(r["cuts"])
    words = _cell(", ".join(r.get("words", [])[:MAX_WORDS_SHOWN])) or "—"
    verdict = VERDICT_ICON.get(r.get("verdict") or "", "—")
    return f"| {name} | {egif} | {cuts} | {words} | {verdict} | {'✅' if r.get('agrees') else '·'} |"


def _cell(s: str) -> str:
    """Text safe inside a Markdown table cell."""
    return str(s).replace("|", "\\|").replace("\n", " ")
