"""What each workflow step did, as bullet points for the Steps notebook.

Each step's one-line summary says what it found; these points say what it did to get there, with
the numbers of this page: for the preprocessing, the crop, the scale, the turn and how it was
decided, the cleaning and the pen width. They are read from the blackboard right after the step
ran, so they describe this run, not the step in general. A step without its own writer gets its
summary split into points.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable

HOW_TURNED = {
    "fixed": "fixed in the settings (preprocess.orientation)",
    "classical": "estimated from the direction of the lines of writing",
    "classical+vlm": "estimated from the lines of writing, confirmed by the VLM",
    "vlm": "the VLM saw the page upside down and turned it 180° more",
}
# what triage found, by the reason it gives (vision.diagram_first.Region.reasons)
REASONS = {"line of identity": "heavy bar with its words", "oval": "oval drawn open or broken", "closed outline": "closed outline",
           "given by you": "rectangle given by you"}


def step_points(agent: str, ctx: Any, rep: Any) -> list[str]:
    """The bullet points of one finished step (empty for a skipped step: its summary says why).

    Never raises: a point that cannot be worked out is left out, the notebook must not break.
    """
    if rep.skipped:
        return []
    writer = POINTS.get(agent)
    try:
        points = writer(ctx, rep) if writer else []
    except Exception:  # a missing field on an odd page: fall back to the summary
        points = []
    return [*([p for p in points if p] or _split(rep.summary)), *opencv_points(agent)]


def opencv_points(agent: str) -> list[str]:
    """How the step uses OpenCV (``cv2``), as its last bullet: which functions, on what, and why.
    A step that does not use OpenCV says so (and what it uses instead), so every step answers it."""
    how = OPENCV.get(agent)
    return [f"OpenCV: {how}"] if how else []


# How each step uses OpenCV, written from the code of the step (agents/ and vision/). scikit-image
# (skeletonize) and SciPy (k-d trees, labelling) are named where they do part of the work.
OPENCV: dict[str, str] = {
    "preprocess": (
        "the scan is turned grey (cvtColor), its uneven lighting flattened (a morphological close and a median blur "
        "estimate the paper, CLAHE + normalize stretch the contrast), then inked with Otsu's threshold; small specks are "
        "dropped by size (connectedComponentsWithStats), ruled lines removed with long thin morphological opens, the "
        "page cropped from its bright paper (Gaussian blur + Otsu + open) and turned upright (rotate, resize); when a VLM "
        "checks the orientation, the page and its upside-down copy are put side by side for it (resize, copyMakeBorder, "
        "hconcat, putText)"
    ),
    "triage": (
        "the pen width is measured with a distance transform; ink pieces are labelled (connectedComponentsWithStats) "
        "and measured (minAreaRect, convexHull, boundingRect) to find heavy bars, open or broken ovals and closed loops; "
        "dilate joins the pieces of one diagram, pointPolygonTest tells what lies inside a loop "
        "(the skeleton of a stroke comes from scikit-image)"
    ),
    "separate": (
        "each diagram keeps the ink near its outlines and bars (distance transform, dilate, polylines); the text far "
        "from it is cut out by its connected pieces (connectedComponentsWithStats), and the area of a piece's convex "
        "hull (convexHull, contourArea) tells a spread-out stroke of the drawing from a word; each diagram's own "
        "picture is then its rectangle of the cleaned page (plain NumPy slicing)"
    ),
    "shapes": (
        "gaps in outlines are closed (morphologyEx close), regions filled (fillPoly, floodFill) and their outlines taken "
        "with findContours; each outline is classed by fitting: fitEllipse and minAreaRect for ovals, approxPolyDP and "
        "arcLength for polygons, minEnclosingTriangle for triangles, contourArea and convexHull for how closed and full "
        "it is; adaptive thresholds and an ellipse vote (oval ensemble) find faint ovals"
    ),
    "connections": (
        "the ink left once the shapes' rings are removed (dilate) is thinned to one pixel (scikit-image skeletonize); "
        "its branches become lines, a distance transform gives their thickness (heavy or thin) and polylines draws "
        "them back to check what they cover"
    ),
    "text_layout": (
        "the text ink is labelled (connectedComponentsWithStats) to measure the letter height, smeared along the lines "
        "of writing with a wide dilate, and labelled again: each blob is one word or line of text"
    ),
    "topology": (
        "pointPolygonTest says whether a point or an outline lies inside another shape's outline (what is inside "
        "what); SciPy k-d trees find what touches"
    ),
    "diagrams": (
        "closed loops are found by filling the paper from the border (floodFill: what stays unfilled is enclosed) and "
        "their outlines taken with findContours; dilate and connectedComponentsWithStats grow each loop, bar or oval "
        "into the ink round it, so a diagram is everything that touches; morphologyEx removes the ruled lines first"
    ),
    "text_reader": "each text's box is cut from the page and enlarged with resize so the OCR or VLM can read small writing",
    "vlm_analyst": "not used: the picture is sent to the VLM as it is (only resized when it is too large)",
    "verifier": "not used: the VLM compares the page with the detections drawn on it",
    "eg": "pointPolygonTest places each word and line end inside or outside the cuts (ovals) to read the existential graph",
    "text_blocks": (
        "the prose's ink is labelled (connectedComponentsWithStats) and joined into paragraphs with dilate; "
        "rectangle and putText draw the blocks on the step's picture"
    ),
    "diagram_check": (
        "the diagram as drawn and as found are put side by side for the VLM (resize, putText for the two titles, "
        "cvtColor to colour)"
    ),
}


def _split(summary: str) -> list[str]:
    """A summary with several parts (``a; b; c``) as one point each; a single part gives none."""
    parts = [s.strip() for s in (summary or "").split(";") if s.strip()]
    return parts if len(parts) > 1 else []


def _pct(part: float, whole: float) -> str:
    """``part`` as a percentage of ``whole``."""
    if not whole or not part:
        return "0%"
    share = part / whole
    return "under 1%" if share < 0.01 else f"{share:.0%}"


# ------------------------------------------------------------------ one writer per step
def _preprocess(ctx, rep) -> list[str]:
    """Crop, scale, turn, cleaning and pen width of the working image."""
    prep, cfg = ctx.prep, ctx.config.preprocess
    ow, oh = prep.original_size
    w, h = prep.size
    notes = " ".join(prep.notes)
    out = [f"Loaded the scan: {ow}×{oh} px."]
    if prep.crop:
        x, y, cw, ch = prep.crop
        out.append(f"Found the paper inside the scanner frame and cropped to it: {cw}×{ch} px at ({x}, {y}).")
    else:
        out.append("No scanner frame around the paper: the whole scan is used." if cfg.crop_page else "Page crop switched off: the whole scan is used.")
    out.append(f"Scaled ×{prep.scale:.2f} to a working image of {w}×{h} px (longest side at most {cfg.max_side}).")
    how = HOW_TURNED.get(rep.data.get("orientation_method"), rep.data.get("orientation_method", ""))
    out.append(f"Turned {prep.rotation}°: {how}." if prep.rotation else f"Kept upright (0°): {how}.")
    if "negative scan" in notes:
        out.append("The scan was a negative (light ink on dark): inverted.")
    out.append("Flattened the background (stains, uneven light), raised the local contrast and separated ink from paper: "
               f"ink covers {_pct(float(prep.page_ink.sum()), prep.page_ink.size)} of the page.")
    out.append(_rules_point(prep, cfg))
    out.append(f"Measured the pen: normal stroke {prep.stroke_width:.1f} px, heavy stroke {prep.heavy_width:.1f} px "
               "(later steps size their thresholds on these).")
    if prep.ink_full is not None and "far_text_mask" in ctx.artifacts:
        cut = float(ctx.artifacts["far_text_mask"].sum())
        out.append(f"Set aside the text far from the drawings (preprocess.clean_prose): {_pct(cut, float(prep.ink_full.sum()))} of the ink.")
    return out


def _rules_point(prep, cfg) -> str:
    """What happened to the printed lines of ruled paper."""
    if not cfg.remove_rules:
        return "Ruled-line removal switched off."
    n = int(prep.rules.sum()) if prep.rules is not None else 0
    if not n:
        return "Looked for the printed lines of ruled paper: none found."
    return f"Removed the printed lines of ruled paper: {n} px, {_pct(n, n + float(prep.ink.sum()))} of the dark pixels."


def _triage(ctx, rep) -> list[str]:
    """The diagram regions found first, by kind, and the page's mix."""
    page = ctx.graph.page or {}
    return _region_points(page) + _mix_points(page)


def _region_points(page: dict) -> list[str]:
    """The size of the handwriting, the parts of diagrams found first (by kind), and the regions
    they were grouped into."""
    from ..agents.perception import region_table

    regions, reasons = page.get("diagram_regions") or [], page.get("diagram_reasons") or []
    where = [f"{r['id']}: x {r['x']}, y {r['y']}, {r['width']} × {r['height']} px" for r in region_table(regions)]
    measured = f"Measured the handwriting: a line of text is about {page.get('line_height', 0):.0f} px high."
    if page.get("method") == "given":
        return [measured, f"Used the {len(regions)} rectangle(s) you gave instead of looking for the diagrams.", *where]
    kinds = Counter(r for rs in reasons for r in rs)
    found = ", ".join(f"{n} × {REASONS.get(k, k)}" for k, n in kinds.items())
    return [
        measured,
        f"Looked for the parts of hand-drawn diagrams before anything else: {found or 'none found'}.",
        f"Grouped them into {len(regions)} diagram region(s), each grown to take in its words:",
        *where,
    ]


def _mix_points(page: dict) -> list[str]:
    """The page's mix of contents (estimated by the VLM or from the ink), and what the VLM says of
    its diagrams."""
    out = []
    mix = ", ".join(f"{k} {v:.0%}" for k, v in (page.get("contents") or {}).items() if v >= 0.01)
    if mix:
        by = "the VLM's estimate" if page.get("method") == "vlm" else "ink inside vs outside the regions"
        out.append(f"Page mix ({by}): {mix}.")
    if page.get("diagram_kinds"):
        out.append("Kinds of diagram (VLM): " + ", ".join(page["diagram_kinds"]) + ".")
    if page.get("description"):
        out.append(f"VLM's description: {page['description']}")
    return out


def _separate(ctx, rep) -> list[str]:
    """How the ink was split into the diagram and the text channels."""
    prep = ctx.prep
    total = float(prep.page_ink.sum())
    text = float(ctx.artifacts["far_text_mask"].sum()) if "far_text_mask" in ctx.artifacts else 0.0
    margin = ctx.config.separate.margin_lines
    out = [
        f"Diagram channel: the ink of the {rep.data.get('n_regions', 0)} triage region(s) grown by {margin:g} line(s), "
        f"plus whole strokes mostly inside them and open frames round them: {_pct(total - text, total)} of the ink.",
        f"Text channel: everything else, {_pct(text, total)} of the ink, set aside as prose.",
    ]
    if not ctx.parts:
        return out + ["From here on shapes, lines and diagrams see only the diagram channel; the text steps read the text channel."]
    return out + [
        f"Cut the diagram channel into {len(ctx.parts)} picture(s), one per diagram ({', '.join(p.id for p in ctx.parts)}): "
        "each holds only its own diagram's ink on white paper, framed so its lines are never cut (see the cards below).",
        "From here on the shapes, lines, words and their relations are found in each picture on its own; "
        "these same pictures are the ones in the Diagrams tab.",
    ]


def _shapes(ctx, rep) -> list[str]:
    """Which detector ran, and the shapes it found by kind."""
    g, cfg = ctx.graph, ctx.config.shapes
    kinds = Counter(s.type.value for s in g.shapes)
    out = [f"Searched the ink for closed outlines with the '{cfg.detector}' detector."]
    out.append("Found " + (", ".join(f"{n} {k}" for k, n in sorted(kinds.items())) if kinds else "no shape") + ".")
    crossed = sum(s.crossed_out for s in g.shapes)
    if crossed:
        out.append(f"{crossed} shape(s) look crossed out.")
    return out + [p for p in _split(rep.summary) if "detector" in p or "ensemble" in p]


def _connections(ctx, rep) -> list[str]:
    """The lines left after erasing the outlines, by kind, and what their ends touch."""
    cs = ctx.graph.connections
    heavy = sum(c.heavy for c in cs)
    arrows = sum(any(e.is_head for e in c.endpoints) for c in cs)
    free = sum(1 for c in cs for e in c.endpoints if e.attachment == "free")
    return [
        "Erased the shape outlines and traced the strokes left over.",
        f"Kept {len(cs)} line(s): {heavy} heavy (lines of identity), {len(cs) - heavy} thin, {arrows} with an arrow head.",
        f"{free} line end(s) touch nothing yet (attached later by the topology step)." if cs else "",
    ]


def _text_layout(ctx, rep) -> list[str]:
    """The text regions found, by channel, and the text height."""
    texts = ctx.graph.texts
    prose = sum(1 for t in texts if t.attributes.get("channel") == "text")
    return [
        "Grouped the remaining small strokes into words and lines.",
        f"{len(texts) - prose} text region(s) in the diagrams, {prose} in the text channel (prose).",
        f"Typical text height {rep.data.get('text_height', 0):.0f} px.",
        "Nothing is read yet: the text reader does that later.",
    ]


def _topology(ctx, rep) -> list[str]:
    """Nesting, text placement and what the lines connect."""
    g = ctx.graph
    inside = sum(1 for t in g.texts if t.inside_shape_id)
    attached = sum(1 for c in g.connections if len(c.attached_ids()) >= 2)
    depth = max((s.depth for s in g.shapes), default=0)
    return [
        f"Worked out which shape is inside which: deepest nesting {depth}.",
        f"Placed the texts: {inside} inside a shape, {len(g.texts) - inside} outside.",
        f"Attached the line ends: {attached} of {len(g.connections)} line(s) join two things.",
        f"{len(g.relations)} relation(s) in all.",
    ]


def _diagrams(ctx, rep) -> list[str]:
    """Each diagram with its size and what it holds."""
    if ctx.parts:
        out = ["The diagrams cut out by the separate step, each listed with what was found in its own picture."]
    else:
        out = ["Started from the triage regions and the shapes, grew each to the whole drawing (frames, lines leaving it), and split drawings that are clearly two."]
    for d in ctx.graph.diagrams:
        x0, y0, x1, y1 = d["bbox"]
        out.append(f"{d['id']}: {x1 - x0}×{y1 - y0} px with {len(d.get('shape_ids', []))} shape(s), "
                   f"{len(d.get('connection_ids', []))} line(s), {len(d.get('text_ids', []))} text(s).")
    return out


def _text_reader(ctx, rep) -> list[str]:
    """How many texts were read, and by what."""
    texts = ctx.graph.texts
    read = [t for t in texts if t.text]
    sample = ", ".join(f"“{t.text}”" for t in read[:6])
    out = _split(rep.summary) or [rep.summary]
    out.append(f"{len(read)} of {len(texts)} text region(s) now have a reading" + (f", e.g. {sample}." if sample else "."))
    if ctx.config.text.scope != "page":
        out.append("Only the diagrams' texts are read (text.scope); the prose is left for 'read all text'.")
    return out


def _eg(ctx, rep) -> list[str]:
    """The existential graph: cuts, lines, spots and problems."""
    eg = ctx.graph.eg or {}
    out = [f"Read the page as a Peirce existential graph: {rep.summary.split(':')[0]}."]
    if eg.get("egif"):
        out.append(f"EGIF: {eg['egif'][:200]}")
    if eg.get("fol"):
        out.append(f"Logic: {eg['fol'][:200]}")
    if rep.data.get("n_issues"):
        out.append(f"{rep.data['n_issues']} possible detection problem(s), {rep.data.get('n_errors', 0)} of them errors (see the list under the result).")
    return out


def _text_blocks(ctx, rep) -> list[str]:
    """The prose blocks and their share of the ink."""
    return [
        "Removed the diagram ink and long non-writing strokes (rules, brackets, borders), then grouped what was left into blocks by line and word spacing.",
        f"{rep.data.get('n_blocks', 0)} text-only block(s), {rep.data.get('ink_share', 0):.0%} of the ink, holding {rep.data.get('n_text_items', 0)} text item(s).",
    ]


def _diagram_check(ctx, rep) -> list[str]:
    """Which VLMs checked, then one line per diagram: the verdicts and whether the readings agree."""
    out = [
        "Showed each VLM every diagram as drawn beside what the pipeline found, with the pipeline's reading "
        "(shapes, lines, words, EGIF); each gave a verdict, counted the cuts, read the words and wrote its own EGIF.",
        f"Checked by: {', '.join(_checkers(ctx.graph)) or 'no VLM'}.",
    ]
    for d in ctx.graph.diagrams:
        check = d.get("check")
        if not check:
            continue
        said = ", ".join(f"{k} {v}" for k, v in check["verdicts"].items()) or "no usable answer"
        c = check["consensus"]
        agree = f"{c['status']} ({c['agreement']:.0%})" if c.get("value") else c["status"]
        line = f"{d['id']}: verdicts {said}; readings compared: {agree}"
        if check["differences"]:
            line += f"; first difference: {check['differences'][0]}"
        out.append(line)
    return out


def _checkers(g) -> list[str]:
    """The VLMs that checked at least one diagram, in the order they answered."""
    names: list[str] = []
    for d in g.diagrams:
        for m in (d.get("check") or {}).get("checked_by", []):
            if m not in names:
                names.append(m)
    return names


POINTS: dict[str, Callable[[Any, Any], list[str]]] = {
    "preprocess": _preprocess,
    "triage": _triage,
    "separate": _separate,
    "shapes": _shapes,
    "connections": _connections,
    "text_layout": _text_layout,
    "topology": _topology,
    "diagrams": _diagrams,
    "text_reader": _text_reader,
    "eg": _eg,
    "text_blocks": _text_blocks,
    "diagram_check": _diagram_check,
}
