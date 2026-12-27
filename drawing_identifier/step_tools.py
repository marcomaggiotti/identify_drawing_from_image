"""The tools each workflow step uses, and their settings (shown in the Workflow tab's side panel).

Every step (agent) is built from functions and classes in ``vision/``, ``transcription/``,
``eg.py``...; :data:`STEP_TOOLS` lists them per agent, with the config settings each one reads.
A setting is a dotted config path (``preprocess.max_side``, ``preprocess.polish.speck_area``);
a workflow node stores the ones you change as ``params.settings`` and the orchestrator applies
them to that step only (``Orchestrator._run``). The editor also shows each tool's source code
(read-only: the code itself is changed in the files, not from the browser).

Defaults, types and help come from the current configuration and from the comments next to each
field in ``config.py`` / the parameter dataclasses, so a new field shows up without editing this file.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import re
from dataclasses import dataclass
from typing import Any

from .config import AppConfig, load_config


@dataclass(frozen=True)
class Tool:
    ref: str  # "module:qualname" inside drawing_identifier
    summary: str
    settings: tuple[str, ...] = ()  # dotted config paths this tool reads
    note: str = ""


def _t(ref: str, summary: str, *settings: str, note: str = "") -> Tool:
    return Tool(ref, summary, tuple(settings), note)


_POLISH = tuple(
    f"preprocess.polish.{f}"
    for f in (
        "min_side", "speck_area", "page_min_frac", "page_max_frac", "page_contrast",
        "background_divisor", "threshold_range", "hysteresis", "rule_frac", "rule_page_span",
    )
)

_DIAGRAM_FIRST = tuple(
    f"triage.diagram_first.{f}"
    for f in (
        "bars", "ovals", "loops", "bar_min_lines", "bar_max_thick_lines", "bar_clear_share", "word_gap_lines",
        "oval_cover", "oval_side_cover", "oval_member_sw", "merge_overlap", "pad_lines",
    )
)

STEP_TOOLS: dict[str, list[Tool]] = {
    "preprocess": [
        _t("vision.image_utils:load_image", "Reads the uploaded file (any format; EXIF rotation applied, transparency -> white paper) as a BGR array.",
           note="Runs before the workflow starts; no settings."),
        _t("vision.preprocess:preprocess", "Runs the polisher, measures the pen's stroke width, then fixes the orientation."),
        _t("vision.image_utils:ImagePolisher", "Polishes the page: crop it from the scanner frame, resize, flatten the background, binarise, remove specks and ruled lines.",
           "preprocess.max_side", "preprocess.crop_page", "preprocess.remove_rules"),
        _t("vision.image_utils:PolishParams", "Every threshold of the polisher.", *_POLISH),
        _t("vision.image_utils:estimate_rotation", "Guesses whether the page lies on its side (classical, no VLM).",
           "preprocess.orientation", "preprocess.orientation_params.vertical_ratio"),
        _t("vision.image_utils:text_direction_ratio", "Ink of upright word blobs / ink of flat ones: well above 1 means the page is on its side.",
           "preprocess.orientation_params.word_max_sw", "preprocess.orientation_params.word_min_px",
           "preprocess.orientation_params.word_merge_sw", "preprocess.orientation_params.elongation"),
        _t("vision.image_utils:_small_components", "Keeps the ink pieces smaller than a size (the letters and words).",
           note="Its size limit is word_max_sw / word_min_px of text_direction_ratio."),
        _t("vision.image_utils:rotate", "Turns an image by 0, 90, 180 or 270 degrees clockwise.", note="Uses the ROTATIONS table (OpenCV rotation codes)."),
        _t("vision.image_utils:ROTATIONS", "Degrees clockwise -> OpenCV rotation code.", note="A fixed table: 0, 90, 180, 270."),
        _t("vision.geometry:stroke_width", "Measures the pen's stroke width and the width of heavy lines from the ink."),
        _t("agents.perception:PreprocessAgent._ask_orientation", "Asks the VLM whether the page or its upside-down copy is upright.",
           "preprocess.orientation_use_vlm"),
        _t("vision.clean:keep_mask", "Optional: cuts out the text far from the drawings.", "preprocess.clean_prose", "preprocess.clean_reach"),
    ],
    "triage": [
        _t("agents.perception:TriageAgent._classical", "Finds the diagram regions first and the share of the ink in them, without a VLM."),
        _t("vision.diagram_first:find_diagram_regions", "The hand-drawn diagrams: lines of identity, ovals with gaps and closed loops, each with the words on its line.",
           *_DIAGRAM_FIRST),
        _t("vision.diagram_first:heavy_bars", "Lines of identity: thick, straight, solid strokes with blank paper above and below."),
        _t("vision.diagram_first:gapped_ovals", "Ovals traced by arcs, gaps allowed: the arcs must lie on one convex outline and cover both long sides and an end."),
        _t("vision.diagram_first:DiagramFirstParams", "Every threshold of the diagram-first finder."),
        _t("agents.perception:_vlm_survey", "Reads the VLM's page survey (prose / diagram / formula / drawing shares)."),
    ],
    "separate": [
        _t("agents.perception:SeparateAgent.run", "Keeps the diagram channel for the next steps and sets the text not related to the diagrams aside.",
           "separate.enabled", "separate.margin_lines"),
        _t("agents.perception:_split_channels", "Ink pieces touching a diagram region (grown by the margin) are diagram ink; the rest is text."),
        _t("agents.parts:find_parts", "Cuts each diagram out as its own picture (only its own ink, lines never cut); the next steps look at each one on its own.",
           "separate.one_image_per_diagram", "diagrams.pad_lines", "diagrams.split_lines"),
    ],
    "shapes": [
        _t("vision.shapes:detect_shapes", "Finds closed outlines in the ink and fits regular shapes to them.",
           "shapes.min_shape_scale", "shapes.gap_close_scale", "shapes.fit_threshold", "shapes.keep_subregions", "shapes.max_merge"),
        _t("vision.shapes:ShapeDetectorParams", "All thresholds of the classical shape detector."),
        _t("agents.perception:ShapeDetectionAgent._fuse_local", "Merges the trained YOLO detector's shapes.", "shapes.detector", "shapes.weights", "shapes.yolo_conf"),
        _t("agents.perception:ShapeDetectionAgent._fuse_spiral", "Merges the spiral oval detector's ovals.",
           "shapes.spiral_policy", "shapes.spiral_min_agree", "shapes.spiral_families"),
    ],
    "connections": [
        _t("vision.lines:shape_ring_mask", "Masks the outlines of the shapes so lines can be traced without them."),
        _t("vision.lines:extract_lines", "Traces lines, arrows and heavy lines; re-joins lines cut at outlines.",
           "connections.min_line_scale", "connections.heavy_ratio"),
        _t("vision.lines:LineParams", "All thresholds of the line tracer."),
        _t("vision.text_layout:estimate_text_height", "Typical height of a handwritten letter, to scale the thresholds."),
    ],
    "text_layout": [
        _t("vision.text_layout:group_text", "Groups the leftover ink into words and text lines."),
        _t("vision.text_layout:craft_regions", "Alternative: the CRAFT word detector (needs easyocr).", "text.regions"),
    ],
    "topology": [
        _t("vision.topology:update_topology", "Nesting, overlaps, which text is in or near which shape, what each line end touches.",
           "text.near_scale", "connections.attach_scale"),
        _t("vision.topology:compute_containment", "Which shape contains which."),
        _t("vision.topology:place_texts", "Which text is inside / near which shape.", note="Uses near_scale of update_topology."),
        _t("vision.topology:attach_connections", "What each line end is attached to.", note="Uses attach_scale of update_topology."),
    ],
    "vlm_analyst": [
        _t("agents.reasoning:VLMAnalystAgent._read", "Asks the VLM to read each diagram's crop (text.scope diagrams) or the whole page.",
           "vlm_analyst.enabled", "vlm_analyst.compare", "vlm_analyst.max_diagrams"),
        _t("agents.scope:reading_zones", "Which part of the page is read: the diagrams (default) or the whole page.", "text.scope"),
        _t("agents.reasoning:fuse", "Merges the VLM's reading into the detections (confirm, retype, add)."),
    ],
    "text_reader": [
        _t("agents.reasoning:TextReaderAgent._crop", "Cuts out each text region for reading.", "text.crop_pad"),
        _t("agents.reasoning:TextReaderAgent._texts_to_read", "Chooses the texts to read: by default only those in the diagrams.",
           "text.scope"),
        _t("agents.reasoning:TextReaderAgent._single_engine", "Picks the reader: the VLM, Tesseract, EasyOCR, TrOCR or any engine id.",
           "text.ocr", "text.batch_size", "text.max_items"),
        _t("transcription.consensus:ConsensusCascade", "text.ocr = consensus: local engines first, bigger ones only where they disagree.",
           "consensus.engines", "consensus.min_agree", "consensus.agreement", "consensus.similarity", "consensus.case_sensitive",
           "consensus.allow_remote", "consensus.max_tier", "consensus.per_engine"),
    ],
    "verifier": [
        _t("agents.reasoning:VerifierAgent.run", "The VLM checks a numbered overlay of the detections and corrects them.",
           "verifier.enabled", "verifier.max_rounds"),
        _t("agents.reasoning:apply_corrections", "Applies the verifier's corrections to the graph."),
    ],
    "eg": [
        _t("eg:interpret_with", "Reads the graph as a Peirce existential graph (EGIF + first-order logic).",
           "eg.enabled", "eg.line_mode", "eg.join_scale", "eg.sheet_text", "eg.max_spot_words"),
        _t("eg:to_egif", "Writes the graph in EGIF."),
        _t("eg:to_fol", "Writes the graph as first-order logic."),
    ],
    "diagram_check": [
        _t("agents.check:check_picture", "Shows each VLM the diagram as drawn beside what the pipeline found on it."),
        _t("agents.check:describe_reading", "Tells the VLM the pipeline's reading: shapes, lines, words and EGIF."),
        _t("agents.check:DiagramCheckAgent.run", "Asks every VLM in use to check every diagram (largest first).",
           "diagram_check.enabled", "diagram_check.compare", "diagram_check.max_diagrams"),
        _t("agents.check:compare_diagram", "Compares the readings (pipeline, each VLM, each check) and votes on them.",
           "consensus.min_agree", "consensus.agreement", "consensus.similarity"),
    ],
    "text_blocks": [
        _t("vision.text_blocks:find_text_only", "Removes the diagram ink and long strokes and groups the remaining writing into blocks."),
        _t("vision.text_blocks:text_only_view", "Draws the text-only ink cut out on blank paper."),
    ],
    "diagrams": [
        _t("vision.diagrams:find_diagrams", "Finds each separate diagram (closed outlines plus their labels and lines).",
           "diagrams.enabled", "diagrams.faint_gray", "diagrams.min_area_lines2", "diagrams.grow_lines", "diagrams.pad_lines",
           "diagrams.whole_drawing", "diagrams.frame_lines", "diagrams.split_lines"),
        _t("vision.diagrams:DiagramParams", "All thresholds of the diagram finder."),
        _t("vision.text_blocks:line_height", "Height of a line of writing, the unit of the diagram finder's sizes."),
    ],
}

# dict-valued config sections whose keys are the fields of a parameter dataclass
DATACLASS_SECTIONS = {
    "preprocess.polish": "vision.image_utils:PolishParams",
    "preprocess.orientation_params": "vision.image_utils:OrientationParams",
    "triage.diagram_first": "vision.diagram_first:DiagramFirstParams",
}

CHOICES = {
    "preprocess.orientation": ["auto", "none", "0", "90", "180", "270"],
    "preprocess.orientation_use_vlm": ["always", "vertical", "never"],
    "shapes.spiral_families": ["both", "raw", "clean"],
    "text.regions": ["morph", "craft"],
    "text.scope": ["diagrams", "page"],
    "vlm_analyst.compare": ["all", "local", "none"],
    "eg.enabled": ["auto", "true", "false"],
    "eg.line_mode": ["auto", "heavy", "all"],
    "eg.sheet_text": ["attached", "all"],
}

EXTRA_HELP = {
    "preprocess.orientation": "auto = estimate; none = never turn; 0/90/180/270 = force this rotation",
    "preprocess.orientation_use_vlm": "when to ask the VLM about upside-down pages",
    "shapes.detector": "any + combination of cv, yolo, spiral (e.g. cv+spiral)",
    "text.ocr": "vlm | consensus | tesseract | easyocr | trocr | <engine id> | none",
}


def resolve(ref: str) -> Any:
    """Import the object named by ``"module:Qualified.name"`` inside the drawing_identifier package."""
    module, _, qual = ref.partition(":")
    obj: Any = importlib.import_module(f"drawing_identifier.{module}")
    for part in qual.split("."):
        obj = getattr(obj, part)
    return obj


def _comments(cls: type) -> dict[str, str]:
    """``name: type = default  # comment`` lines of a class body -> {name: comment}."""
    try:
        src = inspect.getsource(cls)
    except (OSError, TypeError):
        return {}
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"^\s+(\w+)\s*:[^#\n]*#\s*(.+)$", src, re.M)}


def _kind(value: Any) -> str:
    """Editor kind for a setting's value (bool, int, float, json or str); bool is tested first because it is also
    an int."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, (list, tuple, dict)):
        return "json"
    return "str"


def _jsonable(v: Any) -> Any:
    """JSON-friendly copy of a default value: tuples become lists."""
    if isinstance(v, tuple):
        return list(v)
    return v


def describe_setting(path: str, config: AppConfig) -> dict[str, Any]:
    """{key, name, kind, default, help, choices} for one dotted setting."""
    parent, _, name = path.rpartition(".")
    if parent in DATACLASS_SECTIONS:
        cls = resolve(DATACLASS_SECTIONS[parent])
        f = {x.name: x for x in dataclasses.fields(cls)}[name]
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()  # type: ignore[misc]
        # a value set in the config file wins over the dataclass default
        section: Any = config
        for k in parent.split("."):
            section = getattr(section, k) if not isinstance(section, dict) else section.get(k, {})
        default = section.get(name, default) if isinstance(section, dict) else default
        help_ = _comments(cls).get(name, "")
    else:
        obj: Any = config
        for k in parent.split("."):
            obj = getattr(obj, k)
        default = getattr(obj, name)
        help_ = _comments(type(obj)).get(name, "")
    help_ = EXTRA_HELP.get(path, help_)
    out = {"key": path, "name": name, "kind": _kind(default), "default": _jsonable(default), "help": help_}
    if path in CHOICES:
        out["kind"], out["choices"] = "choice", CHOICES[path]
        out["default"] = str(default).lower() if isinstance(default, bool) else str(default)
    return out


def _source(obj: Any) -> tuple[str, str, int]:
    """(source code, file relative to the package, first line)."""
    try:
        target = obj if (inspect.isclass(obj) or inspect.isfunction(obj) or inspect.ismethod(obj)) else None
        if target is None:
            return repr(obj), "", 0
        lines, start = inspect.getsourcelines(target)
        path = inspect.getsourcefile(target) or ""
        rel = path[path.rfind("drawing_identifier"):].replace("\\", "/") if "drawing_identifier" in path else path
        return "".join(lines), rel, start
    except (OSError, TypeError):
        return "", "", 0


def _kind_of(obj: Any) -> str:
    """Kind of a tool shown on its card: class, method, function or constant."""
    if inspect.isclass(obj):
        return "class"
    if callable(obj):
        return "method" if "." in getattr(obj, "__qualname__", "") else "function"
    return "constant"


def step_tools(config: AppConfig | None = None, with_source: bool = True) -> dict[str, list[dict[str, Any]]]:
    """agent -> [{name, ref, kind, file, line, summary, note, settings: [...], source}]."""
    config = config or load_config()
    out: dict[str, list[dict[str, Any]]] = {}
    for agent, tools in STEP_TOOLS.items():
        items = []
        for t in tools:
            obj = resolve(t.ref)
            src, file, line = _source(obj) if with_source else ("", "", 0)
            items.append(
                {
                    "name": t.ref.partition(":")[2],
                    "ref": t.ref,
                    "kind": _kind_of(obj),
                    "file": file,
                    "line": line,
                    "summary": t.summary,
                    "note": t.note,
                    "settings": [describe_setting(s, config) for s in t.settings],
                    "source": src,
                }
            )
        out[agent] = items
    return out


def duplicate_settings() -> list[tuple[str, str]]:
    """(agent, setting) listed under two tools of the same step (the editor shows each setting once)."""
    out = []
    for agent, tools in STEP_TOOLS.items():
        seen: set[str] = set()
        for t in tools:
            out += [(agent, s) for s in t.settings if s in seen]
            seen |= set(t.settings)
    return out


def known_settings(agent: str) -> set[str]:
    return {s for t in STEP_TOOLS.get(agent, []) for s in t.settings}
