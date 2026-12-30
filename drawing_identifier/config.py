"""Configuration: VLM profiles, per-agent VLM selection and agent parameters."""

from __future__ import annotations

import copy
from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class VLMProfile(BaseModel):
    provider: str
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    api_key: str | None = None  # prefer api_key_env; never commit keys
    max_tokens: int = 4096
    temperature: float | None = None
    max_image_side: int = 1568
    max_images_per_call: int = 8
    bbox_format: str = "xyxy_1000"  # xyxy_1000 | yxyx_1000 | xyxy_pixels
    # The size of the image the model really sees. Some processors resize what they are given
    # (Qwen2.5-VL: sides rounded to multiples of 28, at most ~1 megapixel); a model answering in
    # pixels answers in *that* image's pixels, so the backend sends an image already of that size.
    pixel_multiple: int | None = None  # round both sides to a multiple of this
    max_pixels: int | None = None  # at most this many pixels (width x height)
    min_image_side: int | None = None  # enlarge smaller images (a small diagram crop) to this longer side
    timeout: float = 180.0
    # consensus ordering: inferred from provider/model/base_url when left unset
    local: bool | None = None  # runs on your own hardware (hf, ollama, localhost servers)
    params_b: float | None = None  # model size in billions of parameters
    cost_rank: float | None = None  # relative price: 0 free/local, 1 cheap ... 5 most expensive
    weight: float | None = None  # vote weight in the consensus (default from the tier)
    extra: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, _context: Any) -> None:
        """Qwen2.5-VL answers boxes in pixels of the image its processor made (sides rounded to multiples
        of 28, at most 1280 x 28 x 28 pixels), whatever the prompt asks: Qwen2-VL used a 0-1000 grid, 2.5
        switched to absolute pixels. Read as 0-1000 those answers land too close to the top-left corner,
        by far on a small diagram crop. So a Qwen2.5-VL profile uses pixels and sends an image of
        exactly that size, unless the profile sets these itself. A fine-tuned adapter (``extra.adapter_path``)
        keeps the 0-1000 grid it was trained on."""
        if not _is_qwen25_vl(self.model) or self.extra.get("adapter_path"):
            return
        for field, value in QWEN25_VL_FRAME.items():
            if field not in self.model_fields_set:
                setattr(self, field, value)


# How Qwen2.5-VL sees an image (its processor's smart_resize with Ollama's and vLLM's defaults),
# applied to every Qwen2.5-VL profile that does not set these (see VLMProfile.model_post_init).
QWEN25_VL_FRAME = {"bbox_format": "xyxy_pixels", "pixel_multiple": 28, "max_pixels": 28 * 28 * 1280, "min_image_side": 640}


def _is_qwen25_vl(model: str) -> bool:
    """Whether the model name is a Qwen2.5-VL ("qwen2.5vl:7b", "Qwen/Qwen2.5-VL-3B-Instruct", ...)."""
    m = model.lower().replace("-", "").replace("_", "")
    return "qwen2.5vl" in m


class OrchestratorConfig(BaseModel):
    mode: str = "pipeline"  # pipeline | langgraph (the same workflow run by LangGraph) | planner (a VLM picks each step)
    max_steps: int = 20
    # pipeline mode: a workflow graph (JSON file path or inline dict) instead of the built-in order;
    # edit it graphically in the UI's Workflow tab or export the default with `drawid workflow`
    workflow: str | dict | None = None
    # keep a picture of the page after every step (the UI's Steps tab, `drawid analyze --steps`)
    step_images: bool = False


class PreprocessConfig(BaseModel):
    max_side: int = 1800
    crop_page: bool = True
    orientation: str | int = "auto"
    orientation_use_vlm: bool | str = "vertical"  # always | vertical | never
    remove_rules: bool = True
    clean_prose: bool = False  # older cut, kept for old configs: drop prose by reach from shapes (vision/clean.py); see `separate`
    clean_reach: float = 0.012  # cleanliness <-> completeness (x page diagonal)
    polish: dict[str, Any] = Field(default_factory=dict)  # other ImagePolisher settings (PolishParams fields)
    orientation_params: dict[str, Any] = Field(default_factory=dict)  # estimate_rotation settings (OrientationParams fields)
    # the pen's stroke width in pixels of the working image; None measures it on the ink. Most
    # thresholds scale with it, so a diagram analysed alone is given its page's (ui_diagram_rerun)
    stroke_width: float | None = None


class ShapesConfig(BaseModel):
    detector: str = "cv"  # any "+" combination of cv, yolo, spiral (e.g. cv+spiral, cv+yolo+spiral)
    spiral_policy: str | None = None  # tuned AggPolicy json from `drawid tune-ovals`
    spiral_min_agree: int = 3  # traces that must agree before the ensemble adds / retypes a shape
    spiral_families: str = "both"  # both | raw | clean
    weights: str | None = None
    yolo_conf: float = 0.35
    min_shape_scale: float = 7.0
    gap_close_scale: float = 2.0
    fit_threshold: float = 0.86
    keep_subregions: bool = False
    max_merge: int = 3


class ConnectionsConfig(BaseModel):
    min_line_scale: float = 10.0
    heavy_ratio: float = 1.6
    attach_scale: float = 3.0
    # a connector looks like a minus or an arc: a line that bulges at most this share of its
    # length away from the straight line between its ends, and never turns back on itself
    # (0 turns the check off)
    max_bulge: float = 0.35
    max_turn_deg: float = 150.0
    # ovals are diagrams, not connectors: ink this many stroke widths from an oval's outline
    # is never traced as a line (the drawn oval wobbles round the outline found for it)
    oval_band: float = 3.0


class TextConfig(BaseModel):
    regions: str = "morph"  # morph (ink grouping) | craft (CRAFT word detector, needs easyocr)
    near_scale: float = 2.5
    ocr: str = "vlm"  # vlm | consensus | tesseract | easyocr | trocr | <engine id> | none
    scope: str = "diagrams"  # diagrams: read only the text in the diagrams (the VLM sees each diagram's crop) | page: the prose too
    batch_size: int = 6
    crop_pad: int = 6
    max_items: int = 150


class ConsensusConfig(BaseModel):
    """Escalating consensus between transcription engines (cheap/local first, expensive last)."""

    engines: list[str] | str = "auto"  # "auto" = every available engine, or a list of engine ids
    min_agree: int = 2  # distinct engines that must agree
    agreement: float = 0.6  # weighted share of the votes the winning answer needs
    similarity: float = 0.85  # two readings agree when 1 - normalised edit distance >= this
    case_sensitive: bool = True  # "A" and "a" are different labels in logic diagrams
    allow_remote: bool = True  # False: never escalate to cloud models
    max_tier: int = 5  # 0 local OCR, 1 local VLM <=4B, 2 local VLM >4B, 3 cheap cloud, 4 mid cloud, 5 top cloud
    per_engine: bool = False  # escalate one engine at a time instead of a whole tier
    include_mock: bool = False
    extra_engines: list[str] = Field(default_factory=list)  # e.g. ["trocr:models/trocr-eg", "smolvlm:models/smolvlm-eg", "tesseract:psm7:eg@models/tessdata"]


class ToggleConfig(BaseModel):
    enabled: bool = True


class TriageConfig(BaseModel):
    """The page survey, which finds the hand-drawn diagrams first (vision/diagram_first.py)."""

    diagram_first: dict[str, Any] = Field(default_factory=dict)  # DiagramFirstParams settings (bars, ovals, loops)


class SeparateConfig(ToggleConfig):
    """Split the ink into two channels right after triage: the diagrams, and the text not related to them.

    On: the shape, line and text-layout steps see only the diagram channel; the text channel is
    kept for the Text only view and the text-blocks step. With no diagram found nothing is cut.
    """

    margin_lines: float = 0.5  # ink this far (in text lines) round a diagram region stays with the diagram
    one_image_per_diagram: bool = True  # cut each diagram out as its own picture; the next steps look at each one on its own


class DiagramsConfig(ToggleConfig):
    """Each separate diagram on the page, cropped (vision/diagrams.py; sizes in text-line heights)."""

    faint_gray: int = 215  # faint pencil below this grey level still closes an outline (0 = off)
    min_area_lines2: float = 16.0  # smallest enclosed area of a figure
    grow_lines: float = 1.5  # how far round a figure its labels and lines are taken in
    pad_lines: float = 0.4  # margin round each crop
    whole_drawing: bool = True  # take in the whole drawing: lines leaving a figure, outlines round it (never cut)
    frame_lines: float = 1.5  # how far round a figure an outline drawn round it is looked for
    split_lines: float = 1.0  # split a diagram where empty paper this wide runs right across it (0 = never)


class AnalystConfig(ToggleConfig):
    compare: str = "all"  # with default_vlm auto: also read the page with the other available VLMs (all | local | none)
    max_diagrams: int = 12  # with text.scope diagrams: crops sent to each VLM at most (the largest diagrams first)


class DiagramCheckConfig(ToggleConfig):
    """Each VLM checks the reading of each diagram (``agents/check.py``) and the readings are compared."""

    compare: str = "all"  # with default_vlm auto: every available VLM checks (all | local | none = only one)
    max_diagrams: int = 12  # diagrams checked at most (the largest first)


class VerifierConfig(BaseModel):
    enabled: bool = True
    max_rounds: int = 2


class EGConfig(BaseModel):
    """Peirce's existential graphs: read the detected diagram as logic (EGIF + first-order)."""

    enabled: str | bool = "auto"  # auto = when the page has at least one closed curve (cut)
    line_mode: str = "auto"  # heavy | all | auto (heavy strokes when there are any)
    join_scale: float = 4.0  # line ends this many stroke widths apart are one ligature
    sheet_text: str = "attached"  # attached | all: which texts outside every cut are spots
    max_spot_words: int = 4  # longer free text on the sheet is prose


class DatabaseConfig(BaseModel):
    """The drawings database (drawing_identifier/db): local SQLite now, Azure Cosmos DB later."""

    url: str = "sqlite:data/db/drawings.sqlite"  # sqlite:<file> | cosmos (COSMOS_ENDPOINT / COSMOS_KEY from the environment)
    blobs: str = "data/db/blobs"  # folder of the images (an Azure Blob Storage container later)
    save_analyses: bool = True  # the Analyse tab saves every analysis
    store_graphs: bool = True  # keep a compact copy of each tool's graph in its interpretation
    cosmos_database: str = "drawings"
    cosmos_container: str = "items"


class SearchConfig(BaseModel):
    """Searching the diagrams of the database (drawing_identifier/search): embeddings, reranking, index."""

    folder: str = "data/search"  # one sub-folder per embedder (their vectors have different sizes)
    embedder: str = "auto"  # auto | hash | sentence-transformers model id (auto = the model below when installed)
    semantic_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker: str = "auto"  # auto | heuristic | cross-encoder model id (auto = the model below when installed)
    cross_encoder: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    recall: int = 50  # candidates taken from the vector index before reranking
    min_score: float = 0.2  # hits scoring below this after reranking are dropped


class TestCasesConfig(BaseModel):
    """Test cases made by a person: their own diagram boxes on a page, checked against the analysis."""

    __test__ = False  # a config section, not a pytest test class

    root: str = "testcases"  # one folder per case: the image and case.json (kept in git, so they can be shared)
    found_iou: float = 0.5  # a diagram of the app overlapping a marked diagram this much is the same diagram
    similar_iou: float = 0.2  # below found_iou but at least this: the right place, wrong extent
    min_score: float = 0.8  # a case passes with a score of at least this (1 = every diagram found, nothing extra)
    # ... and with no marked diagram missed or merged into another one
    line_tolerance: float = 0.15  # an app line is the expected one when both ends are this close (share of the diagram's longer side)
    min_line_score: float = 0.75  # where the person drew the lines: their F1 must be at least this
    min_text_similarity: float = 0.7  # where the person wrote the words: 1 - character error rate must be at least this
    oval_iou: float = 0.5  # a closed shape of the app is the expected oval when their boxes overlap this much
    min_oval_score: float = 0.75  # where the person drew the ovals: their F1 must be at least this
    text_iou: float = 0.3  # a text of the app is the expected text when their boxes overlap this much (word boxes are small)
    min_text_score: float = 0.75  # where the person marked the texts: their F1 must be at least this


class AppConfig(BaseModel):
    default_vlm: str = "auto"
    auto_preference: list[str] = Field(default_factory=list)
    agent_vlms: dict[str, str] = Field(default_factory=dict)
    # The VLMs that read each diagram, one diagram at a time (vlm_analyst on the crops, diagram_check),
    # in this order: the first one's reading is merged into the detections, the others are second
    # opinions that are compared with it. Empty: as default_vlm / agent_vlms say (auto = every one available).
    diagram_vlms: list[str] = Field(default_factory=list)
    vlms: dict[str, VLMProfile] = Field(default_factory=dict)
    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    shapes: ShapesConfig = Field(default_factory=ShapesConfig)
    connections: ConnectionsConfig = Field(default_factory=ConnectionsConfig)
    text: TextConfig = Field(default_factory=TextConfig)
    vlm_analyst: AnalystConfig = Field(default_factory=AnalystConfig)
    verifier: VerifierConfig = Field(default_factory=VerifierConfig)
    diagram_check: DiagramCheckConfig = Field(default_factory=DiagramCheckConfig)
    consensus: ConsensusConfig = Field(default_factory=ConsensusConfig)
    eg: EGConfig = Field(default_factory=EGConfig)
    diagrams: DiagramsConfig = Field(default_factory=DiagramsConfig)
    triage: TriageConfig = Field(default_factory=TriageConfig)
    separate: SeparateConfig = Field(default_factory=SeparateConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    testcases: TestCasesConfig = Field(default_factory=TestCasesConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)

    def vlm_for(self, agent: str) -> str:
        return self.agent_vlms.get(agent, self.default_vlm)


def _deep_merge(base: dict, override: dict, _key: str | None = None) -> dict:
    """Recursive merge. A VLM profile redefined with another provider/base_url replaces the old one
    entirely, so stale fields (api_key_env, extra.adapter_path...) do not leak into it."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        old = out.get(k)
        if _key == "vlms" and isinstance(v, dict) and isinstance(old, dict):
            same = v.get("provider", old.get("provider")) == old.get("provider") and v.get("base_url", old.get("base_url")) == old.get("base_url")
            out[k] = _deep_merge(old, v) if same else copy.deepcopy(v)
        elif isinstance(v, dict) and isinstance(old, dict):
            out[k] = _deep_merge(old, v, k)
        else:
            out[k] = copy.deepcopy(v)
    return out


def default_config_dict() -> dict:
    text = resources.files("drawing_identifier").joinpath("resources/default.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(text)


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> AppConfig:
    """Load defaults, then merge a user YAML file and programmatic overrides."""
    data = default_config_dict()
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            data = _deep_merge(data, yaml.safe_load(fh) or {})
    if overrides:
        data = _deep_merge(data, overrides)
    return AppConfig.model_validate(data)


def set_dotted(data: dict, dotted: str, value: Any) -> None:
    """Set ``a.b.c=value`` inside a nested dict (used by ``--set`` on the CLI)."""
    keys = dotted.split(".")
    cur = data
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def config_with(config: AppConfig, settings: dict[str, Any]) -> AppConfig:
    """A copy of ``config`` with dotted settings applied, e.g. {"preprocess.polish.speck_area": 8}."""
    data = config.model_dump()
    for key, value in settings.items():
        set_dotted(data, key, value)
    return AppConfig.model_validate(data)
