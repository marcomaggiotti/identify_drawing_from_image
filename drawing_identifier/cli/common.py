"""Options and helpers shared by the commands."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from ..config import AppConfig, load_config, set_dotted

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
DETECTORS = ["cv", "yolo", "cv+yolo", "cv+spiral", "cv+yolo+spiral"]

# simple option -> config key (value used as given)
_DIRECT = {
    "mode": "orchestrator.mode",
    "detector": "shapes.detector",
    "weights": "shapes.weights",
    "ocr": "text.ocr",
    "workflow": "orchestrator.workflow",
}
# on/off option -> (config key, value it sets when given)
_SWITCHES = {
    "no_verify": ("verifier.enabled", False),
    "cut_far_text": ("separate.enabled", True),
    "keep_all_ink": ("separate.enabled", False),
    "read_all_text": ("text.scope", "page"),
    "steps": ("orchestrator.step_images", True),
}


def config_overrides(args: argparse.Namespace) -> dict:
    """The config changes requested by the common options (see :func:`add_common`).

    Applied in this order, so a later one wins: the VLM options, the plain options, the
    switches, then every ``--set key=value``.
    """
    o: dict = {}
    _vlm_overrides(args, o)
    for opt, key in _DIRECT.items():
        if getattr(args, opt, None):
            set_dotted(o, key, getattr(args, opt))
    if getattr(args, "orientation", None) is not None:
        set_dotted(o, "preprocess.orientation", args.orientation)
    for opt, (key, value) in _SWITCHES.items():
        if getattr(args, opt, False):
            set_dotted(o, key, value)
    for item in getattr(args, "set", None) or []:
        key, _, val = item.partition("=")
        set_dotted(o, key.strip(), yaml.safe_load(val))
    return o


def _vlm_overrides(args: argparse.Namespace, o: dict) -> None:
    """``--vlm``, ``--no-vlm`` (wins over ``--vlm``) and every ``--agent-vlm agent=spec``."""
    if isinstance(getattr(args, "vlm", None), str) and args.vlm:
        o["default_vlm"] = args.vlm
    if getattr(args, "no_vlm", False):
        o["default_vlm"] = "none"
    for item in getattr(args, "agent_vlm", None) or []:
        agent, _, spec = item.partition("=")
        if not spec:
            raise SystemExit(f"--agent-vlm expects agent=profile_or_spec, got {item!r}")
        o.setdefault("agent_vlms", {})[agent.strip()] = spec.strip()


def config_from(args: argparse.Namespace) -> AppConfig:
    """The config file given with ``--config`` (or the default) with the command's options applied."""
    return load_config(getattr(args, "config", None), config_overrides(args))


def add_common(p: argparse.ArgumentParser, vlm_multi: bool = False) -> None:
    """Options of every command that runs the analysis."""
    p.add_argument("--config", help="YAML config file (see configs/example.yaml)")
    if not vlm_multi:
        p.add_argument("--vlm", help="VLM for all agents: profile name, provider:model[@base_url], 'auto' or 'none'")
    p.add_argument("--no-vlm", action="store_true", help="classical CV (+ local detector) only")
    p.add_argument("--agent-vlm", action="append", metavar="AGENT=VLM", help="per-agent VLM, e.g. text_reader=ollama-qwen (repeatable)")
    p.add_argument("--mode", choices=["pipeline", "langgraph", "planner"], help="fixed pipeline, the same workflow run by LangGraph, or VLM planner")
    p.add_argument("--orientation", help="auto | none | 0 | 90 | 180 | 270")
    p.add_argument("--detector", choices=DETECTORS, help="shape detector (spiral = the oval ensemble)")
    p.add_argument("--weights", help="local detector weights (drawid train-detector)")
    p.add_argument("--ocr", help="how text is read: vlm | consensus | tesseract | easyocr | trocr | <engine id> | none")
    p.add_argument("--no-verify", action="store_true", help="skip the VLM verification loop")
    p.add_argument(
        "--read-all-text", action="store_true",
        help="read the text outside the diagrams too (the prose); by default only the diagrams' text is read",
    )
    p.add_argument("--cut-far-text", action="store_true", help="set the text not related to the diagrams aside before finding shapes (the default)")
    p.add_argument("--keep-all-ink", action="store_true", help="do not separate: every step sees all the ink, prose included")
    p.add_argument("--steps", action="store_true", help="also save <name>_steps.html: the page after every workflow step")
    p.add_argument("--workflow", help="workflow graph JSON (drawid workflow / the UI's Workflow tab) to run instead of the default order")
    add_set(p)


def add_set(p: argparse.ArgumentParser) -> None:
    """The ``--set KEY=VALUE`` option, for commands that take a config but not the analysis options."""
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override any config value, e.g. shapes.fit_threshold=0.84")


def images_in(paths: list[str]) -> list[Path]:
    """Image files given directly or found (non-recursively) in the given folders."""
    out: list[Path] = []
    for p in paths:
        pp = Path(p)
        out += sorted(x for x in pp.iterdir() if x.suffix.lower() in IMAGE_EXTS) if pp.is_dir() else [pp]
    return out


def parse_box(text: str | None) -> tuple[float, float, float, float] | None:
    """``"x0,y0,x1,y1"`` as four floats (None when not given); stops the command on any other shape."""
    if not text:
        return None
    vals = [float(v) for v in text.replace(" ", "").split(",")]
    if len(vals) != 4:
        raise SystemExit("--box expects x0,y0,x1,y1")
    return tuple(vals)  # type: ignore[return-value]
