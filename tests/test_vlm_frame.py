"""The coordinates a VLM answers in: Qwen2.5-VL answers in pixels of the image its processor made."""

import numpy as np
import pytest

from drawing_identifier import Orchestrator, load_config
from drawing_identifier.config import VLMProfile
from drawing_identifier.prompts import from_model_box, graph_to_vlm_target, to_model_box, verify_prompt
from drawing_identifier.schema import BBox, DiagramGraph, Shape
from drawing_identifier.vlm import MockBackend
from drawing_identifier.vlm.base import sent_dimensions
from drawing_identifier.vlm.registry import parse_spec

from test_scope import _page  # tests/ is on the path (rootdir conftest)


def _iou(a: BBox, b: BBox) -> float:
    ax0, ay0, ax1, ay1 = a.xyxy
    bx0, by0, bx1, by1 = b.xyxy
    iw, ih = max(0, min(ax1, bx1) - max(ax0, bx0)), max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / (a.w * a.h + b.w * b.h - inter)


class _QwenLike:
    """Answers like Qwen2.5-VL: the box round all the ink, in pixels of the image it was given."""

    def __init__(self):
        self.sizes = []

    def __call__(self, prompt, images):
        if not prompt.startswith("Analyse the hand drawing"):
            return {}
        self.sizes.append(images[0].size)
        ys, xs = np.nonzero(np.asarray(images[0].convert("L")) < 100)
        box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        return {"shapes": [{"id": "S1", "type": "ellipse", "bbox": box}], "texts": [], "connections": [], "summary": "an oval"}


def _read(profile: VLMProfile):
    script = _QwenLike()
    cfg = load_config(overrides={"default_vlm": "none", "preprocess": {"orientation_use_vlm": "never"}, "verifier": {"enabled": False}, "text": {"ocr": "none"}})
    res = Orchestrator(cfg, vlm=MockBackend(profile, responder=script)).analyze(_page())
    (reading,) = res.graph.vlm_readings
    return script, res.graph, DiagramGraph.model_validate(reading["graph"])


def _ovals(g: DiagramGraph):
    return sorted((s.bbox for s in g.shapes if s.bbox.w > 300), key=lambda b: b.y)


def test_qwen_answers_in_its_own_pixels_land_on_the_ovals():
    script, g, vg = _read(VLMProfile(provider="mock", model="qwen2.5vl:3b"))
    for w, h in script.sizes:  # the image the model sees: on its 28-pixel grid, small crops enlarged
        assert w % 28 == 0 and h % 28 == 0 and w * h <= 28 * 28 * 1280 and max(w, h) >= 616
    found = sorted((s.bbox for s in vg.shapes), key=lambda b: b.y)
    assert len(found) == 2
    for got, oval in zip(found, _ovals(g)):
        assert _iou(got, oval) > 0.8


def test_the_same_answers_read_on_a_0_1000_grid_land_in_the_wrong_place():
    """The bug: pixels of a ~500 px crop read as 0-1000 end up about half size, near the crop's top-left corner."""
    _, g, vg = _read(VLMProfile(provider="mock", model="qwen2.5vl:3b", bbox_format="xyxy_1000", min_image_side=None, pixel_multiple=None))
    found = sorted((s.bbox for s in vg.shapes), key=lambda b: b.y)
    assert all(_iou(got, oval) < 0.5 for got, oval in zip(found, _ovals(g)))


def test_which_profiles_use_qwen_pixels():
    cfg = load_config()
    for name in ("hf-qwen", "ollama-qwen", "ollama-qwen-small", "vllm-qwen"):
        assert cfg.vlms[name].bbox_format == "xyxy_pixels" and cfg.vlms[name].pixel_multiple == 28
    assert cfg.vlms["local-finetuned"].bbox_format == "xyxy_1000"  # fine-tuned on the 0-1000 grid
    assert cfg.vlms["claude"].bbox_format == "xyxy_1000" and cfg.vlms["claude"].pixel_multiple is None
    assert parse_spec("ollama:qwen2.5vl:7b")[1].bbox_format == "xyxy_pixels"  # typed in the custom box too
    assert VLMProfile(provider="hf", model="Qwen/Qwen2.5-VL-7B-Instruct", bbox_format="xyxy_1000").bbox_format == "xyxy_1000"


@pytest.mark.parametrize(
    "size, expected",
    [((1800, 1400), (1120, 868)), ((260, 83), (644, 196)), ((1000, 1000), (980, 980)), ((28, 10), (644, 224))],
)
def test_the_size_qwen_sees(size, expected):
    p = load_config().vlms["ollama-qwen"]
    w, h = sent_dimensions(*size, p)
    assert (w, h) == expected and w % 28 == 0 and h % 28 == 0 and w * h <= p.max_pixels


@pytest.mark.parametrize("fmt, sent", [("xyxy_1000", None), ("yxyx_1000", None), ("xyxy_pixels", (644, 252))])
def test_model_coordinates_round_trip(fmt, sent):
    b = BBox.from_xyxy(100, 40, 300, 90)
    back = from_model_box(to_model_box(b, 1000, 400, fmt, sent), 1000, 400, fmt, sent)
    assert all(abs(u - v) <= 1 for u, v in zip(back.xyxy, b.xyxy))


def test_the_verifier_is_shown_the_analysis_in_the_models_coordinates():
    g = DiagramGraph()
    g.image.width, g.image.height = 1000, 400
    g.shapes = [Shape(id="S1", bbox=BBox.from_xyxy(100, 40, 300, 90))]
    assert graph_to_vlm_target(g)["shapes"][0]["bbox"] == [100, 100, 300, 225]  # 0-1000 grid, as before
    assert graph_to_vlm_target(g, fmt="xyxy_pixels", sent=(500, 200))["shapes"][0]["bbox"] == [50, 20, 150, 45]
    assert "in pixels of the image you are given" in verify_prompt("{}", "xyxy_pixels")
    assert "normalised to 0-1000" in verify_prompt("{}")
