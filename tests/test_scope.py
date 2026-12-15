"""text.scope: the readers read the diagrams' text by default, the prose only when asked."""

import re

import cv2
import numpy as np

from drawing_identifier import Orchestrator, load_config
from drawing_identifier.agents.scope import UNREAD_KEY, UNREAD_OUTSIDE
from drawing_identifier.config import VLMProfile
from drawing_identifier.schema import BBox, DiagramGraph, Shape
from drawing_identifier.vlm import MockBackend
from drawing_identifier.workflow import default_workflow

INK = (20, 20, 20)


def _page():
    """Two lines of prose at the top and at the bottom, two oval diagrams with words in between."""
    img = np.full((900, 1200, 3), 250, np.uint8)
    for i, line in enumerate(["It might appear at first glance as if", "the reverse transformation might be effected"]):
        cv2.putText(img, line, (40, 60 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
    cv2.ellipse(img, (420, 330), (230, 70), 0, 0, 360, INK, 3)
    cv2.putText(img, "man", (240, 342), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
    cv2.line(img, (330, 330), (420, 330), INK, 8)
    cv2.putText(img, "wounded", (430, 342), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
    cv2.ellipse(img, (420, 560), (230, 70), 0, 0, 360, INK, 3)
    cv2.putText(img, "woman", (300, 572), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
    for i, line in enumerate(["Rule V. A detached line of identity", "can always be drawn unenclosed."]):
        cv2.putText(img, line, (40, 760 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
    return img


class _Reader:
    """A VLM that reads every text crop as "w<id>" and, as the analyst, sees one oval with one word."""

    def __init__(self, fail_first_crop: bool = False):
        self.analysed: list[tuple[int, int]] = []  # size of each image the analyst was shown
        self.fail_first_crop = fail_first_crop

    def __call__(self, prompt, images):
        if prompt.startswith("Analyse the hand drawing"):
            self.analysed.append(images[0].size)
            if self.fail_first_crop and len(self.analysed) <= 2:  # the first crop and the one retry it gets
                return "I cannot read this."
            return {
                "shapes": [{"id": "S1", "type": "ellipse", "bbox": [50, 100, 950, 900], "parent": None}],
                "texts": [{"id": "T1", "text": f"vlm{len(self.analysed)}", "bbox": [400, 400, 600, 600], "inside": "S1", "near": []}],
                "connections": [],
                "summary": f"oval {len(self.analysed)}",
            }
        if "Transcribe each crop" in prompt or "sheet of" in prompt:
            ids = re.search(r"crop ids: ([^)]*)\)", prompt).group(1).split(", ")
            return {"items": [{"id": i, "text": f"w{i}", "confidence": 0.9} for i in ids]}
        return {}


def _orc(responder, **over):
    """An orchestrator whose every agent uses the scripted VLM (no orientation question, no verifier)."""
    base = {"default_vlm": "none", "preprocess": {"orientation_use_vlm": "never"}, "verifier": {"enabled": False}}
    cfg = load_config(overrides={**base, **over})
    return Orchestrator(cfg, vlm=MockBackend(VLMProfile(provider="mock", model="scripted"), responder=responder))


def _in_a_diagram(g: DiagramGraph, box: BBox) -> bool:
    cx, cy = box.center
    return any(d["bbox"][0] <= cx <= d["bbox"][2] and d["bbox"][1] <= cy <= d["bbox"][3] for d in g.diagrams)


def test_the_diagrams_are_found_before_anything_reads_handwriting():
    order = [n.id for n in default_workflow().order()]
    assert order.index("topology") < order.index("diagrams") < order.index("vlm_analyst") < order.index("text_reader")


def test_only_the_text_in_the_diagrams_is_read_by_default():
    res = _orc(_Reader(), text={"ocr": "vlm"}, vlm_analyst={"enabled": False}).analyze(_page())
    g = res.graph
    assert len(g.diagrams) == 2
    inside = [t for t in g.texts if _in_a_diagram(g, t.bbox)]
    outside = [t for t in g.texts if not _in_a_diagram(g, t.bbox)]
    assert inside and all(t.text for t in inside)  # the words in the ovals are located and read
    # the prose is not even located: no text item outside the diagrams
    assert all(t.text is None and t.attributes[UNREAD_KEY] == UNREAD_OUTSIDE for t in outside)
    assert len(outside) <= 1
    reader = next(r for r in res.context.reports if r.agent == "text_reader")
    assert reader.data["outside"] == len(outside)


def test_the_prose_is_read_when_asked():
    res = _orc(_Reader(), text={"ocr": "vlm", "scope": "page"}, vlm_analyst={"enabled": False}).analyze(_page())
    assert res.graph.texts and all(t.text for t in res.graph.texts)
    assert not any(UNREAD_KEY in t.attributes for t in res.graph.texts)


def test_without_the_diagrams_step_the_whole_page_is_read():
    res = _orc(_Reader(), text={"ocr": "vlm"}, vlm_analyst={"enabled": False}, diagrams={"enabled": False}).analyze(_page())
    assert res.graph.diagrams == [] and all(t.text for t in res.graph.texts)


def test_the_vlm_is_shown_each_diagram_crop_and_its_answers_land_in_place():
    script = _Reader()
    res = _orc(script, text={"ocr": "none"}).analyze(_page())
    g = res.graph
    assert len(script.analysed) == len(g.diagrams) == 2
    page_w, page_h = res.context.image.shape[1], res.context.image.shape[0]
    for w, h in script.analysed:  # a wide crop of one oval, not the page
        assert w / h > 2.0 and abs(w / h - page_w / page_h) > 0.5
    (r,) = g.vlm_readings
    assert r["scope"] == "diagrams" and sorted(r["diagrams"]) == ["D1", "D2"] and r["failed"] == []
    vg = DiagramGraph.model_validate(r["graph"])
    assert len(vg.shapes) == 2 and len({s.id for s in vg.shapes}) == 2
    for s in vg.shapes:  # moved back from the crop onto the page, inside its diagram
        assert _in_a_diagram(g, s.bbox)
    assert {t.text for t in vg.texts} == {"vlm1", "vlm2"}
    assert all(t.inside_shape_id in {s.id for s in vg.shapes} for t in vg.texts)
    assert vg.summary.count("oval") == 2


def test_one_unreadable_crop_does_not_lose_the_others():
    script = _Reader(fail_first_crop=True)
    res = _orc(script, text={"ocr": "none"}).analyze(_page())
    (r,) = res.graph.vlm_readings
    assert len(r["failed"]) == 1 and len(DiagramGraph.model_validate(r["graph"]).shapes) == 1


def test_the_whole_page_is_shown_with_page_scope():
    script = _Reader()
    res = _orc(script, text={"ocr": "none", "scope": "page"}).analyze(_page())
    assert len(script.analysed) == 1
    (r,) = res.graph.vlm_readings
    assert r["scope"] == "page"


def test_no_diagram_nothing_for_the_vlm_to_read():
    from drawing_identifier.ui_vlm import vlm_markdown

    img = np.full((600, 1000, 3), 250, np.uint8)
    for i in range(8):
        cv2.putText(img, "loving and being loved, both of them gladly", (30, 50 + 60 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
    script = _Reader()
    res = _orc(script, text={"ocr": "vlm"}).analyze(img)
    assert res.graph.diagrams == [] and script.analysed == []
    assert all(t.text is None for t in res.graph.texts)
    assert "no diagram on the page" in vlm_markdown(res.graph)


def test_max_diagrams_caps_the_crops_sent():
    script = _Reader()
    _orc(script, text={"ocr": "none"}, vlm_analyst={"max_diagrams": 1}).analyze(_page())
    assert len(script.analysed) == 1


def test_shift_and_absorb_keep_references():
    part = DiagramGraph()
    part.shapes = [Shape(id="S1", bbox=BBox(x=0, y=0, w=10, h=10)), Shape(id="S2", bbox=BBox(x=2, y=2, w=4, h=4), parent_id="S1")]
    g = DiagramGraph()
    g.shapes = [Shape(id="S1", bbox=BBox(x=500, y=500, w=5, h=5))]
    part.shift(100, 200)
    ids = g.absorb(part)
    assert ids == {"S1": "S2", "S2": "S3"} and [s.id for s in part.shapes] == ["S1", "S2"]  # the part is not changed
    assert (g.shape("S3").bbox.x, g.shape("S3").bbox.y, g.shape("S3").parent_id) == (102, 202, "S2")


def test_ui_and_cli_switches():
    import argparse

    from drawing_identifier.cli.common import add_common, config_overrides
    from drawing_identifier.ui import _AnalyseChoices, _AnalyseControls

    values = {k: None for k in _AnalyseControls.SETTINGS} | {"vlm": "none", "custom": "", "ocr": "vlm", "reach": 0.01}
    for ticked, scope in ((False, "diagrams"), (True, "page")):
        choices = _AnalyseChoices(**{**values, "read_page": ticked}, workflow=None)
        assert choices.overrides(None)["text"] == {"ocr": "vlm", "scope": scope}
    p = argparse.ArgumentParser()
    add_common(p)
    assert config_overrides(p.parse_args(["--read-all-text"]))["text"]["scope"] == "page"
    assert "text" not in config_overrides(p.parse_args([]))
