"""The Diagrams view: each diagram's segments drawn, clickable, and linked to their detection."""

import cv2
import numpy as np
import pytest

from drawing_identifier import Orchestrator, load_config
from drawing_identifier.ui_diagram_view import DiagramSegments
from drawing_identifier.ui_segments import (
    detection_markdown,
    diagram_segments,
    diagram_view,
    page_view,
    segment_at,
    segment_ids,
    view_zoom,
)

INK = (20, 20, 20)
MAGENTA_RGB = (255, 0, 255)


def _page():
    """One oval with a word inside and a heavy line leaving it to a word outside, and some prose."""
    img = np.full((800, 1200, 3), 250, np.uint8)
    cv2.putText(img, "It might appear at first glance as if", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
    cv2.ellipse(img, (420, 380), (230, 110), 0, 0, 360, INK, 3)
    cv2.putText(img, "man", (300, 392), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
    cv2.line(img, (480, 380), (800, 380), INK, 8)
    cv2.putText(img, "wounded", (810, 392), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
    cv2.putText(img, "Rule V. A detached line of identity", (40, 720), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
    return img


@pytest.fixture(scope="module")
def analysed():
    res = Orchestrator(load_config(overrides={"default_vlm": "none"})).analyze(_page())
    g = res.graph
    assert len(g.diagrams) == 1
    return res, g, g.diagrams[0]


def _local(d, pt):
    """A page point in the diagram crop's pixels."""
    return pt[0] - d["bbox"][0], pt[1] - d["bbox"][1]


def test_segments_listed_with_their_ids(analysed):
    _, g, d = analysed
    segs = diagram_segments(g, d)
    assert [ref for _, ref in segs] == segment_ids(d)
    oval = next(s for s in g.shapes if s.id in d["shape_ids"] and s.type.value == "ellipse")
    assert (f"{oval.id} · ellipse", oval.id) in segs
    assert any(label.endswith("heavy line") for label, _ in segs)
    assert all("text (not read)" in label for label, ref in segs if ref.startswith("T"))  # no reader here


def test_a_click_picks_what_is_under_it(analysed):
    _, g, d = analysed
    oval = next(s for s in g.shapes if s.id in d["shape_ids"] and s.type.value == "ellipse")
    line = next(c for c in g.connections if c.id in d["connection_ids"] and c.heavy)
    word = min((t for t in g.texts if t.id in d["text_ids"]), key=lambda t: abs(t.bbox.center[0] - 330))
    assert segment_at(g, d, *_local(d, word.bbox.center)) == word.id  # the word, not the oval round it
    assert segment_at(g, d, *_local(d, (650, 381))) == line.id  # on the heavy line
    assert segment_at(g, d, *_local(d, (420, 271))) == oval.id  # on the top of the outline
    assert segment_at(g, d, *_local(d, (420, 450))) == oval.id  # empty paper inside it
    assert segment_at(g, d, 1, 1) is None  # the crop's corner: nothing there


def test_the_diagram_picture_is_enlarged_and_points_out_the_segment(analysed):
    res, g, d = analysed
    x0, y0, x1, y1 = d["bbox"]
    k = view_zoom(d)
    before = g.model_dump(mode="json", exclude={"trace"})
    plain = diagram_view(res.context.image, g, d)
    assert abs(plain.shape[0] - (y1 - y0) * k) <= 1 and abs(plain.shape[1] - (x1 - x0) * k) <= 1
    assert not (plain == MAGENTA_RGB).all(axis=2).any()
    ref = segment_ids(d)[0]
    picked = diagram_view(res.context.image, g, d, ref)
    assert (picked == MAGENTA_RGB).all(axis=2).sum() > 50
    assert g.model_dump(mode="json", exclude={"trace"}) == before  # drawn from a copy: the analysis is not moved


def test_the_page_view_without_a_pick_is_the_detections_view(analysed):
    res, g, d = analysed
    assert (page_view(res.context.image, g) == res.overlay()[:, :, ::-1]).all()
    ref = segment_ids(d)[0]
    assert (page_view(res.context.image, g, ref) == MAGENTA_RGB).all(axis=2).sum() > 50


def test_details_of_each_kind_of_detection(analysed):
    _, g, d = analysed
    oval = next(s for s in g.shapes if s.id in d["shape_ids"] and s.type.value == "ellipse")
    line = next(c for c in g.connections if c.id in d["connection_ids"] and c.heavy)
    word = next(t for t in g.texts if t.id in d["text_ids"])
    md = detection_markdown(g, oval.id, d["id"])
    assert md.startswith(f"### 🔎 {oval.id} · ellipse") and "in diagram **D1**" in md and "**Box:**" in md
    md = detection_markdown(g, line.id)
    assert "heavy line" in md and "**Ends:**" in md and "px long" in md
    md = detection_markdown(g, word.id)
    assert "**Reading:** *not read*" in md and "**Written:**" in md
    assert "not in this analysis" in detection_markdown(g, "S999")


class _FakeGr:
    """Just enough of Gradio for the handlers: updates, tabs and notices are recorded as dicts."""

    class SelectData:
        pass

    infos: list = []

    @staticmethod
    def update(**kw):
        return {"update": kw}

    @staticmethod
    def Tabs(selected=None):
        return {"tabs": selected}

    @classmethod
    def Info(cls, msg):
        cls.infos.append(msg)


def test_handlers_go_to_the_detection_and_back(analysed):
    res, g, d = analysed
    ui = DiagramSegments(_FakeGr)
    md, back, all_btn, shown, picked = ui.after_analysis(res.context.image, g)
    assert md == "" and picked is None and not back["update"]["visible"] and not all_btn["update"]["visible"]
    assert shown.graph == g and shown.graph is not g  # a copy: the next step of the analysis changes the graph
    gallery, img, seg, check, picked, overlay, md, back, all_btn = ui.open(shown, 0)
    assert gallery["update"]["selected_index"] == 0  # its thumbnail is marked
    assert picked == {"diagram": 0, "segment": None} and img.shape[2] == 3 and md == ""
    assert "No VLM check" in check  # analysed without a VLM: the panel says how to get one
    assert [ref for _, ref in seg["update"]["choices"]] == segment_ids(d)

    k = view_zoom(d)
    word = min((t for t in g.texts if t.id in d["text_ids"]), key=lambda t: abs(t.bbox.center[0] - 330))
    x, y = _local(d, word.bbox.center)
    tabs, overlay, md, back, all_btn, img, seg, check, picked = ui.on_click(shown, picked, x * k, y * k)
    assert tabs == {"tabs": "detections"} and picked["segment"] == word.id
    assert md.startswith(f"### 🔎 {word.id}") and back["update"]["visible"] and "D1" in back["update"]["value"]
    assert seg["update"]["value"] == word.id and (overlay == MAGENTA_RGB).all(axis=2).any()

    assert ui.on_back() == {"tabs": "diagrams"}
    overlay, md, back, all_btn, img, seg, check, picked = ui.on_all(shown, picked)
    assert md == "" and picked["segment"] is None and not back["update"]["visible"]

    line = next(c for c in g.connections if c.id in d["connection_ids"] and c.heavy)
    out = ui.on_segment(shown, picked, line.id)
    assert out[0] == {"tabs": "detections"} and out[-1]["segment"] == line.id

    _FakeGr.infos.clear()
    out = ui.on_click(shown, picked, 1, 1)  # nothing there: nothing changes, a notice says why
    assert out[-1] == picked and _FakeGr.infos


def test_handlers_without_an_analysis():
    ui = DiagramSegments(_FakeGr)
    md, back, all_btn, shown, picked = ui.after_analysis(None, None)
    assert shown is None and picked is None
    assert ui.on_click(None, None, 5, 5)[-1] is None
    gallery, img, seg, check, picked, *_ = ui.open(None, 0)
    assert img is None and seg["update"]["choices"] == [] and picked is None


def test_opening_a_diagram_leaves_the_detection_pointed_out_before(analysed):
    """The Detections tab shows every detection again once another diagram is opened; and a page read
    again with fewer diagrams shows none in place of one that is gone."""
    res, g, d = analysed
    ui = DiagramSegments(_FakeGr)
    shown = ui.after_analysis(res.context.image, g)[3]
    ref = segment_ids(d)[0]
    picked = ui.on_segment(shown, {"diagram": 0, "segment": None}, ref)[-1]
    overlay = ui.open(shown, 0, picked)[ui.OPEN.index("overlay")]
    assert (overlay == page_view(shown.image, shown.graph)).all()
    assert ui.open(shown, 0, {"diagram": 0, "segment": None})[ui.OPEN.index("overlay")] == {"update": {}}  # nothing was pointed out
    gone = len(g.diagrams)
    assert ui.open(shown, gone)[ui.OPEN.index("picked")] is None
    assert ui.on_segment(shown, {"diagram": gone, "segment": None}, ref)[-1] == {"diagram": gone, "segment": None}
    assert ui.on_all(shown, {"diagram": gone, "segment": ref})[-1] == {"diagram": gone, "segment": None}
