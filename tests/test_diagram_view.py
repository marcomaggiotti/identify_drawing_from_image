"""The Diagrams view: each diagram's segments drawn on its own picture, clickable, with their values."""

import cv2
import numpy as np
import pytest

from drawing_identifier import Orchestrator, load_config
from drawing_identifier.ui_diagram_view import DiagramSegments, Shown
from drawing_identifier.ui_segments import (
    diagram_segments,
    diagram_view,
    segment_at,
    segment_details,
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
    picture = res.context.diagram_picture(d)
    assert picture.shape[:2] == (y1 - y0, x1 - x0)  # the diagram's own picture, its box's size
    plain = diagram_view(picture, g, d)
    assert abs(plain.shape[0] - (y1 - y0) * k) <= 1 and abs(plain.shape[1] - (x1 - x0) * k) <= 1
    assert not (plain == MAGENTA_RGB).all(axis=2).any()
    ref = segment_ids(d)[0]
    picked = diagram_view(picture, g, d, ref)
    assert (picked == MAGENTA_RGB).all(axis=2).sum() > 50
    assert g.model_dump(mode="json", exclude={"trace"}) == before  # drawn from a copy: the analysis is not moved


def test_the_values_of_each_kind_of_segment(analysed):
    _, g, d = analysed
    x0, y0 = d["bbox"][:2]
    oval = next(s for s in g.shapes if s.id in d["shape_ids"] and s.type.value == "ellipse")
    line = next(c for c in g.connections if c.id in d["connection_ids"] and c.heavy)
    word = next(t for t in g.texts if t.id in d["text_ids"])
    info = segment_details(g, d, oval.id)
    for value in (f"{oval.id} · ellipse", "Colour", "Position", "Centroid", f"{len(oval.polygon)} on its outline", "Area", "#"):
        assert value in info
    cx, cy = oval.bbox.center
    assert f"({cx - x0:.0f}, {cy - y0:.0f}) in D1" in info  # the ellipse's centroid is its centre, in the diagram's picture
    assert f"on the page: ({cx:.0f}, {cy:.0f})" in info
    info = segment_details(g, d, line.id)
    assert "heavy line" in info and f"{len(line.path)} along its path" in info and "Length" in info and "#c80000" in info  # red
    info = segment_details(g, d, word.id)
    assert "4 box corners" in info and "Reading" in info and "#009600" in info  # green, like its box
    assert "Click a shape" in segment_details(g, d, None) and "Click a shape" in segment_details(g, d, "S999")


class _FakeGr:
    """Just enough of Gradio for the handlers: updates are recorded as dicts."""

    class SelectData:
        pass

    @staticmethod
    def update(**kw):
        return {"update": kw}


def test_a_click_points_the_segment_out_and_shows_its_values(analysed):
    res, g, d = analysed
    ui = DiagramSegments(_FakeGr)
    info, shown, picked = ui.after_analysis(res.context.image, g, None, res.context.diagram_pictures())
    assert info == "" and picked is None
    assert shown.graph == g and shown.graph is not g  # a copy: the next step of the analysis changes the graph
    gallery, img, seg, info, check, picked = ui.open(shown, 0)
    assert gallery["update"]["selected_index"] == 0  # its thumbnail is marked
    assert picked == {"diagram": 0, "segment": None} and img.shape[2] == 3 and "Click a shape" in info
    assert "No VLM check" in check  # analysed without a VLM: the panel says how to get one
    assert [ref for _, ref in seg["update"]["choices"]] == segment_ids(d)
    assert not (img == MAGENTA_RGB).all(axis=2).any()

    k = view_zoom(d)
    word = min((t for t in g.texts if t.id in d["text_ids"]), key=lambda t: abs(t.bbox.center[0] - 330))
    x, y = _local(d, word.bbox.center)
    out = ui.on_click(shown, picked, x * k, y * k)
    assert len(out) == len(ui.PICK) and "tabs" not in ui.PICK  # the page stays on the Diagrams tab
    img, seg, info, picked = out
    assert picked["segment"] == word.id and seg["update"]["value"] == word.id
    assert (img == MAGENTA_RGB).all(axis=2).sum() > 20 and "Centroid" in info and word.id in info

    line = next(c for c in g.connections if c.id in d["connection_ids"] and c.heavy)
    img, seg, info, picked = ui.on_segment(shown, picked, line.id)
    assert picked["segment"] == line.id and "heavy line" in info

    img, seg, info, picked = ui.on_click(shown, picked, 1, 1)  # empty paper: nothing picked any more
    assert picked["segment"] is None and seg["update"]["value"] is None and "Click a shape" in info
    assert not (img == MAGENTA_RGB).all(axis=2).any()


def test_handlers_without_an_analysis():
    ui = DiagramSegments(_FakeGr)
    info, shown, picked = ui.after_analysis(None, None)
    assert shown is None and picked is None
    assert ui.on_click(None, None, 5, 5)[-1] is None
    gallery, img, seg, info, check, picked = ui.open(None, 0)
    assert img is None and seg["update"]["choices"] == [] and picked is None


def test_opening_a_diagram_starts_with_nothing_picked(analysed):
    """Another diagram opens with no segment picked; a page read again with fewer diagrams shows none
    in place of one that is gone."""
    res, g, d = analysed
    ui = DiagramSegments(_FakeGr)
    shown = ui.after_analysis(res.context.image, g)[1]
    ref = segment_ids(d)[0]
    picked = ui.on_segment(shown, {"diagram": 0, "segment": None}, ref)[-1]
    assert ui.open(shown, 0, picked)[ui.OPEN.index("picked")] == {"diagram": 0, "segment": None}
    gone = len(g.diagrams)
    assert ui.open(shown, gone)[ui.OPEN.index("picked")] is None
    assert ui.on_segment(shown, {"diagram": gone, "segment": None}, ref)[-1] == {"diagram": gone, "segment": None}


def test_shown_uses_each_diagram_s_own_picture(analysed):
    res, g, d = analysed
    own = np.zeros((d["bbox"][3] - d["bbox"][1], d["bbox"][2] - d["bbox"][0], 3), np.uint8)
    assert Shown(res.context.image, g, pictures={d["id"]: own}).picture(d) is own
    wrong_size = own[:-1]
    x0, y0, x1, y1 = d["bbox"]
    assert (Shown(res.context.image, g, pictures={d["id"]: wrong_size}).picture(d) == res.context.image[y0:y1, x0:x1]).all()
