"""Removing and adding a diagram's segments by hand (ui_segment_edit)."""

import numpy as np

from drawing_identifier.agents import Orchestrator
from drawing_identifier.config import load_config
from drawing_identifier.ui_segment_edit import added, diagram_egif, extended, joined, removed, resized, text_at, to_page, with_cross
from drawing_identifier.ui_segments import segment_ids
from tests.test_diagram_case import _page

CFG = load_config(overrides={"default_vlm": "none"})


def _graph():
    return Orchestrator(CFG).analyze(_page(), source="three.png").graph


def test_a_removed_segment_is_gone_from_the_diagram_and_the_page():
    g = _graph()
    d = g.diagrams[0]
    ref = d["shape_ids"][0]
    out = removed(g, 0, ref)
    assert ref not in segment_ids(out.diagrams[0]) and out.shape(ref) is None
    assert g.shape(ref) is not None  # the analysis given is not changed


def test_an_oval_a_line_and_a_text_are_added_where_clicked():
    g = _graph()
    x0, y0, x1, y1 = g.diagrams[0]["bbox"]
    a, b = (x0 + 5, y0 + 5), (x0 + 60, y0 + 40)
    g1, s = added(g, 0, "oval", a, b)
    assert s in g1.diagrams[0]["shape_ids"] and g1.shape(s).source == ["you"] and g1.shape(s).polygon
    g2, c = added(g1, 0, "heavy line", a, b)
    assert c in g2.diagrams[0]["connection_ids"] and g2.connection(c).heavy and len(g2.connection(c).path) == 2
    g3, t = added(g2, 0, "text", b, a, "man")
    assert g3.text(t).text == "man" and g3.text(t).bbox.x == a[0]  # corners in any order
    assert len(segment_ids(g3.diagrams[0])) == len(segment_ids(g.diagrams[0])) + 3
    assert isinstance(diagram_egif(g3, g3.diagrams[0]), str)


def test_a_click_on_the_picture_is_a_point_of_the_page():
    d = {"bbox": [100, 50, 140, 70]}  # a small diagram: its picture is enlarged
    from drawing_identifier.ui_segments import view_zoom

    k = view_zoom(d)
    assert to_page(d, 10 * k, 4 * k) == (110.0, 54.0)
    img = np.full((40, 60, 3), 255, np.uint8)
    assert (with_cross(img, 30, 20) != 255).any() and (img == 255).all()


def test_every_step_says_how_it_uses_opencv():
    from types import SimpleNamespace

    from drawing_identifier.export.step_notes import OPENCV, step_points
    from drawing_identifier.export.steps import steps_html
    from drawing_identifier.workflow import agent_catalog

    assert set(OPENCV) == set(agent_catalog())  # a new step must say it too
    points = step_points("eg", None, SimpleNamespace(skipped=False, summary="a; b"))
    assert points[-1].startswith("OpenCV: pointPolygonTest")
    page = steps_html([{"agent": "eg", "summary": "s", "points": points}])
    assert "<b>OpenCV:</b> pointPolygonTest" in page


def test_a_line_found_in_part_is_extended_from_its_nearer_end():
    import pytest

    from drawing_identifier.schema import BBox, Connection, DiagramGraph, Endpoint, TextItem

    g = DiagramGraph(texts=[TextItem(id="T1", text="man", bbox=BBox.from_xyxy(0, 40, 30, 60))],
                     connections=[Connection(id="C1", path=[(60.0, 50.0), (100.0, 50.0)],
                                             endpoints=[Endpoint(point=(60.0, 50.0)), Endpoint(point=(100.0, 50.0))], heavy=True)])
    out = extended(g, "C1", (32.0, 50.0))  # the missing part, toward "man"
    c = out.connection("C1")
    assert c.path[0] == (32.0, 50.0) and c.path[-1] == (100.0, 50.0) and c.heavy
    assert c.endpoints[0].point == (32.0, 50.0) and c.endpoints[0].text_id == "T1"  # attached to the word now
    assert "you" in c.source and g.connection("C1").path[0] == (60.0, 50.0)  # the analysis given is not changed
    longer = extended(out, "C1", (130.0, 52.0))  # the other end is nearer: it goes on there
    assert longer.connection("C1").path[-1] == (130.0, 52.0) and len(longer.connection("C1").path) == 4
    with pytest.raises(ValueError):
        extended(g, "T1", (0, 0))


def test_a_word_found_as_two_boxes_is_joined_and_a_box_resized():
    import pytest

    from drawing_identifier.schema import BBox, Connection, DiagramGraph, Endpoint, Shape, TextItem

    g = DiagramGraph(
        texts=[TextItem(id="T1", text="disgra", bbox=BBox.from_xyxy(10, 10, 60, 30)),
               TextItem(id="T2", text="ced", bbox=BBox.from_xyxy(62, 8, 90, 32))],
        shapes=[Shape(id="S1", bbox=BBox.from_xyxy(0, 0, 100, 40), polygon=[(0, 0), (100, 0), (100, 40), (0, 40)], text_inside=["T2"])],
        connections=[Connection(id="C1", path=[(120, 20), (91, 20)], endpoints=[Endpoint(point=(120, 20)), Endpoint(point=(91, 20), text_id="T2")])],
        diagrams=[{"id": "D1", "bbox": [0, 0, 130, 40], "shape_ids": ["S1"], "connection_ids": ["C1"], "text_ids": ["T1", "T2"]}],
    )
    d = g.diagrams[0]
    assert text_at(g, d, (70, 20)) == "T2" and text_at(g, d, (70, 20), but="T2") is None
    out = joined(g, "T1", "T2")
    t = out.text("T1")
    assert out.text("T2") is None and t.text == "disgra ced" and t.bbox.xyxy == (10, 8, 90, 32)
    assert out.diagrams[0]["text_ids"] == ["T1"] and out.connection("C1").endpoints[1].text_id == "T1"  # the line keeps its word
    assert out.shape("S1").text_inside == ["T1"]
    with pytest.raises(ValueError):
        joined(g, "T1", "S1")
    big = resized(out, "T1", (95, 40), (5, 5))  # corners in any order
    assert big.text("T1").bbox.xyxy == (5, 5, 95, 40) and "you" in big.text("T1").source
    shape = resized(g, "S1", (0, 0), (50, 20)).shape("S1")
    assert shape.bbox.xyxy == (0, 0, 50, 20) and max(x for x, _ in shape.polygon) == 50  # the outline is stretched too
    with pytest.raises(ValueError):
        resized(g, "C1", (0, 0), (5, 5))
