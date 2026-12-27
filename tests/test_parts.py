"""One picture per diagram: cut out by `separate`, looked at on its own by the steps after it."""

import cv2
import numpy as np
import pytest

from drawing_identifier import Orchestrator, load_config
from drawing_identifier.agents.parts import DIAGRAM_KEY, _owned_ink

INK = (20, 20, 20)


def _page():
    """Two "man ▬ wounded" diagrams, one above the other, and a line of prose."""
    img = np.full((900, 1200, 3), 250, np.uint8)
    cv2.putText(img, "It might appear at first glance as if", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
    for cy in (300, 620):
        cv2.ellipse(img, (420, cy), (230, 100), 0, 0, 360, INK, 3)
        cv2.putText(img, "man", (300, cy + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
        cv2.line(img, (480, cy), (800, cy), INK, 8)
        cv2.putText(img, "wounded", (810, cy + 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
    return img


def _analyse(**separate):
    cfg = load_config(overrides={"default_vlm": "none", "separate": separate})
    return Orchestrator(cfg).analyze(_page())


@pytest.fixture(scope="module")
def res():
    return _analyse()


def test_separate_cuts_each_diagram_out_as_its_own_picture(res):
    ctx, g = res.context, res.graph
    assert [p.id for p in ctx.parts] == ["D1", "D2"] == [d["id"] for d in g.diagrams]
    for p, d in zip(ctx.parts, g.diagrams):
        x0, y0, x1, y1 = p.box
        assert list(p.box) == d["bbox"] and p.image.shape[:2] == p.ink.shape == (y1 - y0, x1 - x0)
        assert (p.image[~p.ink] >= 240).mean() > 0.97  # only its own ink, on white paper
        assert res.diagram_crops()[ctx.parts.index(p)][1] is p.image  # the picture the Diagrams tab shows
    assert ctx.parts[0].box[3] <= ctx.parts[1].box[1] + 5  # top to bottom, not one over the other


def test_every_element_is_tagged_with_its_diagram_and_related_only_within_it(res):
    g = res.graph
    for d in g.diagrams:
        ids = set(d["shape_ids"]) | set(d["text_ids"]) | set(d["connection_ids"])
        assert d["shape_ids"] and d["text_ids"]
        for item in (*g.shapes, *g.texts, *g.connections):
            if item.id in ids:
                assert item.attributes[DIAGRAM_KEY] == d["id"]
    where = {x.id: x.attributes.get(DIAGRAM_KEY) for x in (*g.shapes, *g.texts, *g.connections)}
    for r in g.relations:
        assert where.get(r.subject) == where.get(r.object), r  # never across two diagrams


def test_each_piece_of_ink_belongs_to_one_diagram_only():
    """Two boxes overlapping: a stroke goes, whole, to the box holding most of it."""
    ink = np.zeros((100, 200), bool)
    ink[20:30, 10:90] = True  # mostly in the left box
    ink[60:70, 110:190] = True  # mostly in the right box
    left, right = _owned_ink(ink, [(0, 0, 120, 100), (80, 0, 200, 100)])
    assert left[20:30, 10:90].all() and not left[60:70].any()
    assert right[60:70, 110:190].all() and not right[20:30].any()


def test_the_steps_look_at_the_whole_channel_when_the_setting_is_off():
    res = _analyse(one_image_per_diagram=False)
    assert res.context.parts == [] and len(res.graph.diagrams) == 2
    assert all(DIAGRAM_KEY not in s.attributes for s in res.graph.shapes)
