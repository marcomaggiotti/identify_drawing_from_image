"""Cropping each diagram on a page."""

from pathlib import Path

import cv2
import numpy as np

from drawing_identifier.agents import Orchestrator
from drawing_identifier.config import load_config
from drawing_identifier.vision.diagrams import find_diagrams

EXAMPLE = Path(__file__).parent.parent / "examples" / "images" / "two_diagrams_rotated.png"


def _page():
    """Prose at the top and bottom, two oval diagrams with words and a heavy line between them."""
    img = np.full((900, 1200, 3), 250, np.uint8)
    for i, line in enumerate(["It might appear at first glance as if", "the reverse transformation might be effected"]):
        cv2.putText(img, line, (40, 60 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    cv2.ellipse(img, (420, 330), (230, 70), 0, 0, 360, (20, 20, 20), 3)
    cv2.putText(img, "man", (240, 342), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    cv2.line(img, (330, 330), (420, 330), (20, 20, 20), 8)
    cv2.putText(img, "wounded", (430, 342), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    cv2.ellipse(img, (420, 560), (230, 70), 0, 0, 360, (120, 120, 120), 2)  # a fainter outline
    cv2.putText(img, "man", (240, 572), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    for i, line in enumerate(["Rule V. A detached line of identity", "can always be drawn unenclosed."]):
        cv2.putText(img, line, (40, 760 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    return img


def _cfg(**diagrams):
    return load_config(overrides={"default_vlm": "none", "diagrams": diagrams})


def test_two_diagrams_cropped_without_the_prose():
    res = Orchestrator(_cfg()).analyze(_page())
    ds = res.graph.diagrams
    assert len(ds) == 2
    s = res.context.prep.scale
    for d, cy in zip(ds, (330, 560)):
        x0, y0, x1, y1 = (v / s for v in d["bbox"])
        assert x0 < 200 and x1 > 640 and y0 < cy - 60 and y1 > cy + 60  # the whole oval
        assert y0 > 110 and y1 < 720  # none of the prose
    crops = res.diagram_crops()
    assert [c.shape[:2] for _, c in crops] == [(d["bbox"][3] - d["bbox"][1], d["bbox"][2] - d["bbox"][0]) for d in ds]


def test_switched_off():
    res = Orchestrator(_cfg(enabled=False)).analyze(_page())
    assert res.graph.diagrams == [] and res.diagram_crops() == []


def test_no_diagram_on_plain_prose():
    img = np.full((600, 1000, 3), 250, np.uint8)
    for i in range(8):
        cv2.putText(img, "loving and being loved, both of them gladly", (30, 50 + 60 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    res = Orchestrator(_cfg()).analyze(img)
    assert res.graph.diagrams == []


def test_example_page_two_faint_ovals(tmp_path):
    """A rotated, low-resolution scan whose ovals are too faint for the shape detector."""
    res = Orchestrator(_cfg()).analyze(str(EXAMPLE))
    assert res.graph.image.rotation == 90
    ds = res.graph.diagrams
    assert len(ds) == 2
    (a, b) = (d["bbox"] for d in ds)
    assert a[3] <= b[1] + 5  # one above the other
    for x0, y0, x1, y1 in (a, b):
        assert 200 < x1 - x0 < 330 and 50 < y1 - y0 < 110  # oval-sized, not a paragraph
    paths = res.save(tmp_path)
    assert {"diagram_D1", "diagram_D2"} <= set(paths)


def test_find_diagrams_without_a_graph():
    from drawing_identifier.vision.preprocess import preprocess

    p = preprocess(_page(), rotation=0)
    assert len(find_diagrams(p.ink, p.stroke_width, 20.0, None, gray=p.gray)) == 2
