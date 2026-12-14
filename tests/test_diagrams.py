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


def _inside(box, outer) -> bool:
    return outer[0] <= box[0] and outer[1] <= box[1] and outer[2] >= box[2] and outer[3] >= box[3]


def _figure_page(dashed_frame: bool = True, margin_rule: bool = False):
    """One oval with a word, a heavy line leaving it to a second word far to the right, a dashed
    frame drawn round both, and prose above and below. Optionally a margin rule down the page."""
    img = np.full((900, 1300, 3), 250, np.uint8)
    cv2.putText(img, "There is a benefactress of everybody", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    cv2.ellipse(img, (330, 420), (150, 60), 0, 0, 360, (20, 20, 20), 3)
    cv2.putText(img, "loves", (270, 432), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    cv2.line(img, (380, 420), (775, 420), (20, 20, 20), 9)  # a line of identity, out of the oval, into its word
    cv2.putText(img, "rejects", (770, 432), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    cv2.line(img, (772, 432), (878, 432), (20, 20, 20), 2)  # joined letters, as in handwriting
    if dashed_frame:
        corners = [(155, 335), (905, 335), (905, 505), (155, 505), (155, 335)]
        for (xa, ya), (xb, yb) in zip(corners, corners[1:]):
            n = int(max(abs(xb - xa), abs(yb - ya)) // 22)
            for k in range(n):  # 16 px dashes with 6 px gaps, like the broken frames on the example pages
                t0, t1 = k / n, (k + 0.73) / n
                p0 = (int(xa + (xb - xa) * t0), int(ya + (yb - ya) * t0))
                p1 = (int(xa + (xb - xa) * t1), int(ya + (yb - ya) * t1))
                cv2.line(img, p0, p1, (20, 20, 20), 2)
    if margin_rule:
        cv2.line(img, (250, 0), (250, 899), (20, 20, 20), 2)  # crossing the oval
        cv2.line(img, (0, 897), (1299, 897), (20, 20, 20), 3)  # the scan's bottom border
    cv2.putText(img, "Rule V. A detached line of identity", (40, 800), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    return img


def test_heavy_line_and_dashed_frame_are_not_cut():
    """The crop holds the line of identity leaving the oval and the broken outline drawn round it."""
    res = Orchestrator(_cfg()).analyze(_figure_page())
    s = res.context.prep.scale
    ds = res.graph.diagrams
    assert len(ds) == 1
    x0, y0, x1, y1 = (v / s for v in ds[0]["bbox"])
    assert x0 < 155 and y0 < 335 and x1 > 905 and y1 > 505  # the whole dashed frame
    assert y0 > 75 and y1 < 760  # none of the prose


def test_margin_rule_does_not_stretch_the_crop_to_the_page_edge():
    """A figure drawn across a margin rule is joined by it to the scan's border; the crop must
    still be the figure's own, and whole."""
    res = Orchestrator(_cfg()).analyze(_figure_page(dashed_frame=False, margin_rule=True))
    s = res.context.prep.scale
    ds = res.graph.diagrams
    assert len(ds) == 1
    x0, y0, x1, y1 = (v / s for v in ds[0]["bbox"])
    assert x0 < 180 and x1 > 860  # the oval, the whole line of identity and the word it runs into
    assert y0 > 75 and y1 < 760  # not stretched along the rule to the page's top or bottom


def test_heavy_lines_never_cut_on_the_nested_frames_page():
    """On the example page with nested frames, every heavy line that starts in a diagram lies
    wholly inside it, and the big figure holds its outermost frame."""
    page = EXAMPLE.parent / "rotated_nested_rectangles.jpg"
    res = Orchestrator(_cfg()).analyze(cv2.imread(str(page)))
    g = res.graph
    boxes = [d["bbox"] for d in g.diagrams]
    assert len(boxes) == 4
    for c in g.connections:
        if not (c.heavy and c.path):
            continue
        xs, ys = [p[0] for p in c.path], [p[1] for p in c.path]
        line = (min(xs), min(ys), max(xs), max(ys))
        holding = [b for b in boxes if any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for x, y in (c.path[0], c.path[-1]))]
        assert all(_inside(line, b) for b in holding), (c.id, line, holding)
    biggest = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    assert biggest[0] < 367 and biggest[2] > 810  # the outermost frame, left and right


def _rounded_box(img, x0, y0, x1, y1, r=18, t=3):
    """A rounded rectangle, as drawn round a part of an existential graph."""
    ink = (25, 25, 25)
    cv2.line(img, (x0 + r, y0), (x1 - r, y0), ink, t)
    cv2.line(img, (x0 + r, y1), (x1 - r, y1), ink, t)
    cv2.line(img, (x0, y0 + r), (x0, y1 - r), ink, t)
    cv2.line(img, (x1, y0 + r), (x1, y1 - r), ink, t)
    for (cx, cy), a in (((x0 + r, y0 + r), 180), ((x1 - r, y0 + r), 270), ((x1 - r, y1 - r), 0), ((x0 + r, y1 - r), 90)):
        cv2.ellipse(img, (cx, cy), (r, r), a, 0, 90, ink, t)


def _west_east_page(gap: int = 30, joined: bool = False):
    """Two framed figures side by side ("W." and "E." above them, a dotted rule across the page),
    like a page of Peirce's notebooks; ``joined`` draws a line of identity from one to the other."""
    img = np.full((900, 1400, 3), 248, np.uint8)
    ink = (25, 25, 25)
    for x in range(20, 1380, 9):
        cv2.circle(img, (x, 120), 1, (90, 90, 90), -1)
    for k, (label, words) in enumerate((("W.", ("benefactress of", "rejects")), ("E.", ("flattered by", "rejects")))):
        x0 = 40 + k * (520 + gap)
        cv2.putText(img, label, (x0 + 220, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.2, ink, 3)
        for j in range(2):
            top = 225 + j * 175
            _rounded_box(img, x0 + 25, top, x0 + 495, top + 150)
            for i, w in enumerate(words):
                cv2.putText(img, w, (x0 + 110 + 40 * i, top + 55 + 65 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, ink, 2)
            cv2.line(img, (x0 + 70, top + 45), (x0 + 70, top + 112), ink, 9)
            cv2.line(img, (x0 + 70, top + 45), (x0 + 105, top + 45), ink, 9)
            cv2.line(img, (x0 + 70, top + 112), (x0 + 145, top + 112), ink, 9)
        _rounded_box(img, x0, 200, x0 + 520, 575, r=25)
    if joined:
        cv2.line(img, (40 + 520, 390), (40 + 520 + gap, 390), ink, 9)
    for i, line in enumerate(["in order to pass from this to the expanded form", "it will be convenient to think of that form"]):
        cv2.putText(img, line, (40, 720 + 60 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, ink, 2)
    return img


def _west_east(gap: int = 30, joined: bool = False, **params):
    """The diagrams found on the W. / E. page when the shape step also reports a phantom
    rectangle spanning both figures (pieced together from their sides and the dotted rule)."""
    from drawing_identifier.schema import BBox, DiagramGraph, Shape, ShapeType
    from drawing_identifier.vision.diagrams import DiagramParams

    img = _west_east_page(gap, joined)
    ink = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 128
    phantom = Shape(id="S2", type=ShapeType.RECTANGLE, bbox=BBox.from_xyxy(150, 118, 1000, 600))
    return [d.bbox for d in find_diagrams(ink, 3.0, 16.0, DiagramGraph(shapes=[phantom]), DiagramParams(**params))]


def test_a_phantom_shape_spanning_two_figures_does_not_join_them():
    """Ink must run along a detected shape's outline for it to start a diagram."""
    west, east = _west_east()
    assert west[0] < 40 and 560 <= west[2] < 590  # all of W., none of E.
    assert 570 <= east[0] < 590 and east[2] > 1090


def test_two_figures_side_by_side_are_split_apart():
    """Even when something joins them, two figures with empty paper between them are cut apart,
    each keeping its label; the dots of the rule across the page do not hold them together."""
    for gap in (30, 60):
        boxes = _west_east(gap, shape_ink_cover=0.0)
        assert len(boxes) == 2, (gap, boxes)
        (w0, wy0, w1, _), (e0, ey0, e1, _) = boxes
        assert w1 < 40 + 520 + gap < e0 + 15 and e1 > 40 + 520 + gap + 500
        assert wy0 < 145 and ey0 < 145  # "W." and "E." stay with their figures
    assert len(_west_east(30, shape_ink_cover=0.0, split_lines=0)) == 1  # what happened before


def test_a_line_of_identity_between_two_figures_keeps_them_one_diagram():
    """A line drawn from one figure to the other makes them one graph: no corridor, no split."""
    boxes = _west_east(30, joined=True, shape_ink_cover=0.0)
    assert len(boxes) == 1 and boxes[0][0] < 40 and boxes[0][2] > 1090
