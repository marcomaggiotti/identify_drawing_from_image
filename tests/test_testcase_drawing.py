"""Lines and ovals drawn by hand on the test case's drawing pad, read back as expectations."""

import cv2
import numpy as np
import pytest

from drawing_identifier.testcase_drawing import HEAVY, OVAL, THIN, describe, editor_value, read_strokes
from drawing_identifier.testcases import ExpectedLine, ExpectedOval

PAGE = np.full((600, 800, 3), 255, np.uint8)
BOX = [200, 150, 500, 300]  # the diagram, in the file's pixels


def _pad(lines=(), ovals=()):
    return editor_value(PAGE, BOX, list(lines), list(ovals))


def _near(p, q, tol):
    return abs(p[0] - q[0]) <= tol and abs(p[1] - q[1]) <= tol


def test_what_is_expected_is_drawn_and_read_back_the_same():
    heavy = ExpectedLine(a=[220, 230], b=[320, 232], heavy=True)
    thin = ExpectedLine(a=[300, 160], b=[300, 290], heavy=False)
    oval = ExpectedOval(bbox=[330, 190, 480, 280])
    value, view = _pad([heavy, thin], [oval])
    assert value["background"].shape[:2] == value["layers"][0].shape[:2] and view["k"] > 1
    lines, ovals = read_strokes(value, view)
    tol = 6 / view["k"] + 2  # the pen's width, back in file pixels
    assert [ln.heavy for ln in lines] == [False, True]  # top to bottom: the thin one starts higher
    got = {ln.heavy: ln for ln in lines}
    for want in (heavy, thin):
        ends = sorted([got[want.heavy].a, got[want.heavy].b])
        assert _near(ends[0], sorted([want.a, want.b])[0], tol) and _near(ends[1], sorted([want.a, want.b])[1], tol)
    assert len(ovals) == 1 and all(abs(u - v) <= tol for u, v in zip(ovals[0].bbox, oval.bbox))
    assert describe(lines, ovals) == "2 line(s) (1 heavy, 1 thin), 1 oval(s)"


def test_freehand_strokes_on_the_pad():
    """Strokes as a person draws them: a wobbly curved heavy line, a hand-made loop, a slip of the mouse."""
    value, view = _pad()
    layer = value["layers"][0]
    pts = np.array([[40 + i * 6, 200 + int(8 * np.sin(i / 3))] for i in range(40)], np.int32)  # wobbly, ~234 px long
    cv2.polylines(layer, [pts], False, (*HEAVY, 255), 9)
    cv2.ellipse(layer, (500, 230), (110, 60), 10, 20, 350, (*OVAL, 255), 5)  # not quite closed
    cv2.circle(layer, (700, 50), 2, (*THIN, 255), -1)  # a slip: ignored
    lines, ovals = read_strokes(value, view)
    assert len(lines) == 1 and lines[0].heavy and len(ovals) == 1
    a, b = sorted([lines[0].a, lines[0].b])
    assert _near(a, [view["x"] + 40 / view["k"], view["y"] + 200 / view["k"]], 4)
    assert b[0] == pytest.approx(view["x"] + 274 / view["k"], abs=4)


def test_an_empty_or_missing_pad_reads_as_nothing():
    value, view = _pad()
    assert read_strokes(value, view) == ([], [])
    assert read_strokes(None, view) == ([], [])
    flat = {"background": value["background"], "layers": [], "composite": value["background"].copy()}
    cv2.line(flat["composite"], (50, 50), (300, 60), THIN, 4)  # a pad that flattens what is drawn
    lines, _ = read_strokes(flat, view)
    assert len(lines) == 1 and lines[0].heavy is False
