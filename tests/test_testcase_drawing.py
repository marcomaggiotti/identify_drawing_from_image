"""Lines and ovals drawn by hand on the test case's drawing pad, read back as expectations."""

from pathlib import Path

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


def test_pad_waits_for_its_pictures_to_be_complete(tmp_path, monkeypatch):
    """On Windows Gradio copies a picture uploaded again over the file already there, while the
    event that uses it is being read: the file is empty for a moment. Gradio's own ImageEditor
    then fails ("cannot identify image file"); the pad waits for the copy to end instead."""
    import threading

    gr = pytest.importorskip("gradio")
    from gradio.components.image_editor import EditorData
    from gradio.data_classes import FileData

    from drawing_identifier import testcase_drawing

    picture = tmp_path / "background.png"
    cv2.imwrite(str(picture), np.full((40, 60, 3), 200, np.uint8))
    whole = picture.read_bytes()
    payload = EditorData(background=FileData(path=str(picture)), layers=[], composite=FileData(path=str(picture)))
    pad = testcase_drawing.pad(gr, "Expected lines and ovals")
    assert pad.get_block_name() == "imageeditor"  # the browser shows it as the ImageEditor it is

    picture.write_bytes(b"")  # the copy has just emptied the file
    with pytest.raises(Exception, match="cannot identify image file"):
        gr.ImageEditor(type="numpy", image_mode="RGBA").preprocess(payload)
    copying = threading.Timer(0.3, picture.write_bytes, [whole])  # ... and ends a moment later
    copying.start()
    value = pad.preprocess(payload)
    copying.join()
    assert value["background"].shape == (40, 60, 4) and value["composite"].shape == (40, 60, 4)

    picture.write_bytes(b"")  # a file that never gets complete: the pad is left unread, nothing breaks
    monkeypatch.setattr(testcase_drawing, "UPLOAD_WAIT", 0.2)
    assert pad.preprocess(payload) is None


def test_pad_writes_each_picture_it_sends_once(tmp_path, monkeypatch):
    """Gradio writes a picture it sends again even while the browser is fetching it (the browser
    then gets it cut short). The pad writes each picture once, where Gradio looks for it, so Gradio
    copies nothing and the file never changes under the browser."""
    from PIL import Image

    gr = pytest.importorskip("gradio")
    from gradio.processing_utils import hash_file

    from drawing_identifier import testcase_drawing

    value, _ = _pad([ExpectedLine(a=[220, 200], b=[400, 210], heavy=True)], [ExpectedOval(bbox=[300, 180, 420, 260])])
    pad = testcase_drawing.pad(gr, "Expected lines and ovals")
    pad.GRADIO_CACHE = str(tmp_path)
    sent = pad.postprocess(value)
    files = testcase_drawing.picture_files(value, tmp_path)
    assert sent.background.path == files["background"] and sent.composite.path == files["composite"]
    for key in ("background", "composite"):
        assert np.array_equal(np.array(Image.open(files[key])), value[key])  # PNG: the brushes' colours exact
        assert hash_file(files[key]) == Path(files[key]).parent.name  # the folder Gradio looks in...
        assert pad.move_resource_to_block_cache(files[key]) == files[key]  # ... so it copies nothing
    assert len(sent.layers) == len(value["layers"])

    monkeypatch.setattr(testcase_drawing.os, "replace", lambda *a: pytest.fail("a picture already there was written again"))
    assert testcase_drawing.picture_files(value, tmp_path) == files
    assert not list(tmp_path.rglob("*.part"))
    assert testcase_drawing.picture_files(None, tmp_path) is None and testcase_drawing.picture_files("x.png", tmp_path) == "x.png"
