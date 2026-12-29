"""The drawing pad of the test case editors (a React component in a ``gr.HTML``): what it is given, the
picture it shows and the script it runs. What it sends back is in test_testcase_editor.py."""

import json

import cv2
import numpy as np
import pytest

from drawing_identifier import ui_element_pad, ui_pictures
from drawing_identifier.testcases import ExpectedLine, ExpectedOval
from drawing_identifier.testcases.editor import Draft, Element
from drawing_identifier.testcases.legend import describe

BOX = [200, 150, 500, 300]


@pytest.fixture
def draft(tmp_path, monkeypatch):
    """A diagram on a page file; the pad's pictures go to a folder of the test."""
    monkeypatch.setattr(ui_pictures, "ROOT", tmp_path / "pictures")
    path = tmp_path / "page.png"
    img = np.full((600, 800, 3), 235, np.uint8)  # paper, with an oval and a line in ink
    cv2.ellipse(img, (400, 235), (75, 45), 0, 0, 360, (40, 40, 40), 3)
    cv2.line(img, (220, 230), (320, 232), (30, 30, 30), 6)
    cv2.imwrite(str(path), img)
    return Draft.start("0", str(path), BOX, [Element(kind="oval", a=[330, 190], b=[480, 280], uid=1)], rotation=90, title="D1")


def test_the_elements_in_words():
    lines = [ExpectedLine(a=[0, 0], b=[1, 1], heavy=True), ExpectedLine(a=[0, 0], b=[1, 1], heavy=False)]
    assert describe(lines, [ExpectedOval(bbox=[0, 0, 1, 1])]) == "2 line(s) (1 heavy, 1 thin), 1 oval(s), 0 text(s)"
    assert describe([], []) == "0 line(s), 0 oval(s), 0 text(s)"


def test_the_pad_is_given_the_draft_and_a_link_to_its_picture(draft):
    value = json.loads(ui_element_pad.pad_value(draft))
    assert {k: v for k, v in value.items() if k != "picture"} == draft.pad_state()
    files = list((ui_pictures.ROOT / "pads").glob("*.jpg"))
    assert len(files) == 1 and value["picture"].startswith("gradio_api/file=") and value["picture"].endswith(files[0].name)
    shown = cv2.imread(str(files[0]))
    assert shown.shape[1::-1] == draft.pad_view().shown_size  # upright: the turned diagram, nothing drawn on it
    assert np.abs(shown.astype(int) - draft.picture()).mean() < 3  # but for the JPEG's losses
    assert ui_element_pad.pad_value(None) == ""


def test_each_picture_is_written_once(draft, monkeypatch):
    first = json.loads(ui_element_pad.pad_value(draft))["picture"]
    with monkeypatch.context() as m:
        m.setattr(ui_pictures.cv2, "imwrite", lambda *a: pytest.fail("a picture already there was written again"))
        moved = draft.model_copy(update={"elements": []})  # other elements: the same picture
        assert json.loads(ui_element_pad.pad_value(moved))["picture"] == first
    turned = json.loads(ui_element_pad.pad_value(draft.turn(90)))["picture"]
    assert turned != first and len(list((ui_pictures.ROOT / "pads").glob("*"))) == 2  # no half-written file left


def test_the_component_loads_the_built_script_and_keeps_its_root():
    gr = pytest.importorskip("gradio")
    bundle = ui_element_pad.BUNDLE.read_text(encoding="utf-8")
    assert "ElementPad" in bundle and "Pick & move" in bundle  # built from frontend/element_pad (npm run build)
    with gr.Blocks():
        pad = ui_element_pad.element_pad(gr, elem_id="pad-x")
    assert pad.get_block_name() == "html" and "ElementPad.mount" in pad.js_on_load
    assert ui_element_pad._bundle_url() in pad.head and "?v=" in ui_element_pad._bundle_url()
    assert pad.html_template == ui_element_pad.TEMPLATE and "${" not in pad.html_template  # never redrawn over the pad
