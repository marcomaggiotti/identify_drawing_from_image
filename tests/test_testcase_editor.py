"""The test case editors: the diagram shown upright, and the element list beside the drawing pad
(pick, change the kind, move, resize, delete, add), kept per diagram."""

import cv2
import numpy as np
import pytest

from drawing_identifier.testcase_drawing import HEAVY, OVAL, editor_value, paint_line, read_edits, read_strokes
from drawing_identifier.testcase_editor import Draft, Drafts, Element, screen_to_file
from drawing_identifier.testcases import (
    ExpectedLine, ExpectedOval, TestCaseStore, file_to_view, focus_box, page_view, picture_of, quarter_turn, view_to_file,
)

ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
BOX = [200, 150, 500, 300]  # the diagram, in the file's pixels
EXAMPLE = "examples/images/two_diagrams_rotated.png"


class _FakeGr:
    """The few Gradio calls the handlers make, recorded."""

    warned = ""

    def update(self, **kw):
        return kw

    def Warning(self, msg):
        self.warned = msg


@pytest.fixture
def page(tmp_path):
    """A noisy 800 × 600 page saved as a file (noise, so a wrong turn cannot go unseen)."""
    img = np.random.default_rng(1).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    path = tmp_path / "page.png"
    cv2.imwrite(str(path), img)
    return str(path), img


def _draft(path, rotation=0, elements=None):
    elements = elements if elements is not None else [
        Element(kind="oval", a=[330, 190], b=[480, 280], source="S1 ellipse"),
        Element(kind="heavy", a=[220, 230], b=[320, 232], source="C1"),
        Element(kind="heavy", a=[320, 232], b=[420, 180]),  # touches the first line: a ligature
    ]
    return Draft.start("0", path, BOX, elements, rotation=rotation, title="D1")


def _near(p, q, tol):
    return all(abs(u - v) <= tol for u, v in zip(p, q))


# ------------------------------------------------------------------ turning
@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_a_turned_view_shows_the_page_turned_and_maps_back(page, rot):
    _, img = page
    view = focus_box(BOX, 800, 600, rot)
    flat = picture_of(img, {**view, "rot": 0})
    assert (picture_of(img, view) == (cv2.rotate(flat, ROTATE[rot]) if rot else flat)).all()
    for p in [(210.0, 160.0), (480.5, 290.0), (300.0, 200.0)]:
        assert _near(view_to_file(view, *file_to_view(view, *p)), p, 0.3)
    assert quarter_turn(-90) == 270 and quarter_turn(361) == 0 and quarter_turn(None) == 0


@pytest.mark.parametrize("rot", [90, 270])
def test_the_pad_reads_back_through_the_turn(page, rot):
    _, img = page
    oval = ExpectedOval(bbox=[330, 190, 480, 280])
    line = ExpectedLine(a=[220, 230], b=[320, 232], heavy=True)
    value, view = editor_value(img, BOX, [line], [oval], rotation=rot)
    assert value["background"].shape[:2] == (round(view["w"] * view["k"]), round(view["h"] * view["k"]))  # upright: sides swapped
    lines, ovals = read_strokes(value, view)
    tol = 12 / view["k"] + 2
    assert len(lines) == 1 and lines[0].heavy and _near(sorted([lines[0].a, lines[0].b])[0], line.a, tol)
    assert len(ovals) == 1 and _near(ovals[0].bbox, oval.bbox, tol)


def test_edits_keep_touching_lines_apart_and_see_erased_and_new_strokes(page):
    _, img = page
    lines = [ExpectedLine(a=[220, 230], b=[320, 232], heavy=True), ExpectedLine(a=[320, 232], b=[420, 180], heavy=True)]
    ovals = [ExpectedOval(bbox=[330, 190, 480, 280])]
    value, view = editor_value(img, BOX, lines, ovals, rotation=90)
    assert len(read_strokes(value, view)[0]) == 1  # read afresh, the ligature is one stroke...
    assert read_edits(value, view, lines, ovals) == ([True, True], [True], [], [])  # ...but nothing was changed
    layer = value["layers"][0]
    gone = np.zeros(layer.shape[:2], np.uint8)
    paint_line(gone, view, lines[1], 255, 16)
    layer[gone > 0] = 0  # the second line erased
    a, b = file_to_view(view, 230, 280), file_to_view(view, 300, 290)
    cv2.line(layer, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (*HEAVY, 255), 8)  # a new heavy line
    keep_lines, keep_ovals, new_lines, new_ovals = read_edits(value, view, lines, ovals)
    assert keep_lines == [True, False] and keep_ovals == [True] and len(new_lines) == 1 and not new_ovals
    assert _near(sorted([new_lines[0].a, new_lines[0].b])[0], [230, 280], 4)


# ------------------------------------------------------------------ the element list
def test_the_list_names_each_element_and_what_the_app_called_it(page):
    d = _draft(page[0])
    assert [c[0] for c in d.choices()] == [
        "🟢 O1 · oval · the app's S1 ellipse", "🔴 L1 · heavy line · the app's C1", "🔴 L2 · heavy line",
    ]
    assert [c[1] for c in d.choices()] == ["1", "2", "3"] and d.names() == ["O1", "L1", "L2"]
    picked = d.select("2")
    assert picked.picked().source == "C1" and picked.picked_value() == "2" and d.select("9").picked() is None
    assert "**D1** · 2 line(s) (2 heavy), 1 oval(s)" in d.summary() and "changed" not in d.summary()


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_arrows_move_the_element_on_the_screen_however_the_page_is_turned(page, rot):
    d = _draft(page[0], rot).select("1")
    view = d.view()
    before = file_to_view(view, *d.picked().centre())
    right = d.move(1, 0)
    after = file_to_view(view, *right.picked().centre())
    assert after[0] > before[0] + 5 and abs(after[1] - before[1]) < 1 and right.changed
    down = d.move(0, 1)
    assert file_to_view(view, *down.picked().centre())[1] > before[1] + 5
    assert screen_to_file(90, 1, 0) == (0, -1)  # right on a page turned 90° is up in the file


def test_resize_retype_delete_add_and_turn(page):
    d = _draft(page[0], 90)
    oval = d.select("1")
    w0 = oval.picked().b[0] - oval.picked().a[0]
    assert oval.resize(1.15).picked().b[0] - oval.resize(1.15).picked().a[0] == pytest.approx(w0 * 1.15)
    assert oval.resize(0.001).picked().extent()[2] - oval.resize(0.001).picked().extent()[0] >= 3.9  # never vanishes
    thin = d.select("2").retype("thin")
    assert thin.picked().kind == "thin" and thin.picked().source == "C1" and thin.lines()[0].heavy is False
    as_line = oval.retype("heavy")  # an oval made a line: along the longer side of its box
    assert not as_line.picked().is_oval and as_line.picked().source == "" and len(as_line.ovals()) == 0
    back = as_line.retype("oval")
    assert back.picked().is_oval and back.picked().extent()[3] - back.picked().extent()[1] > 0
    gone = d.select("3").delete()
    assert len(gone.elements) == 2 and gone.picked() is None and gone.changed and gone.names() == ["O1", "L1"]
    added = d.add("thin")
    new = added.picked()
    assert new.kind == "thin" and new.uid == 4 and added.next_uid == 5
    v = added.view()
    (ax, ay), (bx, by) = file_to_view(v, *new.a), file_to_view(v, *new.b)
    assert abs(ay - by) < 1 and bx > ax  # across the screen, left to right, on a page turned 90°
    turned = d.turn(90)
    assert turned.rotation == 180 and turned.elements == d.elements and not turned.changed
    assert d.move(1, 0) is d  # nothing picked: nothing moves


def test_absorb_reads_the_pad_once_and_the_same_way(page):
    d = _draft(page[0], 90)
    value = d.pad()
    assert d.absorb(value) is d  # nothing drawn: nothing changes
    layer = value["layers"][0]
    v = d.view()
    centre = tuple(int(c) for c in file_to_view(v, 260, 170))
    cv2.ellipse(layer, centre, (60, 40), 0, 0, 360, (*OVAL, 255), 5)  # a new oval drawn by hand
    seen = d.absorb(value)
    assert len(seen.ovals()) == 2 and seen.elements[-1].uid == 4 and seen.changed
    assert d.absorb(value).elements == seen.elements  # the same pad read again: the same uids
    assert seen.absorb(seen.pad()) is seen  # once drawn again from the draft, the pad holds nothing new
    picked = d.select("3")
    erased = picked.pad()
    mask = np.zeros(erased["layers"][0].shape[:2], np.uint8)
    paint_line(mask, v, picked.lines()[1], 255, 20)
    erased["layers"][0][mask > 0] = 0
    after = picked.absorb(erased)
    assert len(after.lines()) == 1 and after.picked() is None  # the picked line was erased


def test_drafts_keep_each_diagram_and_the_turn(page):
    a = _draft(page[0]).select("1").delete()
    b = Draft.start("1", page[0], BOX, [], title="D2")
    drafts = Drafts().put(a).put(b)
    assert drafts.unsaved() == ["D1"] and drafts.unsaved(but="0") == []
    turned = drafts.turned(270)
    assert turned.get("0").rotation == 270 and turned.get("0").elements == a.elements
    assert turned.drop("0").get("0") is None and Drafts().put(None) == Drafts()


# ------------------------------------------------------------------ the editor's handlers
def test_editor_handlers_read_the_pad_first(page):
    from drawing_identifier.ui_element_editor import ElementEditor

    gr = _FakeGr()
    ed = ElementEditor(gr, "t")
    d = _draft(page[0], 90)
    out = ed.show(d)
    assert out[0] is d and out[2]["choices"] == d.choices() and out[2]["value"] is None and out[3]["value"] is None
    assert ed.show(None)[:2] == (None, None)
    assert ed.changer(lambda x: x.delete())(None, None) == ed.unchanged() and "Pick a diagram" in gr.warned
    assert ed.changer(lambda x: x.delete())(d, out[1])[0] is d and "Pick an element" in gr.warned
    picked = ed.on_pick(d, out[1], "1")
    assert picked[0].selected == 1 and picked[2]["value"] == "1" and picked[3]["value"] == "oval"
    assert (picked[1]["background"] != out[1]["background"]).any()  # the picked oval glows on the pad
    retyped = ed.on_kind(picked[0], picked[1], "heavy")
    assert retyped[0].picked().kind == "heavy" and retyped[3]["value"] == "heavy"
    added = ed.on_add(d, out[1], "oval")
    assert len(added[0].ovals()) == 2 and added[2]["value"] == str(added[0].selected)
    value = out[1]
    cv2.ellipse(value["layers"][0], (200, 200), (50, 30), 0, 0, 360, (*OVAL, 255), 5)
    state, items, info = ed.on_drawn(d, value)
    assert state == {} and len(items["choices"]) == 4 and "changed" in info  # listed at once; the draft waits for the next change
    assert ed.on_drawn(d, d.pad()) == ({}, {}, {})
    typed = Draft.start("1", page[0], BOX, [Element(kind="line", a=[220, 230], b=[320, 232])]).select("1")
    out = ed.show(typed)  # a line typed without a weight: listed, its kind left unchosen, saved without a weight
    assert "line (either weight)" in out[2]["choices"][0][0] and out[3]["value"] is None and typed.lines()[0].heavy is None
    assert typed.absorb(typed.pad()) is typed  # drawn in blue, read back as itself


def test_testcases_tab_turns_the_case_and_maps_clicks_on_the_turned_page(tmp_path):
    from drawing_identifier.ui_components import Components
    from drawing_identifier.ui_testcases import _TestCaseActions

    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"default_vlm: none\ntestcases:\n  root: {tmp_path / 'cases'}\n", encoding="utf-8")
    act = _TestCaseActions(_FakeGr(), str(cfg), Components())
    store = TestCaseStore(tmp_path / "cases")
    case = store.create("two", EXAMPLE)
    act.on_mark("two", [150, 255, 219, 461], "", "", "", {})
    label, egif, text, draft, value, items, kind, info, drafts = act.on_pick_marked("two", "D1")
    turned = act.editor.changer(lambda d: d.turn(90), needs_element=False)(draft, value)
    page = act.on_turned("two", turned[0], {})
    assert store.load("two").rotation == 90 and page.shape[:2] == (case.width, case.height)  # the page is shown turned
    x, y = file_to_view(page_view(store.load("two")), 219, 461)  # where the file's (219, 461) is on the turned page
    pts, box, *_ = act.on_click("two", [], {}, (x, y))
    assert _near(pts[0], [219, 461], 0.6) and (x, y) != (219, 461)
    # a change kept while another diagram is open, then brought back
    act.on_mark("two", [300, 100, 400, 200], "", "", "", {})
    added = act.editor.on_add(turned[0], turned[1], "oval")
    out = act.on_pick_marked("two", "D2", added[0], added[1], drafts)
    assert out[3].title == "D2" and "D1" in out[-1].unsaved()
    back = act.on_pick_marked("two", "D1", out[3], out[4], out[-1])
    assert len(back[3].ovals()) == 1 and back[3].changed and back[3].rotation == 90
    undone = act.on_reset_drawing("two", "D1", back[-1])
    assert len(undone[0].ovals()) == 0 and undone[-1].unsaved() == []
