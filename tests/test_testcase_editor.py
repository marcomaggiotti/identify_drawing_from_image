"""The test case editors: the diagram shown upright, and the element list beside the drawing pad
(pick, change the kind, move, resize, delete, add), kept per diagram."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from drawing_identifier.testcases.strokes import HEAVY, OVAL, editor_value, paint_line, paint_oval, read_edits, read_strokes
from drawing_identifier.testcases.editor import Draft, Drafts, Element
from drawing_identifier.testcases.view import PAD_FRAME, PAD_SIZE
from drawing_identifier.testcases import (
    ExpectedLine, ExpectedOval, TestCaseStore, View, page_view, quarter_turn,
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
    view = View.around(BOX, 800, 600, rot)
    flat = replace(view, rot=0).picture(img)
    assert (view.picture(img) == (cv2.rotate(flat, ROTATE[rot]) if rot else flat)).all()
    for p in [(210.0, 160.0), (480.5, 290.0), (300.0, 200.0)]:
        assert _near(view.to_file(*view.to_picture(*p)), p, 0.3)
    assert quarter_turn(-90) == 270 and quarter_turn(361) == 0 and quarter_turn(None) == 0


@pytest.mark.parametrize("rot", [90, 270])
def test_the_pad_reads_back_through_the_turn(page, rot):
    _, img = page
    oval = ExpectedOval(bbox=[330, 190, 480, 280])
    line = ExpectedLine(a=[220, 230], b=[320, 232], heavy=True)
    value, view = editor_value(img, BOX, [line], [oval], rotation=rot)
    assert view.shown_size == view.size[::-1]  # upright: sides swapped
    assert (value["background"][view.area] == view.picture(img)[:, :, ::-1]).mean() > 0.95  # but for the names on it
    lines, ovals = read_strokes(value, view)
    tol = 12 / view.k + 2
    assert len(lines) == 1 and lines[0].heavy and _near(sorted([lines[0].a, lines[0].b])[0], line.a, tol)
    assert len(ovals) == 1 and _near(ovals[0].bbox, oval.bbox, tol)


@pytest.mark.parametrize("rot", [0, 90])
@pytest.mark.parametrize("box", [[200, 150, 500, 300], [300, 100, 340, 500], [10, 10, 40, 30], [0, 0, 800, 600]])
def test_every_diagram_has_a_pad_of_the_same_size(page, box, rot):
    """Gradio's editor puts the strokes in the middle of the picture it showed before. Were the next
    diagram's picture larger or smaller, its strokes would land beside it, and be read back there."""
    x0, y0, x1, y1 = box
    d = Draft.start("0", page[0], box, [Element(kind="heavy", a=[x0 + 4, y0 + 4], b=[x1 - 4, y1 - 4])], rotation=rot)
    value, view = d.pad(), d.view()
    assert value["background"].shape[1::-1] == PAD_SIZE and value["layers"][0].shape[1::-1] == PAD_SIZE
    w, h = view.shown_size
    assert min(view.left, view.top) >= PAD_FRAME and abs(PAD_SIZE[0] - w - 2 * view.left) <= 1 and abs(PAD_SIZE[1] - h - 2 * view.top) <= 1
    assert w >= PAD_SIZE[0] - 2 * PAD_FRAME - 1 or h >= PAD_SIZE[1] - 2 * PAD_FRAME - 1 or view.k == 6  # as large as it fits
    line = read_strokes(value, view)[0][0]
    ends = sorted([line.a, line.b])
    assert _near(ends[0], [x0 + 4, y0 + 4], 8 / view.k + 1) and _near(ends[1], [x1 - 4, y1 - 4], 8 / view.k + 1)
    assert d.absorb(value) is d  # nothing drawn: nothing changes


def test_elements_hidden_under_others_are_not_taken_for_erased(page):
    """In a crowded diagram the elements cover each other: a pad nobody touched reads as it is."""
    rng = np.random.default_rng(5)
    under = Element(kind="thin", a=[240, 200], b=[460, 200])
    over = [Element(kind="oval", a=[230 + 7 * i, 196], b=[250 + 7 * i, 204]) for i in range(31)]  # little ovals all along it
    crowd = [
        Element(kind=("oval", "heavy", "thin")[i % 3], a=[float(x), float(y)], b=[float(x + w), float(y + h)])
        for i, (x, y, w, h) in enumerate(zip(rng.integers(200, 460, 40), rng.integers(150, 270, 40), rng.integers(4, 40, 40), rng.integers(4, 30, 40)))
    ]
    d = _draft(page[0], elements=[under, *over, *crowd])
    assert d.absorb(d.pad()) is d
    value = d.pad()
    value["layers"][0][d.view().area] = 0  # and one wiped clean has none left
    assert d.absorb(value).elements == []

    d = _draft(page[0], elements=[under, Element(kind="oval", a=[300, 180], b=[340, 220])])
    value, gone = d.pad(), np.zeros(PAD_SIZE[::-1], np.uint8)
    paint_oval(gone, d.view(), d.ovals()[0], 255, 14)
    value["layers"][0][gone > 0] = 0  # an oval erased, with the bits of the line it crossed: the line stays
    assert [e.kind for e in d.absorb(value).elements] == ["thin"]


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
    a, b = view.to_picture(230, 280), view.to_picture(300, 290)
    cv2.line(layer, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (*HEAVY, 255), 8)  # a new heavy line
    keep_lines, keep_ovals, new_lines, new_ovals = read_edits(value, view, lines, ovals)
    assert keep_lines == [True, False] and keep_ovals == [True] and len(new_lines) == 1 and not new_ovals
    assert _near(sorted([new_lines[0].a, new_lines[0].b])[0], [230, 280], 4)


def test_a_stroke_drawn_over_an_element_is_read_whole(page):
    """A new line that runs along an oval's edge, or crosses it at a small angle, is one line; and an
    element painted over in another colour becomes that kind."""
    d = _draft(page[0], elements=[Element(kind="oval", a=[230, 180], b=[470, 280]), Element(kind="thin", a=[230, 160], b=[460, 164])])
    value, v = d.pad(), d.view()
    cv2.line(value["layers"][0], v.pixel(280, 272), v.pixel(420, 282), (*HEAVY, 255), 8)
    seen = d.absorb(value)
    assert [e.kind for e in seen.elements] == ["oval", "thin", "heavy"]
    new = seen.lines()[1]
    assert _near(new.a, [280, 272], 3) and _near(new.b, [420, 282], 3)
    value = d.pad()
    cv2.line(value["layers"][0], v.pixel(230, 160), v.pixel(460, 164), (*HEAVY, 255), 12)  # red over the blue line
    assert [e.kind for e in d.absorb(value).elements] == ["oval", "heavy"]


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
    before = view.to_picture(*d.picked().centre())
    right = d.move(1, 0)
    after = view.to_picture(*right.picked().centre())
    assert after[0] > before[0] + 5 and abs(after[1] - before[1]) < 1 and right.changed
    down = d.move(0, 1)
    assert view.to_picture(*down.picked().centre())[1] > before[1] + 5
    assert View.whole(10, 10, 90).file_direction(1, 0) == (0, -1)  # right on a page turned 90° is up in the file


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
    (ax, ay), (bx, by) = v.to_picture(*new.a), v.to_picture(*new.b)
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
    centre = tuple(int(c) for c in v.to_picture(260, 170))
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


def test_a_pad_out_of_step_with_the_diagram_changes_nothing(page):
    """Gradio's editor may send a pad it no longer shows, or one it has only half loaded. Read as the
    diagram now open, it would remove its elements and add those of another."""
    first = _draft(page[0])
    second = Draft.start("1", page[0], [100, 350, 300, 500], [Element(kind="oval", a=[120, 370], b=[250, 480])], title="D2")
    assert second.absorb(first.pad()) is second and first.absorb(second.pad()) is first  # another diagram's
    for later in (first.select("1").move(1, 0), first.select("1").delete(), first.add("oval"), first.turn(90)):
        assert later.absorb(first.pad()) is later  # its own, as it was before the change
    value = first.pad()
    for layers in ([], [np.zeros_like(value["layers"][0])]):  # the picture is there, the strokes are not yet
        assert first.absorb({**value, "layers": layers}) is first
    assert first.absorb(None) is first


def test_what_the_person_changed_is_known_from_what_the_app_reads(page):
    d = _draft(page[0]).with_fields({"label": "", "words": "", "egif": ""})
    assert not d.edited and "changed" not in d.summary()
    typed = d.with_fields({"label": "", "words": "man", "egif": ""})
    assert typed.edited and typed.typed == ["words"] and not typed.changed and "changed" in typed.summary()
    assert typed.with_fields({"label": "", "words": "man", "egif": "[]"}).typed == ["egif", "words"]
    saved = typed.saved(label="D1")
    assert not saved.edited and saved.fields == {"label": "D1", "words": "man", "egif": ""}
    emptied = d.select("1").emptied()
    assert emptied.elements == [] and emptied.picked() is None and emptied.edited
    assert not emptied.saved().emptied().edited  # nothing was there to remove


def test_a_page_read_again_keeps_what_the_person_changed(page):
    """The app reads a page several times in one analysis, and may number its shapes anew."""
    path = page[0]
    fields = {"label": "D1", "words": "", "egif": "~[]"}
    before = _draft(path).model_copy(update={"fields": fields})
    now = Draft.start("2", path, [202, 149, 503, 301], [
        Element(kind="oval", a=[330.4, 190], b=[480, 280.3], source="S7 ellipse"),
        Element(kind="heavy", a=[220, 230], b=[320, 232], source="C4"),
    ], title="D3", fields={"label": "D3", "words": "man wounded", "egif": "~[ (man) ]"})

    same = before.read_again(now)  # nothing changed by the person: all as the app reads it now
    assert same.elements == now.elements and same.fields == now.fields and (same.key, same.title) == ("2", "D3") and not same.edited

    typed = before.with_fields({**fields, "words": "man"}).read_again(now)
    assert typed.fields == {"label": "D3", "words": "man", "egif": "~[ (man) ]"} and typed.elements == now.elements and typed.edited

    moved = before.select("2").move(0, 1).add("thin").read_again(now)  # elements changed: they stay, by the app's new names
    assert [(e.kind, e.source) for e in moved.elements] == [("oval", "S7 ellipse"), ("heavy", ""), ("heavy", ""), ("thin", "")]
    assert moved.fields == now.fields and (moved.key, moved.bbox) == ("2", now.bbox) and moved.edited

    added = before.saved(words="man").model_copy(update={"case": "one"}).read_again(now)  # in a case already: as it was added
    assert added.fields["words"] == "man" and len(added.elements) == 3 and not added.edited


def test_drafts_follow_their_diagrams_when_the_page_is_read_again(page):
    a = _draft(page[0]).select("1").delete()
    b = Draft.start("1", page[0], [100, 350, 300, 500], [], title="D2")
    c = Draft.start("2", page[0], [600, 400, 760, 560], [], title="D3").add("oval")
    now = [  # D3 is no longer found, and the other two changed places
        Draft.start("0", page[0], [98, 352, 300, 498], [], title="D1"),
        Draft.start("1", page[0], BOX, [], title="D2"),
    ]
    drafts, lost = Drafts(run="r").put(a).put(b).put(c).turned(90).read_again(now)
    assert lost == ["D3"] and sorted(drafts.items) == ["0", "1"] and (drafts.run, drafts.rotation) == ("r", 90)
    assert drafts.get("1").title == "D2" and len(drafts.get("1").elements) == 2 and drafts.get("1").edited
    assert drafts.unsaved() == ["D2"]
    unchanged = Drafts().put(b).read_again([])
    assert unchanged == (Drafts(), [])  # nothing was changed there: nothing is lost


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
    cv2.ellipse(value["layers"][0], d.view().pixel(260, 170), (50, 30), 0, 0, 360, (*OVAL, 255), 5)
    state, items, info = ed.on_drawn(d, value)
    assert state == {} and len(items["choices"]) == 4 and "changed" in info  # listed at once; the draft waits for the next change
    state, items, info = ed.on_drawn(d, d.pad())  # the stroke undone on the pad: the list follows
    assert state == {} and items["choices"] == d.choices() and "changed" not in info
    other = Draft.start("1", page[0], [100, 350, 300, 500], [Element(kind="oval", a=[120, 370], b=[250, 480])])
    assert ed.on_drawn(d, other.pad()) == ({}, {}, {}) == ed.on_drawn(None, d.pad())  # a pad no longer shown: left alone
    unread = d.pad()
    unread["layers"][0][:, :, 3] = np.where(unread["layers"][0][:, :, 3] > 127, 255, 0)  # strokes without a version
    assert "cannot be read" in ed.on_drawn(d, unread)[2]
    cleared = ed.on_cleared(d)  # the pad's own 🗑 takes the diagram away with the strokes: it is drawn again
    assert cleared[0].elements == [] and (cleared[1]["background"] != 255).any() and cleared[2]["choices"] == []
    assert ed.on_cleared(None) == ed.unchanged() and ed.keep(d) == (d, {}, {}, {}, {})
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
    x, y = page_view(store.load("two")).to_picture(219, 461)  # where the file's (219, 461) is on the turned page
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
