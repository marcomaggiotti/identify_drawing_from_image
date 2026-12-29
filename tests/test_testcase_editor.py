"""The test case editors' drafts: the diagram's elements, as the drawing pad edits them."""

import json
from dataclasses import replace

import cv2
import numpy as np
import pytest

from drawing_identifier.testcases.editor import Draft, Drafts, Element
from drawing_identifier.testcases import (
    TestCaseStore, View, page_view, quarter_turn,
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


def _on_pad(draft, change=None, selected=None, next_uid=None):
    """The pad's value as the browser sends it back: the state it was given, with the elements as
    ``change`` (a function of the list of element dicts) left them."""
    state = draft.pad_state()
    elements = [dict(e) for e in state["elements"]]
    state.update(elements=change(elements) if change else elements, edited=True, picture="gradio_api/file=x.jpg")
    if selected is not None:
        state["selected"] = selected
    if next_uid is not None:
        state["next_uid"] = next_uid
    return json.dumps(state)


def _edited(draft, change, **kw):
    """The draft after ``change`` on the pad (see :func:`_on_pad`)."""
    return draft.absorb(_on_pad(draft, change, **kw))


def _new(kind, a, b, uid):
    """An element drawn on the pad, as the pad sends it."""
    return {"kind": kind, "a": a, "b": b, "source": "", "uid": uid}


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


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_the_pad_is_given_its_picture_and_how_it_maps_onto_the_file(page, rot):
    """The pad places the elements on its picture with the view it is given: the same as the server's."""
    d = _draft(page[0], rot)
    state, view = d.pad_state(), d.pad_view()
    assert (view.left, view.top) == (0, 0) and d.picture().shape[1::-1] == view.shown_size
    assert (d.picture() == view.picture(page[1])).all() and state["version"] == d.version()
    assert View(**{k: state["view"][k] for k in ("x", "y", "w", "h", "k", "rot")}).to_picture(330, 190) == view.to_picture(330, 190)
    assert state["view"]["size"] == list(view.size) and state["bounds"] == list(view.box) and state["bbox"] == BOX
    assert [Element.model_validate(e) for e in state["elements"]] == d.elements and state["next_uid"] == 4
    assert json.loads(json.dumps(state)) == state  # plain JSON, for the browser


# ------------------------------------------------------------------ what the pad sends back
def test_the_pad_s_elements_are_taken_as_the_person_left_them(page):
    d = _draft(page[0], 90)
    assert d.absorb(_on_pad(d)) is d  # nothing changed on the pad: nothing changes

    def edit(els):
        els[0].update(a=[340, 195], b=[490, 285])  # the oval dragged
        els[1].update(kind="thin")  # the first line made thin
        del els[2]  # the second deleted
        return els + [{"kind": "oval", "a": [300, 260], "b": [250, 200], "source": "", "uid": 9}]  # one drawn, corner to corner

    seen = d.absorb(_on_pad(d, edit, selected=9, next_uid=10))
    assert [(e.kind, e.uid) for e in seen.elements] == [("oval", 1), ("thin", 2), ("oval", 9)] and seen.changed
    assert seen.elements[0].a == [340, 195] and seen.elements[2].a == [250, 200] and seen.elements[2].b == [300, 260]  # corners in order
    assert seen.picked().uid == 9 and seen.next_uid == 10 and seen.lines()[0].heavy is False
    assert "1 line(s) (1 thin), 2 oval(s)" in seen.summary() and "changed" in seen.summary()
    assert d.absorb(_on_pad(d, edit, selected=9)) == seen.model_copy(update={"next_uid": 10})  # read twice: the same
    assert seen.absorb(_on_pad(seen)) is seen  # given back to the pad: nothing new
    emptied = d.absorb(_on_pad(d, lambda els: []))
    assert emptied.elements == [] and emptied.edited and emptied.next_uid == 4  # a new element never takes an old uid
    picked = d.absorb(_on_pad(d, selected=2))
    assert picked.picked().source == "C1" and not picked.changed  # picking changes nothing in the case


def test_a_pad_out_of_step_or_unreadable_changes_nothing(page):
    """The browser may send a pad showing another diagram, or this one before the last change (a turn,
    the page read again). Taken as the diagram now open, it would put another's elements in it."""
    first = _draft(page[0])
    second = Draft.start("1", page[0], [100, 350, 300, 500], [Element(kind="oval", a=[120, 370], b=[250, 480])], title="D2")
    dropped = _on_pad(first, lambda els: [])
    assert second.absorb(dropped) is second and first.turn(90).absorb(dropped) == first.turn(90)
    for bad in (None, "", "{not json", "[]", json.dumps({"version": first.version(), "elements": [{"kind": "star"}]}),
                _on_pad(first, lambda els: els + [dict(els[0])])):  # a kind it does not know; two elements with one uid
        assert first.absorb(bad) is first
    assert first.absorb(json.loads(dropped)).elements == []  # a dict is read as well as its JSON


def test_what_the_person_changed_is_known_from_what_the_app_reads(page):
    d = _draft(page[0]).with_fields({"label": "", "words": "", "egif": ""})
    assert not d.edited and "changed" not in d.summary()
    typed = d.with_fields({"label": "", "words": "man", "egif": ""})
    assert typed.edited and typed.typed == ["words"] and not typed.changed and "changed" in typed.summary()
    assert typed.with_fields({"label": "", "words": "man", "egif": "[]"}).typed == ["egif", "words"]
    saved = typed.saved(label="D1")
    assert not saved.edited and saved.fields == {"label": "D1", "words": "man", "egif": ""}
    emptied = _edited(d, lambda els: [], selected=1)
    assert emptied.elements == [] and emptied.picked() is None and emptied.edited
    assert not _edited(emptied.saved(), lambda els: []).edited  # nothing was there to remove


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

    def nudge(els):  # the first line moved down a little, a thin line drawn
        els[1].update(a=[220, 236], b=[320, 238])
        return els + [_new("thin", [300, 160], [300, 290], 4)]

    moved = _edited(before, nudge).read_again(now)  # elements changed: they stay, by the app's new names
    assert [(e.kind, e.source) for e in moved.elements] == [("oval", "S7 ellipse"), ("heavy", ""), ("heavy", ""), ("thin", "")]
    assert moved.fields == now.fields and (moved.key, moved.bbox) == ("2", now.bbox) and moved.edited

    added = before.saved(words="man").model_copy(update={"case": "one"}).read_again(now)  # in a case already: as it was added
    assert added.fields["words"] == "man" and len(added.elements) == 3 and not added.edited


def test_drafts_follow_their_diagrams_when_the_page_is_read_again(page):
    a = _edited(_draft(page[0]), lambda els: els[1:])
    b = Draft.start("1", page[0], [100, 350, 300, 500], [], title="D2")
    c = _edited(Draft.start("2", page[0], [600, 400, 760, 560], [], title="D3"), lambda els: [_new("oval", [620, 420], [700, 500], 1)])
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
    a = _edited(_draft(page[0]), lambda els: els[1:])
    b = Draft.start("1", page[0], BOX, [], title="D2")
    drafts = Drafts().put(a).put(b)
    assert drafts.unsaved() == ["D1"] and drafts.unsaved(but="0") == []
    turned = drafts.turned(270)
    assert turned.get("0").rotation == 270 and turned.get("0").elements == a.elements
    assert turned.drop("0").get("0") is None and Drafts().put(None) == Drafts()


# ------------------------------------------------------------------ the editor's handlers
def test_editor_handlers_take_the_pad_first(page, tmp_path, monkeypatch):
    from drawing_identifier import ui_pictures
    from drawing_identifier.ui_element_editor import ElementEditor

    monkeypatch.setattr(ui_pictures, "ROOT", tmp_path / "pictures")
    gr = _FakeGr()
    ed = ElementEditor(gr, "t")
    d = _draft(page[0], 90)
    draft, value, info = ed.show(d)
    state = json.loads(value)
    assert draft is d and state["version"] == d.version() and state["picture"].startswith("gradio_api/file=") and "turned 90°" in info
    assert len(list((tmp_path / "pictures" / "pads").glob("*.jpg"))) == 1
    assert ed.show(None) == (None, "", "") and ed.keep(d) == (d, {}, {})
    turn = ed.changer(lambda x: x.turn(90))
    assert turn(None, value) == ed.unchanged() and "Pick a diagram" in gr.warned
    turned = turn(d, _on_pad(d, lambda els: els[:1]))
    assert turned[0].rotation == 180 and len(turned[0].elements) == 1 and turned[0].changed  # what was done on the pad is kept
    assert json.loads(turned[1])["version"] == turned[0].version() != d.version()
    assert turn(d, _on_pad(_draft(page[0], 0), lambda els: []))[0].elements == d.elements  # another pad's: ignored
    assert len(list((tmp_path / "pictures" / "pads").glob("*.jpg"))) == 2  # each picture written once


def test_testcases_tab_turns_the_case_and_maps_clicks_on_the_turned_page(tmp_path):
    from drawing_identifier.ui_components import Components
    from drawing_identifier.ui_testcases import _TestCaseActions

    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"default_vlm: none\ntestcases:\n  root: {tmp_path / 'cases'}\n", encoding="utf-8")
    act = _TestCaseActions(_FakeGr(), str(cfg), Components())
    store = TestCaseStore(tmp_path / "cases")
    case = store.create("two", EXAMPLE)
    act.on_mark("two", [150, 255, 219, 461], "", "", "", {})
    label, egif, text, draft, value, info, drafts = act.on_pick_marked("two", "D1")
    turned = act.editor.changer(lambda d: d.turn(90))(draft, value)
    page = act.on_turned("two", turned[0], {})
    assert store.load("two").rotation == 90 and page.shape[:2] == (case.width, case.height)  # the page is shown turned
    x, y = page_view(store.load("two")).to_picture(219, 461)  # where the file's (219, 461) is on the turned page
    pts, box, *_ = act.on_click("two", [], {}, (x, y))
    assert _near(pts[0], [219, 461], 0.6) and (x, y) != (219, 461)
    # a change kept while another diagram is open, then brought back
    act.on_mark("two", [300, 100, 400, 200], "", "", "", {})
    drawn = _on_pad(turned[0], lambda els: els + [_new("oval", [160, 300], [200, 340], 1)])
    out = act.on_pick_marked("two", "D2", turned[0], drawn, drafts)
    assert out[3].title == "D2" and "D1" in out[-1].unsaved()
    back = act.on_pick_marked("two", "D1", out[3], out[4], out[-1])
    assert len(back[3].ovals()) == 1 and back[3].changed and back[3].rotation == 90
    undone = act.on_reset_drawing("two", "D1", back[-1])
    assert len(undone[0].ovals()) == 0 and undone[-1].unsaved() == []


def test_a_line_drawn_freehand_keeps_its_path_into_the_case_and_its_picture(page):
    d = _draft(page[0])
    path = [[300, 200], [330, 180], [360, 185], [390, 210]]
    drawn = d.absorb(_on_pad(d, lambda els: els + [{**_new("heavy", path[0], path[-1], 9), "path": path}], selected=9, next_uid=10))
    line = drawn.lines()[-1]
    assert line.heavy and line.path == path and line.a == path[0] and line.b == path[-1]
    assert drawn.picked().extent() == (300, 180, 390, 210)  # the box holds the whole curve
    from drawing_identifier.testcases.editor import elements_of

    again = elements_of(drawn.lines(), drawn.ovals())  # saved and read back
    assert again[-1].path == path
    from drawing_identifier.testcases.model import ExpectedLine

    assert ExpectedLine(a=[0, 0], b=[1, 1]).path == []  # straight lines (and old cases) have none


def test_a_text_is_kept_with_its_box_and_words_into_the_case(page):
    d = _draft(page[0])
    box = {**_new("text", [330, 240], [300, 220], 9), "text": " man "}  # drawn corner to corner, any order
    seen = d.absorb(_on_pad(d, lambda els: els + [box], selected=9, next_uid=10))
    t = seen.texts()[-1]
    assert t.bbox == [300, 220, 330, 240] and t.text == "man"  # corners in order, words trimmed
    assert "1 text(s)" in seen.summary()
    from drawing_identifier.testcases.editor import elements_of

    lines, ovals, texts = seen.expected()
    back = elements_of(lines, ovals, texts)
    assert [(e.kind, e.text) for e in back if e.is_text] == [("text", "man")] and back[-1].is_box
