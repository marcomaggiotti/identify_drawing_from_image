"""The Diagrams tab's test case form: it always shows the diagram that is picked, with the segments the
app lists for it, whatever the browser sends and however often the page is read again."""

import json
import re
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from drawing_identifier import Orchestrator, load_config
from drawing_identifier.schema import DiagramGraph
from drawing_identifier.testcases import TestCaseStore
from drawing_identifier.ui_diagram_case import CaseForm, DiagramToCase
from drawing_identifier.ui_diagram_view import DiagramSegments, Shown

FORM = ("names", "label", "words", "egif", "filled", "draft", "pad", "info", "drafts", "msg")
SENT = ("pad", "label", "words", "egif", "filled")  # what the browser sends of the form (the server keeps the drafts)
D1, D2, D3 = 0, 1, 2


class _Update(dict):
    """What ``gr.update()`` returns: the properties to change."""


class _FakeGr:
    """The few Gradio calls the handlers make; warnings are recorded."""

    class SelectData:
        pass

    def __init__(self):
        self.warned = []

    def update(self, **kw):
        return _Update(kw)

    def Warning(self, msg):
        self.warned.append(msg)


def _page():
    """Three diagrams: an oval and a line; two ovals and a line; one oval."""
    img, ink = np.full((1100, 1500, 3), 255, np.uint8), (15, 15, 15)

    def words(text, x, y):
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, ink, 2, cv2.LINE_AA)

    cv2.ellipse(img, (620, 200), (130, 70), 0, 0, 360, ink, 3)
    words("man", 200, 210)
    cv2.line(img, (290, 200), (540, 200), ink, 8)
    words("wounded", 555, 212)
    cv2.ellipse(img, (560, 620), (330, 170), 0, 0, 360, ink, 3)
    cv2.ellipse(img, (680, 620), (120, 70), 0, 0, 360, ink, 3)
    cv2.line(img, (380, 620), (600, 620), ink, 8)
    words("disgraced", 610, 632)
    cv2.ellipse(img, (1250, 930), (120, 70), 0, 0, 360, ink, 3)
    words("king", 1215, 940)
    return img


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    """The page's file and the app's reading of it (without a VLM)."""
    path = tmp_path_factory.mktemp("page") / "page.png"
    cv2.imwrite(str(path), _page())
    res = Orchestrator(load_config(overrides={"default_vlm": "none"})).analyze(str(path))
    assert [(len(d["shape_ids"]), len(d["connection_ids"])) for d in res.graph.diagrams] == [(1, 1), (2, 1), (1, 0)]
    return str(path), res.context.image, res.graph


def _adding(kind):
    """An element drawn by hand on the pad, across the diagram (an oval round it, or a line through it)."""

    def draw(state):
        x0, y0, x1, y1 = state["bbox"]
        a, b = ([x0 + 2, y0 + 2], [x1 - 2, y1 - 2]) if kind == "oval" else ([x0 + 2, (y0 + y1) / 2], [x1 - 2, (y0 + y1) / 2])
        state["elements"].append({"kind": kind, "a": a, "b": b, "source": "", "uid": state["next_uid"]})
        state["next_uid"] += 1
        return state

    return draw


def _elements(pad):
    """The elements on the pad, as it shows them."""
    return json.loads(pad)["elements"] if pad else []


def _read_again(shown, order=(D1, D2, D3), words=None, running=False):
    """The same page read again in the same analysis: its diagrams in another order (or some of them),
    every shape and line numbered anew, the texts read as ``words``."""
    g = DiagramGraph.model_validate_json(re.sub(r'"([SC])(\d+)"', lambda m: f'"{m[1]}{int(m[2]) + 20}"', shown.graph.model_dump_json()))
    g.diagrams = [{**g.diagrams[i], "id": f"D{n}"} for n, i in enumerate(order, 1)]
    for t in g.texts:
        t.text = words or t.text
    return Shown(shown.image, g, shown.page_path, run=shown.run, running=running)


class _Tab:
    """The Diagrams tab as the browser holds it: what the handlers set is on screen (``on``), and is
    sent back with the next event. ``late`` is what the browser still sends of an earlier moment."""

    def __init__(self, tmp_path):
        cfg = tmp_path / "config.yaml"
        cfg.write_text(f"default_vlm: none\ntestcases:\n  root: {tmp_path / 'cases'}\n", encoding="utf-8")
        self.gr = _FakeGr()
        self.view, self.form = DiagramSegments(self.gr), DiagramToCase(self.gr, str(cfg))
        self.cases = TestCaseStore(tmp_path / "cases")
        self.on = dict.fromkeys((*DiagramSegments.OPEN, *FORM))
        self.shown = None

    def sent(self, late=None):
        """What the browser sends of the form with an event."""
        return {**{k: self.on[k] for k in SENT}, **(late or {})}

    def put(self, names, values):
        """A handler's outputs on screen: a value replaces the one there, an update changes a part of it."""
        for name, new in zip(names, values, strict=True):
            if not isinstance(new, _Update):
                self.on[name] = new
            elif new:
                self.on[name] = {**(self.on[name] or {}), **new}

    def read(self, shown, late=None):
        """The page was read (the analysis, a step of it, or the page analysed again)."""
        self.shown = shown
        kept = self.on["picked"], self.on["drafts"], self.on["draft"]
        self.put(self.on, self.form._reading_handler(self.view)(shown, *kept, *self.sent(late).values()))

    def click(self, index, late=None):
        """A thumbnail was clicked; the gallery marks it on its own."""
        self.on["diagrams_gal"] = {"selected_index": index}
        kept = self.on["picked"], self.on["drafts"], self.on["draft"]
        handler = self.form._gallery_handler(self.view)
        self.put(self.on, handler(self.shown, *kept, *self.sent(late).values(), SimpleNamespace(index=index)))

    def edit(self, change):
        """Something was done on the pad. It happens in the browser: the server hears of it with the
        next event, which sends the pad's value."""
        self.on["pad"] = json.dumps({**change(json.loads(self.on["pad"])), "edited": True})

    def add(self, name, late=None):
        """*Add to the test case* was pressed."""
        self.put(FORM, self.form.on_add(name, CaseForm.of(self.on["drafts"], self.on["draft"], *self.sent(late).values())))

    def shows(self, index):
        """Everything on screen is diagram ``index``: the picture's segments and the form, which lists
        every one of them (shapes, lines and texts): the test case holds as many elements as the diagram."""
        d = self.shown.graph.diagrams[index]
        refs = [ref for _, ref in self.on["segments"]["choices"]]
        listed = [e["source"].split()[0] for e in _elements(self.on["pad"]) if e["source"]]
        return (
            self.on["diagrams_gal"]["selected_index"] == self.on["picked"]["diagram"] == index
            and d["id"] in self.on["segments"]["label"] and f"**{d['id']}**" in self.on["info"]
            and sorted(refs) == sorted([*d["shape_ids"], *d["connection_ids"], *d["text_ids"]]) and sorted(listed) == sorted(refs)
        )


def _n_segments(tab, index):
    """How many segments (shapes, lines and texts) the app found in diagram ``index``."""
    d = tab.shown.graph.diagrams[index]
    return len(d["shape_ids"]) + len(d["connection_ids"]) + len(d["text_ids"])


@pytest.fixture
def tab(tmp_path, page):
    path, image, graph = page
    t = _Tab(tmp_path)
    t.read(Shown(image, graph.model_copy(deep=True), path))
    return t


def test_the_form_lists_the_segments_of_the_diagram_picked(tab):
    assert tab.shows(D1) and tab.on["label"] == "D1"  # opened by the analysis
    for index in (D2, D3, D1):
        tab.click(index)
        assert tab.shows(index) and tab.on["label"] == f"D{index + 1}" and "as the app found it" in tab.on["msg"]
        assert "changed" not in tab.on["info"] and not tab.gr.warned


@pytest.mark.parametrize("late", [("pad",), ("label", "words", "egif", "filled"), ("pad", "label", "words", "egif", "filled")])
def test_a_browser_a_moment_behind_changes_no_diagram(tab, late):
    """D2 is clicked, then D3 before the browser shows D2: it still sends (some of) what D1 looked like."""
    first = {k: v for k, v in tab.sent().items() if k in late}
    tab.click(D2)
    app_reads = tab.on["draft"]
    tab.click(D3, late=first)
    assert tab.shows(D3) and tab.on["drafts"].get("1") == app_reads and tab.on["drafts"].unsaved() == []
    tab.click(D2, late=first)
    assert tab.shows(D2) and tab.on["label"] == "D2" and "as the app found it" in tab.on["msg"]


def test_each_diagram_keeps_what_was_changed_in_it(tab):
    tab.on["words"] = "man wounded"
    tab.edit(_adding("oval"))
    tab.click(D2)
    assert tab.shows(D2) and tab.on["words"] != "man wounded" and "not added yet: D1" in tab.on["msg"]
    tab.click(D1)
    assert len(_elements(tab.on["pad"])) == _n_segments(tab, D1) + 1 and tab.on["words"] == "man wounded" and "with your changes" in tab.on["msg"]


def test_the_diagram_open_stays_open_while_the_page_is_read_on(tab):
    """More steps of the same analysis find the diagrams again, in another order and numbered anew."""
    tab.click(D2)
    tab.edit(_adding("thin"))
    tab.on["words"] = "typed by hand"
    tab.read(_read_again(tab.shown, order=(D3, D1, D2), words="read", running=True))
    assert tab.on["picked"]["diagram"] == 2 and tab.shows(2)  # the same diagram, now D3, its elements by their new names
    assert tab.on["words"] == "typed by hand" and tab.on["label"] == "D3" and "read" in tab.on["egif"]
    assert len(tab.on["draft"].elements) == _n_segments(tab, 2) + 1 and "The analysis goes on" in tab.on["msg"]
    tab.click(1)
    assert tab.shows(1) and set(tab.on["words"].split()) == {"read"}  # D1, now D2: nothing was changed there


def test_what_is_on_screen_is_left_alone_when_the_reading_is_the_same(tab):
    """While an analysis runs the form is filled in again and again: a word being typed, or a stroke
    being drawn, must not be replaced by the same form."""
    shown = Shown(tab.shown.image, tab.shown.graph.model_copy(deep=True), tab.shown.page_path, run=tab.shown.run)
    _, out = tab.form.on_reading(shown, CaseForm.of(tab.on["drafts"], tab.on["draft"], *tab.sent().values()))
    out = dict(zip(FORM, out))
    assert all(out[k] == {} for k in ("label", "words", "egif", "pad", "info"))
    typing = {**tab.sent(), "words": "being typ"}
    _, out = tab.form.on_reading(_read_again(tab.shown, words="read"), CaseForm.of(tab.on["drafts"], tab.on["draft"], *typing.values()))
    out = dict(zip(FORM, out))
    assert out["words"] == {} and out["draft"].fields["words"] == "being typ" and out["egif"] != {}


def test_another_analysis_starts_afresh(tab):
    tab.click(D2)
    tab.edit(_adding("oval"))
    tab.on["words"] = "typed by hand"
    again = _read_again(tab.shown)
    tab.read(Shown(again.image, again.graph, again.page_path))  # a new analysis, of the same page
    assert tab.shows(D1) and tab.on["drafts"].unsaved() == [] and "typed by hand" not in tab.on["words"]
    tab.click(D2)
    assert tab.shows(D2) and "as the app found it" in tab.on["msg"]


def test_a_changed_diagram_that_is_no_longer_found_is_told(tab):
    tab.click(D3)
    tab.edit(_adding("oval"))
    tab.read(_read_again(tab.shown, order=(D1, D2)))
    assert tab.shows(D1) and len(tab.gr.warned) == 1 and "D3" in tab.gr.warned[0]
    tab.read(_read_again(tab.shown, order=()))  # no diagram at all
    assert tab.on["draft"] is None and tab.on["pad"] == "" and tab.on["label"] == "" and tab.on["diagram_img"] is None


def test_only_what_the_person_sees_is_added(tab):
    first = tab.sent()
    tab.click(D2)
    tab.add("mine", late=first)  # pressed at the very moment the form was filled with D2
    assert "check it" in tab.gr.warned[-1] and tab.cases.names() == []
    tab.on["words"] = "man disgraced"
    tab.add("mine")
    saved = tab.cases.load("mine").diagrams
    assert [(d.label, d.text, len(d.ovals), len(d.lines)) for d in saved] == [("D2", "man disgraced", 2, 1)]
    tab.read(_read_again(tab.shown, words="read"))  # read on: what was added stays as it was added
    assert tab.on["words"] == "man disgraced" and "as you added it to **mine**" in tab.on["msg"]


def test_what_reads_or_sets_the_drawing_runs_one_after_another():
    """Two events at once would both start from the same draft, and the later one undo the other. And
    a thumbnail or a diagram picked while the one before is being opened must not be skipped. Nor
    may "working" ever show on the pad: Gradio could leave it there for good, over the drawing."""
    pytest.importorskip("gradio")
    from drawing_identifier.ui import build_app

    app = build_app(None)
    pads = [b for b in app.blocks.values() if "element-pad" in (getattr(b, "elem_classes", None) or [])]
    assert len(pads) == 2  # the Diagrams tab's and the Test cases tab's
    for pad in pads:
        events = [f for f in app.fns.values() if pad in [*f.inputs, *f.outputs]]
        assert len(events) >= 5 and len({f.concurrency_id for f in events}) == 1 and {f.concurrency_limit for f in events} == {1}
        picks = [f for f in events if any(t[1] in ("select", "input") for t in f.targets)]
        assert len(picks) >= 1 and {f.trigger_mode for f in picks} == {"always_last"}
        assert all(f.show_progress_on and pad not in f.show_progress_on for f in events)
