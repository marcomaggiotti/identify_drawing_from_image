"""Test cases marked by a person: the store, the comparison, the command line, the tab's handlers,
and every case kept in ``testcases/`` (each must pass with the image processing alone)."""

import json

import pytest

from drawing_identifier.cli import main
from drawing_identifier.testcases import (
    ExpectedDiagram, ExpectedLine, ExpectedOval, FoundDiagram, FoundLine, FoundShape, TestCase, TestCaseStore, clip_box, compare,
    draw_case, focus_view, found_diagrams, lines_text, ovals_text, parse_lines, parse_ovals, result_markdown, run_case, safe_name,
)
from drawing_identifier.config import TestCasesConfig as CasesConfig

EXAMPLE = "examples/images/two_diagrams_rotated.png"


def _case(*boxes, egifs=()):
    """A case with the given marked boxes (labels D1, D2...)."""
    egifs = list(egifs) + [""] * len(boxes)
    return TestCase(name="t", image="image.png", width=1000, height=1000,
                    diagrams=[ExpectedDiagram(label=f"D{i + 1}", bbox=b, egif=egifs[i]) for i, b in enumerate(boxes)])


def test_compare_found_similar_merged_missed_extra():
    case = _case([0, 0, 100, 100], [200, 0, 300, 100], [400, 0, 500, 100], [420, 120, 480, 180], [800, 800, 900, 900])
    found = [
        FoundDiagram(id="A", bbox=[2, 2, 100, 104]),  # found
        FoundDiagram(id="B", bbox=[200, 0, 400, 160]),  # the right place, too big: similar
        FoundDiagram(id="C", bbox=[398, -2, 502, 182]),  # D3 and D4 cropped together
        FoundDiagram(id="E", bbox=[600, 600, 650, 650]),  # nothing marked there
    ]
    r = compare(case, found)
    assert [d.status for d in r.diagrams] == ["found", "similar", "found", "merged", "missed"]
    assert r.diagrams[3].found_id == "C"
    assert [f.id for f in r.extra] == ["E"]
    assert r.counts() == {"found": 2, "similar": 1, "merged": 1, "missed": 1, "extra": 1}
    assert r.precision == pytest.approx(2.5 / 4, abs=1e-3) and r.recall == pytest.approx(2.5 / 5, abs=1e-3)
    assert not r.passed
    assert "🟠 merged" in result_markdown(r) and "➕ extra" in result_markdown(r)


def test_compare_perfect_and_empty():
    case = _case([0, 0, 100, 100])
    assert compare(case, [FoundDiagram(id="A", bbox=[0, 0, 100, 100])]).passed
    assert compare(_case(), []).score == 1.0  # nothing marked, nothing found
    nothing = compare(case, [])
    assert nothing.score == 0 and nothing.diagrams[0].status == "missed"


def test_compare_egif_ignores_order_and_variable_names():
    case = _case([0, 0, 100, 100], egifs=["~[ [*x] (man x) ~[ (mortal x) ] ]"])
    same = FoundDiagram(id="A", bbox=[0, 0, 100, 100], egif="~[ [*y] ~[ (mortal y) ] (man y) ]")
    other = FoundDiagram(id="A", bbox=[0, 0, 100, 100], egif="[*x] (man x)")
    assert compare(case, [same]).diagrams[0].egif_same is True
    d = compare(case, [other]).diagrams[0]
    assert d.egif_same is False and 0 < d.egif_similarity < 1
    assert compare(_case([0, 0, 100, 100]), [same]).diagrams[0].egif_same is None  # no EGIF given


def test_thresholds_come_from_the_config():
    case = _case([0, 0, 100, 100])
    found = [FoundDiagram(id="A", bbox=[0, 0, 100, 160])]  # IoU 0.625
    assert compare(case, found).diagrams[0].status == "found"
    assert compare(case, found, CasesConfig(found_iou=0.7)).diagrams[0].status == "similar"


def test_store_create_mark_unmark_delete(tmp_path):
    store = TestCaseStore(tmp_path)
    case = store.create("My page #1", EXAMPLE)
    assert case.name == "My-page-1" and (case.width, case.height) == (563, 703)
    with pytest.raises(FileExistsError):
        store.create("My page #1", EXAMPLE)
    store.add_diagram(case.name, ExpectedDiagram(bbox=[219, 461, 150, 255]))  # corners in any order
    store.add_diagram(case.name, ExpectedDiagram(label="right", bbox=[231, 266, 900, 473]))  # clipped to the image
    case = store.load(case.name)
    assert [d.label for d in case.diagrams] == ["D1", "right"]
    assert case.diagrams[0].bbox == [150, 255, 219, 461] and case.diagrams[1].bbox[2] == 563
    with pytest.raises(ValueError):
        store.add_diagram(case.name, ExpectedDiagram(label="right", bbox=[0, 0, 10, 10]))
    assert [d.label for d in store.remove_diagram(case.name, "D1").diagrams] == ["right"]
    assert store.add_diagram(case.name, ExpectedDiagram(bbox=[0, 0, 10, 10])).diagrams[-1].label == "D1"  # the free label again
    store.delete(case.name)
    assert store.names() == []


def test_names_and_boxes():
    assert safe_name(" a/b c ") == "a-b-c"
    with pytest.raises(ValueError):
        safe_name("  ")
    assert clip_box([50, 60, -5, 10], 40, 40) == [0, 10, 40, 40]


def test_found_diagrams_are_in_the_image_files_pixels(tmp_path, cv_config):
    """The analysis turns this page a quarter turn and scales it; the boxes must come back onto the file."""
    store = TestCaseStore(tmp_path)
    case = store.create("two", EXAMPLE)
    store.add_diagram("two", ExpectedDiagram(bbox=[150, 255, 219, 461]))
    store.add_diagram("two", ExpectedDiagram(bbox=[231, 266, 294, 473]))
    result, res = run_case(store, store.load("two"), cv_config)
    assert res.graph.image.rotation in (90, 270)
    assert result.passed and result.mean_iou > 0.8, result_markdown(result)
    for f in found_diagrams(res.graph, cv_config):
        assert 0 <= f.bbox[0] < f.bbox[2] <= case.width and 0 <= f.bbox[1] < f.bbox[3] <= case.height


def test_a_failing_analysis_fails_the_case_only(tmp_path, cv_config):
    store = TestCaseStore(tmp_path)
    store.create("two", EXAMPLE)
    store.add_diagram("two", ExpectedDiagram(bbox=[150, 255, 219, 461]))

    class Broken:
        def analyze(self, path):
            raise RuntimeError("boom")

    result, res = run_case(store, store.load("two"), cv_config, Broken())
    assert res is None and not result.passed and "boom" in result.error


def test_cli_add_list_run(tmp_path, capsys):
    root = str(tmp_path)
    assert main(["testcase", "add", "two", EXAMPLE, "--root", root, "--box", "150", "255", "219", "461", "--box", "231", "266", "294", "473"]) == 0
    assert main(["testcase", "list", "--root", root]) == 0
    assert "D1 [150, 255, 219, 461]" in capsys.readouterr().out
    out = tmp_path / "r.json"
    assert main(["testcase", "run", "--root", root, "--no-vlm", "--json", str(out)]) == 0
    assert json.loads(out.read_text())[0]["passed"] is True
    # a box where there is no diagram: the run fails, so a script or CI notices
    assert main(["testcase", "add", "two", "--root", root, "--box", "5", "5", "60", "40", "--label", "nothing"]) == 0
    assert main(["testcase", "run", "two", "--root", root, "--no-vlm"]) == 1
    out = capsys.readouterr().out
    assert "❌ missed" in out and "0/1 passed" in out
    assert main(["testcase", "remove", "two", "nothing", "--root", root]) == 0
    assert main(["testcase", "delete", "two", "--root", root]) == 0
    assert TestCaseStore(root).names() == []


def test_tab_handlers(tmp_path):
    """Two clicks select a box, marking saves it, a run scores it (the Gradio-free part of the tab)."""
    from drawing_identifier.ui_testcases import _TestCaseActions
    from drawing_identifier.ui_components import Components

    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"default_vlm: none\ntestcases:\n  root: {tmp_path / 'cases'}\n", encoding="utf-8")

    class FakeGr:
        def update(self, **kw):
            return kw

        def Warning(self, msg):
            self.warned = msg

    gr = FakeGr()
    act = _TestCaseActions(gr, str(cfg), Components())
    TestCaseStore(tmp_path / "cases").create("two", EXAMPLE)
    pts, box, page, msg, *_ = act.on_click("two", [], {}, (219, 461))
    assert pts and box is None and page.shape == (703, 563, 3)
    pts, box, page, msg, *_ = act.on_click("two", pts, {}, (150, 255))
    assert pts == [] and box == [150, 255, 219, 461]
    out = act.on_mark("two", box, "", "", "man", {})
    assert out[3]["value"] == "D1" and "Marked **D1**" in out[4] and out[7] == "man"
    draft, pad_value = out[8], out[9]  # the new diagram opens in the element editor
    assert draft.title == "D1" and draft.case == "two" and json.loads(pad_value)["version"] == draft.version() and draft.view().k > 1
    act.on_mark("two", None, "", "", "", {})
    assert "Select a diagram first" in gr.warned
    page, md, results = act.on_run("two", None, True, {})
    assert "1 found" in md and "1 extra" in md and results["two"]["diagrams"][0]["status"] == "found"
    summary, results, page, shown = act.on_run_all(None, True, "two", results)
    assert "0/1 passed" in summary and "two" in shown


def test_lines_as_text_both_ways():
    lines = parse_lines("10,20 -> 110,22 heavy\n# a comment\n\n(5, 5) → (50, 60)\n1 2 - 3 4 thin")
    assert [ln.heavy for ln in lines] == [True, None, False]
    assert lines[1].a == [5, 5] and lines[1].b == [50, 60]
    assert parse_lines(lines_text(lines)) == lines
    with pytest.raises(ValueError, match="line 2"):
        parse_lines("1,2 -> 3,4\nfrom here to there")


def _with_lines(*lines, text=""):
    """One marked diagram (0..200 square) with the given expected lines and words."""
    d = ExpectedDiagram(label="D1", bbox=[0, 0, 200, 200], text=text, lines=list(lines))
    return TestCase(name="t", image="image.png", width=1000, height=1000, diagrams=[d])


def test_lines_are_compared_roughly():
    heavy = ExpectedLine(a=[10, 100], b=[90, 100], heavy=True)
    thin = ExpectedLine(a=[100, 20], b=[100, 180])
    case = _with_lines(heavy, thin)
    found = [
        FoundLine(id="C1", a=[95, 102], b=[12, 96], heavy=True),  # the heavy one, drawn the other way, a few px off
        FoundLine(id="C2", a=[150, 150], b=[190, 190]),  # not expected
    ]
    r = compare(case, [FoundDiagram(id="A", bbox=[0, 0, 200, 200], lines=found)])
    d = r.diagrams[0]
    assert (d.lines_expected, d.lines_matched, d.lines_found, d.lines_missing) == (2, 1, 2, [2])
    assert d.line_score == pytest.approx(0.5) and not r.passed
    assert "lines 1/2 found" in " ".join(r.reasons) and "missing line 2" in result_markdown(r)
    # within the tolerance (15% of 200 px = 30 px) both match; a thin line where heavy was expected costs half
    found = [FoundLine(id="C1", a=[30, 110], b=[80, 90], heavy=False), FoundLine(id="C2", a=[104, 10], b=[96, 170])]
    d = compare(case, [FoundDiagram(id="A", bbox=[0, 0, 200, 200], lines=found)]).diagrams[0]
    assert d.lines_matched == 2 and d.lines_wrong_weight == 1 and d.line_score == pytest.approx(0.75)


def test_ovals_are_compared_with_a_margin():
    outer = ExpectedOval(bbox=[10, 10, 190, 190])
    inner = ExpectedOval(bbox=[60, 60, 140, 140])
    case = TestCase(name="t", image="image.png", width=1000, height=1000,
                    diagrams=[ExpectedDiagram(label="D1", bbox=[0, 0, 200, 200], ovals=[outer, inner])])
    shapes = [FoundShape(id="S1", bbox=[18, 4, 185, 180], type="ellipse"),  # the outer one, drawn a bit off: still it
              FoundShape(id="S2", bbox=[150, 150, 198, 198], type="rectangle")]  # somewhere else
    r = compare(case, [FoundDiagram(id="A", bbox=[0, 0, 200, 200], shapes=shapes)])
    d = r.diagrams[0]
    assert (d.ovals_expected, d.ovals_matched, d.ovals_found, d.ovals_missing) == (2, 1, 2, [2])
    assert d.oval_score == pytest.approx(0.5) and not r.passed and "ovals 1/2 found" in " ".join(r.reasons)
    assert "missing oval 2" in result_markdown(r)
    shapes[1] = FoundShape(id="S2", bbox=[66, 52, 150, 135], type="region")  # any closed shape counts as a cut
    assert compare(case, [FoundDiagram(id="A", bbox=[0, 0, 200, 200], shapes=shapes)]).passed
    assert parse_ovals(ovals_text([outer, inner])) == [outer, inner]
    assert parse_ovals("190,10 -> 10,190")[0].bbox == [10, 10, 190, 190]  # corners in any order


def test_drawing_a_case_zoomed_on_a_diagram():
    import numpy as np

    case = TestCase(name="t", image="i.png", width=400, height=300, diagrams=[
        ExpectedDiagram(label="D1", bbox=[100, 100, 160, 140], lines=[ExpectedLine(a=[105, 120], b=[130, 120], heavy=True)],
                        ovals=[ExpectedOval(bbox=[125, 105, 158, 138])])])
    page = np.full((300, 400, 3), 255, np.uint8)
    whole = draw_case(page, case)
    assert whole.shape == page.shape and (whole[:, :, 1] > 150).any()
    view = focus_view(case, "D1")
    zoomed = draw_case(page, case, view=view)
    assert zoomed.shape[1] == pytest.approx(view.w * view.k, abs=2) and view.k > 3
    assert view.to_file(*[(120 - view.x) * view.k, (130 - view.y) * view.k]) == (120, 130)
    assert focus_view(case, "nothing").k == 1


def test_words_below_the_threshold_fail_the_case():
    case = _with_lines(text="man disgraced")
    good = compare(case, [FoundDiagram(id="A", bbox=[0, 0, 200, 200], text="man disgraced")])
    bad = compare(case, [FoundDiagram(id="A", bbox=[0, 0, 200, 200], text="wounded")])
    assert good.passed and good.diagrams[0].line_score is None
    assert not bad.passed and "words read" in bad.reasons[0] and "Why it failed" in result_markdown(bad)


def test_store_lines_update_and_put(tmp_path):
    store = TestCaseStore(tmp_path)
    store.create("two", EXAMPLE)
    store.add_diagram("two", ExpectedDiagram(bbox=[150, 255, 219, 461]))
    store.add_line("two", "D1", (160, 300), (200, 300.04), heavy=True)
    case = store.update_diagram("two", "D1", text="man")
    assert case.diagrams[0].lines[0].b == [200, 300.0] and case.diagrams[0].text == "man"
    with pytest.raises(ValueError):
        store.add_line("two", "D9", (0, 0), (1, 1))
    case, label = store.put_diagram("two", ExpectedDiagram(bbox=[152, 256, 220, 460], text="wounded"))  # same place: replaced
    assert label == "D1" and len(case.diagrams) == 1 and case.diagrams[0].text == "wounded"
    case, label = store.put_diagram("two", ExpectedDiagram(bbox=[231, 266, 294, 473]))
    assert label == "D2" and len(case.diagrams) == 2


def test_found_diagrams_have_their_lines(tmp_path, cv_config):
    store = TestCaseStore(tmp_path)
    store.create("two", EXAMPLE)
    _, res = run_case(store, store.load("two"), cv_config)
    found = found_diagrams(res.graph, cv_config)
    lines = [ln for f in found for ln in f.lines]
    assert sum(len(d.get("connection_ids", [])) for d in res.graph.diagrams) == len(lines)
    for f in found:
        for ln in f.lines:  # the ends are on the file, near the diagram
            x0, y0, x1, y1 = f.bbox
            for x, y in (ln.a, ln.b):
                assert x0 - 30 <= x <= x1 + 30 and y0 - 30 <= y <= y1 + 30


def test_cli_lines(tmp_path):
    root = str(tmp_path)
    assert main(["testcase", "add", "two", EXAMPLE, "--root", root, "--box", "150", "255", "219", "461",
                 "--lines", "160,300 -> 200,300 heavy; 170,260 -> 170,280"]) == 0
    lines = TestCaseStore(root).load("two").diagrams[0].lines
    assert [ln.heavy for ln in lines] == [True, None]
    assert main(["testcase", "add", "two", "--root", root, "--box", "231", "266", "294", "473", "--ovals", "240,280 -> 290,320; 235,300 -> 292,470"]) == 0
    assert len(TestCaseStore(root).load("two").diagrams[1].ovals) == 2


class _FakeGr:
    """The few Gradio calls the handlers make, recorded."""

    def update(self, **kw):
        return kw

    def Warning(self, msg):
        self.warned = msg


def test_tab_saves_what_was_drawn_on_the_pad(tmp_path):
    """Picking a marked diagram opens it on the drawing pad; what is drawn there is saved as its
    expected lines and ovals, and the pad then shows what was saved."""
    from drawing_identifier.ui_components import Components
    from drawing_identifier.ui_testcases import _TestCaseActions

    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"default_vlm: none\ntestcases:\n  root: {tmp_path / 'cases'}\n", encoding="utf-8")
    act = _TestCaseActions(_FakeGr(), str(cfg), Components())
    TestCaseStore(tmp_path / "cases").create("two", EXAMPLE)
    act.on_mark("two", [150, 255, 219, 461], "", "", "", {})
    label, egif, text, draft, value, info, drafts = act.on_pick_marked("two", "D1")
    view, state = draft.view(), json.loads(value)
    assert label == "D1" and view.k > 1 and view.x < 150 and view.y < 255  # enlarged, with room round it
    assert state["elements"] == [] and state["bbox"] == [150, 255, 219, 461] and "**D1**" in info

    state["elements"] = [  # what the person drew on the pad
        {"kind": "heavy", "a": [160, 300], "b": [205, 302], "source": "", "uid": 1},
        {"kind": "oval", "a": [203, 400], "b": [153, 330], "source": "", "uid": 2},
    ]
    page, msg, draft2, value2, info, drafts = act.on_save_drawing("two", draft, json.dumps(state), drafts, {})
    d = TestCaseStore(tmp_path / "cases").load("two").diagrams[0]
    assert "1 line(s) (1 heavy), 1 oval(s)" in msg and len(d.lines) == 1 and d.lines[0].heavy
    assert (d.lines[0].a, d.lines[0].b) == ([160, 300], [205, 302]) and d.ovals[0].bbox == [153, 330, 203, 400]
    assert len(json.loads(value2)["elements"]) == 2 and not draft2.changed  # the saved drawing is shown again
    assert act.on_save_drawing("two", None, value, drafts, {})[0] == {} and "Choose a marked diagram" in act.gr.warned
    act.on_save("two", "D1", "", "man", {})
    assert TestCaseStore(tmp_path / "cases").load("two").diagrams[0].text == "man"
    page, marked, msg, draft3, pad_value, *_ = act.on_unmark("two", "D1", {})
    assert draft3 is None and pad_value == "" and "Unmarked" in msg


def test_diagram_view_adds_a_diagram_to_a_case(tmp_path):
    """From the Analyse tab's Diagrams view: the form starts with what the app found, and adding
    creates the case from the analysed page; another page's case is refused."""
    import cv2

    from drawing_identifier.agents import Orchestrator
    from drawing_identifier.config import load_config
    from drawing_identifier.ui_diagram_case import CaseForm, DiagramToCase
    from drawing_identifier.ui_diagram_view import Shown

    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"default_vlm: none\ntestcases:\n  root: {tmp_path / 'cases'}\n", encoding="utf-8")
    res = Orchestrator(load_config(str(cfg))).analyze(EXAMPLE)
    shown = Shown(res.context.image, res.graph, EXAMPLE)
    gr = _FakeGr()
    form = DiagramToCase(gr, str(cfg))
    names, label, words, egif, filled, draft, drawing, info, drafts, msg = form.on_pick(shown, CaseForm.of(None, None, None, "", "", "", ""), 1)
    d = res.graph.diagrams[1]  # the one with an oval
    assert label == d["id"] and label in msg and draft.view().k > 1
    sources = [e["source"] for e in json.loads(drawing)["elements"]]  # the app's lines and ovals are on the pad
    assert len(draft.ovals()) == len(d.get("shape_ids", [])) and any(s.startswith("S") for s in sources)
    rot = res.graph.image.rotation
    assert rot in (90, 270) and draft.rotation == rot  # the page is on its side: the pad shows the diagram upright
    v = draft.view()
    assert v.shown_size == v.size[::-1]  # turned: width and height swapped
    out = form.on_add("my page", CaseForm.of(drafts, draft, drawing, label, "man disgraced", "", filled))
    cases, msg = out[0], out[-1]
    assert cases["value"] == "my-page" and "Created the test case **my-page**" in msg
    case = TestCaseStore(tmp_path / "cases").load("my-page")
    assert case.diagrams[0].label == d["id"] and case.diagrams[0].text == "man disgraced" and len(case.diagrams[0].lines) == len(draft.lines())
    assert len(case.diagrams[0].ovals) == len(d.get("shape_ids", [])) and case.rotation == rot  # the case shows the page upright too
    msg = form.on_add("my-page", CaseForm.of(out[-2], out[5], None, "", "man", "", out[4]))[-1]  # the same diagram again: replaced
    assert "Added to **my-page**" in msg and len(TestCaseStore(tmp_path / "cases").load("my-page").diagrams) == 1
    other = tmp_path / "other.png"
    cv2.imwrite(str(other), cv2.imread(EXAMPLE)[:300])
    TestCaseStore(tmp_path / "cases").create("other", other)
    form.on_add("other", CaseForm.of(drafts, draft, None, "", "", "", filled))
    assert "another page" in gr.warned
    form.on_add("x", CaseForm.of(None, None, None, "", "", "", ""))
    assert "pick a diagram" in gr.warned


@pytest.mark.parametrize("name", TestCaseStore("testcases").names())
def test_kept_case_passes(name, cv_config):
    """Every case kept in ``testcases/`` passes: a change that breaks a person's page fails here."""
    store = TestCaseStore("testcases")
    result, _ = run_case(store, store.load(name), cv_config)
    assert result.passed, result_markdown(result)


def test_texts_are_found_by_their_boxes_and_their_words_compared():
    from drawing_identifier.testcases import ExpectedText, FoundText
    from drawing_identifier.testcases.compare import compare_texts
    from drawing_identifier.testcases.compare import DiagramResult

    e = ExpectedDiagram(label="D1", bbox=[0, 0, 200, 100], texts=[
        ExpectedText(bbox=[10, 10, 60, 30], text="man"), ExpectedText(bbox=[100, 10, 180, 30], text="wounded"),
        ExpectedText(bbox=[10, 70, 50, 90]),  # marked, no words given
    ])
    found = [FoundText(id="T1", bbox=[12, 11, 58, 31], text="man"), FoundText(id="T2", bbox=[102, 12, 178, 30], text="wounbed")]
    r = DiagramResult(label="D1", status="found", expected_bbox=e.bbox)
    compare_texts(r, e, found, 0.3)
    assert (r.texts_expected, r.texts_matched, r.texts_found, r.texts_missing) == (3, 2, 2, [3])
    assert r.text_score == 0.8 and 0.9 < r.text_words < 1.0  # 2 of 3 found, 2 of 2 right; "wounbed" one letter off
