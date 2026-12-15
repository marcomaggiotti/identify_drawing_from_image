"""Test cases marked by a person: the store, the comparison, the command line, the tab's handlers,
and every case kept in ``testcases/`` (each must pass with the image processing alone)."""

import json

import pytest

from drawing_identifier.cli import main
from drawing_identifier.testcases import (
    ExpectedDiagram, FoundDiagram, TestCase, TestCaseStore, clip_box, compare, found_diagrams, result_markdown, run_case, safe_name,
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
    store.add_diagram(case.name, [219, 461, 150, 255])  # corners in any order
    store.add_diagram(case.name, [231, 266, 900, 473], label="right")  # clipped to the image
    case = store.load(case.name)
    assert [d.label for d in case.diagrams] == ["D1", "right"]
    assert case.diagrams[0].bbox == [150, 255, 219, 461] and case.diagrams[1].bbox[2] == 563
    with pytest.raises(ValueError):
        store.add_diagram(case.name, [0, 0, 10, 10], label="right")
    assert [d.label for d in store.remove_diagram(case.name, "D1").diagrams] == ["right"]
    assert store.add_diagram(case.name, [0, 0, 10, 10]).diagrams[-1].label == "D1"  # the free label again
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
    store.add_diagram("two", [150, 255, 219, 461])
    store.add_diagram("two", [231, 266, 294, 473])
    result, res = run_case(store, store.load("two"), cv_config)
    assert res.graph.image.rotation in (90, 270)
    assert result.passed and result.mean_iou > 0.8, result_markdown(result)
    for f in found_diagrams(res.graph, cv_config):
        assert 0 <= f.bbox[0] < f.bbox[2] <= case.width and 0 <= f.bbox[1] < f.bbox[3] <= case.height


def test_a_failing_analysis_fails_the_case_only(tmp_path, cv_config):
    store = TestCaseStore(tmp_path)
    store.create("two", EXAMPLE)
    store.add_diagram("two", [150, 255, 219, 461])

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
    pts, box, page, msg = act.on_click("two", [], {}, (219, 461))
    assert pts and box is None and page.shape == (703, 563, 3)
    pts, box, page, msg = act.on_click("two", pts, {}, (150, 255))
    assert pts == [] and box == [150, 255, 219, 461]
    out = act.on_mark("two", box, "", "", "", {})
    assert out[3]["value"] == "D1" and "Marked **D1**" in out[4]
    act.on_mark("two", None, "", "", "", {})
    assert "Select a diagram first" in gr.warned
    page, md, results = act.on_run("two", None, True, {})
    assert "1 found" in md and "1 extra" in md and results["two"]["diagrams"][0]["status"] == "found"
    summary, results, page, shown = act.on_run_all(None, True, "two", results)
    assert "0/1 passed" in summary and "two" in shown


@pytest.mark.parametrize("name", TestCaseStore("testcases").names())
def test_kept_case_passes(name, cv_config):
    """Every case kept in ``testcases/`` passes: a change that breaks a person's page fails here."""
    store = TestCaseStore("testcases")
    result, _ = run_case(store, store.load(name), cv_config)
    assert result.passed, result_markdown(result)
