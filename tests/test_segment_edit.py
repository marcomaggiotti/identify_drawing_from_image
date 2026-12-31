"""Correcting a diagram with the editor, applying it to the analysis, and saving it to train on
(ui_segment_edit, training_samples)."""

import json
from functools import lru_cache

from drawing_identifier.agents import Orchestrator
from drawing_identifier.config import load_config
from drawing_identifier.testcases.editor import Element
from drawing_identifier.training_samples import add_to_folder, sample_files, zipped
from drawing_identifier.ui_diagram_case import DiagramToCase
from drawing_identifier.ui_diagram_view import Shown
from drawing_identifier.ui_segment_edit import DiagramCorrections, Components, graph_from_draft
from drawing_identifier.vision.image_utils import load_image

PAGE = "examples/images/two_diagrams_rotated.png"


@lru_cache(maxsize=1)
def _shown() -> Shown:
    res = Orchestrator(load_config(overrides={"default_vlm": "none"})).analyze(load_image(PAGE), source=PAGE)
    return Shown(res.context.image, res.graph, PAGE, pictures=res.context.diagram_pictures())


def _draft(i: int):
    return DiagramToCase(None).draft_of(_shown(), i)


def test_an_unchanged_draft_leaves_the_analysis_as_it_was():
    shown = _shown()
    for i in range(len(shown.graph.diagrams)):
        out = graph_from_draft(shown.graph, i, _draft(i).elements)
        assert out.model_dump() == shown.graph.model_dump()


def test_corrections_on_the_pad_become_the_diagram_s_segments():
    shown = _shown()
    draft = _draft(1)
    els = list(draft.elements)
    text = next(e for e in els if e.is_text)
    other_texts = [e for e in els if e.is_text and e is not text]
    x0, y0 = text.a
    grown = text.model_copy(update={"b": [text.b[0] + 30, text.b[1] + 5], "text": "wounded"})  # resized, words typed
    new_line = Element(kind="heavy", a=[x0 - 40, y0], b=[x0 - 5, y0], path=[[x0 - 40, y0], [x0 - 20, y0 + 2], [x0 - 5, y0]])
    els = [e for e in els if e is not text and e not in other_texts[:1]] + [grown, new_line]  # one text deleted, a line drawn
    g = graph_from_draft(shown.graph, 1, els)
    d = g.diagrams[1]
    ref = text.source.split(" ")[0]
    t = g.text(ref)
    assert t.text == "wounded" and "you" in t.source and t.bbox.w > shown.graph.text(ref).bbox.w  # same id, new box and words
    if other_texts:
        gone = other_texts[0].source.split(" ")[0]
        assert g.text(gone) is None and gone not in d["text_ids"]
    added = [c for c in g.connections if c.id in d["connection_ids"] and "you" in c.source]
    assert len(added) == 1 and added[0].heavy and len(added[0].path) == 3
    assert shown.graph.text(ref).text != "wounded"  # the analysis given is not changed


def test_apply_and_undo_through_the_handlers():
    shown = _shown()
    ui = DiagramCorrections(None, None, Components(), Components())
    draft = _draft(1)
    els = [e for e in draft.elements if not e.is_text]  # every text deleted
    edited = draft.model_copy(update={"elements": els})
    shown_now, history, note = ui.on_apply(shown, {"diagram": 1}, edited, None, [])
    assert shown_now.graph.diagrams[1]["text_ids"] == [] and len(history) == 1 and "Applied to" in note
    back, history, note = ui.on_undo(shown_now, history)
    assert back.graph.model_dump() == shown.graph.model_dump() and history == []


def test_a_corrected_diagram_is_saved_in_the_training_layout(tmp_path):
    shown = _shown()
    d = shown.graph.diagrams[1]
    files = sample_files(shown.graph, d, shown.picture(d), PAGE, "~[]")
    name = "two_diagrams_rotated_D2"
    assert set(files) == {f"images/{name}.png", f"annotations/{name}.json", f"labels/{name}.txt", "vlm_train.jsonl"}
    ann = json.loads(files[f"annotations/{name}.json"])
    h, w = shown.picture(d).shape[:2]
    assert (ann["width"], ann["height"]) == (w, h) and ann["egif"] == "~[]" and ann["source"]["diagram"] == "D2"
    s = ann["graph"]["shapes"][0]["bbox"]
    assert 0 <= s["x"] < w and 0 <= s["y"] < h  # in the diagram's own picture
    rec = json.loads(files["vlm_train.jsonl"])
    assert rec["images"] == [f"images/{name}.png"] and json.loads(rec["messages"][-1]["content"])["shapes"]
    root, n = add_to_folder(files, tmp_path)
    root, n = add_to_folder(files, tmp_path)  # saved again: replaced, not doubled
    assert n == 1 and (tmp_path / "images" / f"{name}.png").exists() and (tmp_path / "labels" / f"{name}.txt").read_text()
    assert zipped(files)[:2] == b"PK"


def test_every_step_says_how_it_uses_opencv():
    from types import SimpleNamespace

    from drawing_identifier.export.step_notes import OPENCV, step_points
    from drawing_identifier.export.steps import steps_html
    from drawing_identifier.workflow import agent_catalog

    assert set(OPENCV) == set(agent_catalog())  # a new step must say it too
    points = step_points("eg", None, SimpleNamespace(skipped=False, summary="a; b"))
    assert points[-1].startswith("OpenCV: pointPolygonTest")
    page = steps_html([{"agent": "eg", "summary": "s", "points": points}])
    assert "<b>OpenCV:</b> pointPolygonTest" in page
