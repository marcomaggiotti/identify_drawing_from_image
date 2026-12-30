"""Re-processing one diagram alone with settings of one's own (ui_diagram_rerun)."""

import pytest

from drawing_identifier.agents import Orchestrator
from drawing_identifier.config import load_config
from drawing_identifier.ui_diagram_rerun import (
    FIXED, _analyse, alone_page, around, counts, diagram_box, overrides, page_row, parse_more, picked_diagram, result_markdown,
    run_row, settings_for,
)
from drawing_identifier.ui_diagram_view import Shown
from tests.test_diagram_case import _page  # the page of three diagrams the test-case tests use

CFG = load_config(overrides={"default_vlm": "none"})


def test_typed_settings_are_read_as_key_value_rows():
    assert parse_more("shapes.fit_threshold = 0.8\n\n# a comment\neg.line_mode = all  # why\nx.y = [1, 2]\nflag = true") == {
        "shapes.fit_threshold": 0.8, "eg.line_mode": "all", "x.y": [1, 2], "flag": True,
    }
    with pytest.raises(ValueError, match="row 1"):
        parse_more("no equals sign")


def test_only_the_settings_changed_are_listed_and_the_page_s_conditions_kept():
    settings = settings_for(CFG)
    keys = [s.key for s in settings]
    values = [s.value_in(CFG) for s in settings]
    data, changed = overrides(settings, values, "", CFG, region=[10, 20, 110, 70], pen=2.5)
    assert changed == {} and data["preprocess"]["crop_page"] is False and data["preprocess"]["stroke_width"] == 2.5  # the page's pen
    triage = next(n for n in data["orchestrator"]["workflow"]["nodes"] if n["agent"] == "triage")
    assert triage["params"]["regions"] == [[10, 20, 110, 70]]  # triage is told where the diagram is
    values[keys.index("connections.heavy_ratio")] = 2.0
    values[keys.index("shapes.min_shape_scale")] = 5.0  # a slider sends floats
    values[keys.index("preprocess.stroke_width")] = 3.0
    data, changed = overrides(settings, values, "shapes.keep_subregions = true", CFG, pen=2.5)
    assert changed == {"connections.heavy_ratio": 2.0, "shapes.min_shape_scale": 5.0, "preprocess.stroke_width": 3.0,
                       "shapes.keep_subregions": True}
    cfg = load_config(None, data)
    assert cfg.shapes.keep_subregions is True and cfg.preprocess.stroke_width == 3.0 and FIXED["orchestrator"]["mode"] == "pipeline"


def test_a_diagram_is_analysed_alone_with_other_settings(tmp_path):
    import cv2

    path = tmp_path / "page.png"
    cv2.imwrite(str(path), _page())
    page = Orchestrator(CFG).analyze(str(path))
    shown = Shown(page.context.image, page.graph, str(path), pictures=page.context.diagram_pictures())
    d = picked_diagram(shown, {"diagram": 1})
    assert d is page.graph.diagrams[1] and picked_diagram(shown, {"diagram": 9}) is None and picked_diagram(None, {}) is None
    picture = alone_page(shown, d)
    x0, y0, x1, y1 = diagram_box(d)
    assert picture.shape == shown.image.shape and (picture[:y0] == 255).all()  # only the diagram, at its place
    assert around(picture, [x0, y0, x1, y1]).shape[0] == (y1 - y0) + 48
    data, changed = overrides(settings_for(CFG), [s.value_in(CFG) for s in settings_for(CFG)], "", CFG,
                              region=[x0, y0, x1, y1], pen=page.graph.image.stroke_width)
    alone = _analyse(load_config(None, data), picture, d["id"])
    assert alone.context.sw == page.graph.image.stroke_width and alone.graph.page["method"] == "given"
    shapes, lines, texts = counts(alone.graph)
    assert len(alone.graph.diagrams) == 1 and abs(shapes - len(d["shape_ids"])) <= 1  # the same diagram, found again on its own
    assert page_row(d, page.graph)[:3] == ["page", d["id"], "the page analysis (the whole page)"]
    row = run_row(1, d["id"], changed, alone.graph, 1.5)
    assert row[:3] == [1, d["id"], "as the page analysis"] and row[3] == shapes
    assert f"**{d['id']} alone**" in result_markdown(d["id"], alone.graph, changed, 1.5)
