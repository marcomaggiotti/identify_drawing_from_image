"""Triage with a person's rectangles: re-run, the earlier cut-out undone, the table and the re-run plan."""

import cv2
import pytest

from drawing_identifier.agents import Orchestrator
from drawing_identifier.agents.lc_tools import AgentToolkit
from drawing_identifier.agents.perception import _given_regions, region_table
from drawing_identifier.config import load_config
from drawing_identifier.ui_stepwise import StepSession, region_rows, regions_from_rows, rerun_plan

PAGE = "examples/images/two_diagrams_rotated.png"


@pytest.fixture()
def toolkit():
    """A step session on the two-diagram example page, without a VLM."""
    cfg = load_config(None)
    cfg.default_vlm = "none"
    o = Orchestrator(cfg)
    ctx = o.new_context(cv2.imread(PAGE), source="page")
    return AgentToolkit(o, ctx)


def test_given_regions_are_clipped_sorted_and_cleaned():
    assert _given_regions(None, (100, 80)) is None
    assert _given_regions([], (100, 80)) == []
    got = _given_regions([[10, 50, 40, 70], [90, -5, 200, 30], [5, 5, 5, 40], ["a", 1, 2, 3]], (100, 80))
    assert got == [[90, 0, 100, 30], [10, 50, 40, 70]]  # clipped, top to bottom, empty and bad dropped


def test_region_table_gives_corner_and_size():
    assert region_table([[10, 20, 110, 70]]) == [{"id": "D1", "x": 10, "y": 20, "width": 100, "height": 50}]


def test_rerun_triage_with_rectangles_undoes_the_cut_and_marks_later_steps_stale(toolkit):
    for step in ("preprocess", "triage", "separate", "shapes"):
        assert toolkit.call(step).ran
    ctx = toolkit.context
    regions = ctx.graph.page["diagram_regions"]
    assert len(regions) == 2 and len(ctx.parts) == 2
    cut_ink = int(ctx.prep.ink.sum())

    out = toolkit.call("triage", {"regions": [regions[0]]})
    assert out.ran and "(given)" in out.text and "D1 at" in out.text
    assert ctx.graph.page["method"] == "given" and ctx.graph.page["diagram_regions"] == [regions[0]]
    assert ctx.parts == [] and int(ctx.prep.ink.sum()) > cut_ink  # the whole page is back
    assert {"separated", "shapes"}.isdisjoint(ctx.facts) and "triaged" in ctx.facts

    assert toolkit.call("separate").ran
    assert [p.id for p in ctx.parts] == ["D1"]  # only the rectangle given: the other diagram is not brought in
    assert toolkit.call("separate").ran and [p.id for p in ctx.parts] == ["D1"]  # run again, same cut


def test_table_rows_round_trip():
    class G:
        page = {"diagram_regions": [[10, 20, 110, 70]]}

    rows = region_rows(G())
    assert rows == [["D1", 10, 20, 100, 50]]
    rects, bad = regions_from_rows(rows + [["", None, None, None, None], ["D3", 1, 2, "x", 4], ["D4", 1, 2, 0, 4]])
    assert rects == [[10, 20, 110, 70]] and bad == [3, 4]
    assert region_rows(None) == [["", None, None, None, None]]


def test_rerun_plan(toolkit):
    session = StepSession(toolkit.orchestrator, toolkit.context, toolkit, PAGE, "k")
    plan = rerun_plan(session, True)
    assert plan[:2] == ["preprocess", "triage"] and "verifier" not in plan and "shapes" in plan  # no session yet: all after triage
    assert rerun_plan(session, False) == ["preprocess", "triage"]
    for step in ("preprocess", "triage", "separate", "shapes"):
        toolkit.call(step)
    assert rerun_plan(session, True) == ["triage", "separate", "shapes"]  # what the session had done
