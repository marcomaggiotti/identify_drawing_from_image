"""The live notebook (each step's cell as soon as it is done) and the Stop button."""

import threading
import time
from types import SimpleNamespace

import cv2
import pytest

from drawing_identifier.agents import Orchestrator
from drawing_identifier.config import load_config
from drawing_identifier.export.steps import steps_html
from drawing_identifier.progress import Stopped, listening, stopping
from drawing_identifier.ui_live import LiveRun, registered, request_stop


@pytest.fixture
def live_config():
    return load_config(overrides={"default_vlm": "none", "orchestrator": {"step_images": True}})


def _wait(pred, timeout=60.0):
    t0 = time.time()
    while not pred():
        assert time.time() - t0 < timeout, "timed out"
        time.sleep(0.05)


def test_a_stop_request_ends_the_analysis_at_the_next_step(live_config, simple_drawing):
    stop, cells = threading.Event(), []

    def listener(event, **d):
        if event == "step_done":
            cells.append(d["cell"]["agent"])
            if len(cells) == 2:
                stop.set()  # as if Stop were pressed while the second step finished

    with listening(listener), stopping(stop), pytest.raises(Stopped):
        Orchestrator(live_config).analyze(simple_drawing)
    assert cells == ["preprocess", "triage"]  # the third step never started


def test_stopped_gets_through_the_agents_error_handlers():
    assert not issubclass(Stopped, Exception)  # agents turn every Exception into a "failed" step


def test_the_live_run_streams_every_cell(live_config, simple_drawing):
    live = LiveRun().start(lambda: Orchestrator(live_config).analyze(simple_drawing))
    seen = [len(live.snapshot()[0]) for _ in live.changes()]
    _wait(lambda: live.done)
    assert live.error is None and not live.stopped
    assert seen and seen == sorted(seen)  # the notebook only grows
    assert [c["agent"] for c in live.cells] == [c["agent"] for c in live.result.context.snapshots]


def test_stop_ends_the_live_run_without_waiting(live_config, simple_drawing):
    live = LiveRun().start(lambda: Orchestrator(live_config).analyze(simple_drawing))
    with registered("tab-1", live):
        for _ in live.changes():
            if live.snapshot()[0]:
                assert request_stop("tab-1")
        _wait(lambda: live.done)
    assert live.stopped and live.result is None
    assert 1 <= len(live.cells) < 6
    assert not request_stop("tab-1")  # forgotten once the run ended


def test_the_notebook_shows_the_running_step_and_a_closing_note():
    cell = {"agent": "preprocess", "summary": "ok", "seconds": 0.1, "skipped": False, "data": {}, "image": None}
    page = steps_html([cell], running="shapes", detail="D2 (2/5)")
    assert "In&nbsp;[1]:" in page and "In&nbsp;[*]:" in page and "shapes" in page and "D2 (2/5)" in page
    assert "In&nbsp;[*]:" in steps_html([], running=True)  # before the first agent starts
    stopped = steps_html([cell], note="Stopped by you after 1 step(s).")
    assert "Stopped by you" in stopped and "[*]" not in stopped


def _handler_values(path):
    from drawing_identifier.ui import AGENT_SLOTS, DEFAULT

    settings = dict(
        image=str(path), vlm="none", custom="", diagram_vlms=[], mode="pipeline", detector="cv", weights="", ocr="none", read_page=False,
        verify=False, cut_far=False, reach=0.01, crop_diagrams=True, save_db=False,
    )
    from drawing_identifier.ui import _AnalyseControls

    return [settings[k] for k in _AnalyseControls.SETTINGS] + [None] + [DEFAULT] * len(AGENT_SLOTS)


def test_the_analyse_handler_yields_the_notebook_step_by_step(tmp_path, simple_drawing):
    gr = pytest.importorskip("gradio")
    from drawing_identifier.ui import _ResultViews, _analysis_handler

    path = tmp_path / "page.png"
    cv2.imwrite(str(path), simple_drawing)
    outs = list(_analysis_handler(gr, None)(None, *_handler_values(path), progress=lambda *a, **k: None))
    steps = _ResultViews.OUTPUTS.index("steps")
    assert len(outs) >= 2 and all(len(o) == len(_ResultViews.OUTPUTS) + 1 for o in outs)
    first, last = outs[0], outs[-1]
    assert "In&nbsp;[*]:" in first[steps] and first[0] is not None  # running cell; the overlay is left alone (skip)
    assert "In&nbsp;[*]:" not in last[steps] and "In&nbsp;[3]:" in last[steps]
    assert getattr(last[0], "shape", None) is not None  # the final views: the detections picture


def test_stop_in_the_ui_keeps_the_steps_done(tmp_path, simple_drawing):
    gr = pytest.importorskip("gradio")
    from drawing_identifier.ui import _ResultViews, _analysis_handler

    path = tmp_path / "page.png"
    cv2.imwrite(str(path), simple_drawing)
    run = _analysis_handler(gr, None)(SimpleNamespace(session_hash="tab-2"), *_handler_values(path), progress=lambda *a, **k: None)
    next(run)
    assert request_stop("tab-2")
    out = next(run)
    steps = out[_ResultViews.OUTPUTS.index("steps")]
    assert "Stopped by you" in steps and "[*]" not in steps
    with pytest.raises(StopIteration):
        next(run)


def test_the_diagrams_tab_fills_in_as_soon_as_the_diagrams_are_found(tmp_path):
    """While the analysis runs, the Diagrams tab gets the gallery once the diagrams step is done,
    before the end, and only again when the diagrams change."""
    gr = pytest.importorskip("gradio")
    from drawing_identifier.ui import _ResultViews, _analysis_handler
    from drawing_identifier.ui_diagram_view import DiagramSegments

    outs = list(_analysis_handler(gr, None)(None, *_handler_values("examples/images/two_diagrams_rotated.png"), progress=lambda *a, **k: None))
    gal, steps = _ResultViews.OUTPUTS.index("diagrams_gal"), _ResultViews.OUTPUTS.index("steps")
    live = outs[:-1]
    filled = [i for i, o in enumerate(live) if isinstance(o[gal], list)]
    assert filled, "the gallery was only filled at the end"
    first = live[filled[0]]
    assert len(first[gal]) >= 1 and "diagrams</b>" in first[steps]  # right after the diagrams step's cell
    assert "In&nbsp;[*]:" in first[steps]  # the analysis is still running
    assert len(filled) < len(live)  # unchanged diagrams are not sent again at every step
    shown = [o[_ResultViews.OUTPUTS.index("shown")] for o in [*(live[i] for i in filled), outs[-1]]]
    assert all(s.running for s in shown[:-1]) and not shown[-1].running
    assert len({s.run for s in shown}) == 1  # one analysis: the diagram the person has open stays open
    view = DiagramSegments(gr)
    check = view.open(shown[0], 0)[view.OPEN.index("check_md")]  # the diagram view can be used at once
    assert "near the end of the analysis" in check  # not "no VLM"
