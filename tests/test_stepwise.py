"""Step by step in the Analyse tab: each button runs one step on the same blackboard, in the order clicked."""

import cv2
import pytest

from tests.test_live import _handler_values


class _Gr:
    """The Gradio calls the handlers make, with the real ``skip``/``update``/``Tabs``; warnings recorded."""

    def __init__(self, gr):
        self.gr, self.warned = gr, []

    def __getattr__(self, name):
        return getattr(self.gr, name)

    def Warning(self, msg):
        self.warned.append(msg)


def _click(gr, name, session, values):
    from drawing_identifier.ui_stepwise import _step_handler

    outs = list(_step_handler(gr, None, name)(None, session, *values, progress=lambda *a, **k: None))
    return outs[-1]


def test_steps_run_one_by_one_in_the_order_clicked(tmp_path, simple_drawing):
    gradio = pytest.importorskip("gradio")
    from drawing_identifier.ui import _ResultViews
    from drawing_identifier.ui_stepwise import STEPS, _finish_handler

    gr = _Gr(gradio)
    path = tmp_path / "page.png"
    cv2.imwrite(str(path), simple_drawing)
    values = _handler_values(path)
    steps_at = 1 + len(STEPS) + 1 + _ResultViews.OUTPUTS.index("steps")

    out = _click(gr, "shapes", None, values)  # out of order: refused, nothing run
    assert "shapes needs preprocessed" in gr.warned[-1] and "preprocess" in gr.warned[-1]
    session = out[0]
    assert session.order == [] and session.context.prep is None

    for name in ("preprocess", "shapes"):  # the person's own order: shapes straight after preprocess
        out = _click(gr, name, session, values)
        assert out[0] is session
    assert session.order == ["preprocess", "shapes"] and {"preprocessed", "shapes"} <= session.context.facts
    assert "In&nbsp;[2]:" in out[steps_at] and "[*]" not in out[steps_at]
    buttons = dict(zip(STEPS, out[1 : 1 + len(STEPS)]))
    assert buttons["preprocess"]["value"].startswith("✓") and buttons["shapes"]["value"].startswith("✓")
    assert buttons["connections"]["value"].startswith("▶")  # ready now
    assert "`preprocess` → `shapes`" in out[1 + len(STEPS)]
    assert getattr(out[1 + len(STEPS) + 1], "shape", None) is not None  # the detections picture
    assert out[1 + len(STEPS) + 1 + _ResultViews.OUTPUTS.index("shown")].run == session.id  # every step belongs to one analysis

    _click(gr, "preprocess", session, values)  # done once: skipped, the shapes stay
    assert session.context.graph.shapes and session.context.snapshots[-1]["skipped"]

    out = _finish_handler(gr, None)(session, *values)
    assert session.finished and "Finished" in out[1 + len(STEPS)]

    changed = list(values)
    changed[1] = "auto"  # another setting: the next click starts a new session
    out = _click(gr, "preprocess", session, changed)
    assert out[0] is not session and out[0].order == ["preprocess"]
