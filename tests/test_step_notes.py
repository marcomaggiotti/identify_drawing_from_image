"""The bullet points under each step of the Steps notebook."""

from drawing_identifier.agents import Orchestrator
from drawing_identifier.config import load_config
from drawing_identifier.export.step_notes import opencv_points, step_points
from drawing_identifier.export.steps import steps_html


def test_every_step_says_what_it_did():
    cfg = load_config(overrides={"default_vlm": "none", "orchestrator": {"step_images": True}})
    res = Orchestrator(cfg).analyze("examples/images/two_diagrams_rotated.png")
    cells = {c["agent"]: c for c in res.context.snapshots}
    pre = cells["preprocess"]["points"]
    assert pre[0].startswith("Loaded the scan: 563×703")
    assert any("Turned 90°" in p for p in pre) and any("Measured the pen" in p for p in pre)
    assert any("2 diagram region(s)" in p for p in cells["triage"]["points"])
    assert any("Text channel" in p for p in cells["separate"]["points"])
    assert any(p.startswith("D1:") for p in cells["diagrams"]["points"])
    # the oval drawn open is found by triage and becomes a cut, so the graph is read
    assert any(p.startswith("EGIF: ") for p in cells["eg"]["points"])
    html = steps_html(res.context.snapshots)
    assert "<li>Loaded the scan: 563×703 px.</li>" in html


def test_a_step_without_its_own_points_splits_its_summary():
    class Rep:
        skipped, summary, data = False, "complete; applied 2 changes; re-run requested: shapes", {}

    assert step_points("verifier", None, Rep()) == ["complete", "applied 2 changes", "re-run requested: shapes", *opencv_points("verifier")]
    Rep.summary = "one thing only"
    assert step_points("verifier", None, Rep()) == opencv_points("verifier")  # only how OpenCV is used


def test_a_broken_writer_never_breaks_the_notebook():
    class Rep:
        skipped, summary, data = False, "a; b", {}

    assert step_points("preprocess", object(), Rep()) == ["a", "b", *opencv_points("preprocess")]
