"""Cutting out the text far from the drawings, and the picture after every step."""

import cv2
import numpy as np

from drawing_identifier.agents import Orchestrator
from drawing_identifier.config import load_config
from drawing_identifier.export.steps import MAX_SIDE, steps_html, steps_page


def _page():
    img = np.full((700, 1000, 3), (215, 230, 240), np.uint8)  # beige paper
    for i, line in enumerate(["Every body loves somebody", "unless he is scorned by her", "and so on and so forth"]):
        cv2.putText(img, line, (40, 80 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    cv2.ellipse(img, (300, 450), (150, 80), 0, 0, 360, (20, 20, 20), 3)
    cv2.putText(img, "loves", (250, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    cv2.line(img, (450, 450), (600, 450), (20, 20, 20), 9)
    cv2.ellipse(img, (750, 450), (150, 80), 0, 0, 360, (20, 20, 20), 3)
    cv2.putText(img, "rejects", (690, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    return img


def _run(separate: bool = True, **pre):
    over = {"default_vlm": "none", "orchestrator": {"step_images": True}, "preprocess": pre, "separate": {"enabled": separate}}
    return Orchestrator(load_config(overrides=over)).analyze(_page())


def test_far_text_cut_out_but_still_shown_as_text():
    plain, cut = _run(separate=False), _run()
    far = cut.context.artifacts["far_text_mask"]
    assert far[:220].sum() > 0.5 * cut.context.prep.ink_full[:220].sum()  # the prose lines were cut
    assert far[350:].sum() < 0.1 * cut.context.prep.ink_full[350:].sum()  # the diagram stayed
    assert cut.context.prep.ink[:220].sum() == 0 or cut.context.prep.ink[:220].sum() < 0.3 * plain.context.prep.ink[:220].sum()
    # the text-only view and the page survey still see the whole page
    assert cut.graph.text_blocks and cut.graph.page["contents"]["prose"] > 0.2
    # "drawings only": the text is gone (white paper), the diagram ink is kept as scanned
    d = cut.drawings_only()
    assert d.shape == cut.context.image.shape and plain.drawings_only() is None
    ys, xs = np.nonzero(far)
    assert d[ys, xs].min() > 240
    ys, xs = np.nonzero(cut.context.prep.ink)
    assert np.array_equal(d[ys, xs], cut.context.image[ys, xs])


def test_a_picture_after_every_step(tmp_path):
    res = _run()
    snaps = res.context.snapshots
    first = [s["agent"] for s in snaps if s["agent"] in ("preprocess", "triage", "separate", "shapes")]
    assert first == ["preprocess", "triage", "separate", "shapes"]
    gallery = ("diagrams", "vlm_analyst", "diagram_check")  # one card per diagram instead of the page
    assert all(s["image"] is not None for s in snaps if not s["skipped"] and s["agent"] not in gallery)
    cell = next(s for s in snaps if s["agent"] == "diagrams")
    assert cell["image"] is None and len(cell["cards"]) == len(res.graph.diagrams) >= 1
    card = cell["cards"][0]
    assert card["image"].shape[2] == 3 and card["sections"][0]["points"]  # its own crop, with bullet points
    assert all(max(s["image"].shape[:2]) <= MAX_SIDE for s in snaps if s["image"] is not None)
    page = steps_html(snaps)
    assert page.count("In&nbsp;[") == len(snaps) and "data:image/jpeg;base64," in page
    assert f"{res.graph.diagrams[0]['id']} · " in page  # the diagrams' gallery
    paths = res.save(tmp_path)
    assert "steps" in paths and "drawings_only" in paths
    page = steps_page(snaps, "t")
    assert page.startswith("<!doctype html>") and 'class="dz-zoom"' in page and "})(document.body);</script>" in page


def test_no_pictures_unless_asked():
    res = Orchestrator(load_config(overrides={"default_vlm": "none"})).analyze(_page())
    assert res.context.snapshots is None
