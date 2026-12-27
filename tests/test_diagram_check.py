"""Every VLM checks each diagram, and the readings of each diagram are compared (agents/check.py)."""

import cv2
import numpy as np
import pytest

from drawing_identifier.agents.check import check_picture, parse_check
from drawing_identifier.agents.orchestrator import Orchestrator
from drawing_identifier.config import load_config
from drawing_identifier.db import DrawingDB
from drawing_identifier.export.step_notes import step_points
from drawing_identifier.ui_vlm import diagram_check_markdown
from drawing_identifier.vlm import MockBackend
from drawing_identifier.vlm.base import VLMProfile
from drawing_identifier.workflow import default_workflow

INK = (20, 20, 20)
CHECK_PROMPT = "You are checking how a program read ONE"


def _page():
    """Prose at the top, two oval diagrams with words below it."""
    img = np.full((900, 1200, 3), 250, np.uint8)
    cv2.putText(img, "It might appear at first glance as if", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
    cv2.ellipse(img, (420, 330), (230, 70), 0, 0, 360, INK, 3)
    cv2.putText(img, "man", (240, 342), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
    cv2.line(img, (330, 330), (420, 330), INK, 8)
    cv2.putText(img, "wounded", (430, 342), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
    cv2.ellipse(img, (420, 600), (230, 70), 0, 0, 360, INK, 3)
    cv2.putText(img, "woman", (300, 612), cv2.FONT_HERSHEY_SIMPLEX, 1.0, INK, 2)
    return img


class _Checker:
    """A VLM that only answers the diagram check: one cut, two words, its own EGIF."""

    def __init__(self, egif="~[ [*x] (man x) (wounded x) ]"):
        self.egif = egif
        self.pictures: list[tuple[int, int]] = []

    def __call__(self, prompt, images):
        if prompt.startswith(CHECK_PROMPT):
            assert "EGIF:" in prompt  # the pipeline's reading is given to check
            self.pictures.append(images[0].size)
            return {"kind": "existential graph", "observations": ["one oval holds 'wounded'", "a heavy line joins 'man' to the oval"],
                    "verdict": "partially correct", "cuts": "1", "words": ["man", "wounded"], "missing": [],
                    "wrong": ["C9 is part of S1"], "misread": {"T1": "man"}, "egif": self.egif, "comment": "No man is wounded."}
        return {}


def _orc(checker, tmp_path=None, **over):
    base = {"default_vlm": "none", "preprocess": {"orientation_use_vlm": "never"}, "verifier": {"enabled": False},
            "vlm_analyst": {"enabled": False}}
    if tmp_path is not None:
        base["database"] = {"url": f"sqlite:{tmp_path}/db.sqlite", "blobs": str(tmp_path / "blobs")}
    cfg = load_config(overrides={**base, **over})
    return Orchestrator(cfg, vlm=MockBackend(VLMProfile(provider="mock", model="scripted"), name="vlm-a", responder=checker))


def test_the_check_is_the_last_step():
    order = [n.id for n in default_workflow().order()]
    assert order.index("eg") < order.index("diagram_check")


def test_answers_with_small_mistakes_are_understood():
    a = parse_check({"verdict": "Partially correct", "cuts": "2", "words": "man", "misread": [{"id": "T3", "text": "mortal"}]})
    assert a["verdict"] == "partly" and a["cuts"] == 2 and a["words"] == ["man"] and a["misread"] == {"T3": "mortal"}
    assert parse_check({"verdict": "incorrect", "cuts": "many"})["verdict"] == "wrong"
    assert parse_check({"verdict": "correct"})["cuts"] is None
    with pytest.raises(ValueError):
        parse_check(["not", "an", "object"])


def test_every_vlm_checks_every_diagram_and_the_readings_are_compared(tmp_path):
    first, second = _Checker(), _Checker(egif="~[ [*x] (man x) (wounded x) ]")
    orc = _orc(first, tmp_path)
    broken = MockBackend(VLMProfile(provider="mock", model="broken"), name="vlm-broken", responder=lambda p, i: "I cannot read this.")
    other = MockBackend(VLMProfile(provider="mock", model="other"), name="vlm-b", responder=second)
    orc.agents["diagram_check"].others = [other, broken]
    res = orc.analyze(_page())
    g = res.graph
    checked = [d for d in g.diagrams if d.get("check")]
    assert len(checked) == len(g.diagrams) >= 2  # still on the diagrams after the final renumbering
    assert len(first.pictures) == len(second.pictures) == len(g.diagrams)

    check = checked[0]["check"]
    assert check["checked_by"] == ["vlm-a", "vlm-b", "vlm-broken"]
    assert check["verdicts"] == {"partly": 2}
    broken_answer = next(a for a in check["checks"] if a["model"] == "vlm-broken")
    assert broken_answer["error"]  # one unusable answer does not hide the others
    tools = [r["tool"] for r in check["rows"]]
    assert tools[0] == "pipeline" and {"vlm-check:vlm-a", "vlm-check:vlm-b", "vlm-check:vlm-broken"} <= set(tools)
    # the two checks wrote the same EGIF: two VLMs agree, whatever the pipeline read
    assert check["consensus"]["value"] == "~[ [*x] (man x) (wounded x) ]"
    assert {"vlm-check:vlm-a", "vlm-check:vlm-b"} <= set(check["consensus"]["supporters"])
    assert any("C9 is part of S1" in x for x in check["differences"])

    from drawing_identifier.export.diagram_cards import check_sections

    sections = check_sections(checked[0])
    assert [s["title"] for s in sections] == ["vlm-a", "vlm-b", "vlm-broken", "All readings compared"]
    assert "kind: existential graph" in sections[0]["points"] and "a heavy line joins 'man' to the oval" in sections[0]["points"]
    md = diagram_check_markdown(checked[0])
    assert "**What vlm-a sees**" in md and "- one oval holds 'wounded'" in md
    assert "| pipeline (the agents' detections) |" in md and "VLM check · vlm-a" in md and "🟡 partly" in md
    rep = next(r for r in res.context.reports if r.agent == "diagram_check")
    assert "verdicts: partly" in rep.summary
    assert any("vlm-a, vlm-b, vlm-broken" in p for p in step_points("diagram_check", res.context, rep))

    db = DrawingDB.open(orc.config)
    f = db.save_analysis(res, _page(), name="page.png")
    interps = db.diagrams(f.id)[0].interpretations
    assert {"pipeline", "vlm-check:vlm-a", "vlm-check:vlm-b"} <= {i.tool for i in interps}


def test_the_vlm_sees_the_diagram_beside_what_was_found():
    orc = _orc(_Checker(), diagram_check={"enabled": False})
    res = orc.analyze(_page())
    d = res.graph.diagrams[0]
    pic = check_picture(res.context.diagram_picture(d), res.graph, d)
    x0, y0, x1, y1 = d["bbox"]
    assert pic.shape[1] > 2 * (x1 - x0) and pic.shape[0] > (y1 - y0)  # two halves side by side, with labels
    assert not d.get("check") and "No VLM check" in diagram_check_markdown(d)


def test_without_a_vlm_the_check_is_skipped():
    cfg = load_config(overrides={"default_vlm": "none", "preprocess": {"orientation_use_vlm": "never"}})
    res = Orchestrator(cfg).analyze(_page())
    assert res.graph.diagrams and not any(d.get("check") for d in res.graph.diagrams)
    assert any(e.agent == "diagram_check" and "no VLM" in e.message for e in res.graph.trace)
