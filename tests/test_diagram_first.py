"""Diagrams found first (triage), and the page split into a diagram and a text channel.

The test page is drawn like a manuscript page of Peirce's existential graphs: running prose, and
between the paragraphs graphs written on lines of their own, as on the pages that motivated this:

* ``man ▬  ▬wounded``: two lines of identity, no outline at all;
* ``(man ▬ wounded)``: an oval drawn round the words, left open at one end;
* ``man ▬ ( ▬wounded )``: an oval drawn as two separate arcs, with a bottom stroke;
* ``man ▬ ▬(wounded)``: a closed oval, tight round its word.
"""

import cv2
import numpy as np

from drawing_identifier.agents import Orchestrator
from drawing_identifier.agents.perception import _split_channels
from drawing_identifier.config import load_config
from drawing_identifier.vision.diagram_first import DiagramFirstParams, find_diagram_regions, gapped_ovals, heavy_bars
from drawing_identifier.vision.preprocess import preprocess

INK = (25, 25, 25)
FONT = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX
PROSE = [
    "We shall then naturally make the former mean that",
    "something is identical with a man and a wounded thing",
]
GRAPH_ROWS = [260, 420, 580, 740]  # the middle of each graph's line


def _word(img, text, x, y):
    cv2.putText(img, text, (x, y + 10), FONT, 1.1, INK, 2, cv2.LINE_AA)


def _bar(img, x0, x1, y):
    cv2.line(img, (x0, y), (x1, y), INK, 9)


def _page() -> np.ndarray:
    img = np.full((900, 1300, 3), 245, np.uint8)
    for i, line in enumerate(PROSE):
        _word(img, line, 60, 70 + 55 * i)
    _word(img, "will express that something is a man", 60, 340)
    _word(img, "will deny that any man is wounded", 60, 500)
    _word(img, "will assert that something is a man", 60, 660)
    _word(img, "for some man is not wounded", 60, 830)
    y = GRAPH_ROWS[0]  # 1. lines of identity only
    _word(img, "man", 420, y)
    _bar(img, 505, 560, y)
    _bar(img, 620, 670, y)
    _word(img, "wounded", 672, y)
    y = GRAPH_ROWS[1]  # 2. an oval open at its left end
    cv2.ellipse(img, (600, y), (230, 50), 0, 25, 335, INK, 3)
    _word(img, "man", 420, y)
    _bar(img, 505, 580, y)
    _word(img, "wounded", 582, y)
    y = GRAPH_ROWS[2]  # 3. an oval drawn as two separate arcs, with a bottom stroke
    _word(img, "man", 380, y)
    _bar(img, 465, 540, y)
    cv2.ellipse(img, (690, y), (170, 48), 0, 100, 260, INK, 3)
    cv2.ellipse(img, (690, y), (170, 48), 0, -75, 75, INK, 3)
    cv2.ellipse(img, (690, y), (170, 48), 0, 60, 120, INK, 3)
    _word(img, "wounded", 600, y)
    y = GRAPH_ROWS[3]  # 4. a closed oval, tight round its word
    _word(img, "man", 380, y)
    _bar(img, 465, 560, y)
    cv2.ellipse(img, (700, y), (130, 42), 0, 0, 360, INK, 3)
    _word(img, "wounded", 590, y)
    return img


def _prep():
    p = preprocess(_page(), rotation=0)
    return p, 26.0  # the text-line height of this page, about the script font's height


def _covers(region, row) -> bool:
    x0, y0, x1, y1 = region
    return y0 <= row <= y1 and x1 - x0 > 200


def test_every_graph_found_and_no_prose():
    p, lh = _prep()
    regions = find_diagram_regions(p.ink, p.stroke_width, lh, gray=p.gray)
    boxes = [r.box for r in regions]
    for row in GRAPH_ROWS:
        assert sum(_covers(b, row) for b in boxes) == 1, (row, boxes)
    assert len(boxes) == len(GRAPH_ROWS), boxes  # the prose lines are not diagrams
    reasons = {row: next(r.reasons for r in regions if _covers(r.box, row)) for row in GRAPH_ROWS}
    assert reasons[GRAPH_ROWS[0]] == ["line of identity"]  # no outline at all
    assert "oval" in reasons[GRAPH_ROWS[1]] and "oval" in reasons[GRAPH_ROWS[2]]  # gaps in the outline


def test_graph_takes_in_its_words():
    p, lh = _prep()
    regions = find_diagram_regions(p.ink, p.stroke_width, lh, gray=p.gray)
    first = next(r.box for r in regions if _covers(r.box, GRAPH_ROWS[0]))
    assert first[0] < 425 and first[2] > 780  # "man" on the left and "wounded" on the right


def test_bars_are_lines_of_identity_not_prose_strokes():
    p, lh = _prep()
    bars = heavy_bars(p.ink, p.stroke_width, lh, DiagramFirstParams())
    for row in GRAPH_ROWS:  # each graph's line of identity
        assert any(abs((b[1] + b[3]) / 2 - row) < 15 for b in bars), (row, bars)
    assert all(any(abs((b[1] + b[3]) / 2 - row) < 60 for row in GRAPH_ROWS) for b in bars), bars  # none in the prose


def test_open_and_broken_ovals_are_found():
    p, lh = _prep()
    ovals = gapped_ovals(p.ink, p.stroke_width, lh, DiagramFirstParams())
    for row in GRAPH_ROWS[1:]:
        assert any(o[1] <= row <= o[3] for o in ovals), (row, ovals)
    assert all(any(o[1] <= row <= o[3] for row in GRAPH_ROWS) for o in ovals), ovals  # none in the prose


def test_channels_split_after_triage():
    cfg = load_config(overrides={"default_vlm": "none", "orchestrator": {"step_images": True}})
    res = Orchestrator(cfg).analyze(_page())
    ctx, g = res.context, res.graph
    order = [s["agent"] for s in ctx.snapshots]
    assert order.index("triage") < order.index("separate") < order.index("shapes")
    prep = ctx.prep
    text = ctx.artifacts["far_text_mask"]
    assert text[40:140].sum() > 0.8 * prep.ink_full[40:140].sum()  # the first paragraph is text
    for row in GRAPH_ROWS:  # each graph stays in the diagram channel
        band = slice(row - 20, row + 20)
        assert prep.ink[band, 380:900].sum() > 0.8 * prep.ink_full[band, 380:900].sum()
    # the prose is still there, as text of the text channel, never part of a graph
    prose = [t for t in g.texts if t.attributes.get("channel") == "text"]
    assert prose and all(t.bbox.y < 150 or t.bbox.y > 300 for t in prose[:3])
    assert len(g.diagrams) == len(GRAPH_ROWS)
    assert g.page["diagram_regions"] and g.page["diagram_reasons"]


def test_keep_all_ink_turns_the_split_off():
    cfg = load_config(overrides={"default_vlm": "none", "separate": {"enabled": False}})
    res = Orchestrator(cfg).analyze(_page())
    assert "far_text_mask" not in res.context.artifacts and res.context.prep.ink_full is None


def test_a_figure_is_never_set_aside_and_a_stray_stroke_is_not_dragged_in():
    ink = np.zeros((400, 600), bool)
    cv2.rectangle(ink.view(np.uint8), (350, 100), (550, 300), 1, 3)  # a figure triage did not frame
    cv2.line(ink.view(np.uint8), (20, 10), (300, 390), 1, 2)  # a long stray stroke crossing a region
    cv2.putText(ink.view(np.uint8), "prose", (20, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 1, 2)
    diagram, text = _split_channels(ink, [[100, 150, 200, 250]], 5, 20.0)
    assert diagram[100:300, 350:550].sum() == ink[100:300, 350:550].sum()  # the rectangle stays whole
    assert text[10:100, 20:100].any()  # the stroke's far part is not taken in
    assert text[360:385, 20:120].any() and not diagram[360:385, 20:100].any()
