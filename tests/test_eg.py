"""Existential-graph interpretation on graphs whose logic is known."""

import math

from drawing_identifier.eg import interpret
from drawing_identifier.schema import BBox, Connection, DiagramGraph, Endpoint, ImageInfo, Shape, ShapeType, TextItem
from drawing_identifier.vision.topology import update_topology


def oval(sid, cx, cy, a, b):
    pts = [(cx + a * math.cos(t / 36 * 2 * math.pi), cy + b * math.sin(t / 36 * 2 * math.pi)) for t in range(36)]
    return Shape(id=sid, type=ShapeType.ELLIPSE, bbox=BBox.from_points(pts), polygon=pts)


def word(tid, text, cx, cy, w=60, h=24):
    return TextItem(id=tid, text=text, bbox=BBox(x=cx - w / 2, y=cy - h / 2, w=w, h=h))


def line(cid, *pts, heavy=True):
    return Connection(id=cid, path=list(pts), endpoints=[Endpoint(point=pts[0]), Endpoint(point=pts[-1])], heavy=heavy)


def graph(shapes=(), texts=(), conns=()):
    g = DiagramGraph(image=ImageInfo(width=1000, height=800, stroke_width=3.0), shapes=list(shapes), texts=list(texts), connections=list(conns))
    update_topology(g, 3.0, 24.0)
    return g


def test_scroll_reads_as_universal_implication():
    # ~[ man ~[ mortal ] ] with one line of identity from "man" into the inner cut
    g = graph(
        [oval("S1", 400, 400, 330, 220), oval("S2", 520, 400, 150, 100)],
        [word("T1", "man", 180, 400), word("T2", "mortal", 540, 400)],
        [line("C1", (212, 400), (300, 400), (400, 400), (508, 400))],
    )
    eg = interpret(g)
    assert eg.egif == "~[ [*x] (man x) ~[ (mortal x) ] ]"
    assert eg.fol == "∀x (man(x) → mortal(x))"
    assert not [i for i in eg.issues if i.severity == "error"]


def test_line_on_the_sheet_is_existential():
    g = graph([], [word("T1", "man", 300, 300)], [line("C1", (332, 300), (450, 300))])
    eg = interpret(g)
    assert eg.egif == "[*x] (man x)" and eg.fol == "∃x man(x)"


def test_negated_existential_and_dyadic_hooks_in_order():
    g = graph(
        [oval("S1", 400, 400, 260, 140)],
        [word("T1", "loves", 400, 400)],
        [line("C1", (250, 400), (368, 400)), line("C2", (432, 400), (560, 400))],
    )
    eg = interpret(g)
    assert eg.egif == "~[ [*x] [*y] (loves x y) ]"
    assert eg.fol == "¬(∃x ∃y loves(x, y))"


def test_ligature_branches_are_one_individual_and_errors_are_reported():
    # "something is both a man and mortal": one line branching to two spots on the sheet
    g = graph(
        [oval("S1", 300, 650, 80, 60), oval("S2", 360, 650, 80, 60)],  # two overlapping cuts -> error
        [word("T1", "man", 200, 200), word("T2", "mortal", 500, 200)],
        [line("C1", (232, 200), (350, 200)), line("C2", (350, 200), (468, 200)), line("C3", (350, 200), (350, 320))],
    )
    eg = interpret(g)
    assert len(eg.lines) == 1 and eg.egif.startswith("[*x] (man x) (mortal x)")
    assert eg.fol.startswith("∃x (man(x) ∧ mortal(x)")  # the two empty cuts each add a ⊥
    kinds = {i.kind for i in eg.issues}
    assert "cuts_overlap" in kinds and "empty_cut" in kinds


def test_prose_on_the_sheet_is_ignored_and_unread_spots_flagged():
    g = graph([oval("S1", 300, 300, 150, 100)], [word("T1", None, 300, 300), word("T2", "Fig. 3 shows", 800, 700)])
    eg = interpret(g)
    assert "T2" in eg.ignored_texts and eg.egif == '~[ ("?T1") ]' and eg.fol == "¬(UNREAD_T1)"
    assert any(i.kind == "unread_spot" for i in eg.issues)


def test_synthetic_pages_interpret_without_errors():
    from drawing_identifier.synthetic import generate_sample

    for seed in range(5):
        _, g = generate_sample(seed)
        eg = interpret(g)
        assert eg.egif is not None and eg.fol
        assert len(eg.areas) - 1 == sum(1 for s in g.shapes if s.type in {ShapeType.ELLIPSE, ShapeType.CIRCLE, ShapeType.ROUNDED_RECTANGLE, ShapeType.RECTANGLE, ShapeType.POLYGON, ShapeType.REGION, ShapeType.DIAMOND, ShapeType.TRIANGLE} and not s.crossed_out and len(s.polygon) >= 3)
