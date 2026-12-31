"""Correcting a diagram's segments by hand, in the Diagrams tab: remove one, add one, undo.

Beside the diagram's picture, under its list of segments:

- **🗑 Remove the picked segment** takes the segment picked (on the picture or in the list) out of
  the analysis: out of the diagram, and out of the page's shapes, lines or texts.
- **Add a segment**: choose its kind (an oval, a heavy line, a thin line or a text; type a text's
  words first), then click two points on the picture: an oval's or a text's two opposite corners,
  or a line's two ends. The first click is marked with a cross; the second adds the segment, with
  the next free id (S#, C#, T#), found "by you".
- **Extend the picked line**: pick a line that was found only in part, choose *extend the picked
  line*, then click along the missing part: each click continues the line from its nearer end to
  the point clicked, and that end is attached again to what it now touches (a word, an oval).
- **Resize the picked box**: pick a text or a shape whose box is wrong, choose *resize the picked
  box*, then click its two new opposite corners.
- **Join a text to the picked one**: when one word was found as two or more boxes, pick one, choose
  *join a text to the picked one*, then click each other box of the word: each joins the picked one
  (one box round both, their readings put together, the other removed).
- **↶ Undo** goes back one change at a time.

After every change the nesting of the shapes is worked out again and the diagram is read again as
an existential graph, so its EGIF follows the correction. The corrected analysis is the one the
rest of the tab uses: *Add this diagram to a test case* starts from it, and *Re-process this
diagram alone* compares with it.

The graph functions here are plain Python (:func:`removed`, :func:`added`, :func:`diagram_egif`),
tested without a browser; :class:`SegmentEditor` wires them to Gradio.
"""

from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np

from .schema import BBox, Connection, ConnectionType, DiagramGraph, Endpoint, Shape, ShapeType, TextItem
from .ui_components import Components

EXTEND = "extend the picked line"
RESIZE = "resize the picked box"
JOIN = "join a text to the picked one"
KINDS = ["—", "oval", "heavy line", "thin line", "text", EXTEND, RESIZE, JOIN]  # "—": clicks pick segments, they add nothing
NOT_ADDING = KINDS[0]
BY_YOU = "you"  # the source of a segment added by hand
HISTORY = 30  # changes that can be undone
MIN_SIDE = 3.0  # page px: a box or a line is at least this big
ADD_HELP = (
    "Add a segment: choose its kind, then click two points on the picture "
    "(an oval's or a text's opposite corners, a line's two ends)"
)


# ----------------------------------------------------------------------------- the graph
def removed(g: DiagramGraph, d_index: int, ref: str) -> DiagramGraph:
    """A copy of the graph without the segment ``ref``: out of every diagram's lists and out of the
    page's shapes, lines or texts, with every reference to it dropped; the nesting worked out again."""
    from .vision.topology import compute_containment

    out = g.model_copy(deep=True)
    out.shapes = [s for s in out.shapes if s.id != ref]
    out.connections = [c for c in out.connections if c.id != ref]
    out.texts = [t for t in out.texts if t.id != ref]
    for d in out.diagrams:
        for key in ("shape_ids", "connection_ids", "text_ids"):
            d[key] = [i for i in d.get(key, []) if i != ref]
    out.drop_dangling_references()
    compute_containment(out)
    return out


def added(g: DiagramGraph, d_index: int, kind: str, a: tuple[float, float], b: tuple[float, float], words: str = "") -> tuple[DiagramGraph, str]:
    """A copy of the graph with a segment drawn by hand in diagram ``d_index``: an oval or a text in
    the box with opposite corners ``a`` and ``b``, or a heavy or thin line from ``a`` to ``b`` (page
    pixels). Returns the graph and the new segment's id. The nesting is worked out again."""
    from .prompts import bbox_polygon
    from .vision.topology import compute_containment

    out = g.model_copy(deep=True)
    d = out.diagrams[d_index]
    (ax, ay), (bx, by) = a, b
    box = BBox.from_xyxy(min(ax, bx), min(ay, by), max(max(ax, bx), min(ax, bx) + MIN_SIDE), max(max(ay, by), min(ay, by) + MIN_SIDE))
    if kind == "oval":
        new_id = out.next_id("S")
        out.shapes.append(Shape(id=new_id, type=ShapeType.ELLIPSE, bbox=box, polygon=bbox_polygon(box, ShapeType.ELLIPSE), source=[BY_YOU]))
        d.setdefault("shape_ids", []).append(new_id)
    elif kind == "text":
        new_id = out.next_id("T")
        out.texts.append(TextItem(id=new_id, text=(words or "").strip() or None, bbox=box, source=[BY_YOU]))
        d.setdefault("text_ids", []).append(new_id)
    elif kind in ("heavy line", "thin line"):
        new_id = out.next_id("C")
        ends = [(float(ax), float(ay)), (float(bx), float(by))]
        out.connections.append(Connection(
            id=new_id, type=ConnectionType.LINE, path=ends, endpoints=[Endpoint(point=p) for p in ends],
            heavy=kind == "heavy line", source=[BY_YOU],
        ))
        d.setdefault("connection_ids", []).append(new_id)
        attach_ends(out, out.connection(new_id), range(2))
    else:
        raise ValueError(f"no segment of kind {kind!r}")
    compute_containment(out)
    return out, new_id


def extended(g: DiagramGraph, ref: str, point: tuple[float, float]) -> DiagramGraph:
    """A copy of the graph with the line ``ref`` continued from its nearer end to ``point`` (page
    pixels): the point is added to that end of its path, the end moves there and is attached again
    to what it touches now. Raises ``ValueError`` when ``ref`` is not a line."""
    out = g.model_copy(deep=True)
    c = out.connection(ref)
    if c is None:
        raise ValueError(f"{ref} is not a line")
    p = (float(point[0]), float(point[1]))
    path = [tuple(q) for q in c.path] or [tuple(e.point) for e in c.endpoints]
    if not path:
        c.path, c.endpoints = [p], [Endpoint(point=p)]
        return out
    at_start = math.dist(path[0], p) < math.dist(path[-1], p)
    old_end = path[0] if at_start else path[-1]
    c.path = [p, *path] if at_start else [*path, p]
    if not c.endpoints:
        c.endpoints = [Endpoint(point=path[0]), Endpoint(point=path[-1])]
    i = min(range(len(c.endpoints)), key=lambda k: math.dist(tuple(c.endpoints[k].point), old_end))
    c.endpoints[i] = Endpoint(point=p, is_head=c.endpoints[i].is_head)
    c.attributes.pop("locked_ends", None)
    if BY_YOU not in c.source:
        c.source = [*c.source, BY_YOU]
    attach_ends(out, c, [i])
    return out


def resized(g: DiagramGraph, ref: str, a: tuple[float, float], b: tuple[float, float]) -> DiagramGraph:
    """A copy of the graph with the text or shape ``ref`` in the box with opposite corners ``a`` and
    ``b`` (a shape's outline is stretched to it); the nesting worked out again. Raises ``ValueError``
    for a line or an unknown id."""
    from .vision.topology import compute_containment

    out = g.model_copy(deep=True)
    (ax, ay), (bx, by) = a, b
    box = BBox.from_xyxy(min(ax, bx), min(ay, by), max(max(ax, bx), min(ax, bx) + MIN_SIDE), max(max(ay, by), min(ay, by) + MIN_SIDE))
    item = out.text(ref) or out.shape(ref)
    if item is None:
        raise ValueError(f"{ref} has no box to resize (pick a text or a shape)")
    if isinstance(item, Shape) and item.polygon:
        old = item.bbox
        sx, sy = box.w / max(old.w, 1e-6), box.h / max(old.h, 1e-6)
        item.polygon = [(box.x + (x - old.x) * sx, box.y + (y - old.y) * sy) for x, y in item.polygon]
    item.bbox = box
    if BY_YOU not in item.source:
        item.source = [*item.source, BY_YOU]
    compute_containment(out)
    return out


def joined(g: DiagramGraph, keep: str, other: str) -> DiagramGraph:
    """A copy of the graph where the text ``other`` is part of the text ``keep``: one box round both,
    their readings put together in reading order (left to right), ``other`` removed everywhere and
    every reference to it moved to ``keep``. Raises ``ValueError`` unless both are texts."""
    out = g.model_copy(deep=True)
    a, b = out.text(keep), out.text(other)
    if a is None or b is None or keep == other:
        raise ValueError("pick a text, then click another text of the same word")
    first, second = sorted((a, b), key=lambda t: t.bbox.x)
    words = " ".join(w for w in (first.text, second.text) if w)
    x0, y0 = min(a.bbox.x, b.bbox.x), min(a.bbox.y, b.bbox.y)
    x1, y1 = max(a.bbox.x + a.bbox.w, b.bbox.x + b.bbox.w), max(a.bbox.y + a.bbox.h, b.bbox.y + b.bbox.h)
    a.bbox, a.text = BBox.from_xyxy(x0, y0, x1, y1), words or None
    if BY_YOU not in a.source:
        a.source = [*a.source, BY_YOU]
    for c in out.connections:  # what pointed at the other box now points at the kept one
        for ep in c.endpoints:
            if ep.text_id == other:
                ep.text_id = keep
        c.label_ids = list(dict.fromkeys(keep if i == other else i for i in c.label_ids))
    for s in out.shapes:
        s.text_inside = list(dict.fromkeys(keep if i == other else i for i in s.text_inside))
        s.text_near = list(dict.fromkeys(keep if i == other else i for i in s.text_near))
    return removed(out, 0, other)


def text_at(g: DiagramGraph, d: dict, point: tuple[float, float], but: str | None = None, margin: float = 4.0) -> str | None:
    """The diagram's text whose box holds ``point`` (page pixels, ``margin`` px of slack), the smallest
    if several do, other than ``but``; lines and shapes are not looked at."""
    px, py = point
    hits = []
    for ref in d.get("text_ids", []):
        t = g.text(ref)
        if t is None or ref == but:
            continue
        b = t.bbox
        if b.x - margin <= px <= b.x + b.w + margin and b.y - margin <= py <= b.y + b.h + margin:
            hits.append((b.w * b.h, ref))
    return min(hits)[1] if hits else None


def attach_ends(g: DiagramGraph, c: Connection, which) -> None:
    """Attach the line's ends ``which`` (indices into its endpoints) to what they touch: a word, an
    oval's outline or inside, as the analysis does (with the page's pen width and letter height)."""
    from statistics import median

    from .vision.topology import _Attachments

    sw = float(g.image.stroke_width or 2.0) if g.image is not None else 2.0
    heights = [t.bbox.h for t in g.texts if t.bbox.h > 0]
    text_h = float(median(heights)) if heights else 6 * sw
    targets = _Attachments(g, sw, text_h, 3.0)
    for i in which:
        if i < len(c.endpoints):
            targets.attach(c.endpoints[i])


def diagram_egif(g: DiagramGraph, d: dict) -> str:
    """The diagram read on its own as an existential graph (EGIF); empty when it cannot be read."""
    from .config import EGConfig
    from .db.interpret import subgraph
    from .eg import interpret_with

    part = subgraph(g, d.get("shape_ids", []), d.get("text_ids", []), d.get("connection_ids", []))
    try:
        return interpret_with(part, EGConfig()).egif or ""
    except Exception:  # a diagram the interpreter cannot read: no EGIF, the correction still stands
        return ""


def to_page(d: dict, x: float, y: float) -> tuple[float, float]:
    """A click on the diagram's (enlarged) picture as a point of the page."""
    from .ui_segments import view_zoom

    k = view_zoom(d)
    x0, y0 = (max(0, int(v)) for v in d["bbox"][:2])
    return round(x / k + x0, 1), round(y / k + y0, 1)


def with_cross(image_rgb: np.ndarray, x: float, y: float) -> np.ndarray:
    """The picture with a cross where the first point of a new segment was clicked."""
    out = np.ascontiguousarray(image_rgb).copy()
    size = max(6, round(max(out.shape[:2]) / 80))
    cv2.drawMarker(out, (int(x), int(y)), (230, 0, 140), cv2.MARKER_CROSS, 2 * size, max(2, size // 3), cv2.LINE_AA)
    return out


# ----------------------------------------------------------------------------- the Gradio side
def build_segment_editor(gr) -> Components:
    """The controls under the segment list: remove, add (kind, words), undo, and what changed."""
    with gr.Group():
        remove = gr.Button("🗑 Remove the picked segment", size="sm", variant="stop")
        kind = gr.Radio(KINDS, value=NOT_ADDING, label=ADD_HELP)
        words = gr.Textbox(label="Words of a new text", max_lines=1, placeholder="e.g. man")
        undo = gr.Button("↶ Undo the last change", size="sm")
        note = gr.Markdown("")
    return Components(remove=remove, kind=kind, words=words, undo=undo, note=note, pending=gr.State(None), history=gr.State([]))


class SegmentEditor:
    """The handlers of the segment editor. ``view`` is the diagram view's :class:`DiagramSegments`."""

    def __init__(self, gr, view, editor: Components):
        """Keep Gradio, the diagram view and the editor's controls."""
        self.gr, self.view, self.ed = gr, view, editor

    def connect(self, v) -> None:
        """Wire the picture's clicks (pick a segment, or a point of a new one), Remove and Undo."""
        ed = self.ed
        picks = v.pick(*self.view.PICK)
        v.diagram_img.select(self._click_handler(), [v.shown, v.picked, ed.kind, ed.words, ed.pending, ed.history],
                             [*picks, v.shown, ed.pending, ed.history, ed.note])
        ed.remove.click(self.on_remove, [v.shown, v.picked, ed.history], [v.shown, ed.history, ed.note])
        ed.undo.click(self.on_undo, [v.shown, ed.history], [v.shown, ed.history, ed.note])
        ed.kind.change(lambda k: (None, self._kind_note(k)), ed.kind, [ed.pending, ed.note], queue=False)

    def _click_handler(self):
        """``on_click`` with the click's position on the picture (Gradio passes it as ``SelectData``)."""

        def handler(shown, pick, kind, words, pending, history, evt):
            """Forward the click's position."""
            return self.on_click(shown, pick, kind, words, pending, history, float(evt.index[0]), float(evt.index[1]))

        handler.__annotations__["evt"] = self.gr.SelectData
        return handler

    # ------------------------------------------------------------ handlers
    def on_click(self, shown, pick, kind, words, pending, history, x: float, y: float) -> tuple:
        """A click on the picture: picks the segment there when nothing is being added; otherwise the
        first click marks a point and the second adds the segment of the kind chosen."""
        skip = self.gr.skip()
        d = self.view._picked(shown, pick)
        if kind in (None, NOT_ADDING) or d is None:
            return (*self.view.on_click(shown, pick, x, y), skip, None, skip, skip)
        point = to_page(d, x, y)
        if kind == EXTEND:
            return self._extend(shown, pick, pending, history, d, point)
        if kind == RESIZE:
            return self._resize(shown, pick, pending, history, d, point, x, y)
        if kind == JOIN:
            return self._join(shown, pick, pending, history, d, x, y)
        if pending is None:
            img = with_cross(self.view._diagram(shown, pick)[0], x, y)
            return img, skip, skip, skip, skip, point, skip, f"First point at ({point[0]:.0f}, {point[1]:.0f}): click the second one."
        try:
            g, new_id = added(shown.graph, pick["diagram"], kind, tuple(pending), point, words or "")
        except ValueError as e:
            return skip, skip, skip, skip, skip, None, skip, f"Nothing added: {e}"
        what = f"Added **{new_id}** ({kind}{f' “{words.strip()}”' if kind == 'text' and (words or '').strip() else ''})"
        return (skip, skip, skip, skip, *self._changed(shown, g, d, history, what))

    def on_remove(self, shown, pick, history) -> tuple:
        """Remove the picked segment (outputs: shown, history, note)."""
        d = self.view._picked(shown, pick)
        ref = (pick or {}).get("segment")
        if d is None or not ref:
            return self.gr.skip(), history, "Pick a segment first (on the picture or in the list), then remove it."
        g = removed(shown.graph, pick["diagram"], ref)
        shown_now, _, history, note = self._changed(shown, g, d, history, f"Removed **{ref}**")
        return shown_now, history, note

    def on_undo(self, shown, history) -> tuple:
        """Go back one change (outputs: shown, history, note)."""
        history = list(history or [])
        if shown is None or not history:
            return self.gr.skip(), history, "Nothing to undo."
        g = history.pop()
        return replace(shown, graph=g), history, "Undone: the segments are back as they were before the last change."

    # ------------------------------------------------------------ helpers
    def _extend(self, shown, pick, pending, history, d: dict, point) -> tuple:
        """A click while extending a line: continue the line being extended to the point. The line is
        the one picked when the first click came; it is kept in ``pending`` across the clicks, since
        every change redraws the diagram with nothing picked."""
        skip = self.gr.skip()
        ref = pending.get("line") if isinstance(pending, dict) else (pick or {}).get("segment")
        if not ref or shown.graph.connection(ref) is None:
            return skip, skip, skip, skip, skip, None, skip, "Pick the line to extend first (on the picture or in the list), then click where it goes on."
        g = extended(shown.graph, ref, point)
        shown_now, _, history, note = self._changed(shown, g, d, history, f"Extended **{ref}** to ({point[0]:.0f}, {point[1]:.0f})")
        return skip, skip, skip, skip, shown_now, {"line": ref}, history, note + " Click again to go on; choose “—” when done."

    def _resize(self, shown, pick, pending, history, d: dict, point, x: float, y: float) -> tuple:
        """A click while resizing: the first marks a corner (the box picked then is kept in
        ``pending``), the second gives the opposite corner and resizes the box."""
        skip = self.gr.skip()
        held = pending if isinstance(pending, dict) and "box" in pending else {"box": (pick or {}).get("segment")}
        ref = held.get("box")
        if not ref or (shown.graph.text(ref) is None and shown.graph.shape(ref) is None):
            return skip, skip, skip, skip, skip, None, skip, "Pick the text or shape to resize first (on the picture or in the list)."
        if "corner" not in held:
            img = with_cross(self.view._diagram(shown, pick)[0], x, y)
            return img, skip, skip, skip, skip, {"box": ref, "corner": point}, skip, f"First corner of **{ref}** marked: click the opposite one."
        g = resized(shown.graph, ref, tuple(held["corner"]), point)
        shown_now, _, history, note = self._changed(shown, g, d, history, f"Resized **{ref}**")
        return skip, skip, skip, skip, shown_now, None, history, note

    def _join(self, shown, pick, pending, history, d: dict, x: float, y: float) -> tuple:
        """A click while joining: the text clicked joins the text picked first (kept in ``pending``,
        so several boxes can be joined one after the other)."""
        skip = self.gr.skip()
        keep = pending.get("text") if isinstance(pending, dict) and "text" in pending else (pick or {}).get("segment")
        if not keep or shown.graph.text(keep) is None:
            return skip, skip, skip, skip, skip, None, skip, "Pick the text to keep first (on the picture or in the list), then click the box to join to it."
        other = text_at(shown.graph, d, to_page(d, x, y), but=keep)
        if not other:
            return skip, skip, skip, skip, skip, {"text": keep}, skip, f"Click another text box to join to **{keep}**."
        g = joined(shown.graph, keep, other)
        shown_now, _, history, note = self._changed(shown, g, d, history, f"Joined **{other}** to **{keep}**")
        return skip, skip, skip, skip, shown_now, {"text": keep}, history, note + " Click another box to join it too; choose “—” when done."

    def _changed(self, shown, g: DiagramGraph, d: dict, history, what: str) -> tuple:
        """After a change: the analysis with the new graph (the page is read again with it), the
        graph before kept for undo, no point pending, and a note with the diagram's new EGIF."""
        history = [*list(history or [])[-(HISTORY - 1):], shown.graph]
        now = next((x for x in g.diagrams if x.get("id") == d.get("id")), d)
        egif = diagram_egif(g, now)
        note = f"{what}. {d['id']} now reads as: `{egif}`" if egif else f"{what}. {d['id']} has nothing to read as an existential graph now."
        return replace(shown, graph=g), None, history, note

    @staticmethod
    def _kind_note(kind: str) -> str:
        """What to do after choosing a kind to add."""
        if kind in (None, NOT_ADDING):
            return ""
        if kind == EXTEND:
            return ("Extending the **picked line**: click along its missing part; each click continues it from its nearer "
                    "end. Choose “—” to pick segments again.")
        if kind == RESIZE:
            return "Resizing the **picked** text or shape: click its two new opposite corners on the picture."
        if kind == JOIN:
            return "Joining texts: click each other box of the **picked** text's word; each becomes part of it."
        how = "its two opposite corners" if kind in ("oval", "text") else "its two ends"
        return f"Adding a **{kind}**: click {how} on the picture. Choose “—” to pick segments again."
