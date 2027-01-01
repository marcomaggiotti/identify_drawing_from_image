"""Correcting a diagram in the Diagrams tab, with one editor, and reusing it.

The diagram's elements (ovals, heavy and thin lines, text boxes with their words) are edited on the
React pad (:mod:`drawing_identifier.ui_element_pad`): click one to see and change its values, drag
it, drag a handle to resize it, draw new ones (lines freehand), delete, undo. The same edited
diagram then serves three purposes, each in its own named section of the tab:

- **✔ Apply the corrections to the analysis** writes the pad's elements back into the diagram's
  segments (:func:`graph_from_draft`): an element left as the app found it keeps its segment as it
  was (outline, branches, what its ends touch); a changed one is updated; a new one gets the next free
  id; a deleted one is removed. Line ends are attached again to what they touch, the nesting is worked
  out again and the diagram is read again, so its picture, segment list, values and EGIF follow.
  **↶ Undo the last apply** goes back.
- **Save as a test case** (the test-case fields).
- **Reuse it to fine-tune the models**: **➕ Add to the training set** and **⬇ Prepare the training
  sample (.zip)** apply the corrections, then save the diagram in the training layout
  (:mod:`drawing_identifier.training_samples`).

The graph function is plain Python, tested without a browser; :class:`DiagramCorrections` wires it.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from .eg import diagram_egif
from .schema import BBox, Connection, ConnectionType, DiagramGraph, Endpoint, Shape, ShapeType, TextItem
from .ui_components import Components

BY_YOU = "you"  # the source of a segment drawn or changed by hand
HISTORY = 20  # applies that can be undone
SAME = 1.5  # file px: an element this close to what the app found is unchanged


# ----------------------------------------------------------------------------- the graph
IDS = ("shape_ids", "connection_ids", "text_ids")


def graph_from_draft(g: DiagramGraph, d_index: int, elements) -> DiagramGraph:
    """A copy of the graph with diagram ``d_index``'s segments as the editor's ``elements`` (in the
    image file's pixels, as the pad shows them) say.

    Each element named after a segment of the app (its ``source``, e.g. ``S1 ellipse``, ``C22``,
    ``T84``) keeps that id: unchanged, the segment is kept as it was; changed, its box, path or words
    are updated. An element without a source is a new segment with the next free id. A segment the
    pad showed whose element is gone is removed; the segments the pad does not show (scribbles, lines
    without two ends) are kept. Ends of new or changed lines are attached again, the nesting worked out."""
    from .vision.topology import compute_containment

    out = g.model_copy(deep=True)
    d = out.diagrams[d_index]
    corrected = _Corrections(out)
    segments = [corrected.segment(e) for e in elements]
    _replace_segments(out, d, segments)
    out.drop_dangling_references()
    compute_containment(out)
    _attach_line_ends(out, [c for c in corrected.moved_lines if out.connection(c.id) is not None])
    return out


class _Corrections:
    """What each element of the pad becomes in the graph: the app's segment as it was when the
    element is unchanged, the segment updated when it was changed, a new segment otherwise.
    Elements are in the file's pixels, segments on the working page (:class:`PageTransform`)."""

    def __init__(self, g: DiagramGraph):
        """The graph the segments are taken from and new ids given in."""
        from .evaluation import PageTransform

        self.g = g
        self.page = PageTransform.of_image(g.image)
        self.moved_lines: list[Connection] = []  # new or changed lines: their ends are attached again

    def segment(self, e) -> Shape | TextItem | Connection:
        """The segment the element stands for."""
        ref = (e.source or "").split(" ")[0]
        if e.is_oval:
            return self._shape(e, self.g.shape(ref) if ref.startswith("S") else None)
        if e.is_text:
            return self._text(e, self.g.text(ref) if ref.startswith("T") else None)
        return self._line(e, self.g.connection(ref) if ref.startswith("C") else None)

    def _shape(self, e, old: Shape | None) -> Shape:
        """The oval: the app's shape when its box did not move, else moved (see :func:`_shape_of`)."""
        from .testcases.found import found_shape

        if old is not None and _near(found_shape(old, self.page).bbox, [*e.a, *e.b]):
            return old
        return _shape_of(self.g, e, old, self.page.to_page)

    def _text(self, e, old: TextItem | None) -> TextItem:
        """The text: the app's text when neither its box nor its words changed, else updated."""
        from .testcases.found import found_text

        if old is not None and _near(found_text(old, self.page).bbox, [*e.a, *e.b]) and (old.text or "") == e.text:
            return old
        return _text_of(self.g, e, old, self.page.to_page)

    def _line(self, e, old: Connection | None) -> Connection:
        """The line: the app's line when it was not redrawn and its ends and weight are the same,
        else the line as drawn (remembered, so its ends are attached again)."""
        from .testcases.found import found_line

        found = found_line(old, self.page) if old is not None else None
        if (found is not None and not e.path and _near([*found.a, *found.b], [*e.a, *e.b])
                and (e.kind == "line" or found.heavy == (e.kind == "heavy"))):
            return old
        c = _line_of(self.g, e, old, self.page.to_page)
        self.moved_lines.append(c)
        return c


def _replace_segments(g: DiagramGraph, d: dict, segments: list) -> None:
    """Make ``segments`` the diagram's segments, in place: the ones the pad showed are replaced
    (those not among ``segments`` are removed from the graph and from every diagram), the ones it
    did not show stay, and new ones are added after the page's own."""
    shown = _ids_on_pad(g, d)
    kept = {k: [i for i in d.get(k, []) if i not in shown] for k in IDS}
    drop = shown - {x.id for x in segments}
    new = {x.id: x for x in segments}
    by_kind = {k: [x for x in segments if _kind(x) == k] for k in IDS}
    g.shapes = _merged(g.shapes, drop, new, by_kind["shape_ids"])
    g.connections = _merged(g.connections, drop, new, by_kind["connection_ids"])
    g.texts = _merged(g.texts, drop, new, by_kind["text_ids"])
    for k in IDS:
        d[k] = kept[k] + [x.id for x in by_kind[k]]
    for other in g.diagrams:  # a removed segment is gone from every diagram
        if other is not d:
            for k in IDS:
                other[k] = [i for i in other.get(k, []) if i not in drop]


def _merged(items: list, drop: set[str], new: dict, added: list) -> list:
    """The page's items with the dropped ones left out and the changed ones replaced, in their
    places; then the new ones (``new`` is emptied of the ids already placed)."""
    placed = [new.pop(x.id, x) for x in items if x.id not in drop]
    return placed + [x for x in added if x.id in new]


def _kind(segment) -> str:
    """Which list of a diagram names the segment."""
    return "shape_ids" if isinstance(segment, Shape) else "text_ids" if isinstance(segment, TextItem) else "connection_ids"


def _ids_on_pad(g: DiagramGraph, d: dict) -> set[str]:
    """The diagram's segments the pad shows (as :func:`~drawing_identifier.testcases.found.found_diagrams`
    lists them): its shapes but scribbles, its lines with two ends, all its texts."""
    shapes = {i for i in d.get("shape_ids", []) if (s := g.shape(i)) is not None and s.type.value != "scribble"}
    lines = {i for i in d.get("connection_ids", []) if (c := g.connection(i)) is not None and len(list(c.path) or c.endpoints) >= 2}
    return shapes | lines | set(d.get("text_ids", []))


def _near(a, b) -> bool:
    """Whether two lists of coordinates are the same within :data:`SAME` px."""
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= SAME for x, y in zip(a, b))


def _box(e, to_page) -> BBox:
    """An element's box (file pixels) on the working page."""
    pts = [to_page(p) for p in ((e.a[0], e.a[1]), (e.b[0], e.b[1]), (e.a[0], e.b[1]), (e.b[0], e.a[1]))]
    return BBox.from_points(pts)


def _by_you(item) -> Any:
    """The segment marked as drawn or changed by hand."""
    if BY_YOU not in item.source:
        item.source = [*item.source, BY_YOU]
    return item


def _shape_of(g: DiagramGraph, e, old: Shape | None, to_page) -> Shape:
    """The oval element as a shape: the app's shape moved to the new box (its outline stretched), or
    a new ellipse."""
    from .prompts import bbox_polygon

    box = _box(e, to_page)
    if old is None:
        return _by_you(Shape(id=g.next_id("S"), type=ShapeType.ELLIPSE, bbox=box, polygon=bbox_polygon(box, ShapeType.ELLIPSE)))
    s = old.model_copy(deep=True)
    if s.polygon:
        sx, sy = box.w / max(s.bbox.w, 1e-6), box.h / max(s.bbox.h, 1e-6)
        s.polygon = [(box.x + (x - s.bbox.x) * sx, box.y + (y - s.bbox.y) * sy) for x, y in s.polygon]
    else:
        s.polygon = bbox_polygon(box, s.type if s.type != ShapeType.UNKNOWN else ShapeType.ELLIPSE)
    s.bbox = box
    return _by_you(s)


def _text_of(g: DiagramGraph, e, old: TextItem | None, to_page) -> TextItem:
    """The text element as a text: the app's text with the new box and words, or a new text."""
    box, words = _box(e, to_page), (e.text or "").strip() or None
    if old is None:
        return _by_you(TextItem(id=g.next_id("T"), text=words, bbox=box))
    return _by_you(old.model_copy(update={"bbox": box, "text": words}, deep=True))


def _line_of(g: DiagramGraph, e, old: Connection | None, to_page) -> Connection:
    """The line element as a connection along its path (or straight from ``a`` to ``b``), heavy or
    thin as drawn; the app's line keeps its id and kind."""
    pts = [to_page(p) for p in (e.path or [e.a, e.b])]
    heavy = (e.kind == "heavy") if e.kind in ("heavy", "thin") else bool(old and old.heavy)
    ends = [Endpoint(point=pts[0]), Endpoint(point=pts[-1])]
    if old is None:
        return _by_you(Connection(id=g.next_id("C"), type=ConnectionType.LINE, path=pts, endpoints=ends, heavy=heavy))
    c = old.model_copy(deep=True)
    c.path, c.endpoints, c.heavy = pts, ends, heavy
    c.attributes.pop("locked_ends", None)
    return _by_you(c)


def _attach_line_ends(g: DiagramGraph, lines: list[Connection]) -> None:
    """Attach both ends of each line to what they touch: a word, an oval's outline or inside, as
    the analysis does (with the page's pen width and letter height)."""
    from statistics import median

    from .vision.topology import attach_endpoints

    if not lines:
        return
    sw = float(g.image.stroke_width or 2.0) if g.image is not None else 2.0
    heights = [t.bbox.h for t in g.texts if t.bbox.h > 0]
    letter = float(median(heights)) if heights else 6 * sw
    attach_endpoints(g, [ep for c in lines for ep in g.connection(c.id).endpoints], sw, letter)


# ----------------------------------------------------------------------------- the Gradio side
def build_apply_row(gr) -> Components:
    """Under the editor: apply its corrections to the analysis, and undo that."""
    with gr.Row():
        apply = gr.Button("✔ Apply the corrections to the analysis", variant="primary", scale=2)
        undo = gr.Button("↶ Undo the last apply", scale=1)
    note = gr.Markdown("")
    return Components(apply=apply, undo=undo, note=note, history=gr.State([]))


def build_training_section(gr) -> Components:
    """The section that saves the corrected diagram as a training sample."""
    from .training_samples import DEFAULT_FOLDER

    gr.Markdown(
        "The diagram as corrected (the editor's corrections are applied first), saved for fine-tuning: its picture, "
        "its full segmentation (JSON), YOLO labels and a chat record for `drawid finetune-vlm --data <folder>`."
    )
    with gr.Row():
        folder = gr.Textbox(DEFAULT_FOLDER, label="Training folder (on this computer)", max_lines=1, scale=3)
        add = gr.Button("➕ Add to the training set", variant="primary", scale=1)
        zip_btn = gr.Button("⬇ Prepare the training sample (.zip)", scale=1)
    file = gr.DownloadButton("⬇ Download the sample", visible=False, size="sm")
    note = gr.Markdown("")
    return Components(folder=folder, add=add, zip_btn=zip_btn, file=file, note=note)


class DiagramCorrections:
    """The handlers of Apply / Undo and of the training section. ``case`` is the test-case form
    (:class:`~drawing_identifier.ui_diagram_case.DiagramToCase`), whose editor holds the draft."""

    def __init__(self, gr, case, apply_row: Components, training: Components):
        """Keep Gradio, the form and the two rows of controls."""
        self.gr, self.case, self.row, self.train = gr, case, apply_row, training

    def connect(self, v) -> None:
        """Wire the buttons; they read the picked diagram and the editor's draft and pad."""
        ed, row, tr = self.case.editor, self.row, self.train
        inputs = [v.shown, v.picked, ed.draft, ed.pad, row.history]
        turn = ed.in_turn  # in turn with every other event that reads the draft, so each reads the latest one
        row.apply.click(self.on_apply, inputs, [v.shown, row.history, row.note], **turn(row.note))
        row.undo.click(self.on_undo, [v.shown, row.history], [v.shown, row.history, row.note], **turn(row.note))
        tr.add.click(self.on_add, [*inputs, tr.folder], [v.shown, row.history, tr.note], **turn(tr.note))
        tr.zip_btn.click(self.on_zip, inputs, [v.shown, row.history, tr.file, tr.note], **turn(tr.note))

    # ------------------------------------------------------------ handlers
    def on_apply(self, shown, picked, draft, value, history) -> tuple:
        """Write the editor's elements into the analysis (outputs: shown, history, note)."""
        done = self._applied(shown, picked, draft, value, history)
        if isinstance(done, str):
            return self.gr.skip(), history, done
        return done

    def on_undo(self, shown, history) -> tuple:
        """Go back to the analysis before the last apply (outputs: shown, history, note)."""
        history = list(history or [])
        if shown is None or not history:
            return self.gr.skip(), history, "Nothing to undo."
        return replace(shown, graph=history.pop()), history, "Undone: the diagram is back as it was before the last apply."

    def on_add(self, shown, picked, draft, value, history, folder) -> tuple:
        """Apply, then add the diagram to the training folder (outputs: shown, history, note)."""
        from .training_samples import DEFAULT_FOLDER, add_to_folder

        done = self._applied(shown, picked, draft, value, history)
        if isinstance(done, str):
            return self.gr.skip(), history, done
        shown_now, history, _ = done
        files, name = self._sample(shown_now, picked)
        root, n = add_to_folder(files, (folder or "").strip() or DEFAULT_FOLDER)
        return shown_now, history, (f"Added **{name}** to `{root}` ({n} sample(s) in `vlm_train.jsonl`). "
                                    f"Fine-tune with `drawid finetune-vlm --data {root}`.")

    def on_zip(self, shown, picked, draft, value, history) -> tuple:
        """Apply, then offer the diagram's sample as a ZIP (outputs: shown, history, file, note)."""
        from .training_samples import zipped
        from .ui_downloads import FOLDER

        done = self._applied(shown, picked, draft, value, history)
        if isinstance(done, str):
            return self.gr.skip(), history, self.gr.update(visible=False), done
        shown_now, history, _ = done
        files, name = self._sample(shown_now, picked)
        path = Path(FOLDER) / f"{name}_training.zip"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(zipped(files))
        return shown_now, history, self.gr.update(value=str(path), visible=True), f"**{name}** is ready: click *Download the sample*."

    # ------------------------------------------------------------ helpers
    def _applied(self, shown, picked, draft, value, history):
        """The analysis with the editor's corrections, the history and a note; or why not (a string)."""
        if shown is None or picked is None or not 0 <= picked.get("diagram", -1) < len(shown.graph.diagrams):
            return "Pick a diagram first (click its thumbnail)."
        if draft is None:
            return "The editor has no diagram yet: open one with its thumbnail (the page's file must be known)."
        draft = draft.absorb(value)
        d = shown.graph.diagrams[picked["diagram"]]
        if draft.title and draft.title != d.get("id"):
            return f"The editor shows {draft.title}, not {d['id']}: open {d['id']} with its thumbnail first."
        g = graph_from_draft(shown.graph, picked["diagram"], draft.elements)
        history = [*list(history or [])[-(HISTORY - 1):], shown.graph]
        egif = diagram_egif(g, g.diagrams[picked["diagram"]])
        note = f"Applied to **{d['id']}**: " + (f"it now reads as `{egif}`." if egif else "it has nothing to read as an existential graph.")
        return replace(shown, graph=g), history, note

    @staticmethod
    def _sample(shown, picked) -> tuple[dict[str, bytes], str]:
        """The training sample of the picked diagram, and its name."""
        from .training_samples import sample_files, sample_name

        d = shown.graph.diagrams[picked["diagram"]]
        files = sample_files(shown.graph, d, shown.picture(d), shown.page_path, diagram_egif(shown.graph, d))
        return files, sample_name(shown.page_path, d.get("id", "D"))
