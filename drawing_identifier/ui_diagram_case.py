"""The Analyse tab's Diagrams view: turn the picked diagrams into a test case, one at a time.

Under the picked diagram an accordion, *Add this diagram to a test case*, holds a form filled
with what the app found in that diagram: its words, its EGIF, and the element editor
(:mod:`drawing_identifier.ui_element_editor`). The editor shows the diagram enlarged and turned
upright as the analysis turned the page (⟲ / ⟳ turn it further), the app's lines and ovals drawn
over it, and beside it the list of those elements (``🟢 O1 · oval · the app's S1 ellipse``). The
person corrects them by hand on the pad (eraser, then the red, blue or green brush) or in the list
(pick an element, then change its kind, move it, resize it or delete it; or add one), corrects the
words, picks a test case (or types a new name, which creates the case from this page) and presses
**Add to the test case**. Nothing is typed as coordinates.

Each diagram keeps its changes: picking another diagram in the gallery keeps the one being edited
as it is (its elements and the form's fields), and picking it again brings it back. A turn chosen
for one diagram is used for the others, and saved with the case. The diagram's box is the app's
box; adding the same diagram again replaces its mark instead of making a second one. The case is
then in the Test cases tab, where it can be edited again and run (:mod:`drawing_identifier.ui_testcases`).
"""

from __future__ import annotations

from typing import Any

from .config import load_config
from .testcases.strokes import LEGEND, describe
from .testcases.editor import Draft, Drafts, Element, as_drafts, oval_element, page_image
from .testcases import ExpectedDiagram, ExpectedOval, TestCase, TestCaseStore, found_diagrams, safe_name
from .ui_element_editor import ElementEditor

HELP = (
    "The form starts with what the app found in this diagram, shown upright (⟲ / ⟳ under the pad turn it if it is not). "
    "**Correct it to what is really drawn**: the test case expects exactly this. In the list beside the pad, pick an "
    "element to change its kind, move it, resize it or delete it, or add one; or erase and draw by hand on the pad: "
    + LEGEND + ". Each diagram keeps your changes while you go from one to another in the gallery; **Add** saves the one "
    "shown. Roughly is enough: an app line counts when both its ends are close to yours, an app shape counts as your oval "
    "when their boxes overlap by half."
)
FIELDS = ("label", "words", "egif")  # the form's fields kept with each diagram's drawing
N_OUTPUTS = 1 + len(FIELDS) + len(ElementEditor.OUTPUTS) + 2  # the case list, the fields, the editor, the drafts and the message


class DiagramToCase:
    """Lays out the form and handles it. ``gr`` is the Gradio module, ``config_path`` the config
    file (re-read at every use, so the cases folder follows ``testcases.root``)."""

    def __init__(self, gr, config_path: str | None = None):
        """Keep Gradio and the config path; the element editor is laid out with the form."""
        self.gr, self.config_path = gr, config_path
        self.editor = ElementEditor(gr, "diagram-case")

    # ------------------------------------------------------------ layout and wiring
    def layout(self, v: Any) -> None:
        """Add the accordion to the result views ``v`` (inside the Diagrams tab)."""
        gr = self.gr
        with gr.Accordion("➕ Add this diagram to a test case", open=False):
            gr.Markdown(HELP)
            with gr.Row():
                v.case_name = gr.Dropdown(
                    self._store().names(), value=None, allow_custom_value=True, scale=3,
                    label="Test case: pick one, or type a new name to create it from this page",
                )
                v.case_label = gr.Textbox(label="Label in the case", max_lines=1, scale=1)
            v.case_words = gr.Textbox(label="Expected words (what is written in the diagram)", max_lines=3)
            v.case_egif = gr.Textbox(label="Expected EGIF (optional; leave empty not to check it)", max_lines=3)
            self.editor.layout("Expected lines and ovals: correct them in the list beside the pad, or by hand", height=520)
            v.case_drafts = gr.State(None)  # the diagrams moved away from, with their changes
            v.case_add = gr.Button("Add to the test case", variant="primary")
            v.case_msg = gr.Markdown("")

    def outputs(self, v: Any) -> list:
        """What every handler of the form sets: the case list, the three fields, the editor, the
        kept drafts and the message (the order of the handlers' results)."""
        return [v.case_name, v.case_label, v.case_words, v.case_egif, *self.editor.outputs(), v.case_drafts, v.case_msg]

    def connect(self, v: Any, analysis_event=None) -> None:
        """Wire the editor; open the diagram picked in the gallery (and, after an analysis, when
        ``analysis_event`` is given, the first one); wire the Add button."""
        ed = self.editor
        ed.connect()
        here = [v.case_drafts, ed.draft, ed.pad, v.case_label, v.case_words, v.case_egif]
        v.diagrams_gal.select(self._gallery_handler(), [v.shown, *here], self.outputs(v))
        if analysis_event is not None:
            analysis_event.then(self.after_analysis, [v.shown], self.outputs(v))
        v.case_add.click(self.on_add, [v.case_name, *here], self.outputs(v))

    def _gallery_handler(self):
        """``on_pick`` with the index of the clicked thumbnail (Gradio fills a ``SelectData`` argument)."""

        def handler(shown, drafts, draft, value, label, words, egif, evt):
            """Forward the thumbnail's index."""
            return self.on_pick(shown, drafts, draft, value, label, words, egif, int(evt.index))

        handler.__annotations__["evt"] = self.gr.SelectData
        return handler

    # ------------------------------------------------------------ handlers
    def after_analysis(self, shown) -> tuple:
        """A new analysis: the drafts of the last page are dropped and the first diagram opens, as
        the app read it."""
        draft = self.draft_of(shown, 0)
        return self._form(draft, Drafts(), self._opened(draft, Drafts()))

    def on_pick(self, shown, drafts, draft, value, label, words, egif, index: int) -> tuple:
        """A diagram was picked in the gallery. The one being edited is kept with its changes (the
        strokes on the pad and the form's fields included); the picked one opens as it was left,
        or as the app read it, shown with the last turn chosen."""
        drafts = self._kept(as_drafts(drafts), draft, value, label, words, egif)
        new = drafts.get(str(index)) or self.draft_of(shown, index, drafts.rotation)
        return self._form(new, drafts, self._opened(new, drafts))

    def on_add(self, case_name, drafts, draft, value, label, words, egif) -> tuple:
        """Add the diagram being edited to the case (creating the case from its page when the name
        is new), with the elements of the editor (what was just drawn on the pad included) and the
        turn it is shown with.

        Returns the form's outputs, the case chosen in the list. Refuses, with a warning, a case
        made from another page (its image size differs).
        """
        if draft is None:
            return self._refused("Run an analysis and pick a diagram first.")
        draft = draft.absorb(value)
        try:
            name = safe_name(case_name or "")
            store, created = self._case_for(name, draft.image)
        except (ValueError, FileNotFoundError) as e:
            return self._refused(str(e))
        draft, case = _saved(store, name, draft, _fields(label, words, egif))
        drafts = as_drafts(drafts).put(draft).turned(draft.rotation)
        how = "Created the test case" if created else "Added to"
        msg = (
            f"{how} **{name}**: diagram **{draft.fields['label']}** with {describe(*draft.expected())} "
            f"({len(case.diagrams)} diagram(s) in the case). Open the **Test cases** tab to run it."
        )
        return (self.gr.update(choices=store.names(), value=name), *self._form(draft, drafts, msg + _unsaved_note(drafts, draft))[1:])

    def _refused(self, warning: str) -> tuple:
        """A warning, and every output of the form left as it is."""
        self.gr.Warning(warning)
        return tuple(self.gr.update() for _ in range(N_OUTPUTS))

    # ------------------------------------------------------------ drafts
    def draft_of(self, shown, index: int, rotation: int | None = None) -> Draft | None:
        """Diagram ``index`` of the analysis as the app read it: its ovals (named as the app named
        them, e.g. ``S1 ellipse``) and lines in the image file's pixels, its words and EGIF in the
        form's fields, shown turned as the analysis turned the page (or by ``rotation``). ``None``
        when there is no such diagram or the page's file is not known."""
        found = self._found(shown)
        path = getattr(shown, "page_path", None)
        if not path or not 0 <= index < len(found):
            return None
        f = found[index]
        elements = [oval_element(ExpectedOval(bbox=s.bbox), source=f"{s.id} {s.type}".strip()) for s in f.shapes]
        elements += [Element(kind="heavy" if ln.heavy else "thin", a=ln.a, b=ln.b, source=ln.id) for ln in f.lines]
        turn = rotation if rotation is not None else int(getattr(shown.graph.image, "rotation", 0) or 0)
        egif = "" if "?T" in f.egif else f.egif  # a word the app could not read: the EGIF is not worth starting from
        return Draft.start(str(index), str(path), f.bbox, elements, rotation=turn, title=f.id,
                           fields={"label": f.id, "words": f.text, "egif": egif})

    def _kept(self, drafts: Drafts, draft: Draft | None, value, label, words, egif) -> Drafts:
        """The drafts with the one being edited kept: the strokes on the pad read into it, the
        form's fields with it (a field changed by hand counts as a change), and its turn used for
        the next diagrams."""
        if draft is None:
            return drafts
        draft = draft.absorb(value)
        fields = _fields(label, words, egif)
        if fields != {k: draft.fields.get(k, "") for k in FIELDS}:
            draft = draft.model_copy(update={"fields": {**draft.fields, **fields}, "changed": True})
        return drafts.put(draft).turned(draft.rotation)

    def _opened(self, draft: Draft | None, drafts: Drafts) -> str:
        """The message on the diagram just opened: whose reading it shows, and the other diagrams
        changed but not added yet."""
        if draft is None:
            return ""
        if draft.changed:
            msg = f"Opened **{draft.title}** with your changes, not added yet."
        elif draft.case:
            msg = f"Opened **{draft.title}** as you added it to **{draft.case}**."
        else:
            msg = f"Opened **{draft.title}** as the app found it: correct it, then add it."
        return msg + _unsaved_note(drafts, draft)

    def _form(self, draft: Draft | None, drafts: Drafts, msg: str) -> tuple:
        """The form's outputs for ``draft``: the case list, its fields, the editor, the drafts, a message."""
        f = draft.fields if draft is not None else {}
        names = self.gr.update(choices=self._store().names())
        return (names, *(f.get(k, "") for k in FIELDS), *self.editor.show(draft), drafts, msg)

    # ------------------------------------------------------------ helpers
    def _store(self) -> TestCaseStore:
        """The case store at the config's ``testcases.root``."""
        return TestCaseStore(load_config(self.config_path).testcases.root)

    def _found(self, shown) -> list:
        """The analysis's diagrams in the page's pixels, with their words, EGIF and lines."""
        if shown is None:
            return []
        return found_diagrams(shown.graph, load_config(self.config_path))

    def _case_for(self, name: str, page: str | None) -> tuple[TestCaseStore, bool]:
        """The store, and whether the case ``name`` had to be created from the page file ``page``.

        An existing case must be of the same page: a case whose image has another size is refused,
        since the diagram's box and lines would land in the wrong place.
        """
        store = self._store()
        if name not in store.names():
            if not page:
                raise FileNotFoundError("The analysed page's file is not known: analyse the page again.")
            store.create(name, page)
            return store, True
        case = store.load(name)
        if page:
            h, w = page_image(page).shape[:2]
            if (w, h) != (case.width, case.height):
                raise ValueError(f"Test case {name} is another page ({case.width}×{case.height}; this one is {w}×{h}): type a new name.")
        return store, False


def _fields(label: str | None, words: str | None, egif: str | None) -> dict[str, str]:
    """The form's fields as a draft keeps them (:data:`FIELDS`), an empty field as ``""``."""
    return {"label": label or "", "words": words or "", "egif": egif or ""}


def _saved(store: TestCaseStore, name: str, draft: Draft, fields: dict[str, str]) -> tuple[Draft, TestCase]:
    """Put the draft's diagram in the case ``name``, with its elements, the form's words and EGIF
    and the turn it is shown with (replacing the diagram marked at the same place). Returns the
    draft as saved, its label the one the diagram ended with, and the case."""
    lines, ovals = draft.expected()
    diagram = ExpectedDiagram(
        label=fields["label"] or draft.title, bbox=draft.bbox, egif=fields["egif"], text=fields["words"], lines=lines, ovals=ovals,
    )
    case, label = store.put_diagram(name, diagram)
    store.set_rotation(name, draft.rotation)
    return draft.saved(**{**fields, "label": label}).model_copy(update={"case": name}), case


def _unsaved_note(drafts: Drafts, draft: Draft) -> str:
    """The diagrams other than ``draft`` changed and not added yet, as a sentence that ends a
    message (empty when there are none)."""
    others = drafts.unsaved(but=draft.key)
    return " Changed and not added yet: " + ", ".join(others) + "." if others else ""
