"""The Analyse tab's Diagrams view: turn the picked diagrams into a test case, one at a time.

Under the picked diagram an accordion, *Add this diagram to a test case*, holds a form filled
with what the app found in that diagram: its words, its EGIF, and the element editor
(:mod:`drawing_identifier.ui_element_editor`). The editor shows the diagram enlarged and turned
upright as the analysis turned the page (⟲ / ⟳ turn it further), the app's lines and ovals drawn
over it, and beside it the list of those elements (``O1 · oval · the app's S1 ellipse``). The
person corrects them on the pad: clicks one to see its values and types new ones, drags it, resizes it,
draws new ones by hand with the red, blue or green pen, deletes them; corrects the words, picks a test case (or types a new name, which creates the case from this page) and presses
**Add to the test case**. Nothing is typed as coordinates.

Each diagram keeps its changes: picking another diagram in the gallery keeps the one being edited
as it is (its elements and the form's fields), and picking it again brings it back. A turn chosen
for one diagram is used for the others, and saved with the case. The diagram's box is the app's
box; adding the same diagram again replaces its mark instead of making a second one. The case is
then in the Test cases tab, where it can be edited again and run (:mod:`drawing_identifier.ui_testcases`).

One event opens a diagram everywhere: its picture and segments above
(:meth:`~drawing_identifier.ui_diagram_view.DiagramSegments.open`) and this form, so they never show
two different diagrams. The page is read several times in one analysis (while it runs, at its end, at
every step clicked), and the app may then find other diagrams, or number them and their shapes
anew: the diagram that is open stays open, with what the person changed, and everything else in the
form is as the app reads it now (:meth:`DiagramToCase.on_reading`).

The browser sends the form as it shows it, which may be a moment behind (another diagram was opened,
or the page read again, since). So the form carries what it was filled with (``case_form``), and
fields that came from an earlier form are never taken for changes to the diagram now open; the
drawing pad does the same with its version.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any

from .config import load_config
from .testcases.legend import LEGEND, describe
from .testcases.editor import Draft, Drafts, Element, as_drafts, at_place, oval_element, page_image, text_element
from .testcases import ExpectedDiagram, ExpectedOval, ExpectedText, FoundDiagram, TestCase, TestCaseStore, found_diagrams, safe_name
from .ui_diagram_view import DiagramSegments
from .ui_element_editor import ElementEditor

HELP = (
    "The editor starts with what the app found in this diagram, shown upright (⟲ / ⟳ under it turn it if it is not). "
    "**Correct it to what is really drawn**: click an element (on the picture or in the list beside it) to see its values and "
    "type new ones, drag it to move it, drag its handles to resize it, choose a pen and draw new ones by hand (lines freehand), "
    "Delete removes it, Ctrl+Z undoes: " + LEGEND + ". A word found as two boxes: resize one round the whole word, delete "
    "the other. Each diagram keeps your changes while you go from one to another in the gallery. Then **apply** them to the "
    "analysis, **save** the diagram as a test case, or **add** it to the training set (the sections below)."
)
CASE_HELP = (
    "The test case expects exactly what the editor above holds, with the words and EGIF typed here. Roughly is enough: an "
    "app line counts when both its ends are close to yours, an app shape counts as your oval when their boxes overlap by half."
)
FIELDS = ("label", "words", "egif")  # the form's fields kept with each diagram's drawing
N_OUTPUTS = 1 + len(FIELDS) + 1 + len(ElementEditor.OUTPUTS) + 2  # the case list, the fields, what they were filled with, the editor, the drafts, the message


class DiagramToCase:
    """Lays out the form and handles it. ``gr`` is the Gradio module, ``config_path`` the config
    file (re-read at every use, so the cases folder follows ``testcases.root``)."""

    def __init__(self, gr, config_path: str | None = None):
        """Keep Gradio and the config path; the element editor is laid out with the form."""
        self.gr, self.config_path = gr, config_path
        self.editor = ElementEditor(gr, "diagram-case")

    # ------------------------------------------------------------ layout and wiring
    def layout_editor(self, v: Any) -> None:
        """The editor of the picked diagram (the React pad and its element list), in the result
        views ``v``: the one place where a diagram is corrected."""
        self.gr.Markdown(HELP)
        self.editor.layout("The diagram's elements: click one to see and change its values, drag it, or draw new ones", height=520)
        v.case_drafts = self.gr.State(None)  # the diagrams moved away from, with their changes

    def layout_fields(self, v: Any) -> None:
        """The test-case fields and the Add button (the elements are the editor's)."""
        gr = self.gr
        with gr.Accordion("Save the corrected diagram in a test case", open=False):
            gr.Markdown(CASE_HELP)
            with gr.Row():
                v.case_name = gr.Dropdown(
                    self._store().names(), value=None, allow_custom_value=True, scale=3,
                    label="Test case: pick one, or type a new name to create it from this page",
                )
                v.case_label = gr.Textbox(label="Label in the case", max_lines=1, scale=1)
            v.case_words = gr.Textbox(label="Expected words (what is written in the diagram)", max_lines=3)
            v.case_egif = gr.Textbox(label="Expected EGIF (optional; leave empty not to check it)", max_lines=3)
            v.case_form = gr.Textbox(visible=False)  # what the three fields were filled with (_filled_with)
            v.case_add = gr.Button("Add to the test case", variant="primary")
            v.case_msg = gr.Markdown("")

    def outputs(self, v: Any) -> list:
        """What every handler of the form sets: the case list, the three fields and what they are
        filled with, the editor, the kept drafts and the message (the order of the handlers' results)."""
        return [v.case_name, v.case_label, v.case_words, v.case_egif, v.case_form, *self.editor.outputs(), v.case_drafts, v.case_msg]

    def connect(self, v: Any, view: DiagramSegments) -> None:
        """Wire the editor; open a diagram, in ``view`` (its picture and segments) and in the form
        together, when its thumbnail is clicked and when the page was read; wire the Add button."""
        ed = self.editor
        ed.connect()
        form = [v.case_drafts, ed.draft, ed.pad, v.case_label, v.case_words, v.case_egif, v.case_form]
        opened = [*v.pick(*view.OPEN), *self.outputs(v)]
        inputs = [v.shown, v.picked, *form]
        # a second thumbnail clicked before the first one is shown: the last click counts
        v.diagrams_gal.select(self._gallery_handler(view), inputs, opened, **ed.in_turn(v.diagram_img, ed.info, trigger_mode="always_last"))
        v.shown.change(self._reading_handler(view), inputs, opened, **ed.in_turn(show_progress="hidden"))
        v.case_add.click(lambda name, *values: self.on_add(name, CaseForm.of(*values)), [v.case_name, *form], self.outputs(v), **ed.in_turn())

    def _gallery_handler(self, view: DiagramSegments):
        """A thumbnail was clicked: open its diagram in the view and in the form (Gradio passes the
        thumbnail's index to an argument annotated ``SelectData``)."""

        def handler(shown, picked, *values_and_evt):
            """Open the thumbnail's diagram; the gallery marks it on its own."""
            *values, evt = values_and_evt
            _, *views = view.open(shown, int(evt.index), picked)
            return (self.gr.update(), *views, *self.on_pick(shown, CaseForm.of(*values), int(evt.index)))

        handler.__annotations__["evt"] = self.gr.SelectData
        return handler

    def _reading_handler(self, view: DiagramSegments):
        """The page was read: open a diagram in the view and in the form."""

        def handler(shown, picked, *values):
            """Open the diagram :meth:`on_reading` chooses."""
            index, outputs = self.on_reading(shown, CaseForm.of(*values))
            return (*view.open(shown, index, picked), *outputs)

        return handler

    # ------------------------------------------------------------ handlers
    def on_reading(self, shown, form: "CaseForm") -> tuple[int, tuple]:
        """The page was read. Returns the diagram to open and the form's outputs for it.

        The first reading of an analysis drops the drafts of the analysis before and opens the first
        diagram. At a later one the diagram that is open stays open (found again by its place on the
        page), and every diagram keeps what the person changed.
        """
        run = getattr(shown, "run", "")
        if form.drafts.run != run:  # another analysis: its drafts start again
            form = replace(form, drafts=Drafts(run=run), draft=None)
        kept = form.kept()
        now = self.drafts_of(shown, kept.rotation)
        kept, lost = kept.read_again(now)
        if lost:
            self.gr.Warning(f"The app no longer finds {', '.join(lost)}: what you changed there was dropped.")
        draft = form.draft
        there = at_place(draft.bbox, now) if draft is not None else None
        new = there or (now[0] if now else None)
        if new is None:
            return 0, self._form(None, kept, "")
        new = kept.get(new.key) or new
        on_screen = draft.with_fields(form.fields()) if form.is_current() else None
        return int(new.key), self._form(new, kept, self._opened(new, kept, shown.running), on_screen)

    def on_pick(self, shown, form: "CaseForm", index: int) -> tuple:
        """A diagram was picked in the gallery. The one being edited is kept with its changes (what
        was done on the pad and the form's fields included); the picked one opens as it was left,
        or as the app read it, shown with the last turn chosen."""
        drafts = form.kept()
        new = drafts.get(str(index)) or self.draft_of(shown, index, drafts.rotation)
        return self._form(new, drafts, self._opened(new, drafts, getattr(shown, "running", False)))

    def on_add(self, case_name, form: "CaseForm") -> tuple:
        """Add the diagram being edited to the case (creating the case from its page when the name
        is new), with the elements of the editor (what was just drawn on the pad included) and the
        turn it is shown with.

        Returns the form's outputs, the case chosen in the list. Refuses, with a warning, a case
        made from another page (its image size differs).
        """
        if form.draft is None:
            return self._refused("Run an analysis and pick a diagram first.")
        if not form.is_current():  # never save what the person has not seen
            return self._refused("The form was being filled again at that moment: check it, then press Add once more.")
        draft = form.draft.absorb(form.pad)
        try:
            name = safe_name(case_name or "")
            store, created = self._case_for(name, draft.image)
        except (ValueError, FileNotFoundError) as e:
            return self._refused(str(e))
        draft, case = _saved(store, name, draft, form.fields())
        drafts = form.drafts.put(draft).turned(draft.rotation)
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
    def drafts_of(self, shown, rotation: int | None = None) -> list[Draft]:
        """The analysis's diagrams as the app read them: each with its ovals (named as the app named
        them, e.g. ``S1 ellipse``) and lines in the image file's pixels, its words and EGIF in the
        form's fields, shown turned as the analysis turned the page (or by ``rotation``). None when
        the page's file is not known."""
        path = getattr(shown, "page_path", None)
        if not path:
            return []
        turn = rotation if rotation is not None else int(getattr(shown.graph.image, "rotation", 0) or 0)
        found = found_diagrams(shown.graph, load_config(self.config_path))
        return [_draft(str(i), str(path), f, turn) for i, f in enumerate(found)]

    def draft_of(self, shown, index: int, rotation: int | None = None) -> Draft | None:
        """Diagram ``index`` of the analysis as the app read it (:meth:`drafts_of`), if there is one."""
        drafts = self.drafts_of(shown, rotation)
        return drafts[index] if 0 <= index < len(drafts) else None

    def _opened(self, draft: Draft | None, drafts: Drafts, running: bool) -> str:
        """The message on the diagram just opened: whose reading it shows, whether the app is still
        reading, and the other diagrams changed but not added yet."""
        if draft is None:
            return ""
        if draft.edited:
            msg = f"Opened **{draft.title}** with your changes, not added yet."
        elif draft.case:
            msg = f"Opened **{draft.title}** as you added it to **{draft.case}**."
        else:
            msg = f"Opened **{draft.title}** as the app found it: correct it, then add it."
        more = " The analysis goes on: what it still reads is filled in here, and what you change stays." if running else ""
        return msg + more + _unsaved_note(drafts, draft)

    def _form(self, draft: Draft | None, drafts: Drafts, msg: str, on_screen: Draft | None = None) -> tuple:
        """The form's outputs for ``draft``: the case list, its fields and what they are filled with,
        the editor, the drafts, a message. What the form already shows (``on_screen``, when that is
        known) is left alone, so a word being typed or a stroke being drawn is not lost."""
        fields = [draft.fields.get(k, "") if draft is not None else "" for k in FIELDS]
        editor = self.editor.show(draft)
        if on_screen is not None and draft is not None:
            fields = [self.gr.update() if new == on_screen.fields.get(k, "") else new for k, new in zip(FIELDS, fields)]
            if draft.version() == on_screen.version():
                editor = self.editor.keep(draft)
        return (self.gr.update(choices=self._store().names()), *fields, _filled_with(draft), *editor, drafts, msg)

    # ------------------------------------------------------------ helpers
    def _store(self) -> TestCaseStore:
        """The case store at the config's ``testcases.root``."""
        return TestCaseStore(load_config(self.config_path).testcases.root)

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


def _draft(key: str, page: str, f: FoundDiagram, turn: int) -> Draft:
    """The diagram ``f`` that the app found on the page file ``page``, as a draft to correct."""
    elements = [oval_element(ExpectedOval(bbox=s.bbox), source=f"{s.id} {s.type}".strip()) for s in f.shapes]
    elements += [Element(kind="heavy" if ln.heavy else "thin", a=ln.a, b=ln.b, source=ln.id) for ln in f.lines]
    elements += [text_element(ExpectedText(bbox=t.bbox, text=t.text), source=t.id) for t in f.texts]  # every text too: one element per segment
    egif = "" if "?T" in f.egif else f.egif  # a word the app could not read: the EGIF is not worth starting from
    return Draft.start(key, page, f.bbox, elements, rotation=turn, title=f.id, fields=_fields(f.id, f.text, egif))


@dataclass(frozen=True)
class CaseForm:
    """What the form holds when one of its handlers runs, in the order Gradio sends it: the drafts
    of every diagram, the diagram being edited, the pad's value (what was drawn since), the three
    fields, and what the fields were filled with (:func:`_filled_with`)."""

    drafts: Drafts
    draft: Draft | None
    pad: Any
    label: str | None
    words: str | None
    egif: str | None
    filled: str | None

    @classmethod
    def of(cls, drafts, draft, pad, label, words, egif, filled) -> "CaseForm":
        """From the values Gradio passes (the drafts' state is empty before the first change)."""
        return cls(as_drafts(drafts), draft, pad, label, words, egif, filled)

    def fields(self) -> dict[str, str]:
        """The three fields as a draft keeps them."""
        return _fields(self.label, self.words, self.egif)

    def is_current(self) -> bool:
        """Whether the fields were filled for the diagram being edited, as it is now (not for
        another diagram, nor before the page was read again)."""
        return self.draft is not None and self.filled == _filled_with(self.draft)

    def kept(self) -> Drafts:
        """The drafts with the one being edited kept: what was done on the pad taken into it, the
        fields with it (unless they come from an earlier form), and its turn used for the next diagrams."""
        if self.draft is None:
            return self.drafts
        draft = self.draft.absorb(self.pad)
        if self.is_current():
            draft = draft.with_fields(self.fields())
        return self.drafts.put(draft).turned(draft.rotation)


def _filled_with(draft: Draft | None) -> str:
    """What the form's fields are filled with for this draft: its key and the fields. The form keeps
    it unseen and sends it back with the fields, so a form filled for another diagram, or before the
    page was read again, is told from this one."""
    return "" if draft is None else json.dumps([draft.key, {k: draft.fields.get(k, "") for k in FIELDS}], ensure_ascii=False)


def _fields(label: str | None, words: str | None, egif: str | None) -> dict[str, str]:
    """The form's fields as a draft keeps them (:data:`FIELDS`), an empty field as ``""``."""
    return {"label": label or "", "words": words or "", "egif": egif or ""}


def _saved(store: TestCaseStore, name: str, draft: Draft, fields: dict[str, str]) -> tuple[Draft, TestCase]:
    """Put the draft's diagram in the case ``name``, with its elements, the form's words and EGIF
    and the turn it is shown with (replacing the diagram marked at the same place). Returns the
    draft as saved, its label the one the diagram ended with, and the case."""
    lines, ovals, texts = draft.expected()
    diagram = ExpectedDiagram(
        label=fields["label"] or draft.title, bbox=draft.bbox, egif=fields["egif"], text=fields["words"], lines=lines, ovals=ovals,
        texts=texts,
    )
    case, label = store.put_diagram(name, diagram)
    store.set_rotation(name, draft.rotation)
    return draft.saved(**{**fields, "label": label}).model_copy(update={"case": name}), case


def _unsaved_note(drafts: Drafts, draft: Draft) -> str:
    """The diagrams other than ``draft`` changed and not added yet, as a sentence that ends a
    message (empty when there are none)."""
    others = drafts.unsaved(but=draft.key)
    return " Changed and not added yet: " + ", ".join(others) + "." if others else ""
