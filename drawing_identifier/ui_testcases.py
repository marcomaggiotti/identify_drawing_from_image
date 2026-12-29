"""Test cases tab: mark the diagrams of a page yourself, then check the analysis against them.

The person picks or creates a case, clicks two opposite corners round each diagram on the page and
marks it (optionally with its expected EGIF and words). Picking a marked diagram in the list shows
it, enlarged and upright, in the element editor (:mod:`drawing_identifier.ui_element_editor`): its
expected lines and ovals are drawn on the pad (:mod:`drawing_identifier.ui_element_pad`), listed
beside it, and corrected there: click one to see and type its values, drag it, resize it, draw new ones
by hand (red: a heavy line, blue: a thin line, green: an oval or any closed shape), delete; then saved.
Each diagram keeps its changes until they are saved or undone, even while another one is open.
⟲ / ⟳ turn a page scanned on its side; the turn is saved with the case and the page is shown with
it (clicks on it still land on the right pixels of the file). Nothing is typed as coordinates.
Diagrams also come from the Analyse tab's Diagrams view (*Add this diagram to a test case*).
**Run this case** analyses the page with the current settings (the config file and the workflow
drawn in the Workflow tab) and shows, on the page, the marked diagrams in green and the app's in
blue (orange when extra), with a table of what was found, similar, merged or missed. The cases are
plain folders (:mod:`drawing_identifier.testcases`), so ``drawid testcase run`` and the test suite
check the same cases.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import load_config
from .testcases.legend import LEGEND, describe
from .testcases.editor import Draft, Drafts, as_drafts, elements_of, page_image
from .testcases import CaseResult, ExpectedDiagram, TestCaseStore, draw_case, page_view, result_markdown, run_case, summary_markdown
from .ui_components import Components
from .ui_element_editor import ElementEditor

# How many outputs each event sets, so that a warning (``_TestCaseActions._hint``) leaves them all
# unchanged. They follow the output lists of ``_TestCaseActions.connect``, which checks the shared
# parts.
FORM = 3  # the chosen diagram's label, EGIF and words
DRAWING = len(ElementEditor.OUTPUTS) + 1  # the element editor's outputs, then the drafts kept with their changes
SHOWN = 7 + DRAWING  # a case shown: its name, the corners, the box, page, marked list, note and result, then the drawing
OUT_CREATE = 1 + SHOWN + 2  # the case list, the case shown, the new name and image cleared
OUT_DELETE = 1 + SHOWN  # the case list, then the case shown (none)
OUT_MARK = 5 + FORM + DRAWING  # the corners, box, page, marked list and note, the form, the drawing
OUT_SAVE = 2  # the page and the note
OUT_SAVE_DRAWING = 2 + DRAWING  # the page and the note, the drawing
OUT_UNMARK = 3 + DRAWING  # the page, marked list and note, the drawing
OUT_PREFILL = 3  # the page, marked list and note
OUT_RUN = 3  # the page, the result and the results kept
OUT_RUN_ALL = 4  # the summary, the results kept, the page and the result

HELP = (
    "### Test cases\n"
    "Mark the diagrams of a page **yourself**: click two opposite corners round a diagram, give it a label "
    "(and, if you like, its EGIF and words), then **Mark the selected box**. **Run** analyses the page with "
    "the current settings and the workflow of the Workflow tab, and compares: "
    "✅ found (overlap ≥ `found_iou`), 🟡 similar (right place, wrong size), 🟠 merged (cropped together with "
    "another diagram), ❌ missed, ➕ extra. Green boxes are yours, blue the app's, orange the app's extras.\n\n"
    "**Expected lines and ovals.** Pick a marked diagram in the list: it appears enlarged and upright in the "
    "drawing pad under the page, with the list of its elements beside it. On the pad, "
    "click an element (on the picture or in the list beside it) to see its values and type new ones, drag it to move it, drag its handles to resize it, choose a pen and draw new ones by hand, Delete removes it, Ctrl+Z undoes: "
    + LEGEND + ". Then **Save the drawing** (each diagram keeps "
    "its changes until you save or undo them). ⟲ / ⟳ under the pad turn a page scanned on its side, for the whole case. "
    "An app line counts when both its ends are within `line_tolerance` of yours, an app shape counts as your oval "
    "when their boxes overlap by `oval_iou`. "
    "You can also add a diagram from the Analyse tab: **Diagrams → Add this diagram to a test case**."
)


def build_testcases_tab(gr, config_path: str | None = None, workflow=None) -> Any:
    """The Test cases tab; ``workflow`` is the Workflow tab's editor, whose graph a run uses."""
    cfg = load_config(config_path)
    with gr.Tab("Test cases") as tab:
        gr.Markdown(HELP + f"\n\nCases are kept in `{cfg.testcases.root}/` (one folder each, ready to commit).")
        ui = _layout(gr, TestCaseStore(cfg.testcases.root))
        ui.workflow = workflow if workflow is not None else gr.State(None)
        _TestCaseActions(gr, config_path, ui).connect(tab)
    return tab


def _layout(gr, store: TestCaseStore) -> Components:
    """The case list and creation on the left, the clickable page in the middle, the marking form on
    the right; under them the drawing pad of the chosen diagram, then the results. ``State`` values
    keep the case, the corners clicked, the pad's view and the last results."""
    ui = Components(case=gr.State(None), points=gr.State([]), box=gr.State(None), results=gr.State({}), drafts=gr.State(None))
    with gr.Row():
        with gr.Column(scale=1):
            _cases_column(gr, store, ui)
        with gr.Column(scale=3):
            ui.page = gr.Image(label="Page: click two opposite corners round a diagram", interactive=False, height=620)
            ui.sel = gr.Markdown("Pick or create a case.")
        with gr.Column(scale=2):
            _mark_column(gr, ui)
            _run_column(gr, ui)
    with gr.Group():
        gr.Markdown("#### The expected result of the chosen diagram\n" + LEGEND)
        ui.editor = ElementEditor(gr, "testcases")
        ui.editor.layout("The chosen diagram, enlarged and upright: click a line or oval to see and change its values, drag it, or draw new ones", height=640)
        with gr.Row():
            ui.save_drawing = gr.Button("Save the drawing", variant="primary")
            ui.reset_drawing = gr.Button("Undo the changes (show what is saved)")
    with gr.Row():  # full width, so the table of results stays readable
        with gr.Column(scale=3):
            ui.result = gr.Markdown()
        with gr.Column(scale=2):
            ui.summary = gr.Markdown()
    return ui


def _cases_column(gr, store: TestCaseStore, ui: Components) -> None:
    """Pick a case, create one from an image, delete one."""
    ui.cases = gr.Dropdown(store.names(), label="Test case", value=None)
    ui.refresh = gr.Button("↻ Refresh", size="sm")
    with gr.Accordion("New case", open=not store.names()):
        ui.new_name = gr.Textbox(label="Name", placeholder="e.g. peirce-p12")
        ui.new_image = gr.File(label="Page image", file_types=["image"], type="filepath")
        ui.create = gr.Button("Create the case", variant="primary")
    ui.delete = gr.Button("Delete this case", variant="stop", size="sm")


def _mark_column(gr, ui: Components) -> None:
    """The list of marked diagrams (picking one opens it in the drawing pad), and the form that marks
    the selected box as a diagram or corrects the chosen one's EGIF and words."""
    with gr.Row():
        ui.marked = gr.Dropdown([], label="Marked diagrams (pick one to draw or correct it)", scale=3)
        ui.unmark = gr.Button("Unmark", size="sm", scale=1)
    with gr.Group():
        ui.label = gr.Textbox(label="Label (empty = next D1, D2…)", max_lines=1)
        ui.egif = gr.Textbox(label="Expected EGIF (optional)", max_lines=2)
        ui.text = gr.Textbox(label="Expected words (optional)", max_lines=2)
        with gr.Row():
            ui.mark = gr.Button("Mark the selected box", variant="primary")
            ui.save = gr.Button("Save the EGIF and words of the chosen diagram")
    ui.prefill = gr.Button("Start from the app's diagrams (then correct them)", size="sm")


def _run_column(gr, ui: Components) -> None:
    """Run one case or all of them (the results go in the row under the page)."""
    ui.no_vlm = gr.Checkbox(False, label="Without VLMs (faster: image processing only)")
    with gr.Row():
        ui.run = gr.Button("▶ Run this case", variant="primary")
        ui.run_all = gr.Button("▶▶ Run all cases")


class _TestCaseActions:
    """The tab's event handlers; each reads the case from disk, so two browser tabs stay consistent."""

    def __init__(self, gr, config_path: str | None, ui: Components):
        """Keep Gradio, the config path (re-read at every run) and the components; the element
        editor shows the chosen diagram (one is made when the components have none, for tests)."""
        self.gr, self.config_path, self.ui = gr, config_path, ui
        self.editor = getattr(ui, "editor", None) or ElementEditor(gr, "testcases")

    def connect(self, tab) -> None:
        """Wire every event of the tab to its handler."""
        ui, ed = self.ui, self.editor
        turns = ed.connect()
        in_turn, on_page = ed.in_turn(), ed.in_turn(ui.page)  # where it shows that the app is working
        last_pick = {"trigger_mode": "always_last"}  # picked again before the first pick was shown: the last counts
        drawing = [*ed.outputs(), ui.drafts]  # the editor, then the diagrams kept with their changes
        keep = [ed.draft, ed.pad, ui.drafts]  # what a handler needs to keep the open diagram's changes
        shown = [ui.case, ui.points, ui.box, ui.page, ui.marked, ui.sel, ui.result, *drawing]
        form = [ui.label, ui.egif, ui.text]
        assert (len(form), len(drawing), len(shown)) == (FORM, DRAWING, SHOWN), "the output counts at the top of this module are out of date"
        tab.select(self.on_refresh, ui.case, ui.cases)
        ui.refresh.click(self.on_refresh, ui.case, ui.cases)
        ui.cases.input(self.on_case, [ui.cases, ui.results, *keep], shown, **on_page, **last_pick)
        ui.create.click(self.on_create, [ui.new_name, ui.new_image, ui.results, *keep], [ui.cases, *shown, ui.new_name, ui.new_image], **on_page)
        ui.delete.click(self.on_delete, [ui.case, ui.drafts], [ui.cases, *shown], **on_page)
        ui.page.select(self._click_handler(), [ui.case, ui.points, ui.results], [ui.points, ui.box, ui.page, ui.sel])
        ui.mark.click(self.on_mark, [ui.case, ui.box, *form, ui.results, *keep], [ui.points, ui.box, ui.page, ui.marked, ui.sel, *form, *drawing], **on_page)
        ui.marked.input(self.on_pick_marked, [ui.case, ui.marked, *keep], [*form, *drawing], **in_turn, **last_pick)
        ui.save.click(self.on_save, [ui.case, ui.marked, ui.egif, ui.text, ui.results], [ui.page, ui.sel])
        ui.save_drawing.click(self.on_save_drawing, [ui.case, ed.draft, ed.pad, ui.drafts, ui.results], [ui.page, ui.sel, *drawing], **in_turn)
        ui.reset_drawing.click(self.on_reset_drawing, [ui.case, ui.marked, ui.drafts], drawing, **in_turn)
        ui.unmark.click(self.on_unmark, [ui.case, ui.marked, ui.results, ui.drafts], [ui.page, ui.marked, ui.sel, *drawing], **on_page)
        for turn in turns:  # a turn is the whole case's: saved, and the page shown with it
            turn.then(self.on_turned, [ui.case, ed.draft, ui.results], ui.page)
        settings = [ui.workflow, ui.no_vlm]
        ui.prefill.click(self._with_progress(self.on_prefill), [ui.case, *settings, ui.results], [ui.page, ui.marked, ui.sel])
        ui.run.click(self._with_progress(self.on_run), [ui.case, *settings, ui.results], [ui.page, ui.result, ui.results])
        ui.run_all.click(self._with_progress(self.on_run_all), [*settings, ui.case, ui.results], [ui.summary, ui.results, ui.page, ui.result])

    # ------------------------------------------------------------ Gradio-specific wrappers
    def _click_handler(self):
        """``on_click`` with the click position (Gradio fills an argument annotated ``SelectData``)."""
        def handler(name, pts, results, evt):
            return self.on_click(name, pts, results, (float(evt.index[0]), float(evt.index[1])))

        handler.__annotations__["evt"] = self.gr.SelectData
        return handler

    def _with_progress(self, fn):
        """``fn`` (four inputs) with a progress bar.

        Gradio fills an argument whose default is ``gr.Progress()``, but only a named positional one,
        so the wrapper spells the four inputs out instead of taking ``*args``.
        """
        def handler(a, b, c, d, progress=self.gr.Progress()):
            return fn(a, b, c, d, progress=progress)

        return handler

    # ------------------------------------------------------------ helpers
    def _config(self, workflow: str | None, no_vlm: bool):
        """The config of a run: the file's settings, the Workflow tab's graph, and no VLM when asked."""
        from .ui_workflow import workflow_for_run

        overrides: dict[str, Any] = {"orchestrator": {"workflow": workflow_for_run(workflow)}}
        if no_vlm:
            overrides["default_vlm"] = "none"
            overrides["agent_vlms"] = {}
        return load_config(self.config_path, overrides)

    def _store(self) -> TestCaseStore:
        """The case store at the config's ``testcases.root``."""
        return TestCaseStore(load_config(self.config_path).testcases.root)

    def _image(self, store: TestCaseStore, case) -> np.ndarray:
        """The case's page (BGR), as the image file is (not to be changed: it is kept for the next use)."""
        return page_image(str(store.image_path(case)))

    def _page(self, name: str | None, results: dict | None, pending: list | None = None, box: list | None = None) -> np.ndarray | None:
        """The case's page (RGB) with the marked diagrams, their lines and ovals, the last run's
        result and what is being selected."""
        if not name:
            return None
        store = self._store()
        case = store.load(name)
        result = CaseResult.model_validate(results[name]) if results and name in results else None
        return draw_case(self._image(store, case), case, result, pending=pending, selection=box)[:, :, ::-1]

    def _open(self, name: str | None, label: str | None, drafts: Drafts) -> Draft | None:
        """The marked diagram ``label`` of case ``name`` for the editor: as it was left (kept in
        ``drafts`` with its changes) or as it is saved, shown with the case's turn. ``None`` when
        there is no such diagram."""
        if not name or not label:
            return None
        store = self._store()
        case = store.load(name)
        d = next((x for x in case.diagrams if x.label == label), None)
        if d is None:
            return None
        kept = drafts.items.get(_key(name, label))
        if kept is not None:
            return kept.model_copy(update={"rotation": case.rotation})
        return Draft.start(_key(name, label), str(store.image_path(case)), d.bbox, elements_of(d.lines, d.ovals, d.texts),
                           rotation=case.rotation, title=label, case=name)

    def _kept(self, drafts: Drafts, draft: Draft | None, value) -> Drafts:
        """The drafts with the diagram being edited kept while it has changes not saved (what the person
        did on the pad taken into it); without changes it is simply read again from the case next time."""
        if draft is None:
            return drafts
        draft = draft.absorb(value)
        return drafts.put(draft) if draft.changed else drafts.drop(draft.key)

    def _unsaved(self, drafts: Drafts, but: str | None = None) -> str:
        """A sentence naming the diagrams changed and not saved (empty when there is none)."""
        names = [f"{d.title} of {d.case}" for k, d in drafts.items.items() if d.changed and k != but]
        return " Changed and not saved yet: " + ", ".join(names) + "." if names else ""

    def _marked(self, name: str | None, value: str | None = None):
        """The dropdown of marked diagrams of a case."""
        labels = [d.label for d in self._store().load(name).diagrams] if name else []
        return self.gr.update(choices=labels, value=value if value in labels else None)

    def _hint(self, message: str, n: int) -> tuple:
        """A pop-up warning and ``n`` unchanged outputs (a missing selection is not an error)."""
        self.gr.Warning(message)
        return tuple(self.gr.update() for _ in range(n))

    # ------------------------------------------------------------ cases
    def on_refresh(self, name):
        """Reload the case list (cases made from the command line show up)."""
        names = self._store().names()
        return self.gr.update(choices=names, value=name if name in names else None)

    def on_case(self, name, results, draft=None, value=None, drafts=None):
        """A case was picked: show its page and marked diagrams, clear the selection and empty the
        editor (the diagram being edited keeps its changes, to be found again in its case)."""
        drafts = self._kept(as_drafts(drafts), draft, value)
        res = (results or {}).get(name)
        text = result_markdown(CaseResult.model_validate(res)) if res else ""
        msg = "Click two opposite corners round a diagram, or pick a marked diagram to draw it." if name else "Pick or create a case."
        return (name, [], None, self._page(name, results), self._marked(name), msg + self._unsaved(drafts), text,
                *self.editor.show(None), drafts)

    def on_create(self, name, image_path, results, draft=None, value=None, drafts=None):
        """Create a case from the uploaded page and open it."""
        if not image_path or not (name or "").strip():
            return self._hint("Give the case a name and an image.", OUT_CREATE)
        try:
            case = self._store().create(name, image_path)
        except (FileExistsError, ValueError) as e:
            return self._hint(str(e), OUT_CREATE)
        cases = self.gr.update(choices=self._store().names(), value=case.name)
        return (cases, *self.on_case(case.name, results, draft, value, drafts), "", None)

    def on_delete(self, name, drafts=None):
        """Delete the open case with its image (and the changes kept for its diagrams)."""
        if not name:
            return self._hint("Pick a case first.", OUT_DELETE)
        self._store().delete(name)
        drafts = as_drafts(drafts)
        for key in [k for k, d in drafts.items.items() if d.case == name]:
            drafts = drafts.drop(key)
        return (self.gr.update(choices=self._store().names(), value=None), None, [], None, None,
                self.gr.update(choices=[], value=None), f"Deleted **{name}**.", "", *self.editor.show(None), drafts)

    # ------------------------------------------------------------ marking
    def on_click(self, name, pts, results, xy: tuple[float, float]):
        """First click: a corner; second click: the box is selected, ready to be marked. The click
        is on the page as shown (turned as the case says), so it is mapped onto the file first."""
        if not name:
            return pts, None, self.gr.update(), "Pick or create a case first."
        xy = page_view(self._store().load(name)).to_file(*xy)
        if not pts:
            return [list(xy)], None, self._page(name, results, list(xy)), "First corner set: click the opposite corner."
        (x0, y0), (x1, y1) = pts[0], xy
        box = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
        return [], box, self._page(name, results, None, box), f"Selected {[int(v) for v in box]}: press **Mark the selected box**."

    def on_mark(self, name, box, label, egif, text, results, draft=None, value=None, drafts=None):
        """Mark the selected box as a diagram of the case; it is chosen in the list and opened in
        the element editor, ready for its lines and ovals (the diagram open before keeps its changes)."""
        if not name or not box:
            return self._hint("Select a diagram first: click two opposite corners on the page.", OUT_MARK)
        try:
            case = self._store().add_diagram(name, ExpectedDiagram(label=label or "", bbox=box, egif=egif or "", text=text or ""))
        except ValueError as e:
            return self._hint(str(e), OUT_MARK)
        drafts = self._kept(as_drafts(drafts), draft, value)
        d = case.diagrams[-1]
        msg = f"Marked **{d.label}** ({len(case.diagrams)} in all). Now add its lines and ovals in the editor under the page."
        return ([], None, self._page(name, results), self._marked(name, d.label), msg + self._unsaved(drafts), d.label, d.egif, d.text,
                *self.editor.show(self._open(name, d.label, drafts)), drafts)

    def on_pick_marked(self, name, label, draft=None, value=None, drafts=None):
        """A marked diagram was chosen in the list: its label, EGIF and words in the form, and the
        diagram in the element editor, as it was left or as it is saved (the diagram open before
        keeps its changes). Outputs: the form, the editor, the kept drafts."""
        drafts = self._kept(as_drafts(drafts), draft, value)
        d = next((d for d in self._store().load(name).diagrams if d.label == label), None) if name and label else None
        form = (d.label, d.egif, d.text) if d else ("", "", "")
        return (*form, *self.editor.show(self._open(name, label, drafts)), drafts)

    def on_save(self, name, label, egif, text, results):
        """Save the form's EGIF and words to the diagram chosen in the list."""
        if not name or not label:
            return self._hint("Choose a marked diagram in the list first.", OUT_SAVE)
        self._store().update_diagram(name, label, egif=egif or "", text=text or "")
        return self._page(name, results), f"Saved the EGIF and words of **{label}**."

    def on_save_drawing(self, name, draft, value, drafts, results):
        """Save the open diagram's elements (with what was just drawn on the pad) as its expected
        lines and ovals: they replace what was saved. The pad is drawn again from what was saved,
        so the person sees how the drawing was understood. Outputs: page, message, editor, drafts."""
        if not name or draft is None or draft.case != name:
            return self._hint("Choose a marked diagram in the list first: it opens in the drawing pad.", OUT_SAVE_DRAWING)
        draft = draft.absorb(value)
        lines, ovals, texts = draft.expected()
        try:
            self._store().update_diagram(name, draft.title, lines=lines, ovals=ovals, texts=texts)
        except (KeyError, ValueError) as e:
            return self._hint(f"Could not save {draft.title}: {e}", OUT_SAVE_DRAWING)
        drafts = as_drafts(drafts).drop(draft.key)
        msg = f"Saved the drawing of **{draft.title}**: {describe(lines, ovals, texts)}." + self._unsaved(drafts)
        return (self._page(name, results), msg, *self.editor.show(draft.saved()), drafts)

    def on_reset_drawing(self, name, label, drafts):
        """Undo the open diagram's changes: it is shown as it is saved (outputs: editor, drafts)."""
        drafts = as_drafts(drafts)
        if name and label:
            drafts = drafts.drop(_key(name, label))
        return (*self.editor.show(self._open(name, label, drafts)), drafts)

    def on_turned(self, name, draft, results):
        """The picture was turned: the turn is the case's, saved with it, and the page is shown with it."""
        if not name or draft is None or draft.case != name:
            return self.gr.update()
        self._store().set_rotation(name, draft.rotation)
        return self._page(name, results)

    def on_unmark(self, name, label, results, drafts=None):
        """Unmark the diagram chosen in the list (the editor is emptied, its changes dropped)."""
        if not name or not label:
            return self._hint("Choose a marked diagram first.", OUT_UNMARK)
        case = self._store().remove_diagram(name, label)
        drafts = as_drafts(drafts).drop(_key(name, label))
        return (self._page(name, results), self._marked(name), f"Unmarked **{label}** ({len(case.diagrams)} left).",
                *self.editor.show(None), drafts)

    def on_prefill(self, name, workflow, no_vlm, results, progress=None):
        """Mark the app's own diagrams as a starting point; boxes over an existing mark are skipped.

        Saves clicking when the app is nearly right: the person then unmarks the wrong ones and adds
        the missing ones. The case only becomes a fair test once the person has corrected it.
        """
        from .testcases import box_iou, found_diagrams

        if not name:
            return self._hint("Pick a case first.", OUT_PREFILL)
        if progress:
            progress(0.1, desc="Analysing the page")
        store, cfg = self._store(), self._config(workflow, no_vlm)
        case = store.load(name)
        _, res = run_case(store, case, cfg)
        if res is None:
            return self._hint("The analysis failed: see the console.", OUT_PREFILL)
        added = 0
        for f in found_diagrams(res.graph, cfg):
            if all(box_iou(f.bbox, d.bbox) < 0.5 for d in store.load(name).diagrams):
                store.add_diagram(name, ExpectedDiagram(bbox=f.bbox))
                added += 1
        return self._page(name, results), self._marked(name), f"Added the app's {added} diagram(s): now unmark the wrong ones and mark the missing ones."

    # ------------------------------------------------------------ running
    def on_run(self, name, workflow, no_vlm, results, progress=None):
        """Analyse the case's page and compare with the marked diagrams."""
        if not name:
            return self._hint("Pick a case first.", OUT_RUN)
        if progress:
            progress(0.1, desc=f"Analysing {name}")
        store = self._store()
        result, _ = run_case(store, store.load(name), self._config(workflow, no_vlm))
        results = {**(results or {}), name: result.model_dump()}
        return self._page(name, results), result_markdown(result), results

    def on_run_all(self, workflow, no_vlm, name, results, progress=None):
        """Run every case; the summary lists them and the open case's page shows its result."""
        store, cfg = self._store(), self._config(workflow, no_vlm)
        names = store.names()
        if not names:
            return self._hint("No test cases yet: create one first.", OUT_RUN_ALL)
        results = dict(results or {})
        out = []
        for i, n in enumerate(names):
            if progress:
                progress(i / len(names), desc=f"[{i + 1}/{len(names)}] {n}")
            r, _ = run_case(store, store.load(n), cfg)
            results[n] = r.model_dump()
            out.append(r)
        shown = result_markdown(CaseResult.model_validate(results[name])) if name in results else ""
        return summary_markdown(out), results, self._page(name, results), shown


def _key(name: str, label: str) -> str:
    """What tells a marked diagram's draft apart from the others: its case and its label."""
    return f"{name}::{label}"
