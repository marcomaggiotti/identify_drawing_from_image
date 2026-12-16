"""Test cases tab: mark the diagrams of a page yourself, then check the analysis against them.

The person picks or creates a case, clicks two opposite corners round each diagram on the page and
marks it (optionally with its expected EGIF and words). Picking a marked diagram in the list zooms
the page on it and shows what it is expected to say, which **Save changes** corrects. With the
click mode set to a line, two clicks draw one expected line (its two ends, roughly); set to an
oval, two clicks draw one expected oval (two opposite corners of the box round it).
Diagrams also come from the Analyse tab's Diagrams view (*Add this diagram to a test case*). **Run this case** analyses the page with the
current settings (the config file and the workflow drawn in the Workflow tab) and shows, on the
page, the marked diagrams in green and the app's in blue (orange when extra), with a table of what
was found, similar, merged or missed. The cases are plain folders (:mod:`drawing_identifier.testcases`),
so ``drawid testcase run`` and the test suite check the same cases.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import load_config
from .testcases import (
    CaseResult, TestCaseStore, draw_case, focus_view, lines_text, ovals_text, page_view, parse_lines, parse_ovals, result_markdown,
    run_case, summary_markdown, view_to_file,
)
from .ui_components import Components

HELP = (
    "### Test cases\n"
    "Mark the diagrams of a page **yourself**: click two opposite corners round a diagram, give it a label "
    "(and, if you like, its EGIF, words and lines), then **Mark the selected box**. **Run** analyses the page with "
    "the current settings and the workflow of the Workflow tab, and compares: "
    "✅ found (overlap ≥ `found_iou`), 🟡 similar (right place, wrong size), 🟠 merged (cropped together with "
    "another diagram), ❌ missed, ➕ extra. Green boxes are yours, blue the app's, orange the app's extras.\n\n"
    "**Expected lines and ovals:** pick a marked diagram in the list (the page zooms on it), set *Click on the page "
    "to draw* to a heavy or thin line and click its two ends, or to an oval and click two opposite corners round it. "
    "Roughly is enough (green, numbered; red after a run when the app did not find it): an app line counts when both "
    "its ends are within `line_tolerance` of yours, an app shape counts as your oval when their boxes overlap by `oval_iou`. "
    "You can also add a diagram from the Analyse tab: **Diagrams → Add this diagram to a test case**."
)
CLICK_BOX = "a diagram box (two corners)"
CLICK_HEAVY = "a heavy line of the chosen diagram (two ends)"
CLICK_THIN = "a thin line of the chosen diagram (two ends)"
CLICK_OVAL = "an oval of the chosen diagram (two opposite corners round it)"
DRAWING = (CLICK_HEAVY, CLICK_THIN, CLICK_OVAL)  # the modes that draw inside the chosen diagram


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
    """The case list and creation on the left, the clickable page in the middle, the marking form and
    the results underneath. ``State`` values keep the case, the corners clicked and the last results."""
    ui = Components(case=gr.State(None), points=gr.State([]), box=gr.State(None), results=gr.State({}), view=gr.State(None))
    with gr.Row():
        with gr.Column(scale=1):
            _cases_column(gr, store, ui)
        with gr.Column(scale=3):
            ui.page = gr.Image(label="Page: click two opposite corners round a diagram", interactive=False, height=620)
            ui.zoom = gr.Checkbox(True, label="Zoom on the diagram chosen in the list (to draw its lines and ovals)")
            ui.sel = gr.Markdown("Pick or create a case.")
        with gr.Column(scale=2):
            _mark_column(gr, ui)
            _run_column(gr, ui)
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
    """The click mode, the form that marks the selected box as a diagram (or corrects the diagram
    chosen in the list), and the list to unmark one."""
    ui.click_mode = gr.Radio([CLICK_BOX, *DRAWING], value=CLICK_BOX, label="Click on the page to draw")
    with gr.Row():
        ui.marked = gr.Dropdown([], label="Marked diagrams (pick one to see or correct it)", scale=3)
        ui.unmark = gr.Button("Unmark", size="sm", scale=1)
    with gr.Group():
        ui.label = gr.Textbox(label="Label (empty = next D1, D2…)", max_lines=1)
        ui.egif = gr.Textbox(label="Expected EGIF (optional)", max_lines=2)
        ui.text = gr.Textbox(label="Expected words (optional)", max_lines=2)
        ui.lines = gr.Textbox(
            label="Expected lines (optional): one per row, x0,y0 -> x1,y1 heavy|thin, in the page's pixels",
            lines=3, max_lines=12, placeholder="120,340 -> 210,342 heavy",
        )
        ui.ovals = gr.Textbox(
            label="Expected ovals (optional): one per row, x0,y0 -> x1,y1, the corners of the box round the oval",
            lines=2, max_lines=12, placeholder="200,300 -> 320,360",
        )
        with gr.Row():
            ui.mark = gr.Button("Mark the selected box", variant="primary")
            ui.save = gr.Button("Save changes to the chosen diagram")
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
        """Keep Gradio, the config path (re-read at every run) and the components."""
        self.gr, self.config_path, self.ui = gr, config_path, ui

    def connect(self, tab) -> None:
        """Wire every event of the tab to its handler."""
        ui = self.ui
        shown = [ui.case, ui.points, ui.box, ui.page, ui.view, ui.marked, ui.sel, ui.result]
        form = [ui.label, ui.egif, ui.text, ui.lines, ui.ovals]
        tab.select(self.on_refresh, ui.case, ui.cases)
        ui.refresh.click(self.on_refresh, ui.case, ui.cases)
        ui.cases.input(self.on_case, [ui.cases, ui.results], shown)
        ui.create.click(self.on_create, [ui.new_name, ui.new_image, ui.results], [ui.cases, *shown, ui.new_name, ui.new_image])
        ui.delete.click(self.on_delete, ui.case, [ui.cases, *shown])
        ui.page.select(
            self._click_handler(), [ui.case, ui.points, ui.results, ui.click_mode, ui.marked, ui.view],
            [ui.points, ui.box, ui.page, ui.sel, ui.lines, ui.ovals],
        )
        ui.click_mode.input(lambda: ([], None), None, [ui.points, ui.box])  # a half-drawn box, line or oval is dropped
        ui.mark.click(
            self.on_mark, [ui.case, ui.box, *form, ui.results, ui.zoom],
            [ui.points, ui.box, ui.page, ui.view, ui.marked, ui.sel, *form],
        )
        ui.marked.input(self.on_pick_marked, [ui.case, ui.marked, ui.zoom, ui.results], [*form, ui.page, ui.view, ui.points, ui.box])
        ui.zoom.input(self.on_zoom, [ui.case, ui.marked, ui.zoom, ui.results], [ui.page, ui.view, ui.points, ui.box])
        ui.save.click(self.on_save, [ui.case, ui.marked, *form[1:], ui.results, ui.view], [ui.page, ui.sel])
        ui.unmark.click(self.on_unmark, [ui.case, ui.marked, ui.results], [ui.page, ui.view, ui.marked, ui.sel])
        settings = [ui.workflow, ui.no_vlm]
        ui.prefill.click(self._with_progress(self.on_prefill), [ui.case, *settings, ui.results, ui.view], [ui.page, ui.marked, ui.sel])
        ui.run.click(self._with_progress(self.on_run), [ui.case, *settings, ui.results, ui.view], [ui.page, ui.result, ui.results])
        ui.run_all.click(
            self._with_progress(self.on_run_all), [*settings, ui.case, ui.results, ui.view], [ui.summary, ui.results, ui.page, ui.result]
        )

    # ------------------------------------------------------------ Gradio-specific wrappers
    def _click_handler(self):
        """``on_click`` with the click position (Gradio fills an argument annotated ``SelectData``)."""
        def handler(name, pts, results, mode, label, view, evt):
            return self.on_click(name, pts, results, (float(evt.index[0]), float(evt.index[1])), mode, label, view)

        handler.__annotations__["evt"] = self.gr.SelectData
        return handler

    def _with_progress(self, fn):
        """``fn`` (five inputs) with a progress bar.

        Gradio fills an argument whose default is ``gr.Progress()``, but only a named positional one,
        so the wrapper spells the five inputs out instead of taking ``*args``.
        """
        def handler(a, b, c, d, e, progress=self.gr.Progress()):
            return fn(a, b, c, d, e, progress=progress)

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

    def _view(self, name: str | None, label: str | None, zoom: bool) -> dict | None:
        """What the page shows: zoomed on the chosen diagram (when ``zoom``), else the whole page."""
        if not name:
            return None
        case = self._store().load(name)
        return focus_view(case, label) if zoom and label else page_view(case)

    def _page(self, name: str | None, results: dict | None, view: dict | None = None, pending: list | None = None,
              box: list | None = None) -> np.ndarray | None:
        """The case's page (RGB), or the ``view``'s part of it, with the marked diagrams, their lines
        and ovals, the last run's result and what is being selected."""
        from .vision.image_utils import load_image

        if not name:
            return None
        store = self._store()
        case = store.load(name)
        result = CaseResult.model_validate(results[name]) if results and name in results else None
        img = draw_case(load_image(str(store.image_path(case))), case, result, pending, view or page_view(case), box)
        return img[:, :, ::-1]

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

    def on_case(self, name, results):
        """A case was picked: show its whole page and marked diagrams, clear the selection."""
        res = (results or {}).get(name)
        text = result_markdown(CaseResult.model_validate(res)) if res else ""
        msg = "Click two opposite corners round a diagram." if name else "Pick or create a case."
        view = self._view(name, None, False)
        return name, [], None, self._page(name, results, view), view, self._marked(name), msg, text

    def on_create(self, name, image_path, results):
        """Create a case from the uploaded page and open it."""
        if not image_path or not (name or "").strip():
            return self._hint("Give the case a name and an image.", 11)
        try:
            case = self._store().create(name, image_path)
        except (FileExistsError, ValueError) as e:
            return self._hint(str(e), 11)
        cases = self.gr.update(choices=self._store().names(), value=case.name)
        return (cases, *self.on_case(case.name, results), "", None)

    def on_delete(self, name):
        """Delete the open case with its image."""
        if not name:
            return self._hint("Pick a case first.", 9)
        self._store().delete(name)
        return (self.gr.update(choices=self._store().names(), value=None), None, [], None, None, None,
                self.gr.update(choices=[], value=None), f"Deleted **{name}**.", "")

    # ------------------------------------------------------------ marking and drawing
    def on_click(self, name, pts, results, xy: tuple[float, float], mode: str = CLICK_BOX, label: str | None = None,
                 view: dict | None = None):
        """A click on the page, at ``xy`` of the picture shown (outputs: points, box, page, message,
        lines, ovals). The click is mapped back onto the image file through ``view``.

        * box mode: first click a corner, second click the box is selected, ready to be marked;
        * a line mode: first click one end, second the other, and the line is added at once to the
          diagram chosen in the list (heavy or thin as the mode says);
        * oval mode: two opposite corners of the box round the oval, added at once the same way.
        """
        keep = self.gr.update()
        if not name:
            return pts, None, keep, "Pick or create a case first.", keep, keep
        xy = view_to_file(view, *xy)
        drawing = mode in DRAWING
        if drawing and not label:
            return [], None, keep, "Choose the diagram to draw in from **Marked diagrams** first.", keep, keep
        if not pts:
            first = {
                CLICK_OVAL: "First corner set: click the opposite corner round the oval.",
                CLICK_BOX: "First corner set: click the opposite corner.",
            }.get(mode, "First end set: click the other end of the line.")
            return [list(xy)], None, self._page(name, results, view, list(xy)), first, keep, keep
        if mode == CLICK_OVAL:
            d = self._find(self._store().add_oval(name, label, pts[0], xy), label)
            msg = f"Added oval O{len(d.ovals)} to **{label}**: click the next oval's first corner."
            return [], None, self._page(name, results, view), msg, keep, ovals_text(d.ovals)
        if drawing:
            d = self._find(self._store().add_line(name, label, pts[0], xy, heavy=mode == CLICK_HEAVY), label)
            kind = "heavy" if mode == CLICK_HEAVY else "thin"
            msg = f"Added {kind} line {len(d.lines)} to **{label}**: click the next line's first end."
            return [], None, self._page(name, results, view), msg, lines_text(d.lines), keep
        (x0, y0), (x1, y1) = pts[0], xy
        box = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
        msg = f"Selected {[int(v) for v in box]}: press **Mark the selected box**."
        return [], box, self._page(name, results, view, None, box), msg, keep, keep

    @staticmethod
    def _find(case, label: str):
        """The marked diagram called ``label`` of ``case``."""
        return next(d for d in case.diagrams if d.label == label)

    def on_mark(self, name, box, label, egif, text, lines, ovals, results, zoom: bool = True):
        """Mark the selected box as a diagram of the case, with what it is expected to say; the new
        diagram is chosen in the list (and zoomed on), ready for its lines and ovals."""
        if not name or not box:
            return self._hint("Select a diagram first: click two opposite corners on the page.", 11)
        try:
            case = self._store().add_diagram(name, box, label or "", egif or "", text or "", parse_lines(lines), parse_ovals(ovals))
        except ValueError as e:
            return self._hint(str(e), 11)
        d = case.diagrams[-1]
        view = self._view(name, d.label, zoom)
        msg = f"Marked **{d.label}** ({len(case.diagrams)} in all). Now draw its lines and ovals: set the click mode to a line or an oval."
        return ([], None, self._page(name, results, view), view, self._marked(name, d.label), msg,
                d.label, d.egif, d.text, lines_text(d.lines), ovals_text(d.ovals))

    def on_pick_marked(self, name, label, zoom: bool = True, results=None):
        """A marked diagram was chosen in the list: show what it is expected to say (label, EGIF,
        words, lines, ovals) and zoom the page on it (outputs: the form, page, view, points, box)."""
        d = next((d for d in self._store().load(name).diagrams if d.label == label), None) if name and label else None
        view = self._view(name, d.label if d else None, zoom)
        form = (d.label, d.egif, d.text, lines_text(d.lines), ovals_text(d.ovals)) if d else ("", "", "", "", "")
        return (*form, self._page(name, results, view), view, [], None)

    def on_zoom(self, name, label, zoom, results):
        """The zoom was switched on or off: the page shows the chosen diagram or the whole page."""
        view = self._view(name, label, zoom)
        return self._page(name, results, view), view, [], None

    def on_save(self, name, label, egif, text, lines, ovals, results, view=None):
        """Save the form's EGIF, words, lines and ovals to the diagram chosen in the list."""
        if not name or not label:
            return self._hint("Choose a marked diagram in the list first.", 2)
        try:
            case = self._store().update_diagram(name, label, egif or "", text or "", parse_lines(lines), parse_ovals(ovals))
        except ValueError as e:
            return self._hint(str(e), 2)
        d = self._find(case, label)
        said = f"{len(d.lines)} line(s), {len(d.ovals)} oval(s), {'words' if d.text else 'no words'}, {'EGIF' if d.egif else 'no EGIF'}"
        return self._page(name, results, view), f"Saved **{label}**: {said}."

    def on_unmark(self, name, label, results):
        """Unmark the diagram chosen in the list; the whole page is shown again."""
        if not name or not label:
            return self._hint("Choose a marked diagram first.", 4)
        case = self._store().remove_diagram(name, label)
        view = self._view(name, None, False)
        return self._page(name, results, view), view, self._marked(name), f"Unmarked **{label}** ({len(case.diagrams)} left)."

    def on_prefill(self, name, workflow, no_vlm, results, view=None, progress=None):
        """Mark the app's own diagrams as a starting point; boxes over an existing mark are skipped.

        Saves clicking when the app is nearly right: the person then unmarks the wrong ones and adds
        the missing ones. The case only becomes a fair test once the person has corrected it.
        """
        from .testcases import box_iou, found_diagrams

        if not name:
            return self._hint("Pick a case first.", 3)
        if progress:
            progress(0.1, desc="Analysing the page")
        store, cfg = self._store(), self._config(workflow, no_vlm)
        case = store.load(name)
        _, res = run_case(store, case, cfg)
        if res is None:
            return self._hint("The analysis failed: see the console.", 3)
        added = 0
        for f in found_diagrams(res.graph, cfg):
            if all(box_iou(f.bbox, d.bbox) < 0.5 for d in store.load(name).diagrams):
                store.add_diagram(name, f.bbox)
                added += 1
        return self._page(name, results, view), self._marked(name), f"Added the app's {added} diagram(s): now unmark the wrong ones and mark the missing ones."

    # ------------------------------------------------------------ running
    def on_run(self, name, workflow, no_vlm, results, view=None, progress=None):
        """Analyse the case's page and compare with the marked diagrams."""
        if not name:
            return self._hint("Pick a case first.", 3)
        if progress:
            progress(0.1, desc=f"Analysing {name}")
        store = self._store()
        result, _ = run_case(store, store.load(name), self._config(workflow, no_vlm))
        results = {**(results or {}), name: result.model_dump()}
        return self._page(name, results, view), result_markdown(result), results

    def on_run_all(self, workflow, no_vlm, name, results, view=None, progress=None):
        """Run every case; the summary lists them and the open case's page shows its result."""
        store, cfg = self._store(), self._config(workflow, no_vlm)
        names = store.names()
        if not names:
            return self._hint("No test cases yet: create one first.", 4)
        results = dict(results or {})
        out = []
        for i, n in enumerate(names):
            if progress:
                progress(i / len(names), desc=f"[{i + 1}/{len(names)}] {n}")
            r, _ = run_case(store, store.load(n), cfg)
            results[n] = r.model_dump()
            out.append(r)
        shown = result_markdown(CaseResult.model_validate(results[name])) if name in results else ""
        return summary_markdown(out), results, self._page(name, results, view), shown
