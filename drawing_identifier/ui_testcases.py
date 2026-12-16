"""Test cases tab: mark the diagrams of a page yourself, then check the analysis against them.

The person picks or creates a case, clicks two opposite corners round each diagram on the page and
marks it (optionally with its expected EGIF and words). With the click mode set to a line, two
clicks draw one expected line (its two ends, roughly) in the diagram chosen in the list; picking a
marked diagram in the list shows what it is expected to say, which **Save changes** corrects.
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
from .testcases import CaseResult, TestCaseStore, draw_case, lines_text, parse_lines, result_markdown, run_case, summary_markdown
from .ui_components import Components

HELP = (
    "### Test cases\n"
    "Mark the diagrams of a page **yourself**: click two opposite corners round a diagram, give it a label "
    "(and, if you like, its EGIF, words and lines), then **Mark the selected box**. **Run** analyses the page with "
    "the current settings and the workflow of the Workflow tab, and compares: "
    "✅ found (overlap ≥ `found_iou`), 🟡 similar (right place, wrong size), 🟠 merged (cropped together with "
    "another diagram), ❌ missed, ➕ extra. Green boxes are yours, blue the app's, orange the app's extras.\n\n"
    "**Expected lines:** pick a marked diagram in the list, set *Click on the page to draw* to a heavy or thin line, "
    "and click the two ends of each line, roughly (green, numbered; red after a run when the app did not find it). "
    "An app line counts when both its ends are within `line_tolerance` of yours. "
    "You can also add a diagram from the Analyse tab: **Diagrams → Add this diagram to a test case**."
)
CLICK_BOX = "a diagram box (two corners)"
CLICK_HEAVY = "a heavy line of the chosen diagram (two ends)"
CLICK_THIN = "a thin line of the chosen diagram (two ends)"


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
    ui = Components(case=gr.State(None), points=gr.State([]), box=gr.State(None), results=gr.State({}))
    with gr.Row():
        with gr.Column(scale=1):
            _cases_column(gr, store, ui)
        with gr.Column(scale=3):
            ui.page = gr.Image(label="Page: click two opposite corners round a diagram", interactive=False, height=620)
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
    ui.click_mode = gr.Radio([CLICK_BOX, CLICK_HEAVY, CLICK_THIN], value=CLICK_BOX, label="Click on the page to draw")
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
        shown = [ui.case, ui.points, ui.box, ui.page, ui.marked, ui.sel, ui.result]
        tab.select(self.on_refresh, ui.case, ui.cases)
        ui.refresh.click(self.on_refresh, ui.case, ui.cases)
        ui.cases.input(self.on_case, [ui.cases, ui.results], shown)
        ui.create.click(self.on_create, [ui.new_name, ui.new_image, ui.results], [ui.cases, *shown, ui.new_name, ui.new_image])
        ui.delete.click(self.on_delete, ui.case, [ui.cases, *shown])
        ui.page.select(
            self._click_handler(), [ui.case, ui.points, ui.results, ui.click_mode, ui.marked], [ui.points, ui.box, ui.page, ui.sel, ui.lines]
        )
        ui.click_mode.input(lambda: ([], None), None, [ui.points, ui.box])  # a half-drawn box or line is dropped
        form = [ui.label, ui.egif, ui.text, ui.lines]
        ui.mark.click(self.on_mark, [ui.case, ui.box, *form, ui.results], [ui.points, ui.box, ui.page, ui.marked, ui.sel, *form])
        ui.marked.input(self.on_pick_marked, [ui.case, ui.marked], form)
        ui.save.click(self.on_save, [ui.case, ui.marked, *form[1:], ui.results], [ui.page, ui.sel])
        ui.unmark.click(self.on_unmark, [ui.case, ui.marked, ui.results], [ui.page, ui.marked, ui.sel])
        settings = [ui.workflow, ui.no_vlm]
        ui.prefill.click(self._with_progress(self.on_prefill), [ui.case, *settings, ui.results], [ui.page, ui.marked, ui.sel])
        ui.run.click(self._with_progress(self.on_run), [ui.case, *settings, ui.results], [ui.page, ui.result, ui.results])
        ui.run_all.click(self._with_progress(self.on_run_all), [*settings, ui.case, ui.results], [ui.summary, ui.results, ui.page, ui.result])

    # ------------------------------------------------------------ Gradio-specific wrappers
    def _click_handler(self):
        """``on_click`` with the click position (Gradio fills an argument annotated ``SelectData``)."""
        def handler(name, pts, results, mode, label, evt):
            return self.on_click(name, pts, results, (float(evt.index[0]), float(evt.index[1])), mode, label)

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

    def _page(self, name: str | None, results: dict | None, pending: list | None = None, box: list | None = None) -> np.ndarray | None:
        """The case's page (RGB) with its marked diagrams, the last run's result and the selection."""
        import cv2

        from .vision.image_utils import load_image

        if not name:
            return None
        store = self._store()
        case = store.load(name)
        result = CaseResult.model_validate(results[name]) if results and name in results else None
        img = draw_case(load_image(str(store.image_path(case))), case, result, pending)
        if box:
            w = max(2, round(max(img.shape[:2]) / 500))
            cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 0, 255), w)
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
        """A case was picked: show its page and marked diagrams, clear the selection."""
        res = (results or {}).get(name)
        text = result_markdown(CaseResult.model_validate(res)) if res else ""
        msg = "Click two opposite corners round a diagram." if name else "Pick or create a case."
        return name, [], None, self._page(name, results), self._marked(name), msg, text

    def on_create(self, name, image_path, results):
        """Create a case from the uploaded page and open it."""
        if not image_path or not (name or "").strip():
            return self._hint("Give the case a name and an image.", 10)
        try:
            case = self._store().create(name, image_path)
        except (FileExistsError, ValueError) as e:
            return self._hint(str(e), 10)
        cases = self.gr.update(choices=self._store().names(), value=case.name)
        return (cases, *self.on_case(case.name, results), "", None)

    def on_delete(self, name):
        """Delete the open case with its image."""
        if not name:
            return self._hint("Pick a case first.", 8)
        self._store().delete(name)
        return (self.gr.update(choices=self._store().names(), value=None), None, [], None, None,
                self.gr.update(choices=[], value=None), f"Deleted **{name}**.", "")

    # ------------------------------------------------------------ marking
    def on_click(self, name, pts, results, xy: tuple[float, float], mode: str = CLICK_BOX, label: str | None = None):
        """A click on the page (outputs: points, box, page, message, lines).

        In box mode: first click a corner, second click the box is selected, ready to be marked.
        In a line mode: first click one end, second click the other end, and the line is added at
        once to the diagram chosen in the list (heavy or thin as the mode says).
        """
        keep = self.gr.update()
        if not name:
            return pts, None, keep, "Pick or create a case first.", keep
        line_mode = mode in (CLICK_HEAVY, CLICK_THIN)
        if line_mode and not label:
            return [], None, keep, "Choose the diagram the line belongs to in **Marked diagrams** first.", keep
        if not pts:
            first = "First end set: click the other end of the line." if line_mode else "First corner set: click the opposite corner."
            return [list(xy)], None, self._page(name, results, list(xy)), first, keep
        if line_mode:
            case = self._store().add_line(name, label, pts[0], xy, heavy=mode == CLICK_HEAVY)
            d = next(d for d in case.diagrams if d.label == label)
            kind = "heavy" if mode == CLICK_HEAVY else "thin"
            msg = f"Added {kind} line {len(d.lines)} to **{label}**: click the next line's first end."
            return [], None, self._page(name, results), msg, lines_text(d.lines)
        (x0, y0), (x1, y1) = pts[0], xy
        box = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
        return [], box, self._page(name, results, None, box), f"Selected {[int(v) for v in box]}: press **Mark the selected box**.", keep

    def on_mark(self, name, box, label, egif, text, lines, results):
        """Mark the selected box as a diagram of the case, with what it is expected to say."""
        if not name or not box:
            return self._hint("Select a diagram first: click two opposite corners on the page.", 9)
        try:
            case = self._store().add_diagram(name, box, label or "", egif or "", text or "", parse_lines(lines))
        except ValueError as e:
            return self._hint(str(e), 9)
        d = case.diagrams[-1]
        msg = f"Marked **{d.label}** ({len(case.diagrams)} in all). Draw its lines with the click mode set to a line."
        return [], None, self._page(name, results), self._marked(name, d.label), msg, d.label, d.egif, d.text, lines_text(d.lines)

    def on_pick_marked(self, name, label):
        """A marked diagram was chosen in the list: show what it is expected to say (label, EGIF,
        words, lines), ready to be corrected."""
        if not name or not label:
            return "", "", "", ""
        d = next((d for d in self._store().load(name).diagrams if d.label == label), None)
        if d is None:
            return "", "", "", ""
        return d.label, d.egif, d.text, lines_text(d.lines)

    def on_save(self, name, label, egif, text, lines, results):
        """Save the form's EGIF, words and lines to the diagram chosen in the list."""
        if not name or not label:
            return self._hint("Choose a marked diagram in the list first.", 2)
        try:
            case = self._store().update_diagram(name, label, egif or "", text or "", parse_lines(lines))
        except ValueError as e:
            return self._hint(str(e), 2)
        d = next(d for d in case.diagrams if d.label == label)
        return self._page(name, results), f"Saved **{label}**: {len(d.lines)} line(s), {'words' if d.text else 'no words'}, {'EGIF' if d.egif else 'no EGIF'}."

    def on_unmark(self, name, label, results):
        """Unmark the diagram chosen in the list."""
        if not name or not label:
            return self._hint("Choose a marked diagram first.", 3)
        case = self._store().remove_diagram(name, label)
        return self._page(name, results), self._marked(name), f"Unmarked **{label}** ({len(case.diagrams)} left)."

    def on_prefill(self, name, workflow, no_vlm, results, progress=None):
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
        return self._page(name, results), self._marked(name), f"Added the app's {added} diagram(s): now unmark the wrong ones and mark the missing ones."

    # ------------------------------------------------------------ running
    def on_run(self, name, workflow, no_vlm, results, progress=None):
        """Analyse the case's page and compare with the marked diagrams."""
        if not name:
            return self._hint("Pick a case first.", 3)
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
        return summary_markdown(out), results, self._page(name, results), shown
