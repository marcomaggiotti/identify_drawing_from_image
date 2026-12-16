"""The Analyse tab's Diagrams view: turn the picked diagram into a test case.

Under the picked diagram an accordion, *Add this diagram to a test case*, holds a form filled
with what the app found in that diagram: its words, its EGIF, its lines (each line by its two
ends, in the page's pixels, heavy or thin) and its ovals (each by the corners of the box round it). The person corrects what the app got wrong — these
are what the test will expect — picks a test case (or types a new name, which creates the case
from this page) and presses **Add to the test case**. The diagram's box is the app's box; adding
the same diagram again replaces its mark instead of making a second one.

The case is then in the Test cases tab, where the lines can also be drawn on the page with the
mouse, ovals too, on the diagram zoomed in, and the case run (:mod:`drawing_identifier.ui_testcases`).
"""

from __future__ import annotations

from typing import Any

from .config import load_config
from .testcases import ExpectedLine, ExpectedOval, TestCaseStore, found_diagrams, lines_text, ovals_text, parse_lines, parse_ovals, safe_name

HELP = (
    "These fields start with what the app found in this diagram. **Correct them to what is really "
    "drawn**: the test case expects exactly this. Lines are one per row, `x0,y0 -> x1,y1 heavy` "
    "(or `thin`), in the page's pixels; ovals one per row, `x0,y0 -> x1,y1`, the corners of the box "
    "round the oval. Roughly is enough: an app line counts when both its ends are close enough, an app "
    "shape counts as an oval when their boxes overlap by half. Easier: add the diagram, then draw its "
    "lines and ovals with the mouse in the **Test cases** tab (the page zooms on the diagram)."
)


class DiagramToCase:
    """Lays out the form and handles it. ``gr`` is the Gradio module, ``config_path`` the config
    file (re-read at every use, so the cases folder follows ``testcases.root``)."""

    FORM = ("case_name", "case_label", "case_words", "case_egif", "case_lines", "case_ovals", "case_msg")

    def __init__(self, gr, config_path: str | None = None):
        """Keep Gradio and the config path."""
        self.gr, self.config_path = gr, config_path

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
            v.case_lines = gr.Textbox(label="Expected lines: x0,y0 -> x1,y1 heavy|thin, one per row", lines=3, max_lines=12)
            v.case_ovals = gr.Textbox(label="Expected ovals: x0,y0 -> x1,y1 (the box round each oval), one per row", lines=2, max_lines=12)
            v.case_add = gr.Button("Add to the test case", variant="primary")
            v.case_msg = gr.Markdown("")

    def connect(self, v: Any, analysis_event=None) -> None:
        """Fill the form when a diagram is picked in the gallery (and after an analysis, for the
        first diagram, when ``analysis_event`` is given); wire the Add button."""
        v.diagrams_gal.select(self._gallery_handler(), [v.shown], v.pick(*self.FORM))
        if analysis_event is not None:
            analysis_event.then(lambda shown: self.prefill(shown, 0), [v.shown], v.pick(*self.FORM))
        v.case_add.click(
            self.on_add, [v.shown, v.picked, *v.pick(*self.FORM[:-1])], [v.case_name, v.case_msg]
        )

    def _gallery_handler(self):
        """``prefill`` with the index of the clicked thumbnail (Gradio fills a ``SelectData`` argument)."""

        def handler(shown, evt):
            """Forward the thumbnail's index."""
            return self.prefill(shown, int(evt.index))

        handler.__annotations__["evt"] = self.gr.SelectData
        return handler

    # ------------------------------------------------------------ handlers
    def prefill(self, shown, index: int) -> tuple:
        """The form for diagram ``index`` (``FORM`` order): the case list, the diagram's id as the
        label, and the words, EGIF and lines the app found in it, mapped onto the page's pixels."""
        gr = self.gr
        names = gr.update(choices=self._store().names())
        found = self._found(shown)
        if not 0 <= index < len(found):
            return names, "", "", "", "", "", ""
        f = found[index]
        lines = [ExpectedLine(a=ln.a, b=ln.b, heavy=ln.heavy) for ln in f.lines]
        ovals = [ExpectedOval(bbox=s.bbox) for s in f.shapes]
        egif = "" if "?T" in f.egif else f.egif  # a word the app could not read: the EGIF is not worth starting from
        msg = f"The form shows what the app found in **{f.id}**: correct it, then add it."
        return names, f.id, f.text, egif, lines_text(lines), ovals_text(ovals), msg

    def on_add(self, shown, pick, case_name, label, words, egif, lines, ovals="") -> tuple:
        """Add the picked diagram to the case (creating the case from this page when it is new).

        Returns the case list (with the case chosen) and a message. Refuses, with a warning, a case
        made from another page (its image size differs) and lines it cannot read.
        """
        gr = self.gr
        keep = (gr.update(), gr.update())
        found = self._found(shown)
        index = (pick or {}).get("diagram")
        if index is None or not 0 <= index < len(found):
            gr.Warning("Run an analysis and pick a diagram first.")
            return keep
        try:
            name = safe_name(case_name or "")
            expected = parse_lines(lines)
            cuts = parse_ovals(ovals)
            store, created = self._case_for(name, shown)
        except (ValueError, FileNotFoundError) as e:
            gr.Warning(str(e))
            return keep
        case, label = store.put_diagram(name, found[index].bbox, label or found[index].id, egif or "", words or "", expected, cuts)
        how = "Created the test case" if created else "Added to"
        msg = (
            f"{how} **{name}**: diagram **{label}** with {len(expected)} expected line(s) and {len(cuts)} oval(s) "
            f"({len(case.diagrams)} diagram(s) in the case). Open the **Test cases** tab to draw more lines or run it."
        )
        return gr.update(choices=store.names(), value=name), msg

    # ------------------------------------------------------------ helpers
    def _store(self) -> TestCaseStore:
        """The case store at the config's ``testcases.root``."""
        return TestCaseStore(load_config(self.config_path).testcases.root)

    def _found(self, shown) -> list:
        """The analysis's diagrams in the page's pixels, with their words, EGIF and lines."""
        if shown is None:
            return []
        return found_diagrams(shown.graph, load_config(self.config_path))

    def _case_for(self, name: str, shown) -> tuple[TestCaseStore, bool]:
        """The store, and whether the case ``name`` had to be created from the analysed page.

        An existing case must be of the same page: a case whose image has another size is refused,
        since the diagram's box and lines would land in the wrong place.
        """
        from .vision.image_utils import load_image

        store = self._store()
        path = getattr(shown, "page_path", None)
        if name not in store.names():
            if not path:
                raise FileNotFoundError("The analysed page's file is not known: analyse the page again.")
            store.create(name, path)
            return store, True
        case = store.load(name)
        if path:
            h, w = load_image(str(path)).shape[:2]
            if (w, h) != (case.width, case.height):
                raise ValueError(f"Test case {name} is another page ({case.width}×{case.height}; this one is {w}×{h}): type a new name.")
        return store, False
