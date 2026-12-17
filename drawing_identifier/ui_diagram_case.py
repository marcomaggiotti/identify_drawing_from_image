"""The Analyse tab's Diagrams view: turn the picked diagram into a test case.

Under the picked diagram an accordion, *Add this diagram to a test case*, holds a form filled
with what the app found in that diagram: its words, its EGIF, and a drawing pad showing the
diagram enlarged with the app's lines and ovals drawn over it. The person corrects the drawing by
hand (eraser, then the red, blue or green brush; :mod:`drawing_identifier.testcase_drawing` reads the
strokes), corrects the words, picks a test case (or types a new name, which creates the case from
this page) and presses **Add to the test case**. Nothing is typed as coordinates. The diagram's box
is the app's box; adding the same diagram again replaces its mark instead of making a second one.

The case is then in the Test cases tab, where it can be drawn again and run
(:mod:`drawing_identifier.ui_testcases`).
"""

from __future__ import annotations

from typing import Any

from .config import load_config
from .testcase_drawing import LEGEND, describe, editor_value, pad, read_strokes
from .testcases import ExpectedLine, ExpectedOval, TestCaseStore, found_diagrams, safe_name

HELP = (
    "The form starts with what the app found in this diagram; the pad shows its lines and ovals drawn over it. "
    "**Correct them to what is really drawn**: the test case expects exactly this. Erase what is wrong and draw "
    "what is missing, by hand: " + LEGEND + ". Roughly is enough: an app line counts when both its ends are "
    "close to yours, an app shape counts as your oval when their boxes overlap by half."
)


class DiagramToCase:
    """Lays out the form and handles it. ``gr`` is the Gradio module, ``config_path`` the config
    file (re-read at every use, so the cases folder follows ``testcases.root``)."""

    FORM = ("case_name", "case_label", "case_words", "case_egif", "case_pad", "case_pad_view", "case_msg")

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
            v.case_pad = pad(gr, "Expected lines and ovals: correct the drawing by hand", height=520)
            v.case_pad_view = gr.State(None)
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
        label, the words and EGIF the app found in it, and the drawing pad with the app's lines and
        ovals drawn over the enlarged diagram (and the pad's view, to read the strokes back)."""
        gr = self.gr
        names = gr.update(choices=self._store().names())
        found = self._found(shown)
        if not 0 <= index < len(found):
            return names, "", "", "", None, None, ""
        f = found[index]
        lines = [ExpectedLine(a=ln.a, b=ln.b, heavy=ln.heavy) for ln in f.lines]
        ovals = [ExpectedOval(bbox=s.bbox) for s in f.shapes]
        egif = "" if "?T" in f.egif else f.egif  # a word the app could not read: the EGIF is not worth starting from
        drawing, view = self._drawing(shown, f.bbox, lines, ovals)
        msg = f"The form shows what the app found in **{f.id}**: correct it, then add it."
        return names, f.id, f.text, egif, drawing, view, msg

    def on_add(self, shown, pick, case_name, label, words, egif, drawing=None, view=None) -> tuple:
        """Add the picked diagram to the case (creating the case from this page when it is new),
        with the lines and ovals read from the drawing pad.

        Returns the case list (with the case chosen) and a message. Refuses, with a warning, a case
        made from another page (its image size differs).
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
            expected, cuts = read_strokes(drawing, view) if view else ([], [])
            store, created = self._case_for(name, shown)
        except (ValueError, FileNotFoundError) as e:
            gr.Warning(str(e))
            return keep
        case, label = store.put_diagram(name, found[index].bbox, label or found[index].id, egif or "", words or "", expected, cuts)
        how = "Created the test case" if created else "Added to"
        msg = (
            f"{how} **{name}**: diagram **{label}** with {describe(expected, cuts)} "
            f"({len(case.diagrams)} diagram(s) in the case). Open the **Test cases** tab to run it."
        )
        return gr.update(choices=store.names(), value=name), msg

    # ------------------------------------------------------------ helpers
    def _store(self) -> TestCaseStore:
        """The case store at the config's ``testcases.root``."""
        return TestCaseStore(load_config(self.config_path).testcases.root)

    def _drawing(self, shown, bbox, lines, ovals) -> tuple:
        """The drawing pad's value and view for a diagram of the analysed page (an empty pad when
        the page's file is not known)."""
        from .vision.image_utils import load_image

        path = getattr(shown, "page_path", None)
        if not path:
            return None, None
        return editor_value(load_image(str(path)), bbox, lines, ovals)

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
