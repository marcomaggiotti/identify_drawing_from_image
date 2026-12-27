"""The Analyse tab's Diagrams view, wired to Gradio: pick a diagram, click a segment, go to its detection.

The pictures, the hit test and the details are plain functions in
:mod:`drawing_identifier.ui_segments`; this module only connects them to the components laid out
in :func:`drawing_identifier.ui._result_views`:

* a thumbnail in the gallery picks a diagram: its picture, with every segment drawn and numbered,
  is shown large, with the list of its segments beside it. The same event opens the diagram in the
  test-case form under the picture (:mod:`drawing_identifier.ui_diagram_case` wires it), so the
  picture, the segments and the form always show the same diagram;
* under it, how every VLM checked that diagram: the readings compared side by side and their
  consensus (the ``diagram_check`` step);
* a click on a segment in the picture (or on its name in the list) goes to that detection: the
  Detections tab opens with it pointed out in magenta on the page and its details below, with a
  button back to the diagram and one to show every detection again.

An analysis only sets what was read (:class:`Shown`, a ``State``); that change then opens the
diagram, on the first reading of a page and whenever the page is read again.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import numpy as np

from .schema import DiagramGraph
from .ui_vlm import diagram_check_markdown
from .ui_segments import detection_markdown, diagram_segments, diagram_view, page_view, segment_at, view_zoom

NOTHING_HERE = "Nothing here: click on a shape, a line or a text, or pick it in the list beside the picture."
CHECK_PENDING = "*The VLMs check each diagram near the end of the analysis: their readings appear here when it is done.*"


@dataclass
class Shown:
    """The analysis on screen: the working page (BGR, the graph's coordinates), its graph, and the
    analysed file (to make a test case of a diagram; ``None`` when unknown). A page is read several
    times in one analysis (as its steps are done, or at each step the person clicks): ``run`` is the
    same for all of these, and ``running`` says whether more is to come."""

    image: np.ndarray
    graph: DiagramGraph
    page_path: str | None = None
    run: str = field(default_factory=lambda: uuid4().hex)
    running: bool = False


class DiagramSegments:
    """The handlers of the diagram view. ``gr`` is the Gradio module, ``v`` the result views."""

    # what the Analyse button sets after the other result views (in ui._ResultViews.OUTPUTS); the change
    # of ``shown`` then opens a diagram
    ANALYSIS_OUTPUTS = ("detection_md", "back_btn", "all_btn", "shown", "picked")
    # what opening a diagram changes
    OPEN = ("diagrams_gal", "diagram_img", "segments", "check_md", "picked", "overlay", "detection_md", "back_btn", "all_btn")
    # what going to a detection changes
    GO = ("tabs", "overlay", "detection_md", "back_btn", "all_btn", "diagram_img", "segments", "check_md", "picked")
    # what showing every detection again changes
    ALL = ("overlay", "detection_md", "back_btn", "all_btn", "diagram_img", "segments", "check_md", "picked")

    def __init__(self, gr, v: Any = None):
        """Keep Gradio and the result views (``v`` is only needed to :meth:`connect`)."""
        self.gr, self.v = gr, v

    def connect(self) -> None:
        """Wire the diagram picture, the segment list and the two buttons (the test-case form wires the
        gallery, since a thumbnail opens the diagram in both)."""
        v = self.v
        v.diagram_img.select(self._click_handler(), [v.shown, v.picked], v.pick(*self.GO))
        v.segments.input(self.on_segment, [v.shown, v.picked, v.segments], v.pick(*self.GO))  # user clicks only
        v.back_btn.click(self.on_back, None, [v.tabs])
        v.all_btn.click(self.on_all, [v.shown, v.picked], v.pick(*self.ALL))

    # ------------------------------------------------------------ Gradio-specific wrappers
    def _click_handler(self):
        """``on_click`` with the click position in the picture (in the picture's own pixels): Gradio
        passes it to an argument annotated ``SelectData``."""

        def handler(shown, pick, evt):
            """Forward the click's position."""
            return self.on_click(shown, pick, float(evt.index[0]), float(evt.index[1]))

        handler.__annotations__["evt"] = self.gr.SelectData
        return handler

    # ------------------------------------------------------------ handlers
    def after_analysis(self, image: np.ndarray | None, g: DiagramGraph | None, page_path: str | None = None, **reading) -> tuple:
        """What was read (``ANALYSIS_OUTPUTS`` order), with the Detections tab's extras hidden; no
        diagram is picked until the change of ``shown`` opens one. ``reading``: the ``run`` it belongs
        to and whether it is still ``running``. The graph is copied: the next step changes it."""
        hidden = self.gr.update(visible=False)
        shown = None if image is None or g is None else Shown(image, g.model_copy(deep=True), page_path, **reading)
        return "", hidden, hidden, shown, None

    def open(self, shown: Shown | None, index: int, pick: dict | None = None) -> tuple:
        """Show diagram ``index`` with its segments, its thumbnail marked (``OPEN`` order), or nothing
        when there is no such diagram. ``pick`` is what was picked before: when a detection was
        pointed out on the page, the page shows every detection again."""
        gr = self.gr
        hidden = gr.update(visible=False)
        new = {"diagram": index, "segment": None}
        if self._picked(shown, new) is None:
            nothing = gr.update(choices=[], value=None, label="Segments of this diagram")
            return gr.update(), None, nothing, "", None, gr.update(), "", hidden, hidden
        img, seg, check = self._diagram(shown, new)
        page = page_view(shown.image, shown.graph) if pick and pick.get("segment") else gr.update()
        return gr.update(selected_index=index), img, seg, check, new, page, "", hidden, hidden

    def on_click(self, shown: Shown | None, pick: dict | None, x: float, y: float) -> tuple:
        """The diagram's picture was clicked at ``(x, y)`` of the (enlarged) picture: go to the
        segment there (``GO`` order)."""
        d = self._picked(shown, pick)
        if d is None:
            return self._unchanged(pick)
        k = view_zoom(d)
        ref = segment_at(shown.graph, d, x / k, y / k)
        if ref is None:
            self.gr.Info(NOTHING_HERE)
            return self._unchanged(pick)
        return self._go(shown, pick, ref)

    def on_segment(self, shown: Shown | None, pick: dict | None, ref: str | None) -> tuple:
        """A segment was picked in the list: go to it (``GO`` order)."""
        if self._picked(shown, pick) is None or not ref:
            return self._unchanged(pick)
        return self._go(shown, pick, ref)

    def on_all(self, shown: Shown | None, pick: dict | None) -> tuple:
        """Show every detection again, nothing pointed out (``ALL`` order)."""
        gr = self.gr
        hidden = gr.update(visible=False)
        if shown is None:
            return gr.update(), "", hidden, hidden, gr.update(), gr.update(), gr.update(), pick
        pick = None if pick is None else {**pick, "segment": None}
        img, seg, check = self._diagram(shown, pick) if self._picked(shown, pick) else (gr.update(), gr.update(), gr.update())
        return page_view(shown.image, shown.graph), "", hidden, hidden, img, seg, check, pick

    def on_back(self):
        """Back to the Diagrams tab (where the diagram still shows the segment picked)."""
        return self.gr.Tabs(selected="diagrams")

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _picked(shown: Shown | None, pick: dict | None) -> dict | None:
        """The picked diagram, if there is one (the page may have been read again since, with fewer)."""
        if shown is None or pick is None or not 0 <= pick["diagram"] < len(shown.graph.diagrams):
            return None
        return shown.graph.diagrams[pick["diagram"]]

    def _go(self, shown: Shown, pick: dict, ref: str) -> tuple:
        """Go to one detection (``GO`` order): open the Detections tab with it pointed out on the
        page and its details below, and point it out on the diagram's picture and in the list too."""
        gr = self.gr
        g = shown.graph
        d = g.diagrams[pick["diagram"]]
        pick = {**pick, "segment": ref}
        img, seg, check = self._diagram(shown, pick)
        return (
            gr.Tabs(selected="detections"),
            page_view(shown.image, g, ref),
            detection_markdown(g, ref, d["id"]),
            gr.update(value=f"← Back to diagram {d['id']}", visible=True),
            gr.update(visible=True),
            img,
            seg,
            check,
            pick,
        )

    def _diagram(self, shown: Shown, pick: dict) -> tuple:
        """The picked diagram's picture, its segment list (the picked segment pointed out) and how
        the VLMs checked it."""
        g = shown.graph
        d = g.diagrams[pick["diagram"]]
        ref = pick.get("segment")
        img = diagram_view(shown.image, g, d, ref)
        seg = self.gr.update(choices=diagram_segments(g, d), value=ref, label=f"Segments of {d['id']} (click one to go to it)")
        checked = any(x.get("check") for x in g.diagrams)
        return img, seg, CHECK_PENDING if shown.running and not checked else diagram_check_markdown(d)

    def _unchanged(self, pick: dict | None) -> tuple:
        """Nothing changes (``GO`` order); the picked state is given back as it is."""
        u = self.gr.update
        return u(), u(), u(), u(), u(), u(), u(), u(), pick
