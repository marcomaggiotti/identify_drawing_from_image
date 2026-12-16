"""The Analyse tab's Diagrams view, wired to Gradio: pick a diagram, click a segment, go to its detection.

The pictures, the hit test and the details are plain functions in
:mod:`drawing_identifier.ui_segments`; this module only connects them to the components laid out
in :func:`drawing_identifier.ui._result_views`:

* a thumbnail in the gallery picks a diagram: its picture, with every segment drawn and numbered,
  is shown large, with the list of its segments beside it;
* under it, how every VLM checked that diagram: the readings compared side by side and their
  consensus (the ``diagram_check`` step);
* a click on a segment in the picture (or on its name in the list) goes to that detection: the
  Detections tab opens with it pointed out in magenta on the page and its details below, with a
  button back to the diagram and one to show every detection again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .schema import DiagramGraph
from .ui_vlm import diagram_check_markdown
from .ui_segments import detection_markdown, diagram_segments, diagram_view, page_view, segment_at, view_zoom

NOTHING_HERE = "Nothing here: click on a shape, a line or a text, or pick it in the list beside the picture."


@dataclass
class Shown:
    """The analysis on screen: the working page (BGR, the graph's coordinates), its graph, and the
    analysed file (to make a test case of a diagram; ``None`` when unknown)."""

    image: np.ndarray
    graph: DiagramGraph
    page_path: str | None = None


class DiagramSegments:
    """The handlers of the diagram view. ``gr`` is the Gradio module, ``v`` the result views."""

    # what the Analyse button sets after the other result views (in ui._ResultViews.OUTPUTS)
    ANALYSIS_OUTPUTS = ("diagram_img", "segments", "check_md", "detection_md", "back_btn", "all_btn", "shown", "picked")
    # what picking a diagram in the gallery changes
    PICK = ("diagram_img", "segments", "check_md", "picked", "overlay", "detection_md", "back_btn", "all_btn")
    # what going to a detection changes
    GO = ("tabs", "overlay", "detection_md", "back_btn", "all_btn", "diagram_img", "segments", "check_md", "picked")
    # what showing every detection again changes
    ALL = ("overlay", "detection_md", "back_btn", "all_btn", "diagram_img", "segments", "check_md", "picked")

    def __init__(self, gr, v: Any = None):
        """Keep Gradio and the result views (``v`` is only needed to :meth:`connect`)."""
        self.gr, self.v = gr, v

    def connect(self) -> None:
        """Wire the gallery, the diagram picture, the segment list and the two buttons."""
        v = self.v
        v.diagrams_gal.select(self._gallery_handler(), [v.shown, v.picked], v.pick(*self.PICK))
        v.diagram_img.select(self._click_handler(), [v.shown, v.picked], v.pick(*self.GO))
        v.segments.input(self.on_segment, [v.shown, v.picked, v.segments], v.pick(*self.GO))  # user clicks only
        v.back_btn.click(self.on_back, None, [v.tabs])
        v.all_btn.click(self.on_all, [v.shown, v.picked], v.pick(*self.ALL))

    # ------------------------------------------------------------ Gradio-specific wrappers
    def _gallery_handler(self):
        """``on_gallery`` with the index of the clicked thumbnail: Gradio passes it to an argument
        annotated ``SelectData``."""

        def handler(shown, pick, evt):
            """Forward the thumbnail's index."""
            return self.on_gallery(shown, pick, int(evt.index))

        handler.__annotations__["evt"] = self.gr.SelectData
        return handler

    def _click_handler(self):
        """``on_click`` with the click position in the picture (in the picture's own pixels)."""

        def handler(shown, pick, evt):
            """Forward the click's position."""
            return self.on_click(shown, pick, float(evt.index[0]), float(evt.index[1]))

        handler.__annotations__["evt"] = self.gr.SelectData
        return handler

    # ------------------------------------------------------------ handlers
    def after_analysis(self, image: np.ndarray | None, g: DiagramGraph | None, page_path: str | None = None) -> tuple:
        """The diagram view after an analysis (``ANALYSIS_OUTPUTS`` order): the first diagram with
        its segments, nothing picked, the Detections tab's extras hidden."""
        gr = self.gr
        hidden = gr.update(visible=False)
        shown = None if image is None or g is None else Shown(image, g, page_path)
        if shown is None or not g.diagrams:
            return None, gr.update(choices=[], value=None, label="Segments of this diagram"), "", "", hidden, hidden, shown, None
        pick = {"diagram": 0, "segment": None}
        img, seg, check = self._diagram(shown, pick)
        return img, seg, check, "", hidden, hidden, shown, pick

    def on_gallery(self, shown: Shown | None, pick: dict | None, index: int) -> tuple:
        """A thumbnail was clicked (``PICK`` order): show that diagram and its segments; the
        Detections view shows every detection again."""
        gr = self.gr
        if shown is None or not 0 <= index < len(shown.graph.diagrams):
            return gr.update(), gr.update(), gr.update(), pick, gr.update(), gr.update(), gr.update(), gr.update()
        pick = {"diagram": index, "segment": None}
        img, seg, check = self._diagram(shown, pick)
        hidden = gr.update(visible=False)
        return img, seg, check, pick, page_view(shown.image, shown.graph), "", hidden, hidden

    def on_click(self, shown: Shown | None, pick: dict | None, x: float, y: float) -> tuple:
        """The diagram's picture was clicked at ``(x, y)`` of the (enlarged) picture: go to the
        segment there (``GO`` order)."""
        if shown is None or pick is None:
            return self._unchanged(pick)
        d = shown.graph.diagrams[pick["diagram"]]
        k = view_zoom(d)
        ref = segment_at(shown.graph, d, x / k, y / k)
        if ref is None:
            self.gr.Info(NOTHING_HERE)
            return self._unchanged(pick)
        return self._go(shown, pick, ref)

    def on_segment(self, shown: Shown | None, pick: dict | None, ref: str | None) -> tuple:
        """A segment was picked in the list: go to it (``GO`` order)."""
        if shown is None or pick is None or not ref:
            return self._unchanged(pick)
        return self._go(shown, pick, ref)

    def on_all(self, shown: Shown | None, pick: dict | None) -> tuple:
        """Show every detection again, nothing pointed out (``ALL`` order)."""
        gr = self.gr
        hidden = gr.update(visible=False)
        if shown is None:
            return gr.update(), "", hidden, hidden, gr.update(), gr.update(), gr.update(), pick
        pick = None if pick is None else {**pick, "segment": None}
        img, seg, check = self._diagram(shown, pick) if pick is not None else (gr.update(), gr.update(), gr.update())
        return page_view(shown.image, shown.graph), "", hidden, hidden, img, seg, check, pick

    def on_back(self):
        """Back to the Diagrams tab (where the diagram still shows the segment picked)."""
        return self.gr.Tabs(selected="diagrams")

    # ------------------------------------------------------------ helpers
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
        return img, seg, diagram_check_markdown(d)

    def _unchanged(self, pick: dict | None) -> tuple:
        """Nothing changes (``GO`` order); the picked state is given back as it is."""
        u = self.gr.update
        return u(), u(), u(), u(), u(), u(), u(), u(), pick
