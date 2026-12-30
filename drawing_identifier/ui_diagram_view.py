"""The Analyse tab's Diagrams view, wired to Gradio: pick a diagram, click a segment to see its values.

The pictures, the hit test and the values are plain functions in
:mod:`drawing_identifier.ui_segments`; this module only connects them to the components laid out
in :func:`drawing_identifier.ui._result_views`:

* a thumbnail in the gallery picks a diagram: its own picture (the one the ``separate`` step cut
  out), with every segment drawn and numbered, is shown large, with the list of its segments
  beside it. The same event opens the diagram in the test-case form under the picture
  (:mod:`drawing_identifier.ui_diagram_case` wires it), so the picture, the segments and the form
  always show the same diagram;
* under it, how every VLM checked that diagram: the readings compared side by side and their
  consensus (the ``diagram_check`` step);
* a click on a segment in the picture (or on its name in the list) points it out in magenta on the
  picture and shows the values that identify it beside the picture: its kind, colour, position,
  centroid, number of points and what it touches. The page stays where it is (no other tab opens);
  a click on empty paper picks nothing again.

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
from .ui_segments import diagram_segments, diagram_view, segment_at, segment_details, view_zoom

CHECK_PENDING = "*The VLMs check each diagram near the end of the analysis: their readings appear here when it is done.*"


@dataclass
class Shown:
    """The analysis on screen: the working page (BGR, the graph's coordinates), its graph, each
    diagram's own picture by its id (cut out by ``separate``; a diagram without one is cropped from
    the page), and the analysed file (to make a test case of a diagram; ``None`` when unknown). A
    page is read several times in one analysis (as its steps are done, or at each step the person
    clicks): ``run`` is the same for all of these, and ``running`` says whether more is to come."""

    image: np.ndarray
    graph: DiagramGraph
    page_path: str | None = None
    run: str = field(default_factory=lambda: uuid4().hex)
    running: bool = False
    pictures: dict[str, np.ndarray] = field(default_factory=dict)
    page: np.ndarray | None = None  # the whole working page, prose included (``image`` may be the diagrams only)

    @property
    def whole_page(self) -> np.ndarray:
        """The whole working page (prose included), the page the triage rectangles are drawn on."""
        return self.page if self.page is not None else self.image

    def picture(self, d: dict) -> np.ndarray:
        """The diagram's own picture when it has one of its box's size, else its box on the page."""
        x0, y0, x1, y1 = (int(round(v)) for v in d["bbox"])
        own = self.pictures.get(d["id"])
        if own is not None and own.shape[:2] == (y1 - y0, x1 - x0):
            return own
        h, w = self.image.shape[:2]
        return self.image[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]


class DiagramSegments:
    """The handlers of the diagram view. ``gr`` is the Gradio module, ``v`` the result views."""

    # what the Analyse button sets after the other result views (in ui._ResultViews.OUTPUTS); the change
    # of ``shown`` then opens a diagram
    ANALYSIS_OUTPUTS = ("segment_info", "shown", "picked")
    # what opening a diagram changes
    OPEN = ("diagrams_gal", "diagram_img", "segments", "segment_info", "check_md", "picked")
    # what picking a segment changes
    PICK = ("diagram_img", "segments", "segment_info", "picked")

    def __init__(self, gr, v: Any = None):
        """Keep Gradio and the result views (``v`` is only needed to :meth:`connect`)."""
        self.gr, self.v = gr, v

    def connect(self, clicks: bool = True) -> None:
        """Wire the diagram picture and the segment list (the test-case form wires the gallery, since
        a thumbnail opens the diagram in both). ``clicks=False`` leaves the picture's clicks to the
        segment editor (:mod:`drawing_identifier.ui_segment_edit`), which picks or adds with them."""
        v = self.v
        if clicks:
            v.diagram_img.select(self._click_handler(), [v.shown, v.picked], v.pick(*self.PICK))
        v.segments.input(self.on_segment, [v.shown, v.picked, v.segments], v.pick(*self.PICK))  # user clicks only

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
    def after_analysis(self, image: np.ndarray | None, g: DiagramGraph | None, page_path: str | None = None,
                       pictures: dict[str, np.ndarray] | None = None, **reading) -> tuple:
        """What was read (``ANALYSIS_OUTPUTS`` order); no diagram is picked until the change of
        ``shown`` opens one. ``pictures``: each diagram's own picture by its id; ``reading``: the
        ``run`` it belongs to and whether it is still ``running``. The graph is copied: the next
        step changes it."""
        shown = None if image is None or g is None else Shown(image, g.model_copy(deep=True), page_path, pictures=dict(pictures or {}), **reading)
        return "", shown, None

    def open(self, shown: Shown | None, index: int, pick: dict | None = None) -> tuple:
        """Show diagram ``index`` with its segments, its thumbnail marked, no segment picked (``OPEN``
        order), or nothing when there is no such diagram. ``pick`` (what was picked before) is
        not needed: opening a diagram always starts with nothing picked."""
        gr = self.gr
        new = {"diagram": index, "segment": None}
        if self._picked(shown, new) is None:
            nothing = gr.update(choices=[], value=None, label="Segments of this diagram")
            return gr.update(), None, nothing, "", "", None
        img, seg, info, check = self._diagram(shown, new)
        return gr.update(selected_index=index), img, seg, info, check, new

    def on_click(self, shown: Shown | None, pick: dict | None, x: float, y: float) -> tuple:
        """The diagram's picture was clicked at ``(x, y)`` of the (enlarged) picture: pick the
        segment there, or nothing when the click was on empty paper (``PICK`` order)."""
        d = self._picked(shown, pick)
        if d is None:
            return self._unchanged(pick)
        k = view_zoom(d)
        return self._pick(shown, pick, segment_at(shown.graph, d, x / k, y / k))

    def on_segment(self, shown: Shown | None, pick: dict | None, ref: str | None) -> tuple:
        """A segment was picked in the list: point it out (``PICK`` order)."""
        if self._picked(shown, pick) is None or not ref:
            return self._unchanged(pick)
        return self._pick(shown, pick, ref)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _picked(shown: Shown | None, pick: dict | None) -> dict | None:
        """The picked diagram, if there is one (the page may have been read again since, with fewer)."""
        if shown is None or pick is None or not 0 <= pick["diagram"] < len(shown.graph.diagrams):
            return None
        return shown.graph.diagrams[pick["diagram"]]

    def _pick(self, shown: Shown, pick: dict, ref: str | None) -> tuple:
        """Point the segment ``ref`` out on the diagram's picture and in the list, with its values
        beside them (``PICK`` order); ``None`` picks nothing."""
        pick = {**pick, "segment": ref}
        img, seg, info, _ = self._diagram(shown, pick)
        return img, seg, info, pick

    def _diagram(self, shown: Shown, pick: dict) -> tuple:
        """The picked diagram's picture (the picked segment pointed out), its segment list, the
        picked segment's values and how the VLMs checked the diagram."""
        g = shown.graph
        d = g.diagrams[pick["diagram"]]
        ref = pick.get("segment")
        img = diagram_view(shown.picture(d), g, d, ref)
        seg = self.gr.update(choices=diagram_segments(g, d), value=ref, label=f"Segments of {d['id']} (click one to see its values)")
        checked = any(x.get("check") for x in g.diagrams)
        return img, seg, segment_details(g, d, ref), CHECK_PENDING if shown.running and not checked else diagram_check_markdown(d)

    def _unchanged(self, pick: dict | None) -> tuple:
        """Nothing changes (``PICK`` order); the picked state is given back as it is."""
        u = self.gr.update
        return u(), u(), u(), pick
