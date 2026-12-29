"""The case's page, or one diagram enlarged, with the marked diagrams, their expected lines and ovals,
and after a run the app's diagrams.
"""

from __future__ import annotations

import cv2
import numpy as np

from .compare import CaseResult
from .model import ExpectedDiagram, ExpectedLine, TestCase
from .view import View, page_view

MARKED = (0, 170, 0)  # BGR: the person's diagrams, lines and ovals
MISSED = (0, 0, 220)  # what the last run did not find
PAIRED = (220, 120, 0)  # the app's diagrams paired with a marked one
EXTRA = (0, 140, 255)  # the app's diagrams no marked one matched
SELECTION = (0, 0, 255)  # what the person is marking


def draw_case(
    image_bgr: np.ndarray, case: TestCase, result: CaseResult | None = None, *,
    pending: list | None = None, view: View | None = None, selection: list | None = None,
) -> np.ndarray:
    """The page (or the ``view``'s part of it, enlarged) with the marked diagrams and, after a run,
    the app's diagrams.

    The marked diagrams are green, a missed one red; paired app diagrams are blue, extra ones
    orange. Each marked diagram's expected lines and ovals are drawn over it, named (L1, L2… and
    O1, O2…, as in the drawing pad's element list), green (red when the last run did not find them);
    a heavy line is drawn thicker. ``pending`` is a first corner (or line end) clicked, drawn as a
    dot; ``selection`` a box selected for marking, in red. Without a ``view`` the whole page is
    drawn, turned upright as the case says (:func:`~.view.page_view`).
    """
    canvas = _Canvas(image_bgr, view or page_view(case))
    outcome = _Outcome(result)
    for d in case.diagrams:
        canvas.marked_diagram(d, outcome)
    if result:
        canvas.app_diagrams(result)
    canvas.marking(pending, selection)
    return canvas.img


class _Outcome:
    """What the last run said of each marked diagram: whether it was missed, and which of its lines
    and ovals (numbered from 1) were not found. Nothing is lost before a run."""

    def __init__(self, result: CaseResult | None):
        """Index the run's results by the marked diagrams' labels."""
        diagrams = result.diagrams if result else []
        self.status = {d.label: d.status for d in diagrams}
        self.lost_lines = {d.label: set(d.lines_missing) for d in diagrams}
        self.lost_ovals = {d.label: set(d.ovals_missing) for d in diagrams}
        self.lost_texts = {d.label: set(d.texts_missing) for d in diagrams}

    def missed(self, label: str) -> bool:
        """Whether the diagram ``label`` was missed."""
        return self.status.get(label) == "missed"

    def line_lost(self, label: str, number: int) -> bool:
        """Whether the expected line ``number`` of the diagram ``label`` was not found."""
        return self.missed(label) or number in self.lost_lines.get(label, ())

    def oval_lost(self, label: str, number: int) -> bool:
        """Whether the expected oval ``number`` of the diagram ``label`` was not found."""
        return self.missed(label) or number in self.lost_ovals.get(label, ())

    def text_lost(self, label: str, number: int) -> bool:
        """Whether the expected text ``number`` of the diagram ``label`` was not found."""
        return self.missed(label) or number in self.lost_texts.get(label, ())


class _Canvas:
    """The picture being drawn: the view's part of the page, enlarged and turned, with a pen as
    wide as suits its size. Everything is given in the file's pixels and drawn where the view
    shows it."""

    def __init__(self, image_bgr: np.ndarray, view: View):
        """Cut, enlarge and turn the view's part of the page."""
        self.view = view
        self.img = view.picture(image_bgr)
        self.pen = max(2, round(max(self.img.shape[:2]) / 500))

    def marked_diagram(self, d: ExpectedDiagram, outcome: _Outcome) -> None:
        """A diagram the person marked: its box, its expected lines, ovals and texts, each green, or
        red when the last run did not find it."""
        self.labelled_box(d.bbox, MISSED if outcome.missed(d.label) else MARKED, d.label, above=True)
        for k, ln in enumerate(d.lines, 1):
            self.line(ln, MISSED if outcome.line_lost(d.label, k) else MARKED, f"L{k}")
        for k, o in enumerate(d.ovals, 1):
            self.oval(o.bbox, MISSED if outcome.oval_lost(d.label, k) else MARKED, f"O{k}")
        for k, t in enumerate(d.texts, 1):
            self.text_box(t.bbox, MISSED if outcome.text_lost(d.label, k) else MARKED, f"T{k}")

    def app_diagrams(self, result: CaseResult) -> None:
        """The app's diagrams of the last run: those paired with a marked diagram, then the extra ones."""
        for d in result.diagrams:
            if d.found_bbox and d.status in ("found", "similar"):
                self.labelled_box(d.found_bbox, PAIRED, d.found_id or "", above=False)
        for f in result.extra:
            self.labelled_box(f.bbox, EXTRA, f"{f.id} extra", above=False)

    def marking(self, pending: list | None, selection: list | None) -> None:
        """What the person is marking: the box selected, and the first corner clicked as a dot."""
        if selection:
            x0, y0, x1, y1 = self.view.pixel_box(selection)
            cv2.rectangle(self.img, (x0, y0), (x1, y1), SELECTION, self.pen)
        if pending:
            cv2.circle(self.img, self.view.pixel(pending[0], pending[1]), 3 * self.pen, SELECTION, -1)

    def line(self, ln: ExpectedLine, colour: tuple, name: str) -> None:
        """One expected line (along its freehand path when it has one), thicker when heavy, with a dot
        at each end and its name by its middle."""
        points = [self.view.pixel(*p) for p in (ln.path if len(ln.path) > 2 else [ln.a, ln.b])]
        a, b = points[0], points[-1]
        pen = self.pen
        cv2.polylines(self.img, [np.array(points, np.int32)], False, colour, pen * (2 if ln.heavy else 1), cv2.LINE_AA)
        for p in (a, b):
            cv2.circle(self.img, p, 2 * pen, colour, -1)
        mx, my = points[len(points) // 2] if len(points) > 2 else ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
        middle = (mx + pen, my - 2 * pen)
        cv2.putText(self.img, name, middle, cv2.FONT_HERSHEY_SIMPLEX, max(0.4, pen / 4), colour, max(1, pen // 2), cv2.LINE_AA)

    def oval(self, bbox: list[float], colour: tuple, name: str) -> None:
        """One expected oval: the ellipse that fills its box, named at its top."""
        x0, y0, x1, y1 = self.view.pixel_box(bbox)
        pen = self.pen
        centre, axes = ((x0 + x1) // 2, (y0 + y1) // 2), (max(1, (x1 - x0) // 2), max(1, (y1 - y0) // 2))
        cv2.ellipse(self.img, centre, axes, 0, 0, 360, colour, pen, cv2.LINE_AA)
        at = (centre[0] - 3 * pen, y0 + 5 * pen)
        cv2.putText(self.img, name, at, cv2.FONT_HERSHEY_SIMPLEX, max(0.4, pen / 4), colour, max(1, pen // 2), cv2.LINE_AA)

    def text_box(self, bbox: list[float], colour: tuple, name: str) -> None:
        """One expected text: a thin rectangle round it, named at its upper left corner."""
        x0, y0, x1, y1 = self.view.pixel_box(bbox)
        pen = self.pen
        cv2.rectangle(self.img, (x0, y0), (x1, y1), colour, max(1, pen // 2), cv2.LINE_AA)
        cv2.putText(self.img, name, (x0, max(10, y0 - pen)), cv2.FONT_HERSHEY_SIMPLEX, max(0.35, pen / 5), colour, max(1, pen // 2), cv2.LINE_AA)

    def labelled_box(self, bbox: list[float], colour: tuple, label: str, above: bool) -> None:
        """One labelled rectangle: the label above the box (a marked diagram) or inside its bottom
        (the app's)."""
        x0, y0, x1, y1 = self.view.pixel_box(bbox)
        pen = self.pen
        cv2.rectangle(self.img, (x0, y0), (x1, y1), colour, pen)
        at = (x0 + pen, max(12, self._label_y(y0, y1, above)))
        cv2.putText(self.img, label, at, cv2.FONT_HERSHEY_SIMPLEX, max(0.5, pen / 3), colour, max(1, pen // 2 + 1), cv2.LINE_AA)

    def _label_y(self, y0: int, y1: int, above: bool) -> int:
        """Where a box's label is written: inside its bottom for the app's boxes; above a marked
        box, or inside its top when there is no room above it."""
        if not above:
            return y1 - 2 * self.pen
        return y0 - 2 * self.pen if y0 > 20 * self.pen else y0 + 12 * self.pen
