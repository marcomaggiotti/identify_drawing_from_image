"""Test cases made by a person: they mark the diagrams on a page, the app is checked against them.

A test case is a folder ``<root>/<name>/`` with the page image and ``case.json``:

    {"name": "peirce-p12", "image": "image.jpg", "width": 2400, "height": 3200,
     "diagrams": [{"label": "D1", "bbox": [x0, y0, x1, y1], "egif": "...", "text": "...",
                   "lines": [{"a": [x, y], "b": [x, y], "heavy": true}],
                   "ovals": [{"bbox": [x0, y0, x1, y1]}]}],
     "notes": "..."}

The boxes and line ends are in the pixels of the image file itself (after its EXIF turn), so a
case does not depend on how the analysis crops, scales or rotates the page. The EGIF, the text and
the lines of each diagram are optional: when given, the reading of the matching diagram is compared
too. The lines and ovals are approximate: a line of the app counts as the expected one when both
its ends lie within ``line_tolerance`` (a share of the diagram's longer side) of the expected
ends, and a shape of the app counts as an expected oval when their boxes overlap by ``oval_iou``.

Running a case analyses the page, maps every diagram the app found back onto the image file's
pixels and pairs them one-to-one with the marked diagrams by box overlap (IoU):

* ``found``: IoU of at least ``found_iou``;
* ``similar``: IoU between ``similar_iou`` and ``found_iou`` (the right place, the wrong extent);
* ``merged``: the marked diagram lies inside a diagram of the app that was already paired with
  another marked diagram (two diagrams cropped as one);
* ``missed``: nothing of the app there.

The app's diagrams left over are ``extra``. The case's score is an F1 where a similar diagram
counts half. It passes with ``min_score`` or more and no diagram missed or merged: a few extra or
slightly-off boxes are tolerated, losing one of the person's diagrams is not. Where the person
wrote the words or drew the lines or ovals of a diagram, the case also needs the words read with a
similarity of at least ``min_text_similarity``, the lines found with a score of at least
``min_line_score`` and the ovals with ``min_oval_score``; ``CaseResult.reasons`` says what made a
case fail.

The package: :mod:`~.model` (the case documents), :mod:`~.store` (one folder per case),
:mod:`~.found` (the app's diagrams in the file's pixels), :mod:`~.compare` (pairing, scores,
running), :mod:`~.report` (Markdown), :mod:`~.view` and :mod:`~.drawing` (the pictures), and for the
editors :mod:`~.editor` (the elements of the diagram being edited, as the drawing pad changes them)
and :mod:`~.legend` (their colours and names in words). The pad itself is in
:mod:`drawing_identifier.ui_element_pad`.
"""

from .compare import MERGED_INSIDE, CaseResult, DiagramResult, compare, compare_lines, compare_ovals, line_distance, run_case, run_cases, save_results  # noqa: F401
from .drawing import draw_case  # noqa: F401
from .found import FoundDiagram, FoundLine, FoundShape, FoundText, found_diagrams  # noqa: F401
from .model import LINE_RE, NAME_RE, ExpectedDiagram, ExpectedLine, ExpectedOval, ExpectedText, TestCase, box_iou, clip_box, inside_share, lines_text, ovals_text, parse_lines, parse_ovals, safe_name  # noqa: F401
from .report import STATUS_ICON, result_markdown, summary_markdown  # noqa: F401
from .store import CASE_FILE, TestCaseStore, store_for  # noqa: F401
from .view import FOCUS_MARGIN, FOCUS_MAX_ZOOM, FOCUS_SIDE, View, focus_view, page_view, quarter_turn  # noqa: F401

__all__ = ["CASE_FILE", "CaseResult", "DiagramResult", "ExpectedDiagram", "ExpectedLine", "ExpectedOval", "ExpectedText", "FOCUS_MARGIN", "FOCUS_MAX_ZOOM", "FOCUS_SIDE", "FoundDiagram", "FoundLine", "FoundShape", "FoundText", "LINE_RE", "MERGED_INSIDE", "NAME_RE", "STATUS_ICON", "TestCase", "TestCaseStore", "View", "box_iou", "clip_box", "compare", "compare_lines", "compare_ovals", "draw_case", "focus_view", "found_diagrams", "inside_share", "line_distance", "lines_text", "ovals_text", "page_view", "parse_lines", "parse_ovals", "quarter_turn", "result_markdown", "run_case", "run_cases", "safe_name", "save_results", "store_for", "summary_markdown"]
