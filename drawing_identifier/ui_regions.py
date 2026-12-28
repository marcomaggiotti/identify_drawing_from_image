"""The triage rectangles, corrected by hand: in the Steps tab, above the notebook, the whole working
page with the diagram rectangles triage found (D1, D2…) on the left, and the same rectangles as a
table on the right, with the button that runs triage again with them.

- The **pad** on the left is a React component (``RegionPad``, bundled with the test-case pad in
  ``resources/element_pad.js``): click a rectangle to pick it, drag it to move it, drag a handle to
  resize it, *Draw rectangle* to add one round a diagram triage missed, Delete to remove one.
- The **table** on the right lists them: the top-left corner (x, y), width and height, in pixels
  of the working page. Typing in it moves the rectangle on the pad; changing a rectangle on the
  pad updates the table at once.
- **Re-run triage with these rectangles** (wired in :mod:`drawing_identifier.ui_stepwise`) runs
  triage with them, and, when ticked, the steps after it.

After every analysis (full or step by step) the pad and the table show what triage found; the pad's
rectangles are what the re-run uses.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .ui_components import Components

HEADERS = ["diagram", "x", "y", "width", "height"]
TEMPLATE = '<div class="ep-root"></div>'  # never changes, so Gradio never redraws it over React's pad
MOUNT = "RegionPad.mount(element, props, watch, trigger);"
HELP = (
    "**Diagram rectangles found by triage**, in pixels of the working page. Correct them **by hand on the page** "
    "(drag to move, handles to resize, *Draw rectangle* for a diagram triage missed, Delete for a wrong one) "
    "or **type in the table**: both stay the same. Then re-run triage with them."
)
EMPTY_ROW = ["", None, None, None, None]


def build_region_editor(gr) -> Components:
    """Lay out the pad (left) and the table with the re-run button (right); returns the components."""
    from .ui_element_pad import _bundle_url

    with gr.Accordion("Triage: the diagram rectangles, to correct by hand", open=True):
        with gr.Row(equal_height=False):
            with gr.Column(scale=3, min_width=360):
                pad = gr.HTML(
                    "", html_template=TEMPLATE, js_on_load=MOUNT, head=f'<script src="{_bundle_url()}"></script>',
                    elem_id="region-pad", elem_classes=["region-pad"], padding=False, container=False,
                )
            with gr.Column(scale=2, min_width=280):
                gr.Markdown(HELP)
                table = gr.Dataframe(
                    headers=HEADERS, datatype=["str", "number", "number", "number", "number"], type="array",
                    row_count=(1, "dynamic"), col_count=(len(HEADERS), "fixed"), interactive=True, label="Diagram rectangles",
                    value=[EMPTY_ROW],
                )
                rerun = gr.Button("↻ Re-run triage with these rectangles", variant="primary")
                rerun_next = gr.Checkbox(True, label="then re-run the steps after triage")
    return Components(pad=pad, table=table, rerun=rerun, rerun_next=rerun_next)


def connect_region_editor(gr, editor: Components, shown) -> None:
    """Keep the pad and the table the same, and fill both after every analysis (``shown`` changes)."""

    def from_pad(pad: str):
        """The pad changed by hand: the table follows."""
        return rows_of(rects_of_pad(pad))

    def from_table(rows, pad: str):
        """The table was typed in: the pad follows (rows that cannot be read are left out, with a word)."""
        rects, bad = regions_from_rows(rows)
        if bad:
            gr.Warning(f"Row(s) {', '.join(map(str, bad))} left out: x, y, width and height must be numbers, the size above 0.")
        return with_rects(pad, rects)

    editor.pad.input(from_pad, editor.pad, editor.table, queue=False, show_progress="hidden")
    editor.table.input(from_table, [editor.table, editor.pad], editor.pad, queue=False, show_progress="hidden")
    shown.change(lambda s: (rows_of(regions_of(s)), pad_value(s)), shown, [editor.table, editor.pad], queue=False, show_progress="hidden")


# ---------------------------------------------------------------------------- values
def regions_of(shown) -> list[list[int]]:
    """The triage rectangles ``[x0, y0, x1, y1]`` of the analysis on screen (none without one)."""
    if shown is None:
        return []
    return [[int(v) for v in r] for r in (shown.graph.page or {}).get("diagram_regions") or []]


def pad_value(shown) -> str:
    """The pad's value for the analysis on screen: the whole working page's picture, its size and
    the triage rectangles, as JSON; empty without an analysis."""
    from .ui_pictures import picture_file

    if shown is None:
        return ""
    page = shown.whole_page
    h, w = page.shape[:2]
    digest = hashlib.sha256(page[::16, ::16].tobytes()).hexdigest()[:16]
    picture = picture_file(f"triage-page:{w}x{h}:{digest}", lambda: page)
    return json.dumps({"picture": picture, "size": [w, h], "rects": regions_of(shown)})


def rects_of_pad(pad: str | dict | None) -> list[list[int]]:
    """The rectangles the pad holds (as the person left them), or none when it holds nothing readable."""
    value = _parsed(pad)
    out = []
    for r in (value or {}).get("rects") or []:
        try:
            x0, y0, x1, y1 = (int(round(float(v))) for v in r)
        except (TypeError, ValueError):
            continue
        if x1 > x0 and y1 > y0:
            out.append([x0, y0, x1, y1])
    return out


def with_rects(pad: str | dict | None, rects: list[list[int]]) -> str:
    """The pad's value with other rectangles (the page stays); unchanged when the pad holds no page."""
    value = _parsed(pad)
    if not value:
        return pad if isinstance(pad, str) else ""
    value = {k: v for k, v in value.items() if k != "edited"}
    return json.dumps({**value, "rects": rects})


def rows_of(rects: list[list[int]]) -> list[list[Any]]:
    """The table's rows: one per rectangle (diagram, x, y, width, height), or one empty row."""
    return [[f"D{i}", x0, y0, x1 - x0, y1 - y0] for i, (x0, y0, x1, y1) in enumerate(rects, 1)] or [EMPTY_ROW]


def region_rows(graph) -> list[list[Any]]:
    """The table's rows for a graph's triage rectangles."""
    regions = ((graph.page or {}).get("diagram_regions") or []) if graph is not None else []
    return rows_of([[int(v) for v in r] for r in regions])


def regions_from_rows(rows) -> tuple[list[list[int]], list[int]]:
    """The rectangles ``[x0, y0, x1, y1]`` of the table's rows, and the numbers (from 1) of the
    rows left out because a value is missing or not a number, or the size is not positive. Empty
    rows are ignored without a word."""
    rects, bad = [], []
    for i, row in enumerate(rows or [], 1):
        cells = list(row)[1:5] if row is not None else []
        if all(c in (None, "") for c in cells):
            continue
        try:
            x, y, w, h = (float(c) for c in cells)
        except (TypeError, ValueError):
            bad.append(i)
            continue
        if w <= 0 or h <= 0:
            bad.append(i)
            continue
        rects.append([int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))])
    return rects, bad


def _parsed(pad: str | dict | None) -> dict | None:
    """The pad's value as a dict, or None."""
    if isinstance(pad, dict):
        return pad
    try:
        value = json.loads(pad) if isinstance(pad, str) and pad.strip() else None
    except ValueError:
        return None
    return value if isinstance(value, dict) else None
