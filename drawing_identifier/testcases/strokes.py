"""What a person draws by hand over a diagram, read as the test case's expected lines and ovals.

The test case editors (the Analyse tab's *Add this diagram to a test case* and the Test cases tab)
show the diagram enlarged, and turned upright, in a drawing pad with three brushes:

* **red**: a heavy line (a line of identity);
* **blue**: a thin line;
* **green**: an oval, or any closed shape (in an existential graph every closed curve is a cut).

Nothing is typed: :func:`read_strokes` turns the strokes into :class:`~drawing_identifier.testcases.ExpectedLine`
(the two farthest points of a red or blue stroke are its ends) and
:class:`~drawing_identifier.testcases.ExpectedOval` (the box round a green stroke), mapped back onto
the image file's pixels (the zoom and the turn undone). What is already expected is drawn on the
pad the same way (:func:`editor_value`), each element named on the picture under it (L1, L2… and
O1, O2…), so the person corrects it with the eraser and the brushes. :func:`read_edits` then tells
which of the drawn elements are still there and which strokes are new: only what the person changed
is read again, so an element left alone keeps its exact place and two lines that touch (a
ligature) stay two lines. The element list beside the pad
(:mod:`drawing_identifier.testcases.editor`) is built on it. A new stroke must be drawn on its own:
two new lines of the same colour that touch are read as one.

A pad may also come back out of step with the diagram now open; :mod:`drawing_identifier.testcases.pad_version`
tells whether its strokes are the ones to read.
"""

from __future__ import annotations

from typing import Any, Iterable

import cv2
import numpy as np

from .model import ExpectedLine, ExpectedOval
from .pad_version import OUTSIDE, at_pad_size, write_version
from .view import PAD_SIZE, View


HEAVY = (220, 30, 30)
THIN = (30, 90, 230)
OVAL = (20, 160, 40)
BRUSHES = (HEAVY, THIN, OVAL)  # a stroke's kind is its brush's index: 0 heavy, 1 thin, 2 oval
BRUSH_COLORS = ["#dc1e1e", "#1e5ae6", "#14a028"]  # the same, for the pad's colour picker: red, blue, green
LEGEND = "🟥 **red**: a heavy line (line of identity) · 🟦 **blue**: a thin line · 🟩 **green**: an oval or any closed shape (a cut)"
MAX_COLOR_DISTANCE = 120  # a pixel farther than this from every brush colour is not a stroke (an eraser edge, a blend)
MIN_STROKE = 8  # a stroke shorter than this (picture pixels) is a slip of the mouse, ignored
CROSSING = 17  # a stroke cut by another colour drawn over it is mended across a gap up to this wide (picture pixels)
KEPT_SHARE = 0.5  # an element drawn on the pad is still there while this share of its stroke is
MIN_SEEN = 8  # an element with fewer pixels than this in sight is hidden under the others (picture pixels)
LEFTOVER_SHARE = 0.8  # a piece lying this much on an erased element is what the eraser left of it, not a new stroke
SELECTED = (255, 214, 0)  # the glow under the element picked in the list (RGB, on the picture, never a stroke)
NAME_INK = (110, 40, 120)  # the elements' names on the picture (L1, O1…): a violet no brush uses


def pen_width(shape: tuple) -> int:
    """The width the expected elements are drawn with on a pad of this shape (picture pixels); a
    heavy line is drawn twice as wide."""
    return max(3, round(max(shape[:2]) / 220))


def editor_value(
    image_bgr: np.ndarray, bbox: list[float], lines: Iterable[ExpectedLine] = (), ovals: Iterable[ExpectedOval] = (),
    rotation: int = 0, selected: tuple[str, int] | None = None, version: int = 0,
) -> tuple[dict, View]:
    """The drawing pad for the diagram at ``bbox`` (image file pixels) and the view it uses.

    The background is the diagram enlarged (with some room round it) and turned ``rotation``
    degrees clockwise, so a page scanned on its side is shown upright, in the middle of a picture
    that always has the same size (:meth:`View.on_pad` says why). The expected lines and ovals
    are drawn on a transparent layer above it in the brushes' colours, ready to be corrected, and
    their names are written on the background beside them (L1, L2… for the lines, O1, O2… for the
    ovals, as in the element list and on the case's page). ``selected`` (``("line", i)`` or
    ``("oval", i)``, counted from 0 among its kind) glows yellow under its stroke. ``version`` is
    the number the strokes carry (:mod:`~.testcases.pad_version`). Returns the pad's value
    (``background``, ``layers``, ``composite``) and the view, which :func:`read_strokes` and
    :func:`read_edits` need to map the strokes back onto the file.

    The strokes are only on the layer (there is no ``composite``: Gradio would show that picture
    under the layer, and an erased stroke would still be seen).
    """
    h, w = image_bgr.shape[:2]
    view = View.on_pad(bbox, w, h, rotation)
    bg = np.full((PAD_SIZE[1], PAD_SIZE[0], 3), OUTSIDE, np.uint8)
    bg[view.area] = view.picture(image_bgr)[:, :, ::-1]  # RGB
    layer = np.zeros((*bg.shape[:2], 4), np.uint8)
    pen = pen_width(bg.shape)
    lines, ovals = list(lines), list(ovals)
    picked = _picked(selected, lines, ovals)
    if picked is not None:
        _glow(bg, view, picked, pen)
    for ln in lines:
        paint_line(layer, view, ln, (*(HEAVY if ln.heavy else THIN), 255), pen)
    for o in ovals:
        paint_oval(layer, view, o, (*OVAL, 255), pen)
    _name_elements(bg, view, lines, ovals, pen)
    layer = _on_picture(layer, view)
    write_version(layer, version)
    return {"background": bg, "layers": [layer], "composite": None}, view


def _on_picture(img: np.ndarray, view: View) -> np.ndarray:
    """What is drawn over the diagram's picture on ``img`` (of the pad's size); what is drawn beside
    it, on the grey, is not on the page and left out."""
    out = np.zeros_like(img)
    out[view.area] = img[view.area]
    return out


def paint_line(img: np.ndarray, view: View, ln: ExpectedLine, colour: Any, pen: int) -> None:
    """Draw a line of the file on the pad's picture (or on a mask): ``pen`` wide, twice that when
    heavy. The same drawing serves the pad and :func:`read_edits`, so the two agree pixel for pixel."""
    cv2.line(img, view.pixel(*ln.a), view.pixel(*ln.b), colour, pen * (2 if ln.heavy else 1), cv2.LINE_8)


def paint_oval(img: np.ndarray, view: View, o: ExpectedOval, colour: Any, pen: int) -> None:
    """Draw an oval of the file on the pad's picture (or on a mask): the ellipse that fills its box."""
    x0, y0, x1, y1 = view.pixel_box(o.bbox)
    axes = (max(1, (x1 - x0) // 2), max(1, (y1 - y0) // 2))
    cv2.ellipse(img, ((x0 + x1) // 2, (y0 + y1) // 2), axes, 0, 0, 360, colour, pen, cv2.LINE_8)


def _picked(
    selected: tuple[str, int] | None, lines: list[ExpectedLine], ovals: list[ExpectedOval],
) -> ExpectedLine | ExpectedOval | None:
    """The element ``selected`` names (``("line", i)`` or ``("oval", i)``, from 0 among its kind),
    when there is one."""
    if not selected:
        return None
    kind, i = selected
    elements = lines if kind == "line" else ovals if kind == "oval" else []
    return elements[i] if 0 <= i < len(elements) else None


def _glow(bg: np.ndarray, view: View, element: ExpectedLine | ExpectedOval, pen: int) -> None:
    """Tint the picture yellow under the picked element, wider than its stroke, so the person sees
    which element the list's buttons change. It is painted on the background, never on the strokes."""
    overlay = bg.copy()
    if isinstance(element, ExpectedOval):
        paint_oval(overlay, view, element, SELECTED, pen * 4)
    else:
        paint_line(overlay, view, element, SELECTED, pen * 3)
    cv2.addWeighted(overlay, 0.6, bg, 0.4, 0, dst=bg)


def _name_elements(bg: np.ndarray, view: View, lines: list, ovals: list, pen: int) -> None:
    """Write each element's name on the picture: L1, L2… by a line's middle, O1, O2… at an oval's
    upper left corner (outside the curve). The names match the element list beside the pad."""
    scale = max(0.5, pen / 5)
    for k, ln in enumerate(lines, 1):
        (ax, ay), (bx, by) = view.pixel(*ln.a), view.pixel(*ln.b)
        _write(bg, f"L{k}", ((ax + bx) // 2 + 2 * pen, (ay + by) // 2 - 2 * pen), scale)
    for k, o in enumerate(ovals, 1):
        x0, y0, _, _ = view.pixel_box(o.bbox)
        y = y0 - pen if y0 - pen > 22 * scale else y0 + int(22 * scale)
        _write(bg, f"O{k}", (x0, y), scale)


def _write(img: np.ndarray, text: str, at: tuple[int, int], scale: float) -> None:
    """A name in violet with a white outline, readable over ink and paper alike."""
    thick = max(1, round(scale * 2))
    cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, NAME_INK, thick, cv2.LINE_AA)


def strokes_mask(value: dict | None) -> np.ndarray | None:
    """The pad's drawn pixels as an RGBA picture: its layers on top of each other.

    Without layers (a pad that flattens what is drawn), the pixels where the composite differs from
    the background are taken instead.
    """
    if not value:
        return None
    layers = [np.asarray(x) for x in (value.get("layers") or []) if x is not None]
    if layers:
        return _stacked(layers)
    bg, comp = value.get("background"), value.get("composite")
    if bg is None or comp is None:
        return None
    return _changed(np.asarray(bg), np.asarray(comp))


def _stacked(layers: list[np.ndarray]) -> np.ndarray:
    """The pad's layers on top of each other, a later one over an earlier one; a layer of another
    size, or without transparency, is left out."""
    out = np.zeros((*layers[0].shape[:2], 4), np.uint8)
    for lay in layers:
        if lay.ndim == 3 and lay.shape[2] == 4 and lay.shape[:2] == out.shape[:2]:
            on = lay[:, :, 3] > 127
            out[on] = lay[on]
    return out


def _changed(background: np.ndarray, composite: np.ndarray) -> np.ndarray:
    """The pixels where the composite differs from the background, as an opaque RGBA picture."""
    bg, comp = background[:, :, :3].astype(int), composite[:, :, :3]
    changed = np.abs(comp.astype(int) - bg).sum(axis=2) > 60
    out = np.zeros((*comp.shape[:2], 4), np.uint8)
    out[changed, :3], out[changed, 3] = comp[changed], 255
    return out


def read_strokes(value: dict | None, view: View | None) -> tuple[list[ExpectedLine], list[ExpectedOval]]:
    """The expected lines and ovals drawn on the pad, in the image file's pixels.

    Each drawn pixel goes to the nearest brush colour (red, blue or green); each colour's strokes
    are split into connected pieces. A red or blue piece is a line whose ends are its two farthest
    points (so a curved line of identity keeps its two ends); a green piece is an oval, kept as the
    box round it. Pieces smaller than :data:`MIN_STROKE` are ignored.
    """
    rgba = strokes_mask(value)
    if rgba is None or view is None:
        return [], []
    return _strokes(_brush_kinds(_on_picture(at_pad_size(rgba), view)), view)


def read_edits(
    value: dict | None, view: View | None, lines: list[ExpectedLine], ovals: list[ExpectedOval],
) -> tuple[list[bool], list[bool], list[ExpectedLine], list[ExpectedOval]]:
    """What the person changed on a pad that :func:`editor_value` drew with ``lines`` and ``ovals``.

    Returns which of those lines and which of those ovals are still there, then the new lines and
    ovals. An element is still there while :data:`KEPT_SHARE` of its stroke is, as far as it could be
    seen (in a crowded diagram the elements cover each other): one left alone keeps its exact place,
    one mostly erased is gone (and what the eraser left of it is not read as a new stroke). The
    strokes off the kept elements are read as :func:`read_strokes` reads a pad, mended where they
    cross a kept element; so two lines that touch stay two, and a branch drawn from a line is a new
    line. A pad that cannot be read (none, or no view) changes nothing.
    """
    keep_lines, keep_ovals = [True] * len(lines), [True] * len(ovals)
    rgba = strokes_mask(value)
    if rgba is None or view is None:
        return keep_lines, keep_ovals, [], []
    kinds = _brush_kinds(_on_picture(at_pad_size(rgba), view))
    drawn = _kinds_as_drawn(kinds.shape, view, lines, ovals)
    pen = pen_width(kinds.shape)
    # Each element's own pixels, by its colour: another colour there is another stroke, drawn across it
    # or over it, and read whole.
    known = np.zeros(kinds.shape, bool)  # the strokes of the elements still there
    erased = np.zeros(kinds.shape, bool)  # what is left of the elements mostly erased
    grow = np.ones((5, 5), np.uint8)  # a little room round a stroke, for the pad's own rounding

    def still_there(mask: np.ndarray, kind: int) -> bool:
        """Whether the element drawn as ``mask`` is still on the pad; its pixels join ``known`` or ``erased``."""
        in_sight = (mask > 0) & (drawn == kind)
        if int(in_sight.sum()) < MIN_SEEN:  # hidden under the others: there as long as they are
            in_sight = mask > 0
        here = int((kinds[in_sight] == drawn[in_sight]).sum()) >= KEPT_SHARE * int(in_sight.sum())
        where = known if here else erased
        where |= (cv2.dilate(mask, grow) > 0) & (kinds == kind)
        return here

    for i, ln in enumerate(lines):
        keep_lines[i] = still_there(_element_mask(kinds.shape, view, ln, pen), _brush_of(ln))
    for i, o in enumerate(ovals):
        keep_ovals[i] = still_there(_element_mask(kinds.shape, view, o, pen), _brush_of(o))
    new_lines, new_ovals = _strokes(kinds, view, known, erased)
    return keep_lines, keep_ovals, new_lines, new_ovals


def _brush_of(element: ExpectedLine | ExpectedOval) -> int:
    """The brush an element is drawn with (its index in :data:`BRUSHES`)."""
    return 2 if isinstance(element, ExpectedOval) else 0 if element.heavy else 1


def _kinds_as_drawn(shape: tuple, view: View, lines: list[ExpectedLine], ovals: list[ExpectedOval]) -> np.ndarray:
    """Each pixel's brush (as :func:`_brush_kinds` tells them) on the pad as :func:`editor_value` drew
    it: the lines, then the ovals, a later one over an earlier one."""
    pen = pen_width(shape)
    marks = np.zeros(shape[:2], np.uint8)
    for ln in lines:
        paint_line(marks, view, ln, _brush_of(ln) + 1, pen)
    for o in ovals:
        paint_oval(marks, view, o, _brush_of(o) + 1, pen)
    return _on_picture(marks, view).astype(int) - 1


def _element_mask(shape: tuple, view: View, element: ExpectedLine | ExpectedOval, pen: int) -> np.ndarray:
    """The pixels :func:`editor_value` draws for one element, as a mask."""
    mask = np.zeros(shape[:2], np.uint8)
    if isinstance(element, ExpectedOval):
        paint_oval(mask, view, element, 255, pen)
    else:
        paint_line(mask, view, element, 255, pen)
    return _on_picture(mask, view)


def _brush_kinds(rgba: np.ndarray) -> np.ndarray:
    """Each pixel's brush: 0 heavy (red), 1 thin (blue), 2 oval (green), and -1 where nothing is
    drawn or the colour is far from every brush (an eraser edge, a blend)."""
    kinds = np.full(rgba.shape[:2], -1)
    drawn = rgba[:, :, 3] > 127
    dist = np.sqrt(((rgba[drawn][:, None, :3].astype(int) - np.array(BRUSHES)[None]) ** 2).sum(axis=2))
    kinds[drawn] = np.where(dist.min(axis=1) <= MAX_COLOR_DISTANCE, dist.argmin(axis=1), -1) if len(dist) else -1
    return kinds


def _strokes(
    kinds: np.ndarray, view: View, known: np.ndarray | None = None, erased: np.ndarray | None = None,
) -> tuple[list[ExpectedLine], list[ExpectedOval]]:
    """The lines and ovals of the drawn pixels ``kinds`` (see :func:`_brush_kinds`), in the file's
    pixels. The pixels ``known`` (elements already read) are left out, and so is a piece lying on
    the ``erased`` elements (what the eraser left of them)."""
    ink = kinds >= 0
    free = ~known if known is not None else np.ones(kinds.shape, bool)
    lines: list[ExpectedLine] = []
    ovals: list[ExpectedOval] = []
    for kind in range(3):
        mine = (kinds == kind) & free
        mask = cv2.morphologyEx(mine.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # mend a stroke's small breaks
        # where another stroke (or an element already read) was drawn across this one, it cut it: mend
        # the cut, but only over that stroke's pixels, so two strokes of this colour are not joined through paper
        bridged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((CROSSING, CROSSING), np.uint8)) > 0
        mask = ((mask > 0) | (bridged & ink & ~mine)).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            x, y, w, h = stats[i, :4]
            if max(w, h) < MIN_STROKE:
                continue
            piece = labels == i
            if erased is not None and int((piece & erased).sum()) >= LEFTOVER_SHARE * int(piece.sum()):
                continue
            if kind == 2:
                ovals.append(_oval_round(view, x, y, w, h))
            else:
                (ax, ay), (bx, by) = _farthest_points(piece)
                lines.append(ExpectedLine(a=list(view.to_file(ax, ay)), b=list(view.to_file(bx, by)), heavy=kind == 0))
    return _in_reading_order(lines), sorted(ovals, key=lambda o: (o.bbox[1], o.bbox[0]))


def _oval_round(view: View, x: int, y: int, w: int, h: int) -> ExpectedOval:
    """The oval of a green stroke: the box round it on the pad, mapped onto the file (a turn may
    swap the corners, so they are put in order)."""
    (ax, ay), (bx, by) = view.to_file(x, y), view.to_file(x + w, y + h)
    return ExpectedOval(bbox=[min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)])


def _farthest_points(piece: np.ndarray) -> tuple[tuple[int, int], tuple[int, int]]:
    """The two points of a stroke farthest apart (on its convex hull): the ends of a line."""
    ys, xs = np.nonzero(piece)
    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    hull = cv2.convexHull(pts).reshape(-1, 2) if len(pts) >= 3 else pts
    d = ((hull[:, None, :] - hull[None, :, :]) ** 2).sum(axis=2)
    i, j = np.unravel_index(int(d.argmax()), d.shape)
    a, b = tuple(int(v) for v in hull[i]), tuple(int(v) for v in hull[j])
    return (a, b) if a <= b else (b, a)  # left end first


def _in_reading_order(lines: list[ExpectedLine]) -> list[ExpectedLine]:
    """Lines numbered top to bottom, then left to right (by their upper-left end)."""
    return sorted(lines, key=lambda ln: (min(ln.a[1], ln.b[1]), min(ln.a[0], ln.b[0])))


def describe(lines: list[ExpectedLine], ovals: list[ExpectedOval]) -> str:
    """What was read from the pad, in words: ``2 lines (1 heavy, 1 thin), 1 oval``."""
    heavy = sum(1 for ln in lines if ln.heavy)
    kinds = [f"{heavy} heavy"] if heavy else []
    if len(lines) - heavy:
        kinds.append(f"{len(lines) - heavy} thin")
    text = f"{len(lines)} line(s)" + (f" ({', '.join(kinds)})" if kinds else "")
    return f"{text}, {len(ovals)} oval(s)"
