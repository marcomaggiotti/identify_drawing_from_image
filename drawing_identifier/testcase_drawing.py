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
(:mod:`drawing_identifier.testcase_editor`) is built on it. A new stroke must be drawn on its own:
two new lines of the same colour that touch are read as one.

The pad itself (:func:`pad`) never touches a half-written picture: it waits for the pictures the
browser sends to be complete before reading them (:func:`read_when_complete`), and writes the
pictures it sends only once (:func:`picture_files`).
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, TypeVar

import cv2
import numpy as np
from PIL import Image

from .testcases import ExpectedLine, ExpectedOval, file_to_view, focus_box, picture_of, picture_size, view_to_file

# brush colours (RGB): what each one means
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
LEFTOVER_SHARE = 0.8  # a piece lying this much on an erased element is what the eraser left of it, not a new stroke
SELECTED = (255, 214, 0)  # the glow under the element picked in the list (RGB, on the picture, never a stroke)
NAME_INK = (110, 40, 120)  # the elements' names on the picture (L1, O1…): a violet no brush uses
UPLOAD_WAIT = 3.0  # seconds the pad waits for its uploaded pictures to be complete (see read_when_complete)
UPLOAD_RETRY = 0.05  # seconds between two tries

log = logging.getLogger(__name__)
T = TypeVar("T")


def pen_width(shape: tuple) -> int:
    """The width the expected elements are drawn with on a pad of this shape (picture pixels); a
    heavy line is drawn twice as wide."""
    return max(3, round(max(shape[:2]) / 220))


# ------------------------------------------------------------------ drawing the pad
def editor_value(
    image_bgr: np.ndarray, bbox: list[float], lines: Iterable[ExpectedLine] = (), ovals: Iterable[ExpectedOval] = (),
    rotation: int = 0, selected: tuple[str, int] | None = None,
) -> tuple[dict, dict]:
    """The drawing pad for the diagram at ``bbox`` (image file pixels) and the view it uses.

    The background is the diagram enlarged (with some room round it) and turned ``rotation``
    degrees clockwise, so a page scanned on its side is shown upright. The expected lines and ovals
    are drawn on a transparent layer above it in the brushes' colours, ready to be corrected, and
    their names are written on the background beside them (L1, L2… for the lines, O1, O2… for the
    ovals, as in the element list and on the case's page). ``selected`` (``("line", i)`` or
    ``("oval", i)``, counted from 0 among its kind) glows yellow under its stroke. Returns the pad's
    value (``background``, ``layers``, ``composite``) and the view, which :func:`read_strokes` and
    :func:`read_edits` need to map the strokes back onto the file.
    """
    h, w = image_bgr.shape[:2]
    view = focus_box(bbox, w, h, rotation)
    bg = picture_of(image_bgr, view)[:, :, ::-1].copy()  # RGB
    layer = np.zeros((*bg.shape[:2], 4), np.uint8)
    pen = pen_width(bg.shape)
    lines, ovals = list(lines), list(ovals)
    if selected:
        _glow(bg, view, selected, lines, ovals, pen)
    for ln in lines:
        paint_line(layer, view, ln, (*(HEAVY if ln.heavy else THIN), 255), pen)
    for o in ovals:
        paint_oval(layer, view, o, (*OVAL, 255), pen)
    _name_elements(bg, view, lines, ovals, pen)
    composite = bg.copy()
    drawn = layer[:, :, 3] > 0
    composite[drawn] = layer[:, :, :3][drawn]
    return {"background": bg, "layers": [layer], "composite": composite}, view


def paint_line(img: np.ndarray, view: dict, ln: ExpectedLine, colour: Any, pen: int) -> None:
    """Draw a line of the file on the pad's picture (or on a mask): ``pen`` wide, twice that when
    heavy. The same drawing serves the pad and :func:`read_edits`, so the two agree pixel for pixel."""
    cv2.line(img, _pad_point(view, *ln.a), _pad_point(view, *ln.b), colour, pen * (2 if ln.heavy else 1), cv2.LINE_8)


def paint_oval(img: np.ndarray, view: dict, o: ExpectedOval, colour: Any, pen: int) -> None:
    """Draw an oval of the file on the pad's picture (or on a mask): the ellipse that fills its box."""
    x0, y0, x1, y1 = _pad_box(view, o.bbox)
    axes = (max(1, (x1 - x0) // 2), max(1, (y1 - y0) // 2))
    cv2.ellipse(img, ((x0 + x1) // 2, (y0 + y1) // 2), axes, 0, 0, 360, colour, pen, cv2.LINE_8)


def _pad_point(view: dict, x: float, y: float) -> tuple[int, int]:
    """A point of the file on the pad, in whole pixels."""
    px, py = file_to_view(view, x, y)
    return int(round(px)), int(round(py))


def _pad_box(view: dict, b: list[float]) -> tuple[int, int, int, int]:
    """A box of the file on the pad: its two corners mapped (a turn may swap them), then put in order."""
    (ax, ay), (bx, by) = _pad_point(view, b[0], b[1]), _pad_point(view, b[2], b[3])
    return min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)


def _glow(bg: np.ndarray, view: dict, selected: tuple[str, int], lines: list, ovals: list, pen: int) -> None:
    """Tint the picture yellow under the picked element, wider than its stroke, so the person sees
    which element the list's buttons change. It is painted on the background, never on the strokes."""
    kind, i = selected
    overlay = bg.copy()
    if kind == "line" and 0 <= i < len(lines):
        paint_line(overlay, view, lines[i], SELECTED, pen * 3)
    elif kind == "oval" and 0 <= i < len(ovals):
        paint_oval(overlay, view, ovals[i], SELECTED, pen * 4)
    else:
        return
    cv2.addWeighted(overlay, 0.6, bg, 0.4, 0, dst=bg)


def _name_elements(bg: np.ndarray, view: dict, lines: list, ovals: list, pen: int) -> None:
    """Write each element's name on the picture: L1, L2… by a line's middle, O1, O2… at an oval's
    upper left corner (outside the curve). The names match the element list beside the pad."""
    scale = max(0.5, pen / 5)
    for k, ln in enumerate(lines, 1):
        (ax, ay), (bx, by) = _pad_point(view, *ln.a), _pad_point(view, *ln.b)
        _write(bg, f"L{k}", ((ax + bx) // 2 + 2 * pen, (ay + by) // 2 - 2 * pen), scale)
    for k, o in enumerate(ovals, 1):
        x0, y0, _, _ = _pad_box(view, o.bbox)
        y = y0 - pen if y0 - pen > 22 * scale else y0 + int(22 * scale)
        _write(bg, f"O{k}", (x0, y), scale)


def _write(img: np.ndarray, text: str, at: tuple[int, int], scale: float) -> None:
    """A name in violet with a white outline, readable over ink and paper alike."""
    thick = max(1, round(scale * 2))
    cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, NAME_INK, thick, cv2.LINE_AA)


# ------------------------------------------------------------------ reading the pad
def strokes_mask(value: dict | None) -> np.ndarray | None:
    """The pad's drawn pixels as an RGBA picture: its layers on top of each other.

    Without layers (a pad that flattens what is drawn), the pixels where the composite differs from
    the background are taken instead.
    """
    if not value:
        return None
    layers = [np.asarray(x) for x in (value.get("layers") or []) if x is not None]
    if layers:
        out = np.zeros((*layers[0].shape[:2], 4), np.uint8)
        for lay in layers:
            if lay.ndim == 3 and lay.shape[2] == 4 and lay.shape[:2] == out.shape[:2]:
                on = lay[:, :, 3] > 127
                out[on] = lay[on]
        return out
    bg, comp = value.get("background"), value.get("composite")
    if bg is None or comp is None:
        return None
    bg, comp = np.asarray(bg)[:, :, :3].astype(int), np.asarray(comp)[:, :, :3]
    changed = np.abs(comp.astype(int) - bg).sum(axis=2) > 60
    out = np.zeros((*comp.shape[:2], 4), np.uint8)
    out[changed, :3], out[changed, 3] = comp[changed], 255
    return out


def read_strokes(value: dict | None, view: dict | None) -> tuple[list[ExpectedLine], list[ExpectedOval]]:
    """The expected lines and ovals drawn on the pad, in the image file's pixels.

    Each drawn pixel goes to the nearest brush colour (red, blue or green); each colour's strokes
    are split into connected pieces. A red or blue piece is a line whose ends are its two farthest
    points (so a curved line of identity keeps its two ends); a green piece is an oval, kept as the
    box round it. Pieces smaller than :data:`MIN_STROKE` are ignored.
    """
    rgba = strokes_mask(value)
    if rgba is None or view is None:
        return [], []
    return _strokes(_brush_kinds(_fit(rgba, view)), view)


def read_edits(
    value: dict | None, view: dict | None, lines: list[ExpectedLine], ovals: list[ExpectedOval],
) -> tuple[list[bool], list[bool], list[ExpectedLine], list[ExpectedOval]]:
    """What the person changed on a pad that :func:`editor_value` drew with ``lines`` and ``ovals``.

    Returns which of those lines and which of those ovals are still there, then the new lines and
    ovals. An element is still there while :data:`KEPT_SHARE` of the stroke drawn for it is on the
    pad in its colour: one left alone keeps its exact place, one mostly erased is gone (and what the
    eraser left of it is not read as a new stroke). The strokes off the kept elements are read as
    :func:`read_strokes` reads a pad, mended where they cross a kept element; so two lines that
    touch stay two, and a branch drawn from a line is a new line. A pad that cannot be read (none,
    or no view) changes nothing.
    """
    keep_lines, keep_ovals = [True] * len(lines), [True] * len(ovals)
    rgba = strokes_mask(value)
    if rgba is None or view is None:
        return keep_lines, keep_ovals, [], []
    kinds = _brush_kinds(_fit(rgba, view))
    pen = pen_width(kinds.shape)
    known = np.zeros(kinds.shape, bool)  # the strokes of the elements still there
    erased = np.zeros(kinds.shape, bool)  # where the elements mostly erased were drawn
    grow = np.ones((5, 5), np.uint8)  # a little room round a stroke, for the pad's own rounding

    def still_there(mask: np.ndarray, kind: int) -> bool:
        """Whether the element drawn as ``mask`` is still on the pad; its pixels join ``known`` or ``erased``."""
        on = mask > 0
        n = int(on.sum())
        here = n == 0 or int((kinds[on] == kind).sum()) >= KEPT_SHARE * n
        where = known if here else erased
        where |= cv2.dilate(mask, grow) > 0
        return here

    for i, ln in enumerate(lines):
        keep_lines[i] = still_there(_element_mask(kinds.shape, view, ln, pen), 0 if ln.heavy else 1)
    for i, o in enumerate(ovals):
        keep_ovals[i] = still_there(_element_mask(kinds.shape, view, o, pen), 2)
    new_lines, new_ovals = _strokes(kinds, view, known, erased)
    return keep_lines, keep_ovals, new_lines, new_ovals


def _element_mask(shape: tuple, view: dict, element: ExpectedLine | ExpectedOval, pen: int) -> np.ndarray:
    """The pixels :func:`editor_value` draws for one element, as a mask."""
    mask = np.zeros(shape[:2], np.uint8)
    if isinstance(element, ExpectedOval):
        paint_oval(mask, view, element, 255, pen)
    else:
        paint_line(mask, view, element, 255, pen)
    return mask


def _fit(rgba: np.ndarray, view: dict) -> np.ndarray:
    """The pad's strokes at the size the pad was drawn at: a pad that sends them back scaled is
    scaled back, so the strokes map onto the file as drawn."""
    w, h = picture_size(view)
    if view.get("rot", 0) in (90, 270):
        w, h = h, w
    if rgba.shape[:2] != (h, w):
        rgba = cv2.resize(rgba, (w, h), interpolation=cv2.INTER_NEAREST)
    return rgba


def _brush_kinds(rgba: np.ndarray) -> np.ndarray:
    """Each pixel's brush: 0 heavy (red), 1 thin (blue), 2 oval (green), and -1 where nothing is
    drawn or the colour is far from every brush (an eraser edge, a blend)."""
    drawn = rgba[:, :, 3] > 127
    rgb = rgba[:, :, :3].astype(int)
    dist = np.sqrt(((rgb[:, :, None, :] - np.array(BRUSHES)[None, None]) ** 2).sum(axis=3))
    kinds = dist.argmin(axis=2)
    kinds[~(drawn & (dist.min(axis=2) <= MAX_COLOR_DISTANCE))] = -1
    return kinds


def _strokes(
    kinds: np.ndarray, view: dict, known: np.ndarray | None = None, erased: np.ndarray | None = None,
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
                lines.append(ExpectedLine(a=list(view_to_file(view, ax, ay)), b=list(view_to_file(view, bx, by)), heavy=kind == 0))
    return _in_reading_order(lines), sorted(ovals, key=lambda o: (o.bbox[1], o.bbox[0]))


def _oval_round(view: dict, x: int, y: int, w: int, h: int) -> ExpectedOval:
    """The oval of a green stroke: the box round it on the pad, mapped onto the file (a turn may
    swap the corners, so they are put in order)."""
    (ax, ay), (bx, by) = view_to_file(view, x, y), view_to_file(view, x + w, y + h)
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


def pad(gr, label: str, **kw: Any):
    """The drawing pad: the three brushes (red, blue, green), an eraser, no upload, no cropping.
    It never touches a half-written picture (:func:`_never_half_written`)."""
    editor = gr.ImageEditor(
        label=label, type="numpy", image_mode="RGBA", sources=(), transforms=(), layers=False,
        brush=gr.Brush(colors=BRUSH_COLORS, default_color=BRUSH_COLORS[0], color_mode="fixed", default_size=6),
        eraser=gr.Eraser(default_size=16), **kw,
    )
    return _never_half_written(editor)


def _never_half_written(editor):
    """``editor`` reading the pictures the browser sends only once their files are complete
    (:func:`read_when_complete`), and writing the pictures it sends only once (:func:`picture_files`).

    The editor's own two methods are wrapped rather than its class extended: Gradio writes a
    type-stub file next to the module of every component class made, which would hide this
    module's own types from the editor of the code.
    """
    preprocess, postprocess = editor.preprocess, editor.postprocess

    def read(payload):
        """The pictures the browser sent, read once their files are complete; None if they never are."""
        return read_when_complete(lambda: preprocess(payload))

    def send(value):
        """The pictures for the browser, as files written once."""
        return postprocess(picture_files(value, editor.GRADIO_CACHE))

    editor.preprocess, editor.postprocess = read, send
    return editor


def picture_files(value: Any, folder: str | Path) -> Any:
    """The pad's ``value`` with its pictures (arrays) as PNG files in ``folder``, each written once.

    Gradio writes every picture it sends to the browser again, even when the same picture is
    already in its cache, and the browser may be fetching that very file at that moment: it gets a
    picture cut short. A file named by its content's hash, and never written again, cannot change
    under the browser. PNG keeps the brushes' colours exact for when the strokes are read back.
    """
    if not isinstance(value, dict):
        return value
    return {
        "background": _picture_file(value.get("background"), folder, "background"),
        "layers": [_picture_file(layer, folder, f"layer_{i}") for i, layer in enumerate(value.get("layers") or [])],
        "composite": _picture_file(value.get("composite"), folder, "composite"),
    }


def _picture_file(picture: Any, folder: str | Path, name: str) -> Any:
    """One picture (a uint8 RGB or RGBA array) as ``name``.png in the folder named by its content's
    hash, the one Gradio would put it in (so Gradio finds it there and copies nothing). Written in
    one step, and only if it is not there yet. Anything else (a path, None) is passed on as it is."""
    if not isinstance(picture, np.ndarray) or picture.dtype != np.uint8:
        return picture
    buffer = io.BytesIO()
    Image.fromarray(picture).save(buffer, format="PNG")
    data = buffer.getvalue()
    path = Path(folder) / _content_hash(data) / f"{name}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f".{name}.{uuid.uuid4().hex}.part")
        part.write_bytes(data)
        try:
            os.replace(part, path)  # the file appears whole, never half written
        except OSError:  # the same picture was written by another event first (Windows: and is in use)
            part.unlink(missing_ok=True)
    return str(path)


def _content_hash(data: bytes) -> str:
    """The name Gradio gives the folder of a file with this content (its own hash when it has one)."""
    try:
        from gradio.processing_utils import hash_bytes
    except ImportError:
        return hashlib.sha256(data).hexdigest()
    return hash_bytes(data)


def read_when_complete(read: Callable[[], T]) -> T | None:
    """``read()`` the pad's pictures, again and again while their files are not complete.

    The browser uploads the pad's pictures and sends the event straight after, while Gradio puts
    the uploads in place in the background. A picture uploaded again with the same content (the
    diagram under the strokes, every time) goes to a file that is already there, and on Windows
    Gradio then copies it over that file: for a moment the file is empty or half written, and
    reading it fails ("cannot identify image file"). The file's folder is named by its content's
    hash, so once the copy ends it holds the same picture: reading again is right. After
    ``UPLOAD_WAIT`` seconds the pad is left unread (None), which the editor takes as nothing new
    drawn; the next change reads it again.
    """
    deadline = time.monotonic() + UPLOAD_WAIT
    while True:
        try:
            return read()
        except (OSError, SyntaxError) as err:  # PIL's UnidentifiedImageError and "truncated" are OSErrors
            if time.monotonic() >= deadline:
                log.warning("the drawing pad's pictures stayed unreadable (%s): they are read at the next change", err)
                return None
            time.sleep(UPLOAD_RETRY)
