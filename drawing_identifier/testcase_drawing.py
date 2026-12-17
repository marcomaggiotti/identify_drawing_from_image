"""What a person draws by hand over a diagram, read as the test case's expected lines and ovals.

The test case editors (the Analyse tab's *Add this diagram to a test case* and the Test cases tab)
show the diagram enlarged in a drawing pad with three brushes:

* **red**: a heavy line (a line of identity);
* **blue**: a thin line;
* **green**: an oval, or any closed shape (in an existential graph every closed curve is a cut).

Nothing is typed: :func:`read_strokes` turns the strokes into :class:`~drawing_identifier.testcases.ExpectedLine`
(the two farthest points of a red or blue stroke are its ends) and
:class:`~drawing_identifier.testcases.ExpectedOval` (the box round a green stroke), mapped back onto
the image file's pixels. What is already expected is drawn on the pad the same way
(:func:`editor_value`), so the person corrects it with the eraser and the brushes, and saving reads
the whole pad again. Each stroke must be drawn on its own: two lines of the same colour that touch
are read as one.
"""

from __future__ import annotations

from typing import Any, Iterable

import cv2
import numpy as np

from .testcases import ExpectedLine, ExpectedOval, focus_box, picture_of, view_to_file

# brush colours (RGB): what each one means
HEAVY = (220, 30, 30)
THIN = (30, 90, 230)
OVAL = (20, 160, 40)
BRUSH_COLORS = ["#dc1e1e", "#1e5ae6", "#14a028"]  # the same, for the pad's colour picker: red, blue, green
LEGEND = "🟥 **red**: a heavy line (line of identity) · 🟦 **blue**: a thin line · 🟩 **green**: an oval or any closed shape (a cut)"
MAX_COLOR_DISTANCE = 120  # a pixel farther than this from every brush colour is not a stroke (an eraser edge, a blend)
MIN_STROKE = 8  # a stroke shorter than this (picture pixels) is a slip of the mouse, ignored
CROSSING = 17  # a stroke cut by another colour drawn over it is mended across a gap up to this wide (picture pixels)


def editor_value(image_bgr: np.ndarray, bbox: list[float], lines: Iterable[ExpectedLine] = (),
                 ovals: Iterable[ExpectedOval] = ()) -> tuple[dict, dict]:
    """The drawing pad for the diagram at ``bbox`` (image file pixels) and the view it uses.

    The background is the diagram enlarged (with some room round it); the expected lines and ovals
    are drawn on a transparent layer above it in the brushes' colours, ready to be corrected.
    Returns the pad's value (``background``, ``layers``, ``composite``) and the view, which
    :func:`read_strokes` needs to map the strokes back onto the file.
    """
    h, w = image_bgr.shape[:2]
    view = focus_box(bbox, w, h)
    bg = picture_of(image_bgr, view)[:, :, ::-1].copy()  # RGB
    layer = np.zeros((*bg.shape[:2], 4), np.uint8)
    pen = max(3, round(max(bg.shape[:2]) / 220))
    k = view["k"]

    def p(x: float, y: float) -> tuple[int, int]:
        """A file point on the pad."""
        return int(round((x - view["x"]) * k)), int(round((y - view["y"]) * k))

    for ln in lines:
        colour = HEAVY if ln.heavy else THIN
        cv2.line(layer, p(*ln.a), p(*ln.b), (*colour, 255), pen * (2 if ln.heavy else 1), cv2.LINE_8)
    for o in ovals:
        x0, y0 = p(o.bbox[0], o.bbox[1])
        x1, y1 = p(o.bbox[2], o.bbox[3])
        axes = (max(1, (x1 - x0) // 2), max(1, (y1 - y0) // 2))
        cv2.ellipse(layer, ((x0 + x1) // 2, (y0 + y1) // 2), axes, 0, 0, 360, (*OVAL, 255), pen, cv2.LINE_8)
    composite = bg.copy()
    drawn = layer[:, :, 3] > 0
    composite[drawn] = layer[:, :, :3][drawn]
    return {"background": bg, "layers": [layer], "composite": composite}, view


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
    drawn = rgba[:, :, 3] > 127
    rgb = rgba[:, :, :3].astype(int)
    colours = np.array([HEAVY, THIN, OVAL])
    dist = np.sqrt(((rgb[:, :, None, :] - colours[None, None]) ** 2).sum(axis=3))
    nearest = dist.argmin(axis=2)
    close = dist.min(axis=2) <= MAX_COLOR_DISTANCE
    lines: list[ExpectedLine] = []
    ovals: list[ExpectedOval] = []
    ink = drawn & close
    for kind in range(3):
        mine = ink & (nearest == kind)
        mask = cv2.morphologyEx(mine.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # mend a stroke's small breaks
        # where a stroke of another colour was drawn across this one, it cut it: mend the cut, but only
        # over the other stroke's pixels, so two strokes of this colour are not joined through paper
        bridged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((CROSSING, CROSSING), np.uint8)) > 0
        mask = (mask > 0) | (bridged & ink & ~mine)
        mask = mask.astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            x, y, w, h = stats[i, :4]
            if max(w, h) < MIN_STROKE:
                continue
            if kind == 2:
                a, b = view_to_file(view, x, y), view_to_file(view, x + w, y + h)
                ovals.append(ExpectedOval(bbox=[a[0], a[1], b[0], b[1]]))
            else:
                (ax, ay), (bx, by) = _farthest_points(labels == i)
                lines.append(ExpectedLine(a=list(view_to_file(view, ax, ay)), b=list(view_to_file(view, bx, by)), heavy=kind == 0))
    return _in_reading_order(lines), sorted(ovals, key=lambda o: (o.bbox[1], o.bbox[0]))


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
    """The drawing pad: the three brushes (red, blue, green), an eraser, no upload, no cropping."""
    return gr.ImageEditor(
        label=label, type="numpy", image_mode="RGBA", sources=(), transforms=(), layers=False,
        brush=gr.Brush(colors=BRUSH_COLORS, default_color=BRUSH_COLORS[0], color_mode="fixed", default_size=6),
        eraser=gr.Eraser(default_size=16), **kw,
    )
