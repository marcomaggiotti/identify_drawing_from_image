"""Overlay rendering (also used as the 'set-of-marks' image shown to the verifier VLM)."""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

from ..schema import Connection, DiagramGraph, Shape, ShapeType, TextItem

HIGHLIGHT = (255, 0, 255)  # BGR magenta: the detection being pointed out
HIGHLIGHT_OTHERS = 0.35  # how strongly the other detections show while one is pointed out
HALO = (255, 255, 255)  # drawn under a pointed-out detection, so it shows on dark ink and on the other marks
HEAVY_LINE = (0, 0, 200)  # BGR red: a heavy line (a line of identity)
THIN_LINE = (200, 0, 120)  # BGR violet: a thin line
ARROW_HEAD = (0, 140, 255)  # BGR orange: the end of a line that is an arrow head
TEXT_BOX = (0, 150, 0)
TEXT_LABEL = (0, 120, 0)


def render_overlay(
    image: np.ndarray, g: DiagramGraph, *, show_text: bool = True, fade: float = 0.45,
    only: set[str] | None = None, highlight: str | None = None,
) -> np.ndarray:
    """Draw shapes (S#), connections (C#) and texts (T#) on a faded copy of the image.

    ``only`` draws just these ids (a diagram's segments); each shape keeps the colour it has on the
    whole page, so the same shape looks the same in every view. ``highlight`` points one detection
    out: it is drawn thick in magenta on top, and the others faintly.
    """
    out = _faded(image, fade)
    if highlight is None:
        _Marker(out).every_detection(g, show_text, only)
        return out
    marks = out.copy()
    _Marker(marks).every_detection(g, show_text, only)
    out = cv2.addWeighted(marks, HIGHLIGHT_OTHERS, out, 1 - HIGHLIGHT_OTHERS, 0)
    _Marker(out).point_out(g, highlight)
    return out


def _faded(image: np.ndarray, fade: float) -> np.ndarray:
    """A BGR copy of the image, faded ``fade`` of the way to white so the marks stand out."""
    base = image.copy()
    if base.ndim == 2:
        base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(base, 1 - fade, np.full_like(base, 255), fade, 0)


class _Marker:
    """Draws detections on one picture, in place, with labels and lines sized to the picture."""

    def __init__(self, img: np.ndarray):
        """Size the labels and the lines to the picture's longer side."""
        self.img = img
        side = max(img.shape[:2])
        self.scale = max(0.4, min(1.0, side / 2000))
        self.thick = max(2, int(round(side / 700)))
        self.wide = 3 * self.thick  # a pointed-out detection's lines

    # ------------------------------------------------------------ every detection
    def every_detection(self, g: DiagramGraph, show_text: bool, only: set[str] | None) -> None:
        """Every detection (or only those whose id is in ``only``), each with its id."""

        def shown(item) -> bool:
            """Whether ``item`` is to be drawn."""
            return only is None or item.id in only

        for i, s in enumerate(g.shapes):
            if shown(s):
                self.shape(s, _color(i))
        for c in g.connections:
            if shown(c):
                self.connection(c)
        for t in g.texts:
            if shown(t):
                self.text(t, show_text)

    def shape(self, s: Shape, colour: tuple[int, int, int]) -> None:
        """A shape's outline (thinner for a region), with its id and kind above it."""
        if len(s.polygon) >= 3:
            width = self.thick if s.type != ShapeType.REGION else max(1, self.thick - 1)
            cv2.polylines(self.img, [_points(s.polygon)], True, colour, width, cv2.LINE_AA)
        x0, y0, _, _ = s.bbox.xyxy
        _label(self.img, f"{s.id} {s.type.value}", (x0, y0 - 2), colour, self.scale)

    def connection(self, c: Connection) -> None:
        """A line (red when heavy), its ends as dots (an arrow head in orange), its id by its middle."""
        colour = HEAVY_LINE if c.heavy else THIN_LINE
        if len(c.path) >= 2:
            cv2.polylines(self.img, [_points(c.path)], False, colour, self.thick, cv2.LINE_AA)
        for ep in c.endpoints:
            cv2.circle(self.img, _point(ep.point), self.thick + 2, ARROW_HEAD if ep.is_head else colour, -1)
        if c.path:
            mx, my = _middle(c.path)
            _label(self.img, c.id, (mx + 4, my - 4), colour, self.scale)

    def text(self, t: TextItem, show_text: bool) -> None:
        """A text's box, with its id under it (and the words read, when ``show_text``)."""
        x0, y0, x1, y1 = (int(round(v)) for v in t.bbox.xyxy)
        cv2.rectangle(self.img, (x0, y0), (x1, y1), TEXT_BOX, 1)
        _label(self.img, _text_label(t, show_text), (x0, y1 + int(14 * self.scale) + 2), TEXT_LABEL, self.scale * 0.9)

    # ------------------------------------------------------------ one detection pointed out
    def point_out(self, g: DiagramGraph, ref: str) -> None:
        """Draw the detection ``ref`` thick in magenta over a white halo, with its id; nothing when
        there is no such detection."""
        s, c, t = g.shape(ref), g.connection(ref), g.text(ref)
        if s is not None:
            self._pointed_shape(s)
        elif c is not None:
            self._pointed_connection(c)
        elif t is not None:
            self._pointed_text(t)

    def _pointed_shape(self, s: Shape) -> None:
        """A shape's outline (its box when it has none), with its id and kind above it."""
        if len(s.polygon) >= 3:
            self._halo_line(_points(s.polygon), closed=True)
        else:
            self._halo_box(s.bbox.xyxy)
        x0, y0, _, _ = s.bbox.xyxy
        _label(self.img, f"{s.id} {s.type.value}", (x0, y0 - 4), HIGHLIGHT, self.scale * 1.3)

    def _pointed_connection(self, c: Connection) -> None:
        """A line and its ends, with its id by its middle."""
        if len(c.path) >= 2:
            self._halo_line(_points(c.path), closed=False)
        for ep in c.endpoints:
            cv2.circle(self.img, _point(ep.point), self.wide + 2, HIGHLIGHT, -1)
        if c.path:
            mx, my = _middle(c.path)
            _label(self.img, c.id, (mx + 6, my - 6), HIGHLIGHT, self.scale * 1.3)

    def _pointed_text(self, t: TextItem) -> None:
        """A text's box, a little larger than the text, with its id and words under it."""
        x0, y0, x1, y1 = t.bbox.xyxy
        self._halo_box((x0 - 3, y0 - 3, x1 + 3, y1 + 3))
        _label(self.img, _text_label(t, True), (x0, y1 + int(18 * self.scale) + self.wide), HIGHLIGHT, self.scale * 1.2)

    def _halo_line(self, pts: np.ndarray, closed: bool) -> None:
        """A magenta polyline over a white halo."""
        cv2.polylines(self.img, [pts], closed, HALO, self.wide + 4, cv2.LINE_AA)
        cv2.polylines(self.img, [pts], closed, HIGHLIGHT, self.wide, cv2.LINE_AA)

    def _halo_box(self, xyxy) -> None:
        """A magenta rectangle over a white halo."""
        x0, y0, x1, y1 = (int(round(v)) for v in xyxy)
        cv2.rectangle(self.img, (x0, y0), (x1, y1), HALO, self.wide + 4)
        cv2.rectangle(self.img, (x0, y0), (x1, y1), HIGHLIGHT, self.wide)


def colour_of(g: DiagramGraph, ref: str) -> tuple[int, int, int] | None:
    """The BGR colour a detection is drawn in by :func:`render_overlay` (a shape's own colour, red for
    a heavy line, violet for a thin one, green for a text box); None when there is no such detection."""
    for i, s in enumerate(g.shapes):
        if s.id == ref:
            return _color(i)
    c = g.connection(ref)
    if c is not None:
        return HEAVY_LINE if c.heavy else THIN_LINE
    return TEXT_BOX if g.text(ref) is not None else None


def _color(i: int) -> tuple[int, int, int]:
    """Distinct BGR colour for item ``i``: golden-ratio steps around the hue circle keep neighbouring ids apart."""
    h = (i * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 0.85)
    return int(b * 255), int(g * 255), int(r * 255)


def _label(img, text, org, color, scale=0.5):
    """Write ``text`` on a white box at ``org``, moved inside the image so labels near the border stay readable."""
    x, y = int(org[0]), int(org[1])
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = max(0, min(img.shape[1] - tw - 2, x))
    y = max(th + 2, min(img.shape[0] - 2, y))
    cv2.rectangle(img, (x - 1, y - th - 2), (x + tw + 1, y + base - 1), (255, 255, 255), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _text_label(t: TextItem, with_words: bool) -> str:
    """A text's id, and its first words when ``with_words``: ``T3 "loves"``."""
    return t.id + (f' "{t.text[:24]}"' if with_words and t.text else "")


def _points(path) -> np.ndarray:
    """A polygon or a path as the whole-pixel points ``cv2.polylines`` takes."""
    return np.round(np.asarray(path)).astype(np.int32).reshape(-1, 1, 2)


def _point(p) -> tuple[int, int]:
    """A point in whole pixels (cut, not rounded)."""
    return int(p[0]), int(p[1])


def _middle(path) -> tuple[float, float]:
    """The middle point of a path (the point halfway along its list of points)."""
    x, y = path[len(path) // 2][:2]
    return x, y
