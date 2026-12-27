"""How a part of an image file is shown on screen: cut out, enlarged and turned upright, with points
mapped both ways between the file and the picture (:class:`View`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from .model import TestCase

FOCUS_SIDE = 900  # the longer side, in screen pixels, of a diagram shown zoomed in
FOCUS_MAX_ZOOM = 6.0
FOCUS_MARGIN = 0.25  # room round the zoomed diagram, as a share of its size
PAD_SIZE = (1200, 800)  # the drawing pad's picture, always this size (width, height; see View.on_pad)
PAD_FRAME = 12  # the frame kept free round the diagram on the pad (pad pixels)
TURNS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def quarter_turn(degrees: float | int | None) -> int:
    """A turn in degrees rounded to the nearest quarter turn: 0, 90, 180 or 270."""
    return int(round(float(degrees or 0) / 90.0) * 90) % 360


@dataclass(frozen=True)
class View:
    """A part of an image file as shown on screen: the box ``x``, ``y``, ``w``, ``h`` of the file,
    enlarged ``k`` times, then turned ``rot`` degrees clockwise (so a page scanned on its side is
    shown upright). The picture's pixels turn as ``cv2.rotate`` turns them. ``left`` and ``top`` are
    where the picture starts on the drawing pad (0 when the picture is shown on its own)."""

    x: float
    y: float
    w: float
    h: float
    k: float = 1.0
    rot: int = 0
    left: int = 0
    top: int = 0

    @classmethod
    def whole(cls, width: float, height: float, rotation: int = 0) -> "View":
        """The whole ``width`` × ``height`` file at its own size, turned ``rotation`` degrees clockwise."""
        return cls(0.0, 0.0, float(width), float(height), 1.0, quarter_turn(rotation))

    @classmethod
    def around(cls, bbox: list[float], width: int, height: int, rotation: int = 0) -> "View":
        """A box of a ``width`` × ``height`` file with some room round it, enlarged so its longer
        side is about :data:`FOCUS_SIDE` screen pixels, and turned ``rotation`` degrees clockwise."""
        x0, y0, x1, y1 = bbox
        m = max(20.0, FOCUS_MARGIN * max(x1 - x0, y1 - y0))
        # whole pixels, so the picture cut from the page and the click mapping agree exactly
        x0, y0 = float(max(0, int(np.floor(x0 - m)))), float(max(0, int(np.floor(y0 - m))))
        x1, y1 = float(min(width, int(np.ceil(x1 + m)))), float(min(height, int(np.ceil(y1 + m))))
        k = min(FOCUS_MAX_ZOOM, max(1.0, FOCUS_SIDE / max(1.0, x1 - x0, y1 - y0)))
        return cls(x0, y0, x1 - x0, y1 - y0, k, quarter_turn(rotation))

    @classmethod
    def on_pad(cls, bbox: list[float], width: int, height: int, rotation: int = 0) -> "View":
        """A box of a ``width`` × ``height`` file on the drawing pad: with some room round it, upright,
        as large as the pad allows (reduced when it is a large scan), in the middle.

        The pad's picture has the same size for every diagram (:data:`PAD_SIZE`), whatever the
        diagram's shape. Gradio's editor puts the strokes in the middle of the picture it showed
        *before*, so after a taller or wider picture they would land beside the diagram, and be read
        back at the wrong place.
        """
        view = cls.around(bbox, width, height, rotation)
        w, h = (view.h, view.w) if view.rot in (90, 270) else (view.w, view.h)  # as shown, turned
        room_w, room_h = (side - 2 * PAD_FRAME for side in PAD_SIZE)
        view = replace(view, k=min(FOCUS_MAX_ZOOM, room_w / max(1.0, w), room_h / max(1.0, h)))
        w, h = view.shown_size
        return replace(view, left=(PAD_SIZE[0] - w) // 2, top=(PAD_SIZE[1] - h) // 2)

    @property
    def size(self) -> tuple[int, int]:
        """The width and height of the picture before it is turned (screen pixels)."""
        return max(1, int(round(self.w * self.k))), max(1, int(round(self.h * self.k)))

    @property
    def shown_size(self) -> tuple[int, int]:
        """The width and height of the picture as shown, turned (screen pixels)."""
        w, h = self.size
        return (h, w) if self.rot in (90, 270) else (w, h)

    @property
    def box(self) -> tuple[float, float, float, float]:
        """The part of the file shown: ``x0, y0, x1, y1``."""
        return self.x, self.y, self.x + self.w, self.y + self.h

    @property
    def area(self) -> tuple[slice, slice]:
        """Where the picture is on the drawing pad, as the rows and columns of an array."""
        w, h = self.shown_size
        return slice(self.top, self.top + h), slice(self.left, self.left + w)

    def to_picture(self, x: float, y: float) -> tuple[float, float]:
        """A point of the file on the picture (enlarged, then turned; on the pad, where it is there)."""
        w, h = self.size
        px, py = _turned_point(self.rot, (x - self.x) * self.k, (y - self.y) * self.k, w, h)
        return px + self.left, py + self.top

    def to_file(self, x: float, y: float) -> tuple[float, float]:
        """A point of the picture (a click, a stroke on the pad) in the file's pixels, to a tenth of
        a pixel: the turn undone, then the zoom."""
        w, h = self.size
        ux, uy = _unturned_point(self.rot, x - self.left, y - self.top, w, h)
        return round(self.x + ux / self.k, 1), round(self.y + uy / self.k, 1)

    def pixel(self, x: float, y: float) -> tuple[int, int]:
        """A point of the file on the picture, in whole pixels."""
        px, py = self.to_picture(x, y)
        return int(round(px)), int(round(py))

    def pixel_box(self, bbox: list[float]) -> tuple[int, int, int, int]:
        """A box of the file on the picture, in whole pixels: its two corners mapped (a turn may
        swap them), then put in order."""
        (ax, ay), (bx, by) = self.pixel(bbox[0], bbox[1]), self.pixel(bbox[2], bbox[3])
        return min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)

    def file_direction(self, sx: float, sy: float) -> tuple[float, float]:
        """A direction on the screen (``sx`` to the right, ``sy`` down) as a direction in the file:
        → on a page turned 90° goes up in the file."""
        if self.rot == 90:
            return sy, -sx
        if self.rot == 180:
            return -sx, -sy
        if self.rot == 270:
            return -sy, sx
        return sx, sy

    def picture(self, image_bgr: np.ndarray) -> np.ndarray:
        """The view's part of the image, enlarged and turned, with nothing drawn on it."""
        x0, y0 = int(self.x), int(self.y)
        part = image_bgr[y0 : int(np.ceil(self.y + self.h)), x0 : int(np.ceil(self.x + self.w))]
        size = self.size
        way = cv2.INTER_CUBIC if self.k >= 1 else cv2.INTER_AREA  # reduced: thin lines must not drop out
        img = part.copy() if part.shape[1::-1] == size else cv2.resize(part, size, interpolation=way)
        return cv2.rotate(img, TURNS[self.rot]) if self.rot in TURNS else img


def page_view(case: TestCase) -> View:
    """The case's whole page, turned upright as the case says: the view the page starts with."""
    return View.whole(case.width, case.height, case.rotation)


def focus_view(case: TestCase, label: str | None) -> View:
    """The view zoomed on one marked diagram (with some room round it), so its lines and ovals can
    be drawn precisely; the whole page when there is no such diagram."""
    d = next((d for d in case.diagrams if d.label == label), None) if label else None
    if d is None:
        return page_view(case)
    return View.around(d.bbox, case.width, case.height, case.rotation)


def _turned_point(rot: int, x: float, y: float, w: int, h: int) -> tuple[float, float]:
    """A pixel of a ``w`` × ``h`` picture, in the same picture turned ``rot`` degrees clockwise."""
    if rot == 90:
        return h - 1 - y, x
    if rot == 180:
        return w - 1 - x, h - 1 - y
    if rot == 270:
        return y, w - 1 - x
    return x, y


def _unturned_point(rot: int, x: float, y: float, w: int, h: int) -> tuple[float, float]:
    """A pixel of the turned picture, in the ``w`` × ``h`` picture before the turn (the inverse of
    :func:`_turned_point`)."""
    if rot == 90:
        return y, h - 1 - x
    if rot == 180:
        return w - 1 - x, h - 1 - y
    if rot == 270:
        return w - 1 - y, x
    return x, y
