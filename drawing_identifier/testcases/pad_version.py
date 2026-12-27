"""Which version of the drawing pad the strokes that come back from the browser were drawn on.

Gradio's editor sends the pad with every action, but not always the pad now on screen: it may send
what it held before it loaded the last picture, or a picture whose strokes it has not loaded yet.
Read as the diagram now open, such a pad would remove its elements and add another diagram's. So
each pad is sent with a number (:meth:`~.editor.Draft.version`: another diagram, element, place or
turn is another number) written on the strokes' own layer (:func:`write_version`). It comes back
with the strokes, and :func:`drawn_on` tells whether they are the ones to read.

The number is a row of small squares in the grey frame round the diagram, in the frame's own grey
and nearly transparent, so nobody sees them and they are never taken for a stroke.
"""

from __future__ import annotations

import cv2
import numpy as np

from .view import PAD_FRAME, PAD_SIZE

OUTSIDE = (229, 231, 235)  # the pad round the diagram's picture (RGB): a light grey, where nothing is read
ALPHA = 40  # how opaque the squares are (of 255): a stroke is opaque, and one under 128 is not read
BITS = 32
SQUARE = PAD_FRAME - 4  # a square's side: 2 pixels of the frame are left free round it
MIN_READABLE = 40  # pairs of squares (of 164) that must still be readable: the eraser may have taken some
AGREE = 0.9  # the share of them that must agree with the version expected (another version agrees by half)


def _squares() -> np.ndarray:
    """The upper left corners (x, y) of the squares, as ``(pair, square)``: along the top, the
    bottom, the left and the right side of the pad, two by two."""
    w, h = PAD_SIZE
    across, down = range(0, w - PAD_FRAME + 1, PAD_FRAME), range(PAD_FRAME, h - 2 * PAD_FRAME + 1, PAD_FRAME)
    corners = [(x, y) for y in (0, h - PAD_FRAME) for x in across] + [(x, y) for x in (0, w - PAD_FRAME) for y in down]
    return np.array(corners[: len(corners) // 2 * 2], int).reshape(-1, 2, 2) + (PAD_FRAME - SQUARE) // 2


_SQUARES = _squares()


def _bits(version: int) -> np.ndarray:
    """The version's bits, one per pair of squares, repeated all along the frame."""
    return np.array([version >> (i % BITS) & 1 for i in range(len(_SQUARES))], bool)


def write_version(layer: np.ndarray, version: int) -> None:
    """Write ``version`` (a 32-bit number) on the strokes' layer (RGBA, the pad's size): of each pair
    of squares the first is filled for a 1, the second for a 0."""
    for (first, second), bit in zip(_SQUARES, _bits(version)):
        x, y = first if bit else second
        layer[y : y + SQUARE, x : x + SQUARE] = (*OUTSIDE, ALPHA)


def drawn_on(value: dict | None, version: int) -> bool:
    """Whether the pad's strokes were drawn on this version of it: not when the browser sent an
    earlier pad, another diagram's, or one it had not finished loading."""
    bits, readable = _read(_layer(value))
    agree = int((bits == _bits(version))[readable].sum())
    return int(readable.sum()) >= MIN_READABLE and agree >= AGREE * int(readable.sum())


def lost_version(value: dict | None) -> bool:
    """Whether the pad holds strokes but no version at all. They can never be read, so the person
    must be told (an earlier pad has its own version, and one still loading has no strokes)."""
    layer = _layer(value)
    return layer is not None and bool((layer[:, :, 3] > 127).any()) and int(_read(layer)[1].sum()) < MIN_READABLE


def at_pad_size(rgba: np.ndarray) -> np.ndarray:
    """The pad's strokes at the size the pad was drawn at: a pad that sends them back scaled is
    scaled back, so the strokes map onto the file as drawn."""
    return rgba if rgba.shape[1::-1] == PAD_SIZE else cv2.resize(rgba, PAD_SIZE, interpolation=cv2.INTER_NEAREST)


def _layer(value: dict | None) -> np.ndarray | None:
    """The layer the strokes are on, when the pad came back with one."""
    layers = [np.asarray(x) for x in ((value or {}).get("layers") or []) if x is not None]
    return layers[0] if layers and layers[0].ndim == 3 and layers[0].shape[2] == 4 else None


def _read(layer: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """The bits written on the layer, and which of them can be read: exactly one square of the pair
    is filled (neither erased nor drawn over)."""
    if layer is None:
        return np.zeros(len(_SQUARES), bool), np.zeros(len(_SQUARES), bool)
    alpha = at_pad_size(layer)[:, :, 3].astype(float)
    edge = SQUARE // 4  # a square's edge may come back blurred: only its middle is looked at
    seen = np.array([
        [alpha[y + edge : y + SQUARE - edge, x + edge : x + SQUARE - edge].mean() for x, y in pair] for pair in _SQUARES
    ])
    filled, empty = np.abs(seen - ALPHA) < ALPHA / 2, seen < ALPHA / 4
    return filled[:, 0], (filled[:, 0] & empty[:, 1]) | (empty[:, 0] & filled[:, 1])
