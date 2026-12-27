"""The version written on the drawing pad's strokes: it tells the pad of the diagram now open from an
earlier one, another diagram's, or one the browser had not finished loading."""

import cv2
import numpy as np
import pytest

from drawing_identifier.testcases.pad_version import OUTSIDE, drawn_on, lost_version, write_version
from drawing_identifier.testcases.strokes import HEAVY, OVAL, strokes_mask
from drawing_identifier.testcases.view import PAD_FRAME, PAD_SIZE

VERSION = 0x9E3779B9


def _layer(version=None):
    layer = np.zeros((PAD_SIZE[1], PAD_SIZE[0], 4), np.uint8)
    if version is not None:
        write_version(layer, version)
    return layer


def _pad(*layers):
    return {"background": None, "layers": list(layers), "composite": None}


@pytest.mark.parametrize("version", [0, 1, 0xFFFFFFFF, VERSION])
def test_a_pad_is_told_by_its_version(version):
    pad = _pad(_layer(version))
    assert drawn_on(pad, version)
    others = np.random.default_rng(3).integers(0, 2**32, 200)
    assert not any(drawn_on(pad, int(v)) for v in others if v != version)


def test_the_version_survives_what_a_person_does_to_the_pad():
    layer = _layer(VERSION)
    cv2.line(layer, (0, PAD_FRAME // 2), (700, PAD_FRAME // 2), (*HEAVY, 255), 12)  # drawn along the frame
    cv2.ellipse(layer, (600, 400), (595, 395), 0, 0, 360, (*OVAL, 255), 6)
    layer[-PAD_FRAME:] = 0  # the whole lower side erased
    assert drawn_on(_pad(layer), VERSION)
    for share in (0.5, 1.5, 2.0):  # a pad that comes back at another size
        scaled = cv2.resize(layer, None, fx=share, fy=share, interpolation=cv2.INTER_LINEAR)
        assert drawn_on(_pad(scaled), VERSION), share


def test_the_version_is_neither_seen_nor_read_as_a_stroke():
    layer = _layer(VERSION)
    assert strokes_mask(_pad(layer))[:, :, 3].max() == 0
    share = layer[:, :, 3:] / 255
    paper = np.full((*layer.shape[:2], 3), OUTSIDE)
    assert np.abs(layer[:, :, :3] * share + paper * (1 - share) - paper).max() < 0.5  # over the grey frame: the same grey
    inside = layer[PAD_FRAME:-PAD_FRAME, PAD_FRAME:-PAD_FRAME]
    assert inside.max() == 0  # nothing on the diagram


def test_a_pad_without_its_strokes_is_not_read():
    """What the browser may send while it loads a pad: nothing, the picture alone, or an empty layer."""
    for pad in (None, {}, _pad(), _pad(None), _pad(_layer())):
        assert not drawn_on(pad, VERSION) and not lost_version(pad)
    drawn = _layer()
    cv2.line(drawn, (100, 100), (400, 120), (*HEAVY, 255), 8)
    assert lost_version(_pad(drawn))  # strokes that can never be read: the person is told
    write_version(drawn, 7)
    assert not lost_version(_pad(drawn))  # an earlier pad: it has its own version
