"""ImagePolisher: the page-polishing tool used by preprocessing."""

import cv2
import numpy as np
import pytest

from drawing_identifier.vision.image_utils import ImagePolisher, PolishParams
from drawing_identifier.vision.preprocess import preprocess


def _page(ruled=True):
    img = np.full((700, 900, 3), 235, np.uint8)
    if ruled:
        for y in range(60, 700, 40):
            cv2.line(img, (0, y), (899, y), (200, 180, 150), 1)  # light ruled paper
    cv2.ellipse(img, (450, 350), (200, 120), 0, 0, 360, (30, 30, 30), 3)
    cv2.putText(img, "loves", (390, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (30, 30, 30), 3)
    frame = np.full((900, 1200, 3), 20, np.uint8)  # dark scanner frame
    frame[100:800, 150:1050] = img
    return frame


def test_polish_crops_flattens_and_binarises():
    pol = ImagePolisher().polish(_page())
    assert pol.crop is not None and abs(pol.crop[2] - 900) < 30 and abs(pol.crop[3] - 700) < 30
    assert pol.image.shape[:2] == pol.ink.shape and pol.ink.dtype == bool
    assert 0.003 < pol.ink.mean() < 0.1 and not pol.inverted
    assert pol.notes and "cropped page" in pol.notes[0]


def test_parameters_are_one_place():
    base = ImagePolisher(crop_page=False)
    assert base.params == PolishParams(crop_page=False)
    small = ImagePolisher(crop_page=False, max_side=600).polish(_page())
    assert max(small.image.shape[:2]) == 600 and small.scale == pytest.approx(0.5)
    big_specks = ImagePolisher(crop_page=False, speck_area=400).polish(_page())
    assert big_specks.ink.sum() < base.polish(_page()).ink.sum()  # letters smaller than 400 px dropped
    with pytest.raises(TypeError):
        ImagePolisher(no_such_param=1)


def test_preprocess_uses_the_polisher():
    pol = ImagePolisher(PolishParams(max_side=800))
    p = preprocess(_page(), rotation=0, polisher=pol)
    assert max(p.image.shape[:2]) == 800 and p.crop is not None
    ocr_gray, bw = pol.ocr_crop(_page()[400:480, 500:700])
    assert ocr_gray.dtype == np.uint8 and set(np.unique(bw)) <= {0, 255}
