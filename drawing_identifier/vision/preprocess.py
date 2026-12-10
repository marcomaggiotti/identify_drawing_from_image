"""Preprocessing: polish the page, then measure and orient it.

The pixel work (page crop, resize, background flattening, binarisation, speck and rule
removal) is done by :class:`vision.polish.ImagePolisher`; this module adds what is
*measured* on the polished ink: the pen's stroke width and the page orientation
(pages lying on their side are common on microfilm).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

from .geometry import disk, stroke_width
from .polish import ImagePolisher, PolishParams

ROTATIONS = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def load_image(path: str) -> np.ndarray:
    """Load any PIL-readable file (jpg/png/webp/tiff...) as a BGR uint8 array."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
            # transparent background -> white paper, not black
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
        if im.mode in ("I;16", "I", "F"):
            a = np.asarray(im, dtype=np.float64)
            a = 255.0 * (a - a.min()) / max(1e-9, a.max() - a.min())
            im = Image.fromarray(a.astype(np.uint8))
        arr = np.asarray(im.convert("RGB"))
    return np.ascontiguousarray(arr[:, :, ::-1])


def rotate(img: np.ndarray, degrees_cw: int) -> np.ndarray:
    code = ROTATIONS[int(degrees_cw) % 360]
    return img if code is None else cv2.rotate(img, code)


def _small_components(ink: np.ndarray, max_dim: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    keep = (stats[:, cv2.CC_STAT_WIDTH] < max_dim) & (stats[:, cv2.CC_STAT_HEIGHT] < max_dim)
    keep[0] = False
    return keep[lab]


def text_direction_ratio(ink: np.ndarray, sw: float) -> float:
    """Ink mass of vertically elongated word blobs / horizontally elongated ones.

    Words written left-to-right form wide blobs once letters are merged, so a
    ratio well above 1 means the page is lying on its side.
    """
    text = _small_components(ink, max_dim=int(max(25, 18 * sw)))
    r = max(2, int(round(2.5 * sw)))
    blobs = cv2.dilate(text.astype(np.uint8), disk(r))
    n, _, st, _ = cv2.connectedComponentsWithStats(blobs, connectivity=8)
    if n <= 1:
        return 1.0
    w = st[1:, cv2.CC_STAT_WIDTH].astype(float)
    h = st[1:, cv2.CC_STAT_HEIGHT].astype(float)
    a = st[1:, cv2.CC_STAT_AREA].astype(float)
    hor = (a * (w > 2 * h)).sum()
    ver = (a * (h > 2 * w)).sum()
    return float((ver + 1.0) / (hor + 1.0))


def estimate_rotation(ink: np.ndarray, sw: float) -> tuple[int, float]:
    """Classical orientation guess: (clockwise rotation to apply, confidence 0..1).

    Only distinguishes horizontal from vertical writing; telling 90 from 270 (or
    0 from 180) needs reading the text, which the preprocessing agent asks the VLM
    for. Without a VLM a vertical page is turned 90 degrees clockwise, the usual
    microfilm convention (both rotated examples in examples/images need it).
    """
    ratio = text_direction_ratio(ink, sw)
    if ratio > 2.0:
        return 90, float(min(1.0, np.log(ratio) / np.log(20)))
    return 0, float(min(1.0, np.log(1.0 / max(ratio, 1e-6)) / np.log(20)))


@dataclass
class Preprocessed:
    image: np.ndarray  # BGR working image
    gray: np.ndarray  # background-flattened grey (ink dark)
    ink: np.ndarray  # bool ink mask, rules removed
    stroke_width: float
    heavy_width: float
    rotation: int
    crop: tuple[int, int, int, int] | None
    scale: float
    original_size: tuple[int, int]
    rules: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)
    ink_full: np.ndarray | None = None  # all ink, when text far from the drawings was cut out of ``ink``

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.ink.shape
        return w, h


def preprocess(
    bgr: np.ndarray,
    max_side: int = 1800,
    crop_page: bool = True,
    rotation: int | None = None,
    remove_rules: bool = True,
    polisher: ImagePolisher | None = None,
) -> Preprocessed:
    """Polish the page, measure the pen, fix the orientation. ``rotation=None`` means estimate it classically.

    ``polisher`` overrides ``max_side`` / ``crop_page`` / ``remove_rules`` with its own parameters.
    """
    oh, ow = bgr.shape[:2]
    polisher = polisher or ImagePolisher(PolishParams(max_side=max_side, crop_page=crop_page, remove_rules=remove_rules))
    pol = polisher.polish(bgr)
    bgr, gray, ink, rules, notes = pol.image, pol.gray, pol.ink, pol.rules, list(pol.notes)
    sw, heavy = stroke_width(ink)
    if rotation is None:
        rotation, conf = estimate_rotation(ink, sw)
        if rotation:
            notes.append(f"estimated rotation {rotation} deg (confidence {conf:.2f})")
    if rotation:
        bgr = rotate(bgr, rotation)
        gray = rotate(gray, rotation)
        ink = rotate(ink.astype(np.uint8), rotation).astype(bool)
        if rules is not None:
            rules = rotate(rules.astype(np.uint8), rotation).astype(bool)
    ink = polisher.remove_specks(ink, max(polisher.params.speck_area, int(0.8 * sw * sw)))  # specks relative to the pen
    return Preprocessed(
        image=bgr,
        gray=gray,
        ink=ink,
        stroke_width=sw,
        heavy_width=heavy,
        rotation=int(rotation or 0),
        crop=pol.crop,
        scale=pol.scale,
        original_size=(ow, oh),
        rules=rules,
        notes=notes,
    )
