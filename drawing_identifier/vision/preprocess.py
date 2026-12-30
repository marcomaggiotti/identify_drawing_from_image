"""Preprocessing: polish the page, then measure and orient it.

The pixel work (page crop, resize, background flattening, binarisation, speck and rule
removal) and the image helpers (loading, rotating, the orientation guess) live in
:mod:`vision.image_utils`; this module runs them in order and adds what is *measured* on
the polished ink: the pen's stroke width and the page orientation (pages lying on their
side are common on microfilm).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import stroke_width
from .image_utils import (
    ROTATIONS,
    ImagePolisher,
    OrientationParams,
    PolishParams,
    estimate_rotation,
    load_image,
    rotate,
    text_direction_ratio,
)

# the image helpers stay importable from here, where they used to live
__all__ = [
    "Preprocessed", "preprocess", "polisher_for", "ROTATIONS", "ImagePolisher", "OrientationParams", "PolishParams",
    "estimate_rotation", "load_image", "rotate", "text_direction_ratio",
]


@dataclass
class Preprocessed:
    """The working page: upright image, grey and ink, the pen's widths, and how the page was turned,
    cropped and scaled from the original scan."""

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
    image_full: np.ndarray | None = None  # the whole page, when ``image`` was cut down to the diagrams (separate)
    gray_full: np.ndarray | None = None

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) of the working image."""
        h, w = self.ink.shape
        return w, h

    @property
    def page_image(self) -> np.ndarray:
        """The whole page (BGR), prose included, even after ``image`` was cut down to the diagrams."""
        return self.image_full if self.image_full is not None else self.image

    @property
    def page_gray(self) -> np.ndarray:
        """The whole page in grey, prose included."""
        return self.gray_full if self.gray_full is not None else self.gray

    @property
    def page_ink(self) -> np.ndarray:
        """All the ink on the page, including text cut out of ``ink`` as far from the drawings."""
        return self.ink_full if self.ink_full is not None else self.ink


def preprocess(
    bgr: np.ndarray,
    rotation: int | None = None,
    polisher: ImagePolisher | None = None,
    orientation: OrientationParams | dict | None = None,
    stroke: float | None = None,
) -> Preprocessed:
    """Polish the page, measure the pen, fix the orientation.

    ``rotation`` (clockwise degrees) turns the page as told; None estimates it classically.
    ``polisher`` does the pixel work (default settings when None; :func:`polisher_for` makes one
    from the config); ``orientation`` tunes the classical orientation guess. ``stroke``: the pen's
    width to use instead of measuring it (the heavy width keeps its measured ratio to it).
    """
    oh, ow = bgr.shape[:2]
    polisher = polisher or ImagePolisher()
    if isinstance(orientation, dict):
        orientation = OrientationParams(**orientation)
    pol = polisher.polish(bgr)
    bgr, gray, ink, rules, notes = pol.image, pol.gray, pol.ink, pol.rules, list(pol.notes)
    sw, heavy = stroke_width(ink)
    if stroke:
        sw, heavy = float(stroke), float(stroke) * heavy / max(sw, 1e-6)
    if rotation is None:
        rotation, conf = estimate_rotation(ink, sw, orientation)
        if rotation:
            notes.append(f"estimated rotation {rotation} deg (confidence {conf:.2f})")
    if rotation:
        bgr, gray, ink, rules = _rotate_all(rotation, bgr, gray, ink, rules)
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


def polisher_for(settings) -> ImagePolisher:
    """The polisher a ``preprocess:`` config section describes: its three main settings
    (``max_side``, ``crop_page``, ``remove_rules``) plus any other :class:`PolishParams` field
    given under ``polish``."""
    extra = dict(settings.polish or {})
    if "threshold_range" in extra:
        extra["threshold_range"] = tuple(float(v) for v in extra["threshold_range"])
    main = {"max_side": settings.max_side, "crop_page": settings.crop_page, "remove_rules": settings.remove_rules}
    return ImagePolisher(PolishParams(**{**extra, **main}))


def _rotate_all(rotation: int, bgr: np.ndarray, gray: np.ndarray, ink: np.ndarray, rules: np.ndarray | None):
    """Turn the image, its grey version, the ink and the removed rules by the same quarter turns."""
    ink = rotate(ink.astype(np.uint8), rotation).astype(bool)
    if rules is not None:
        rules = rotate(rules.astype(np.uint8), rotation).astype(bool)
    return rotate(bgr, rotation), rotate(gray, rotation), ink, rules

