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
from .image_utils import (  # noqa: F401  (load_image, rotate, estimate_rotation stay importable from here)
    ROTATIONS,
    ImagePolisher,
    OrientationParams,
    PolishParams,
    estimate_rotation,
    load_image,
    rotate,
    text_direction_ratio,
)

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
    polish: dict | None = None,
    orientation: OrientationParams | dict | None = None,
) -> Preprocessed:
    """Polish the page, measure the pen, fix the orientation. ``rotation=None`` means estimate it classically.

    ``polisher`` overrides ``max_side`` / ``crop_page`` / ``remove_rules`` with its own parameters;
    ``polish`` sets other :class:`PolishParams` fields, ``orientation`` the :class:`OrientationParams`.
    """
    oh, ow = bgr.shape[:2]
    if polisher is None:
        extra = dict(polish or {})
        if "threshold_range" in extra:
            extra["threshold_range"] = tuple(float(v) for v in extra["threshold_range"])
        polisher = ImagePolisher(PolishParams(**{**extra, "max_side": max_side, "crop_page": crop_page, "remove_rules": remove_rules}))
    if isinstance(orientation, dict):
        orientation = OrientationParams(**orientation)
    pol = polisher.polish(bgr)
    bgr, gray, ink, rules, notes = pol.image, pol.gray, pol.ink, pol.rules, list(pol.notes)
    sw, heavy = stroke_width(ink)
    if rotation is None:
        rotation, conf = estimate_rotation(ink, sw, orientation)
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
