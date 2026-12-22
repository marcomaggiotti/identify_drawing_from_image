"""Image utilities: loading, rotating and polishing scanned pages.

- :func:`load_image` reads any image file as a BGR array; :func:`rotate` turns it by a
  multiple of 90 degrees; :func:`estimate_rotation` guesses from the ink whether the page
  lies on its side (with the helpers :func:`_small_components` and :func:`text_direction_ratio`).
- :class:`ImagePolisher` is the tool that polishes a page before anything is measured on it.

"Polishing" covers the operations that change the pixels to make the ink clean and easy to read:
cropping the page out of the scanner frame, resizing to a working size, flattening the paper's
shading and stains, binarising the ink (also for negative scans), removing specks and ruled lines,
and boosting the contrast of small crops for OCR. Orientation and measurements (rotation, stroke
width) are not polishing: :mod:`vision.preprocess` runs this tool, then measures and orients the page.

Designed for scans / microfilm of notebooks: bright page on a dark frame, two-page spreads with
a gutter, ruled paper, stains. Every threshold lives in :class:`PolishParams`, so one place
tunes the polishing for another archive.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from PIL import Image, ImageOps

from .geometry import disk, odd, stroke_width


@dataclass(frozen=True)
class PolishParams:
    max_side: int = 1800  # larger pages are shrunk to this (working resolution)
    min_side: int = 900  # smaller ones are enlarged to this
    crop_page: bool = True  # cut the page out of a dark scanner frame
    remove_rules: bool = True  # remove ruled paper lines, gutters, frames
    speck_area: int = 6  # ink blobs smaller than this (pixels) are dust
    page_min_frac: float = 0.12  # the page covers this share of the frame...
    page_max_frac: float = 0.93  # ...but not all of it
    page_contrast: float = 40.0  # page must be this much brighter than the frame (grey levels)
    background_divisor: float = 45.0  # background kernel = shorter side / this
    threshold_range: tuple[float, float] = (140.0, 215.0)  # clamp of the Otsu ink threshold
    hysteresis: float = 0.8  # faint ink kept only when joined to ink darker than threshold x this
    rule_frac: float = 0.33  # a lone straight run this long (x page) is a rule
    rule_page_span: float = 0.7  # any straight run this long (x page) is a rule


@dataclass
class Polished:
    """A polished page: the working image and its ink."""

    image: np.ndarray  # BGR, cropped and resized
    gray: np.ndarray  # background-flattened grey, ink dark
    ink: np.ndarray  # bool ink mask, specks and rules removed
    rules: np.ndarray | None  # bool mask of the removed rules
    crop: tuple[int, int, int, int] | None  # x, y, w, h of the page in the original
    scale: float  # working image / cropped original
    inverted: bool = False  # it was a negative scan
    notes: list[str] = field(default_factory=list)


class ImagePolisher:
    """Polishing operations on page images; ``polish()`` runs them all in order.

    >>> polished = ImagePolisher(remove_rules=False).polish(bgr)
    """

    def __init__(self, params: PolishParams | None = None, **overrides):
        self.params = replace(params or PolishParams(), **overrides)

    # ------------------------------------------------------------------ page geometry
    def find_page(self, gray: np.ndarray) -> tuple[int, int, int, int] | None:
        """Bounding box (x, y, w, h) of the bright page on a dark scanner frame, or None."""
        p = self.params
        h, w = gray.shape
        s = 600.0 / max(h, w)
        small = cv2.resize(gray, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        blur = cv2.GaussianBlur(small, (0, 0), 3)
        _, bright = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, disk(4))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
        if n <= 1:
            return None
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, bw, bh, _ = stats[i]
        frac = (bw * bh) / float(small.shape[0] * small.shape[1])
        inside = blur[lab == i].mean()
        outside = blur[lab != i].mean() if (lab != i).any() else inside
        if not (p.page_min_frac < frac < p.page_max_frac) or inside - outside < p.page_contrast:
            return None
        inset = 0.006 * max(bw, bh)
        x0 = (x + inset) / s
        y0 = (y + inset) / s
        x1 = (x + bw - inset) / s
        y1 = (y + bh - inset) / s
        return int(x0), int(y0), int(x1 - x0), int(y1 - y0)

    def crop_page(self, bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
        """The page cut out of the scanner frame (unchanged when there is no frame)."""
        crop = self.find_page(self.gray(bgr))
        if crop is None:
            return bgr, None
        x, y, w, h = crop
        return bgr[y : y + h, x : x + w], crop

    def resize(self, bgr: np.ndarray) -> tuple[np.ndarray, float]:
        """Shrink large pages to ``max_side``, enlarge small ones to ``min_side``; returns (image, scale)."""
        p = self.params
        h, w = bgr.shape[:2]
        if max(h, w) > p.max_side:
            scale = p.max_side / float(max(h, w))
            return cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA), scale
        if max(h, w) < p.min_side:
            scale = p.min_side / float(max(h, w))
            return cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC), scale
        return bgr, 1.0

    # ------------------------------------------------------------------ tones
    @staticmethod
    def gray(bgr: np.ndarray) -> np.ndarray:
        """Grey image where ink is dark.

        Uses the max channel (HSV value): coloured ruled lines (light blue, red margins)
        stay bright, while black/brown ink stays dark.
        """
        if bgr.ndim == 2:
            return bgr.copy()
        return bgr[:, :, :3].max(axis=2)

    def flatten_background(self, gray: np.ndarray) -> np.ndarray:
        """Divide by an estimate of the paper background (removes stains, shading, vignetting)."""
        h, w = gray.shape
        k = odd(max(15, min(h, w) / self.params.background_divisor))
        bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, disk(k // 2))
        bg = cv2.medianBlur(bg, min(k, 255))
        bg = np.maximum(bg.astype(np.float32), 1.0)
        norm = np.clip(gray.astype(np.float32) * 255.0 / bg, 0, 255)
        return norm.astype(np.uint8)

    @staticmethod
    def enhance_contrast(gray: np.ndarray, clip_limit: float = 2.0, tiles: int = 4) -> np.ndarray:
        """Local contrast boost (CLAHE) stretched to the full range: faint pencil becomes readable."""
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles)).apply(gray)
        return cv2.normalize(clahe, None, 0, 255, cv2.NORM_MINMAX)

    def binarize(self, norm: np.ndarray) -> np.ndarray:
        """Ink mask (bool) from a background-flattened grey image."""
        lo, hi = self.params.threshold_range
        otsu, _ = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t = float(np.clip(otsu, lo, hi))
        ink = norm < t
        # hysteresis: keep faint pixels connected to clearly dark ones
        strong = norm < t * self.params.hysteresis
        n, lab = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
        keep = np.zeros(n, bool)
        keep[np.unique(lab[strong])] = True
        keep[0] = False
        return keep[lab]

    # ------------------------------------------------------------------ cleanup
    @staticmethod
    def remove_specks(ink: np.ndarray, min_area: int) -> np.ndarray:
        """Drop ink blobs smaller than ``min_area`` pixels (dust, paper grain)."""
        n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= min_area
        keep[0] = False
        return keep[lab]

    def remove_ruled_lines(self, ink: np.ndarray, max_thickness: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
        """Remove long, perfectly straight, thin horizontal/vertical rules (ruled paper, gutters, frames).

        A straight run counts as a rule when it spans most of the page (``rule_page_span``), or when it
        is at least ``rule_frac`` long *and* stands alone (its ink is not joined to other strokes, unlike
        the side of a drawn rectangle). Heavy lines (thicker than ``max_thickness``) are kept, and
        strokes crossing a removed rule are re-joined so shapes drawn over ruled paper stay closed.
        Returns (ink without rules, removed rules).
        """
        u8 = ink.astype(np.uint8)
        out = ink.copy()
        rules = np.zeros_like(ink)
        thickness = max(1, int(round(max_thickness)))
        _, ink_labels, ink_stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
        for horizontal in (True, False):
            line = self._rule_runs(u8, (ink_labels, ink_stats), horizontal, thickness)
            if line is None:
                continue
            line = cv2.dilate(line.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            line &= ink
            out = _rejoin_across(out & ~line, line, horizontal, thickness)
            rules |= line & ~out
        return out, rules

    def _rule_runs(self, u8: np.ndarray, ink_components, horizontal: bool, thickness: int) -> np.ndarray | None:
        """Thin straight runs in one direction that look like page furniture; None when there are none."""
        h, w = u8.shape
        frac = self.params.rule_frac
        k = (max(10, int(w * frac)), 1) if horizontal else (1, max(10, int(h * frac)))
        line = cv2.morphologyEx(u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, k)) > 0
        if not line.any():
            return None
        # thickness test: a thin rule disappears when opened across its width
        across = (1, thickness + 1) if horizontal else (thickness + 1, 1)
        line &= ~(cv2.morphologyEx(u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, across)) > 0)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(line.astype(np.uint8), connectivity=8)
        keep = np.zeros(n, bool)
        for i in range(1, n):
            keep[i] = self._is_rule(labels == i, stats[i], ink_components, horizontal, thickness)
        keep[0] = False
        line = keep[labels]
        return line if line.any() else None

    def _is_rule(self, run: np.ndarray, stats, ink_components, horizontal: bool, thickness: int) -> bool:
        """A run is a rule when it spans most of the page, or when nothing else hangs off it."""
        _, _, bw, bh, _ = stats
        ink_labels, ink_stats = ink_components
        h, w = ink_labels.shape
        span = (bw if horizontal else bh) / float(w if horizontal else h)
        if span >= self.params.rule_page_span:
            return True
        ids = np.unique(ink_labels[run])
        ids = ids[ids > 0]
        side = cv2.CC_STAT_HEIGHT if horizontal else cv2.CC_STAT_WIDTH
        across = max(ink_stats[j, side] for j in ids) if len(ids) else 0
        return bool(across <= 3 * thickness + 2)

    # ------------------------------------------------------------------ combined
    def ink(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, bool]:
        """(flattened grey, clean ink mask, removed rules, negative scan?) of a working image."""
        g = self.flatten_background(self.gray(bgr))
        ink = self.binarize(g)
        inverted = False
        if ink.mean() > 0.5:
            # negative scan (light lines on a dark ground): invert and start again
            g = self.flatten_background(255 - self.gray(bgr))
            ink = self.binarize(g)
            inverted = True
        ink = self.remove_specks(ink, self.params.speck_area)
        rules = None
        if self.params.remove_rules:
            ink, rules = self.remove_ruled_lines(ink, max_thickness=max(2.0, 1.5 * stroke_width(ink)[0]))
        return g, ink, rules, inverted

    def polish(self, bgr: np.ndarray) -> Polished:
        """Crop, resize, flatten, binarise and clean a page."""
        oh, ow = bgr.shape[:2]
        notes: list[str] = []
        crop = None
        if self.params.crop_page:
            bgr, crop = self.crop_page(bgr)
            if crop is not None:
                notes.append(f"cropped page {crop} from {ow}x{oh} frame")
        bgr, scale = self.resize(bgr)
        gray, ink, rules, inverted = self.ink(bgr)
        if inverted:
            notes.append("negative scan: inverted")
        return Polished(bgr, gray, ink, rules, crop, scale, inverted, notes)

    def ocr_crop(self, crop_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(contrast-enhanced grey, black-on-white binarised) versions of a small text crop."""
        gray = self.gray(crop_bgr)
        ink = self.binarize(self.flatten_background(gray))
        return self.enhance_contrast(gray), np.where(ink, 0, 255).astype(np.uint8)


def _rejoin_across(removed: np.ndarray, line: np.ndarray, horizontal: bool, thickness: int) -> np.ndarray:
    """Re-join strokes cut by a removed rule: close small gaps across it, adding back only rule pixels."""
    bridge = (1, 2 * thickness + 5) if horizontal else (2 * thickness + 5, 1)
    rejoin = cv2.morphologyEx(removed.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, bridge)) > 0
    return removed | (rejoin & line)


# --- loading and orientation -------------------------------------------------------------

@dataclass(frozen=True)
class OrientationParams:
    """How :func:`estimate_rotation` decides that a page lies on its side."""

    vertical_ratio: float = 2.0  # turn the page when upright word blobs outweigh flat ones this many times
    word_max_sw: float = 18.0  # ink pieces smaller than this (x stroke width) are letters / words
    word_min_px: int = 25  # ...and never less than this many pixels
    word_merge_sw: float = 2.5  # letters closer than this (x stroke width) merge into one word blob
    elongation: float = 2.0  # a blob this many times wider than tall is a flat word (or taller: upright)


ROTATIONS = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def normalize_array(image: np.ndarray) -> np.ndarray:
    """Any numpy image (gray, (H,W,1), BGRA, float 0..1 / 0..255, uint16) -> uint8 BGR."""
    img = np.asarray(image)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.dtype != np.uint8:
        f = img.astype(np.float64)
        if np.issubdtype(img.dtype, np.floating) and f.size and np.nanmax(f) <= 1.0:
            f = f * 255.0
        elif img.dtype == np.uint16:
            f = f / 257.0
        img = np.clip(np.nan_to_num(f), 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        return (img[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a)).astype(np.uint8)
    return np.ascontiguousarray(img[:, :, :3])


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
    """Mask of the connected ink pieces narrower and shorter than ``max_dim`` pixels: letters and small words,
    not lines or shapes."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    keep = (stats[:, cv2.CC_STAT_WIDTH] < max_dim) & (stats[:, cv2.CC_STAT_HEIGHT] < max_dim)
    keep[0] = False
    return keep[lab]


def text_direction_ratio(ink: np.ndarray, sw: float, p: OrientationParams | None = None) -> float:
    """Ink mass of vertically elongated word blobs / horizontally elongated ones.

    Words written left-to-right form wide blobs once letters are merged, so a
    ratio well above 1 means the page is lying on its side.
    """
    p = p or OrientationParams()
    text = _small_components(ink, max_dim=int(max(p.word_min_px, p.word_max_sw * sw)))
    r = max(2, int(round(p.word_merge_sw * sw)))
    blobs = cv2.dilate(text.astype(np.uint8), disk(r))
    n, _, st, _ = cv2.connectedComponentsWithStats(blobs, connectivity=8)
    if n <= 1:
        return 1.0
    w = st[1:, cv2.CC_STAT_WIDTH].astype(float)
    h = st[1:, cv2.CC_STAT_HEIGHT].astype(float)
    a = st[1:, cv2.CC_STAT_AREA].astype(float)
    hor = (a * (w > p.elongation * h)).sum()
    ver = (a * (h > p.elongation * w)).sum()
    return float((ver + 1.0) / (hor + 1.0))


def estimate_rotation(ink: np.ndarray, sw: float, p: OrientationParams | None = None) -> tuple[int, float]:
    """Classical orientation guess: (clockwise rotation to apply, confidence 0..1).

    Only distinguishes horizontal from vertical writing; telling 90 from 270 (or
    0 from 180) needs reading the text, which the preprocessing agent asks the VLM
    for. Without a VLM a vertical page is turned 90 degrees clockwise, the usual
    microfilm convention (both rotated examples in examples/images need it).
    """
    p = p or OrientationParams()
    ratio = text_direction_ratio(ink, sw, p)
    if ratio > p.vertical_ratio:
        return 90, float(min(1.0, np.log(ratio) / np.log(20)))
    return 0, float(min(1.0, np.log(1.0 / max(ratio, 1e-6)) / np.log(20)))
