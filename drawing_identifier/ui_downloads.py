"""Downloading a picture shown in the app as a file, in the format chosen (PNG or JPG).

Gradio's own download button gives the picture only in the format it was sent in, so the pictures
that are worth keeping (the diagram with its segments, the diagram analysed alone) show only the
full-screen button in their corner, and get a row of buttons under them instead: **⬇ PNG**
(lossless, for printing or editing) and **⬇ JPG** (smaller, for sharing). Each button holds a file
written when the picture changes, named after the page and the diagram.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from .ui_pictures import ROOT

FORMATS = {"png": [cv2.IMWRITE_PNG_COMPRESSION, 3], "jpg": [cv2.IMWRITE_JPEG_QUALITY, 95]}
CORNER = ["fullscreen"]  # the buttons kept in a picture's corner: no share (there is nowhere to share to), no download
FOLDER = ROOT / "downloads"


def download_row(gr) -> tuple:
    """The row of download buttons under a picture: one per format, hidden until there is a picture."""
    with gr.Row():
        return tuple(gr.DownloadButton(f"⬇ {fmt.upper()}", visible=False, size="sm", scale=0, min_width=90) for fmt in FORMATS)


def saved(image: np.ndarray | None, name: str, fmt: str) -> Path | None:
    """The picture (RGB, as Gradio holds it) written as ``name.fmt`` in a folder of its own, or None
    without a picture. A new picture of the same name replaces the older file."""
    if image is None or not getattr(image, "size", 0):
        return None
    path = FOLDER / f"{safe(name)}.{fmt}"
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = image[:, :, ::-1] if image.ndim == 3 else image
    if not cv2.imwrite(str(path), np.ascontiguousarray(bgr), FORMATS[fmt]):
        return None
    return path


def files_for(gr, image: np.ndarray | None, name: str) -> list:
    """The download buttons' new state for a picture: each with its file, shown; hidden without one."""
    out = []
    for fmt in FORMATS:
        path = saved(image, name, fmt)
        out.append(gr.update(value=str(path), visible=True) if path else gr.update(value=None, visible=False))
    return out


def connect_downloads(gr, image, buttons: tuple, name_of, extra_inputs: list | None = None) -> None:
    """Rewrite the buttons' files whenever ``image`` changes; ``name_of(*extra_inputs)`` names them."""

    def refresh(picture, *extra):
        """The picture just shown, as a file per format."""
        return files_for(gr, picture, name_of(*extra))

    image.change(refresh, [image, *(extra_inputs or [])], list(buttons), queue=False, show_progress="hidden")


def safe(name: str) -> str:
    """A file name of letters, digits, dot, dash and underscore only (never empty)."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name or "").strip("._") or "picture"


def diagram_name(shown, picked, suffix: str = "") -> str:
    """``page_D3`` (and the suffix): the analysed file's name and the picked diagram's id."""
    from .ui_diagram_rerun import picked_diagram

    d = picked_diagram(shown, picked)
    page = Path(shown.page_path).stem if shown is not None and shown.page_path else "page"
    return f"{page}_{d['id'] if d else 'diagram'}{suffix}"
