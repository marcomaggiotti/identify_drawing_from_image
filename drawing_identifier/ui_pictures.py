"""The Steps notebook's pictures as files, so the notebook sent to the browser stays small.

While an analysis runs, the notebook is sent again each time a step starts or finishes and at each
VLM call. With its pictures inside the page (``data:`` URIs) every one of those sends carried every
picture again: several MB each time, over a hundred MB in one analysis of a page of diagrams. The
browser spent its time rebuilding the notebook, the page froze (thumbnail clicks waited, the
progress bar stood still, Stop could not be pressed). Here each picture is written once, as a JPEG
in a folder of the analysis, and the notebook only links to it: what is sent again is a few KB of
HTML, and the browser takes the pictures it already has from its cache.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

ROOT = Path(tempfile.gettempdir()) / "drawing_identifier_steps"  # served by Gradio (see serve_pictures)
KEPT_RUNS = 4  # the folders of older analyses are deleted (their notebooks are no longer on screen)
QUALITY = 85  # JPEG quality: the pictures can be zoomed into


class PictureFiles:
    """The pictures of one analysis's notebook: each written once to its folder, then linked.

    A picture is known by the array itself: a cell keeps its arrays from one send to the next, so
    the same picture gets the same file (and the browser's cached copy). The arrays are kept here,
    so the id of one is never reused by another while the analysis is on screen.
    """

    def __init__(self, folder: Path):
        """Pictures go to ``folder`` (created on the first one)."""
        self.folder = folder
        self._files: dict[int, tuple[np.ndarray, str]] = {}
        self._lock = threading.Lock()

    def __call__(self, img: np.ndarray) -> str:
        """The URL of ``img``: its file, written the first time this picture is seen."""
        with self._lock:
            known = self._files.get(id(img))
            if known is not None and known[0] is img:
                return known[1]
            url = _url(self._write(img, len(self._files)))
            self._files[id(img)] = (img, url)
            return url

    def _write(self, img: np.ndarray, n: int) -> Path:
        """Save ``img`` as the folder's ``n``-th JPEG."""
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{n:04d}.jpg"
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
        return path


_RUNS: "OrderedDict[str, PictureFiles]" = OrderedDict()
_RUNS_LOCK = threading.Lock()


def pictures_of(run: str) -> PictureFiles:
    """The pictures of analysis ``run`` (the same object each time it is asked for). A new run
    deletes the folders of the analyses before the last :data:`KEPT_RUNS`."""
    with _RUNS_LOCK:
        if run in _RUNS:
            _RUNS.move_to_end(run)
            return _RUNS[run]
        _RUNS[run] = PictureFiles(ROOT / _safe(run))
        while len(_RUNS) > KEPT_RUNS:
            _, old = _RUNS.popitem(last=False)
            shutil.rmtree(old.folder, ignore_errors=True)
        return _RUNS[run]


def picture_file(key: str, make) -> str:
    """The URL of a picture known by ``key`` (any text saying what it shows): written the first time,
    with ``make()`` (a BGR array), and only linked afterwards. For pictures shown again and again,
    such as a diagram on the drawing pad."""
    path = ROOT / "pads" / (hashlib.sha256(key.encode()).hexdigest()[:24] + ".jpg")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.stem + f".{threading.get_ident()}.part.jpg")
        cv2.imwrite(str(part), make(), [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
        try:
            os.replace(part, path)  # a browser never gets a file half written
        except OSError:  # Windows: the same picture, written meanwhile, is being sent; it is the right one
            part.unlink(missing_ok=True)
    return _url(path)


def serve_pictures(gr) -> None:
    """Let Gradio serve the notebooks' pictures (only that folder: nothing else is opened).
    The folders left by an earlier start of the app are deleted first."""
    shutil.rmtree(ROOT, ignore_errors=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    gr.set_static_paths([ROOT])


def _url(path: Path) -> str:
    """The URL Gradio serves ``path`` at, relative to the page (it also works behind a proxy's sub-path)."""
    return "gradio_api/file=" + quote(path.resolve().as_posix(), safe="/:")


def _safe(run: str) -> str:
    """``run`` usable as a folder name."""
    from .file_names import safe_file_name

    return safe_file_name(run, "run")[:64]
