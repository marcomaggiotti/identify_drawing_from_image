"""The drawing pad: Gradio's image editor with the three brushes (red, blue, green) and an eraser, that
never touches a half-written picture.

It waits for the pictures the browser sends to be complete before reading them
(:func:`read_when_complete`), and writes the pictures it sends only once (:func:`picture_files`).
What is drawn on it is read in :mod:`drawing_identifier.testcases.strokes`.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
from PIL import Image

from .strokes import BRUSH_COLORS
from .view import PAD_SIZE


UPLOAD_WAIT = 3.0  # seconds the pad waits for its uploaded pictures to be complete (see read_when_complete)
UPLOAD_RETRY = 0.05  # seconds between two tries
log = logging.getLogger(__name__)
T = TypeVar("T")


def pad(gr, label: str, **kw: Any):
    """The drawing pad: the three brushes (red, blue, green), an eraser, no upload, no cropping.
    It never touches a half-written picture (:func:`_never_half_written`)."""
    editor = gr.ImageEditor(
        label=label, type="numpy", image_mode="RGBA", sources=(), transforms=(), layers=False, canvas_size=PAD_SIZE,
        brush=gr.Brush(colors=BRUSH_COLORS, default_color=BRUSH_COLORS[0], color_mode="fixed", default_size=6),
        eraser=gr.Eraser(default_size=16), **kw,
    )
    return _never_half_written(editor)


def _never_half_written(editor):
    """``editor`` reading the pictures the browser sends only once their files are complete
    (:func:`read_when_complete`), and writing the pictures it sends only once (:func:`picture_files`).

    The editor's own two methods are wrapped rather than its class extended: Gradio writes a
    type-stub file next to the module of every component class made, which would hide this
    module's own types from the editor of the code.
    """
    preprocess, postprocess = editor.preprocess, editor.postprocess

    def read(payload):
        """The pictures the browser sent, read once their files are complete; None if they never are."""
        return read_when_complete(lambda: preprocess(payload))

    def send(value):
        """The pictures for the browser, as files written once."""
        return postprocess(picture_files(value, editor.GRADIO_CACHE))

    editor.preprocess, editor.postprocess = read, send
    return editor


def picture_files(value: Any, folder: str | Path) -> Any:
    """The pad's ``value`` with its pictures (arrays) as PNG files in ``folder``, each written once.

    Gradio writes every picture it sends to the browser again, even when the same picture is
    already in its cache, and the browser may be fetching that very file at that moment: it gets a
    picture cut short. A file named by its content's hash, and never written again, cannot change
    under the browser. PNG keeps the brushes' colours exact for when the strokes are read back.

    The files are named ``pad_…``, never as the browser names the pictures it uploads (``background``,
    ``layer_0``, ``composite``): it uploads a pad left alone with the very same content, and under the
    same name that would be the very file it is still fetching (see :mod:`drawing_identifier.ui_uploads`).
    """
    if not isinstance(value, dict):
        return value
    return {
        "background": _picture_file(value.get("background"), folder, "pad_background"),
        "layers": [_picture_file(layer, folder, f"pad_layer_{i}") for i, layer in enumerate(value.get("layers") or [])],
        "composite": _picture_file(value.get("composite"), folder, "pad_composite"),
    }


def _picture_file(picture: Any, folder: str | Path, name: str) -> Any:
    """One picture (a uint8 RGB or RGBA array) as ``name``.png in the folder named by its content's
    hash, the one Gradio would put it in (so Gradio finds it there and copies nothing). Written in
    one step, and only if it is not there yet. Anything else (a path, None) is passed on as it is."""
    if not isinstance(picture, np.ndarray) or picture.dtype != np.uint8:
        return picture
    buffer = io.BytesIO()
    Image.fromarray(picture).save(buffer, format="PNG")
    data = buffer.getvalue()
    path = Path(folder) / _content_hash(data) / f"{name}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f".{name}.{uuid.uuid4().hex}.part")
        part.write_bytes(data)
        try:
            os.replace(part, path)  # the file appears whole, never half written
        except OSError:  # the same picture was written by another event first (Windows: and is in use)
            part.unlink(missing_ok=True)
    return str(path)


def _content_hash(data: bytes) -> str:
    """The name Gradio gives the folder of a file with this content (its own hash when it has one)."""
    try:
        from gradio.processing_utils import hash_bytes
    except ImportError:
        return hashlib.sha256(data).hexdigest()
    return hash_bytes(data)


def read_when_complete(read: Callable[[], T]) -> T | None:
    """``read()`` the pad's pictures, again and again while their files are not complete.

    The browser uploads the pad's pictures and sends the event straight after, while Gradio puts
    the uploads in place in the background. A picture uploaded again with the same content (the
    diagram under the strokes, every time) goes to a file that is already there, and on Windows
    Gradio then copies it over that file: for a moment the file is empty or half written, and
    reading it fails ("cannot identify image file"). The file's folder is named by its content's
    hash, so once the copy ends it holds the same picture: reading again is right. After
    ``UPLOAD_WAIT`` seconds the pad is left unread (None), which the editor takes as nothing new
    drawn; the next change reads it again.
    """
    deadline = time.monotonic() + UPLOAD_WAIT
    while True:
        try:
            return read()
        except (OSError, SyntaxError) as err:  # PIL's UnidentifiedImageError and "truncated" are OSErrors
            if time.monotonic() >= deadline:
                log.warning("the drawing pad's pictures stayed unreadable (%s): they are read at the next change", err)
                return None
            time.sleep(UPLOAD_RETRY)
