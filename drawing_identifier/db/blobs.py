"""Where the images are kept: files in a local folder now, an Azure Blob Storage container later.

Documents only hold a blob *key* (``ab/ab12...ef.png``), never the pixels. Keys are the SHA-256 of
the file's bytes, so the same image is stored once however often it is referenced, and a key never
changes meaning. Uploading the folder as-is to a Blob Storage container (e.g. with ``azcopy``)
keeps every key valid.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

MEDIA_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".tif": "image/tiff", ".tiff": "image/tiff", ".webp": "image/webp", ".bmp": "image/bmp"}


def sha256(data: bytes) -> str:
    """Hex SHA-256 of some bytes: the identity of an image file."""
    return hashlib.sha256(data).hexdigest()


def encode_png(bgr: np.ndarray) -> bytes:
    """A BGR (or grey) array as PNG bytes: lossless, so crops keep every pixel the engines read."""
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("could not encode the image as PNG")
    return buf.tobytes()


class LocalBlobStore:
    """Content-addressed image files under one folder."""

    def __init__(self, root: str | Path):
        """Use (and create) ``root`` as the blob folder."""
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put_bytes(self, data: bytes, ext: str = ".png") -> str:
        """Store bytes (once) and return their key ``<2 hex>/<sha256><ext>``."""
        ext = ext.lower() if ext.startswith(".") else f".{ext.lower()}"
        h = sha256(data)
        key = f"{h[:2]}/{h}{ext}"
        p = self.root / key
        if not p.exists():  # same content, same key: nothing to write
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(p.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(p)  # atomic: a reader never sees half a file
        return key

    def put_image(self, bgr: np.ndarray) -> str:
        """Store an image array as PNG and return its key."""
        return self.put_bytes(encode_png(bgr), ".png")

    def path(self, key: str) -> Path:
        """The local file of a key (refuses keys that would leave the blob folder)."""
        p = (self.root / key).resolve()
        if self.root.resolve() not in p.parents:
            raise ValueError(f"invalid blob key {key!r}")
        return p

    def get_bytes(self, key: str) -> bytes:
        """The stored bytes of a key."""
        return self.path(key).read_bytes()

    def get_image(self, key: str) -> np.ndarray:
        """The stored image as a BGR array (EXIF rotation and transparency handled like any page)."""
        from ..vision.image_utils import load_image

        return load_image(str(self.path(key)))

    def exists(self, key: str) -> bool:
        """True when the key's file is in the folder."""
        try:
            return self.path(key).exists()
        except ValueError:
            return False
