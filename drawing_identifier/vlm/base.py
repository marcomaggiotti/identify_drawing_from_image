"""Common interface for every vision-language model backend."""

from __future__ import annotations

import base64
import io
import json
import math
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from PIL import Image

from .. import progress
from ..config import VLMProfile

log = logging.getLogger(__name__)

ImageLike = Image.Image | np.ndarray


class VLMError(RuntimeError):
    pass


@dataclass
class VLMResponse:
    text: str
    usage: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0
    raw: Any = None


JSON_REMINDER = "\n\nYour previous answer was not valid JSON. Reply with ONLY the JSON value, no prose."


def to_pil(img: ImageLike) -> Image.Image:
    """An RGB PIL image from a PIL image or a numpy array (grey, or BGR as OpenCV gives)."""
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    arr = np.asarray(img)
    if arr.ndim == 2:
        return Image.fromarray(arr.astype(np.uint8), "L").convert("RGB")
    # numpy images inside this project are BGR (OpenCV convention)
    return Image.fromarray(arr[:, :, ::-1].astype(np.uint8), "RGB")


def scaled_size(w: int, h: int, max_side: int | None) -> tuple[int, int]:
    """(w, h) shrunk so the longer side is at most ``max_side`` (unchanged when it already fits)."""
    if max_side and max(w, h) > max_side:
        r = max_side / max(w, h)
        return max(1, round(w * r)), max(1, round(h * r))
    return w, h


def sent_dimensions(w: int, h: int, profile: Any) -> tuple[int, int]:
    """(w, h) of the image a backend sends for a ``w`` x ``h`` image: shrunk to ``max_image_side``,
    enlarged to ``min_image_side`` when smaller (a small crop is hard to read), then, for models whose
    processor resizes what it gets (``pixel_multiple``, ``max_pixels``: Qwen2.5-VL), put on that grid
    the way the processor would (its smart_resize), so the model sees exactly the image we sent and
    a pixel in its answer is a pixel of that image."""
    w, h = scaled_size(w, h, getattr(profile, "max_image_side", None))
    low = getattr(profile, "min_image_side", None)
    if low and max(w, h) < low:
        r = low / max(w, h)
        w, h = max(1, round(w * r)), max(1, round(h * r))
    m, cap = getattr(profile, "pixel_multiple", None), getattr(profile, "max_pixels", None)
    if m:
        w, h = max(m, round(w / m) * m), max(m, round(h / m) * m)
        if cap and w * h > cap:  # as Qwen's smart_resize: shrink by the area ratio, rounding down
            beta = math.sqrt(w * h / cap)
            w, h = max(m, math.floor(w / beta / m) * m), max(m, math.floor(h / beta / m) * m)
    elif cap and w * h > cap:
        beta = math.sqrt(w * h / cap)
        w, h = max(1, math.floor(w / beta)), max(1, math.floor(h / beta))
    return w, h


def resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    """The image shrunk so its longer side is at most ``max_side``."""
    size = scaled_size(*img.size, max_side)
    return img if size == img.size else img.resize(size, Image.LANCZOS)


def encode_image(img: Image.Image, fmt: str = "PNG") -> tuple[str, str]:
    """Return (base64 string, media type)."""
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.save(buf, format="JPEG", quality=90)
        media = "image/jpeg"
    else:
        img.save(buf, format="PNG", optimize=True)
        media = "image/png"
    return base64.b64encode(buf.getvalue()).decode("ascii"), media


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def _strip_comments(snippet: str) -> str:
    """Remove ``// ...`` line comments that sit outside JSON strings."""
    out = []
    in_str = esc = False
    i = 0
    while i < len(snippet):
        ch = snippet[i]
        if in_str:
            in_str, esc = _still_in_string(ch, esc)
        elif ch == '"':
            in_str = True
        elif snippet.startswith("//", i):
            nl = snippet.find("\n", i)
            i = len(snippet) if nl == -1 else nl
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _still_in_string(ch: str, escaped: bool) -> tuple[bool, bool]:
    """Inside a JSON string, after character ``ch``: (whether the string goes on, whether the next
    character is escaped). ``escaped`` says whether ``ch`` itself is."""
    if escaped:
        return True, False
    if ch == "\\":
        return True, True
    return ch != '"', False


_CLOSER = {"{": "}", "[": "]"}


def _top_level_spans(cand: str):
    """Yield outermost balanced {...}/[...] spans, in order of appearance."""
    i = 0
    while i < len(cand):
        if cand[i] not in _CLOSER:
            i += 1
            continue
        end = _span_end(cand, i)
        if end is None:
            return  # unbalanced (e.g. truncated answer): nothing trustworthy after this point
        yield cand[i:end]
        i = end


def _span_end(cand: str, start: int) -> int | None:
    """The index just after the bracket that closes the one at ``cand[start]`` (brackets inside
    strings do not count); ``None`` when it is never closed or a bracket closes the wrong kind,
    which is then not a JSON value."""
    expected = [_CLOSER[cand[start]]]
    in_str = esc = False
    for j in range(start + 1, len(cand)):
        ch = cand[j]
        if in_str:
            in_str, esc = _still_in_string(ch, esc)
        elif ch == '"':
            in_str = True
        elif ch in _CLOSER:
            expected.append(_CLOSER[ch])
        elif ch in ("}", "]"):
            if ch != expected.pop():
                return None
            if not expected:
                return j + 1
    return None


def extract_json(text: str) -> Any:
    """Tolerant JSON extraction from a model answer (code fences, prose around it, comments, trailing commas).

    Only *outermost* values are considered: a truncated or broken answer raises
    ``ValueError`` (so callers can retry) instead of returning an inner fragment.
    """
    if text is None:
        raise ValueError("empty response")
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for cand in candidates:
        cand = cand.strip()
        try:
            return json.loads(cand)
        except Exception:
            pass
        for snippet in _top_level_spans(cand):
            for fix in (lambda x: x, _strip_comments, lambda x: re.sub(r",\s*([}\]])", r"\1", _strip_comments(x))):
                try:
                    return json.loads(fix(snippet))
                except Exception:
                    continue
    raise ValueError(f"no JSON value found in response: {text[:200]!r}")


class VLMBackend(ABC):
    """A vision-language model that answers a prompt about zero or more images."""

    provider: str = "base"

    def __init__(self, profile: VLMProfile, name: str | None = None):
        """Keep the profile, a display name and counters of calls and time spent."""
        self.profile = profile
        self.name = name or f"{profile.provider}:{profile.model}"
        self.calls = 0
        self.total_seconds = 0.0

    # ----------------------------------------------------------- properties
    @property
    def model(self) -> str:
        return self.profile.model

    @property
    def max_images_per_call(self) -> int:
        return max(1, int(self.profile.max_images_per_call))

    def api_key(self, default_env: str | None = None) -> str | None:
        """The profile's API key, or the one in its (or the provider's default) environment variable."""
        if self.profile.api_key:
            return self.profile.api_key
        env = self.profile.api_key_env or default_env
        return os.environ.get(env) if env else None

    def prepare_images(self, images: Sequence[ImageLike]) -> list[Image.Image]:
        """The images as sent: converted to PIL and sized by :func:`sent_dimensions` (shrunk to the profile's
        ``max_image_side``; for Qwen2.5-VL also enlarged when small and put on its 28-pixel grid)."""
        out = []
        for im in images:
            pil = to_pil(im)
            size = sent_dimensions(*pil.size, self.profile)
            if size != pil.size:
                big = size[0] * size[1] > pil.size[0] * pil.size[1]
                pil = pil.resize(size, Image.BICUBIC if big else Image.LANCZOS)
            out.append(pil)
        return out

    def sent_size(self, image) -> tuple[int, int]:
        """(width, height) of the copy of an image array this backend actually sends; answers given
        in pixels refer to that size."""
        h, w = image.shape[:2]
        return sent_dimensions(w, h, self.profile)

    # -------------------------------------------------------------- abstract
    @abstractmethod
    def _generate(
        self,
        prompt: str,
        images: list[Image.Image],
        system: str | None,
        max_tokens: int,
        json_mode: bool,
    ) -> VLMResponse:
        """Send one request to the model and return its raw answer; each provider implements this."""

    def is_available(self) -> tuple[bool, str]:
        return True, "ok"

    # ------------------------------------------------------------------ API
    def generate(
        self,
        prompt: str,
        images: Sequence[ImageLike] = (),
        system: str | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> VLMResponse:
        """Ask the model about the images; counts the call and reports progress while it waits."""
        pil = self.prepare_images(images)
        if len(pil) > self.max_images_per_call:
            raise VLMError(f"{self.name} accepts at most {self.max_images_per_call} images per call")
        t0 = time.time()
        progress.emit("vlm_start", model=self.name, images=len(pil))
        try:
            resp = self._generate(prompt, pil, system, max_tokens or self.profile.max_tokens, json_mode)
        except Exception:
            progress.emit("vlm_end", model=self.name, seconds=time.time() - t0, ok=False)
            raise
        progress.emit("vlm_end", model=self.name, seconds=time.time() - t0, ok=True)
        resp.seconds = time.time() - t0
        self.calls += 1
        self.total_seconds += resp.seconds
        log.debug("%s answered in %.1fs: %s", self.name, resp.seconds, resp.text[:300])
        return resp

    def generate_json(
        self,
        prompt: str,
        images: Sequence[ImageLike] = (),
        system: str | None = None,
        max_tokens: int | None = None,
        retries: int = 1,
    ) -> Any:
        """Ask for JSON and parse it; an answer that is not JSON is asked for again ``retries`` times."""
        last_err: Exception | None = None
        text = ""
        for attempt in range(retries + 1):
            p = prompt if attempt == 0 else prompt + JSON_REMINDER
            resp = self.generate(p, images, system=system, max_tokens=max_tokens, json_mode=True)
            text = resp.text
            try:
                return extract_json(text)
            except ValueError as e:
                last_err = e
        raise VLMError(f"{self.name} did not return valid JSON: {last_err}; got {text[:300]!r}")

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"
