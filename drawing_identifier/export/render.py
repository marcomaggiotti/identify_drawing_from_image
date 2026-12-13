"""Overlay rendering (also used as the 'set-of-marks' image shown to the verifier VLM)."""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

from ..schema import DiagramGraph, ShapeType


def _color(i: int) -> tuple[int, int, int]:
    """Distinct BGR colour for item ``i``: golden-ratio steps around the hue circle keep neighbouring ids apart."""
    h = (i * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 0.85)
    return int(b * 255), int(g * 255), int(r * 255)


def _label(img, text, org, color, scale=0.5):
    """Write ``text`` on a white box at ``org``, moved inside the image so labels near the border stay readable."""
    x, y = int(org[0]), int(org[1])
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = max(0, min(img.shape[1] - tw - 2, x))
    y = max(th + 2, min(img.shape[0] - 2, y))
    cv2.rectangle(img, (x - 1, y - th - 2), (x + tw + 1, y + base - 1), (255, 255, 255), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


HIGHLIGHT = (255, 0, 255)  # BGR magenta: the detection being pointed out
HIGHLIGHT_OTHERS = 0.35  # how strongly the other detections show while one is pointed out


def render_overlay(
    image: np.ndarray,
    g: DiagramGraph,
    show_text: bool = True,
    fade: float = 0.45,
    only: set[str] | None = None,
    highlight: str | None = None,
) -> np.ndarray:
    """Draw shapes (S#), connections (C#) and texts (T#) on a faded copy of the image.

    ``only`` draws just these ids (a diagram's segments); each shape keeps the colour it has on the
    whole page, so the same shape looks the same in every view. ``highlight`` points one detection
    out: it is drawn thick in magenta on top, and the others faintly.
    """
    base = image.copy()
    if base.ndim == 2:
        base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    out = cv2.addWeighted(base, 1 - fade, np.full_like(base, 255), fade, 0)
    scale = max(0.4, min(1.0, max(out.shape[:2]) / 2000))
    thick = max(2, int(round(max(out.shape[:2]) / 700)))
    if highlight is None:
        _draw_items(out, g, show_text, scale, thick, only)
        return out
    marks = out.copy()
    _draw_items(marks, g, show_text, scale, thick, only)
    out = cv2.addWeighted(marks, HIGHLIGHT_OTHERS, out, 1 - HIGHLIGHT_OTHERS, 0)
    _draw_highlight(out, g, highlight, scale, thick)
    return out


def _draw_items(out: np.ndarray, g: DiagramGraph, show_text: bool, scale: float, thick: int, only: set[str] | None) -> None:
    """Draw every detection (or those in ``only``) with its id label, in place."""
    for i, s in enumerate(g.shapes):
        if only is not None and s.id not in only:
            continue
        col = _color(i)
        if len(s.polygon) >= 3:
            pts = np.round(np.asarray(s.polygon)).astype(np.int32).reshape(-1, 1, 2)
            style = cv2.LINE_AA
            cv2.polylines(out, [pts], True, col, thick if s.type != ShapeType.REGION else max(1, thick - 1), style)
        x0, y0, _, _ = s.bbox.xyxy
        _label(out, f"{s.id} {s.type.value}", (x0, y0 - 2), col, scale)
    for c in g.connections:
        if only is not None and c.id not in only:
            continue
        col = (0, 0, 200) if c.heavy else (200, 0, 120)
        if len(c.path) >= 2:
            pts = np.round(np.asarray(c.path)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], False, col, thick, cv2.LINE_AA)
        for ep in c.endpoints:
            cv2.circle(out, (int(ep.point[0]), int(ep.point[1])), thick + 2, (0, 140, 255) if ep.is_head else col, -1)
        if c.path:
            mid = c.path[len(c.path) // 2]
            _label(out, c.id, (mid[0] + 4, mid[1] - 4), col, scale)
    for t in g.texts:
        if only is not None and t.id not in only:
            continue
        x0, y0, x1, y1 = (int(round(v)) for v in t.bbox.xyxy)
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 150, 0), 1)
        lab = t.id
        if show_text and t.text:
            lab += f' "{t.text[:24]}"'
        _label(out, lab, (x0, y1 + int(14 * scale) + 2), (0, 120, 0), scale * 0.9)


def _draw_highlight(out: np.ndarray, g: DiagramGraph, ref: str, scale: float, thick: int) -> None:
    """Draw one detection thick in magenta over a white halo, with its id, in place.

    The halo keeps it visible on dark ink and on the other detections' colours.
    """
    wide = 3 * thick
    s, c, t = g.shape(ref), g.connection(ref), g.text(ref)
    if s is not None:
        if len(s.polygon) >= 3:
            pts = [np.round(np.asarray(s.polygon)).astype(np.int32).reshape(-1, 1, 2)]
            cv2.polylines(out, pts, True, (255, 255, 255), wide + 4, cv2.LINE_AA)
            cv2.polylines(out, pts, True, HIGHLIGHT, wide, cv2.LINE_AA)
        else:
            _halo_box(out, s.bbox.xyxy, wide)
        x0, y0, _, _ = s.bbox.xyxy
        _label(out, f"{s.id} {s.type.value}", (x0, y0 - 4), HIGHLIGHT, scale * 1.3)
    elif c is not None:
        if len(c.path) >= 2:
            pts = [np.round(np.asarray(c.path)).astype(np.int32).reshape(-1, 1, 2)]
            cv2.polylines(out, pts, False, (255, 255, 255), wide + 4, cv2.LINE_AA)
            cv2.polylines(out, pts, False, HIGHLIGHT, wide, cv2.LINE_AA)
        for ep in c.endpoints:
            cv2.circle(out, (int(ep.point[0]), int(ep.point[1])), wide + 2, HIGHLIGHT, -1)
        if c.path:
            mid = c.path[len(c.path) // 2]
            _label(out, c.id, (mid[0] + 6, mid[1] - 6), HIGHLIGHT, scale * 1.3)
    elif t is not None:
        x0, y0, x1, y1 = t.bbox.xyxy
        _halo_box(out, (x0 - 3, y0 - 3, x1 + 3, y1 + 3), wide)
        _label(out, t.id + (f' "{t.text[:24]}"' if t.text else ""), (x0, y1 + int(18 * scale) + wide), HIGHLIGHT, scale * 1.2)


def _halo_box(out: np.ndarray, xyxy, wide: int) -> None:
    """A magenta rectangle over a white halo."""
    x0, y0, x1, y1 = (int(round(v)) for v in xyxy)
    cv2.rectangle(out, (x0, y0), (x1, y1), (255, 255, 255), wide + 4)
    cv2.rectangle(out, (x0, y0), (x1, y1), HIGHLIGHT, wide)
