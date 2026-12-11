"""Pictures of the page after every workflow step, shown as a notebook.

When ``orchestrator.step_images`` is on, every agent run adds a snapshot to the
blackboard (``AnalysisContext.snapshots``): what the agent produced, drawn on the page.
:func:`steps_html` lays them out like notebook cells (``In [n]: agent`` then the picture),
for the UI's Steps tab and ``drawid analyze --steps``.
"""

from __future__ import annotations

import base64
import html
from typing import Any, Callable

import cv2
import numpy as np

from .render import render_overlay

MAX_SIDE = 1100  # snapshots are only for looking at: keep them small
PAPER = (255, 255, 255)
CUT_COLOR = (60, 60, 230)  # BGR red: text cut out as far from the drawings


def _fit(img: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)


def _bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def _caption(img: np.ndarray, text: str) -> np.ndarray:
    pad = max(28, img.shape[0] // 30)
    out = cv2.copyMakeBorder(img, pad, 0, 0, 0, cv2.BORDER_CONSTANT, value=PAPER)
    cv2.putText(out, text, (8, int(pad * 0.75)), cv2.FONT_HERSHEY_SIMPLEX, pad / 40, (80, 80, 80), max(1, pad // 20), cv2.LINE_AA)
    return out


def _side_by_side(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    h = max(a.shape[0], b.shape[0])
    a = cv2.resize(a, (max(1, int(a.shape[1] * h / a.shape[0])), h))
    b = cv2.resize(b, (max(1, int(b.shape[1] * h / b.shape[0])), h))
    gap = np.full((h, max(8, h // 60), 3), 255, np.uint8)
    return cv2.hconcat([a, gap, b])


def _preprocess(ctx) -> np.ndarray | None:
    """The scan as given next to the polished ink the next steps work on (cut-out text in red)."""
    prep = ctx.prep
    if prep is None:
        return None
    ink = np.full((*prep.ink.shape, 3), 255, np.uint8)
    ink[prep.ink] = (30, 30, 30)
    far = ctx.artifacts.get("far_text_mask")
    if far is not None:
        ink[far] = CUT_COLOR
    left = _caption(_fit(_bgr(ctx.original), 700), "scan")
    right = _caption(_fit(ink, 700), "polished ink" + (" (red: text far from the drawings, cut out)" if far is not None else ""))
    return _side_by_side(left, right)


def _triage(ctx) -> np.ndarray | None:
    """Faded page with the diagram regions the survey found."""
    page = ctx.graph.page or {}
    out = cv2.addWeighted(_bgr(ctx.image), 0.55, np.full_like(_bgr(ctx.image), 255), 0.45, 0)
    t = max(2, max(out.shape[:2]) // 500)
    for i, (x0, y0, x1, y1) in enumerate(page.get("diagram_regions") or [], 1):
        cv2.rectangle(out, (int(x0), int(y0)), (int(x1), int(y1)), (200, 120, 0), t)
        cv2.putText(out, f"D{i}", (int(x0) + 4, int(y0) + 22 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t, (200, 120, 0), t, cv2.LINE_AA)
    return out


def _diagrams(ctx) -> np.ndarray | None:
    """Faded page with each diagram's crop box."""
    out = cv2.addWeighted(_bgr(ctx.image), 0.55, np.full_like(_bgr(ctx.image), 255), 0.45, 0)
    t = max(2, max(out.shape[:2]) // 500)
    for d in ctx.graph.diagrams:
        x0, y0, x1, y1 = d["bbox"]
        cv2.rectangle(out, (x0, y0), (x1, y1), (40, 40, 220), t)
        cv2.putText(out, d["id"], (x0 + 4, y0 + 22 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t, (40, 40, 220), t, cv2.LINE_AA)
    return out


def _text_blocks(ctx) -> np.ndarray | None:
    from ..vision.text_blocks import text_only_view

    mask = ctx.artifacts.get("text_only_mask")
    if mask is None:
        return None
    return text_only_view(ctx.image, mask, ctx.graph.text_blocks, frame=True)


def _overlay(ctx) -> np.ndarray | None:
    if ctx.prep is None:
        return None
    return render_overlay(ctx.image, ctx.graph)


PICTURES: dict[str, Callable[[Any], np.ndarray | None]] = {
    "preprocess": _preprocess,
    "triage": _triage,
    "text_blocks": _text_blocks,
    "diagrams": _diagrams,
}


def snapshot(agent_name: str, ctx) -> np.ndarray | None:
    """The picture for one finished step (BGR, at most ``MAX_SIDE`` pixels), or None."""
    img = PICTURES.get(agent_name, _overlay)(ctx)
    return None if img is None else _fit(_bgr(img))


# ----------------------------------------------------------------------------- notebook HTML
def _jpeg_uri(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def _detail(cell: dict) -> str:
    d = cell.get("data") or {}
    rows = []
    for key, label in (("egif", "EGIF"), ("fol", "FOL")):
        if d.get(key):
            rows.append(f'<div><b>{label}</b> <code>{html.escape(str(d[key]))}</code></div>')
    return "".join(rows)


def steps_html(snapshots: list[dict], title: str | None = None) -> str:
    """Notebook-style HTML: one cell per step, its summary and the page after it."""
    if not snapshots:
        return "<p>Run an analysis to see the page after every step.</p>"
    cells = []
    for i, c in enumerate(snapshots, 1):
        img = c.get("image")
        skipped = c.get("skipped")
        pic = (
            f'<img src="{_jpeg_uri(img)}" style="max-width:100%;height:auto;border:1px solid #ddd;border-radius:4px;margin-top:6px">'
            if img is not None
            else ""
        )
        cells.append(
            f'<div style="display:flex;gap:10px;margin:0 0 14px 0;opacity:{0.55 if skipped else 1}">'
            f'<div style="min-width:64px;text-align:right;font-family:monospace;color:#1f6feb;padding-top:6px">In&nbsp;[{i}]:</div>'
            f'<div style="flex:1;border-left:3px solid {"#bbb" if skipped else "#1f6feb"};padding:4px 10px;background:rgba(127,127,127,0.06)">'
            f'<div style="font-family:monospace"><b>{html.escape(c["agent"])}</b>'
            f' <span style="color:#888">· {c.get("seconds", 0):.2f}s</span></div>'
            f'<div style="margin-top:2px">{html.escape(c.get("summary", ""))}</div>{_detail(c)}{pic}</div></div>'
        )
    head = f"<h3>{html.escape(title)}</h3>" if title else ""
    return f'<div style="max-width:1150px">{head}{"".join(cells)}</div>'


def steps_page(snapshots: list[dict], title: str) -> str:
    """A standalone HTML file of the notebook."""
    return (
        '<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{html.escape(title)}</title></head>"
        '<body style="font-family:system-ui,sans-serif;margin:16px;background:#fff;color:#222">'
        + steps_html(snapshots, title)
        + "</body></html>"
    )
