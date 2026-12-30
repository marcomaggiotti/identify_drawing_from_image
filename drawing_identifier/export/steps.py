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

MAX_SIDE = 1800  # the working image's size: enough detail to zoom into (click a picture)
MAX_TALL = 2400  # a picture of two pages one above the other may be this tall (at most MAX_SIDE wide)
PAPER = (255, 255, 255)
CUT_COLOR = (60, 60, 230)  # BGR red: text cut out as far from the drawings


def _fit(img: np.ndarray, max_side: int = MAX_SIDE, max_tall: int = MAX_TALL) -> np.ndarray:
    """Shrink ``img`` to at most ``max_side`` wide and ``max_tall`` high (a tall picture of two
    stacked pages keeps its width); smaller images are returned unchanged."""
    h, w = img.shape[:2]
    s = min(max_side / w, max_tall / h)
    if s >= 1:
        return img
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)


def _bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def _caption(img: np.ndarray, text: str) -> np.ndarray:
    """Add a band of paper above ``img`` with ``text`` written in it, sized to the image."""
    pad = max(28, img.shape[0] // 30)
    out = cv2.copyMakeBorder(img, pad, 0, 0, 0, cv2.BORDER_CONSTANT, value=PAPER)
    cv2.putText(out, text, (8, int(pad * 0.75)), cv2.FONT_HERSHEY_SIMPLEX, pad / 40, (80, 80, 80), max(1, pad // 20), cv2.LINE_AA)
    return out


WIDEST_PAIR = 1.6  # two pictures side by side wider than this (width / height) are put one above the other


def _side_by_side(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Put two images next to each other at the same height, with a white gap between them; or,
    when that would make a strip much wider than a screen (two landscape pages), one above the
    other at the same width, so each is shown as large as the notebook allows."""
    h = max(a.shape[0], b.shape[0])
    wa, wb = a.shape[1] * h / a.shape[0], b.shape[1] * h / b.shape[0]
    if (wa + wb) / h > WIDEST_PAIR:
        w = max(a.shape[1], b.shape[1])
        a = cv2.resize(a, (w, max(1, int(a.shape[0] * w / a.shape[1]))))
        b = cv2.resize(b, (w, max(1, int(b.shape[0] * w / b.shape[1]))))
        gap = np.full((max(8, w // 60), w, 3), 255, np.uint8)
        return cv2.vconcat([a, gap, b])
    a = cv2.resize(a, (max(1, int(wa)), h))
    b = cv2.resize(b, (max(1, int(wb)), h))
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
    left = _caption(_fit(_bgr(ctx.original), 1200, 1200), "scan")
    right = _caption(_fit(ink, 1200, 1200), "polished ink" + (" (red: text far from the drawings, cut out)" if far is not None else ""))
    return _side_by_side(left, right)


def _triage(ctx) -> np.ndarray | None:
    """The diagram regions found first on the page, next to the diagrams cut out of it (only the
    diagram ink on white paper: everything not recognised as diagram is gone)."""
    from ..agents.perception import diagram_channel
    from ..vision.diagram_first import cut_out

    regions = _regions(ctx)
    keep = diagram_channel(ctx)
    if keep is None:
        return regions
    only = cut_out(_bgr(ctx.page_image), keep, ctx.prep.stroke_width)
    return _side_by_side(_caption(regions, "diagrams recognised"), _caption(only, "diagrams only (the rest cut out): what the next steps see"))


def _regions(ctx) -> np.ndarray:
    """Faded page with the diagram regions the survey found first, each labelled with why it counts."""
    page = ctx.graph.page or {}
    img = _bgr(ctx.page_image)
    out = cv2.addWeighted(img, 0.55, np.full_like(img, 255), 0.45, 0)
    t = max(2, max(out.shape[:2]) // 500)
    reasons = page.get("diagram_reasons") or []
    for i, (x0, y0, x1, y1) in enumerate(page.get("diagram_regions") or [], 1):
        why = ", ".join(reasons[i - 1]) if i - 1 < len(reasons) else ""
        cv2.rectangle(out, (int(x0), int(y0)), (int(x1), int(y1)), (200, 120, 0), t)
        label = f"D{i}" + (f" {why}" if why else "")
        cv2.putText(out, label, (int(x0) + 4, max(12 * t, int(y0) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, (200, 120, 0), t, cv2.LINE_AA)
    return out


def _separate(ctx) -> np.ndarray | None:
    """The two channels cut out of the page: the diagrams only (what the next steps see) next to
    the text set aside."""
    from ..vision.diagram_first import cut_out

    prep = ctx.prep
    far = ctx.artifacts.get("far_text_mask")
    if prep is None or far is None:
        return None
    page, sw = _bgr(ctx.page_image), prep.stroke_width
    left = _caption(cut_out(page, prep.ink, sw), "diagram channel: goes on to shapes, lines, text layout")
    right = _caption(cut_out(page, far, sw), "text channel: set aside")
    return _side_by_side(left, right)


def _text_blocks(ctx) -> np.ndarray | None:
    """Picture of the text-only step: the prose cut out onto blank paper with its blocks framed, or None before
    that step ran."""
    from ..vision.text_blocks import text_only_view

    mask = ctx.artifacts.get("text_only_mask")
    if mask is None:
        return None
    return text_only_view(ctx.page_image, mask, ctx.graph.text_blocks, frame=True)


def _overlay(ctx) -> np.ndarray | None:
    """The detections found so far drawn on the page, or None before preprocessing produced a working image."""
    if ctx.prep is None:
        return None
    return render_overlay(ctx.image, ctx.graph)


def _no_picture(ctx) -> None:
    """Steps whose cell shows a gallery of diagram cards instead of the whole page (see diagram_cards.py)."""
    return None


PICTURES: dict[str, Callable[[Any], np.ndarray | None]] = {
    "preprocess": _preprocess,
    "triage": _triage,
    "separate": _separate,
    "text_blocks": _text_blocks,
    "diagrams": _no_picture,  # each diagram as its own picture, in the cell's gallery
    "vlm_analyst": _no_picture,
    "diagram_check": _no_picture,
}


def snapshot(agent_name: str, ctx) -> np.ndarray | None:
    """The picture for one finished step (BGR, at most ``MAX_SIDE`` pixels), or None."""
    img = PICTURES.get(agent_name, _overlay)(ctx)
    return None if img is None else _fit(_bgr(img))


# ----------------------------------------------------------------------------- notebook HTML
PictureSource = Callable[[np.ndarray], str]  # a picture -> the ``src`` of its <img>


def jpeg_uri(img: np.ndarray) -> str:
    """The picture inside the page itself, as a JPEG ``data:`` URI: a saved notebook needs no other file.
    The web UI links to files instead (:mod:`drawing_identifier.ui_pictures`), so a notebook sent again
    and again while an analysis runs does not carry every picture each time."""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def _detail(cell: dict) -> str:
    """Extra HTML lines under a cell: the EGIF and logic formula when the step produced them."""
    d = cell.get("data") or {}
    rows = []
    for key, label in (("egif", "EGIF"), ("fol", "FOL")):
        if d.get(key):
            rows.append(f'<div><b>{label}</b> <code>{html.escape(str(d[key]))}</code></div>')
    return "".join(rows)


def _running_cell(agent: str | None, detail: str | None) -> str:
    """The cell of the step still running, like Jupyter's ``In [*]``: the agent's name (when known) and what it is on."""
    what = f"<b>{html.escape(agent)}</b>" if agent else "<b>starting</b>"
    on = f' <span style="color:#888">· {html.escape(detail)}</span>' if detail else ""
    return (
        '<div style="display:flex;gap:10px;margin:0 0 14px 0">'
        '<div style="min-width:64px;text-align:right;font-family:monospace;color:#1f6feb;padding-top:6px">In&nbsp;[*]:</div>'
        '<div style="flex:1;border-left:3px solid #f0a020;padding:4px 10px;background:rgba(240,160,32,0.08)">'
        f'<div style="font-family:monospace">{what}{on}</div>'
        '<div style="margin-top:2px;color:#888">running… the cell fills in when the step is done; '
        "the analysis goes on until every step has run (Stop ends it).</div></div></div>"
    )


def _status_line(n_done: int, running: str | bool | None, detail: str | None, note: str | None) -> str:
    """One line under the title saying where the analysis is, so it is seen without scrolling to the
    last cell: the step running now and how many are done, or the closing note."""
    if note:
        text, color = note, "#d1242f"
    else:
        agent = running if isinstance(running, str) else "starting"
        text = f"In [*]: {agent}" + (f" · {detail}" if detail else "") + f" running… {n_done} step(s) done; new cells appear below."
        color = "#f0a020"
    return f'<div style="margin:0 0 12px 0;padding:4px 10px;border-left:3px solid {color};font-family:monospace">{html.escape(text)}</div>'


def _note_cell(note: str) -> str:
    """A closing line under the cells, e.g. that the analysis was stopped."""
    return (
        '<div style="margin:0 0 14px 74px;padding:6px 10px;border-left:3px solid #d1242f;background:rgba(209,36,47,0.07)">'
        f"{html.escape(note)}</div>"
    )


CELL_PICTURE = "max-width:100%;height:auto;border:1px solid #ddd;border-radius:4px;margin-top:6px;cursor:zoom-in"
CARD_PICTURE = ("width:100%;height:auto;max-height:260px;object-fit:contain;background:#fff;border:1px solid #ddd;"
                "border-radius:4px;cursor:zoom-in")
CELL_LIST = "margin:4px 0 0 0;padding-left:20px;font-size:0.93em;line-height:1.45"
CARD_LIST = "margin:2px 0 0 0;padding-left:18px;line-height:1.4"


def _cards(cell: dict, pictures: PictureSource) -> str:
    """The cell's gallery: one card per diagram, its own picture (click to zoom) and bullet points."""
    cards = cell.get("cards") or []
    if not cards:
        return ""
    return (
        '<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px;margin-top:8px">'
        f'{"".join(_card(card, pictures) for card in cards)}</div>'
    )


def _card(card: dict, pictures: PictureSource) -> str:
    """One diagram's card: its title, its picture and its sections of bullet points."""
    body = "".join(_card_section(sec) for sec in card.get("sections", []))
    return (
        '<div style="border:1px solid #ddd;border-radius:6px;padding:8px;background:rgba(127,127,127,0.04);font-size:0.9em">'
        f'<div style="font-family:monospace;font-weight:700;margin-bottom:4px">{html.escape(card.get("title", ""))}</div>'
        f'{_zoomable(card.get("image"), CARD_PICTURE, pictures)}{body}</div>'
    )


def _card_section(sec: dict) -> str:
    """One section of a card: its title (when it has one) and its bullet points."""
    title = f'<div style="font-weight:600;margin-top:6px">{html.escape(sec["title"])}</div>' if sec.get("title") else ""
    return title + _bullets(sec.get("points", []), CARD_LIST)


def _zoomable(img: np.ndarray | None, style: str, pictures: PictureSource) -> str:
    """A picture that opens full screen when clicked (see :data:`ZOOM_JS`); nothing without one."""
    if img is None:
        return ""
    return f'<img class="dz-zoom" src="{html.escape(pictures(img))}" title="Click to zoom" style="{style}">'


def _bullets(points: list[str], style: str) -> str:
    """Bullet points as an HTML list."""
    items = "".join(f"<li>{_point(p)}</li>" for p in points)
    return f'<ul style="{style}">{items}</ul>'


def _point(text: str) -> str:
    """One bullet as HTML: a leading label such as ``OpenCV:`` in bold, the rest as plain text."""
    label, sep, rest = text.partition(": ")
    if sep and label in ("OpenCV",):
        return f"<b>{html.escape(label)}:</b> {html.escape(rest)}"
    return html.escape(text)


def _points(cell: dict) -> str:
    """What the step did, as a bullet list under its summary (see :mod:`.step_notes`)."""
    points = cell.get("points") or []
    return _bullets(points, CELL_LIST) if points else ""


def steps_html(
    snapshots: list[dict], title: str | None = None, *, running: str | bool | None = None, detail: str | None = None,
    note: str | None = None, pictures: PictureSource = jpeg_uri,
) -> str:
    """Notebook-style HTML: one cell per step, its summary and the page after it.

    While an analysis runs (the UI's live notebook) ``running`` adds an ``In [*]`` cell for the step
    in progress (the agent's name, or True before the first agent starts) with ``detail``, what it is
    on; ``note`` adds a closing line, e.g. that the analysis was stopped. ``pictures`` gives each
    picture's ``src``: by default the picture itself, inside the page.
    """
    if not snapshots and not running and not note:
        return "<p>Run an analysis to see the page after every step.</p>"
    cells = [_step_cell(i, c, pictures) for i, c in enumerate(snapshots, 1)]
    if running:
        cells.append(_running_cell(running if isinstance(running, str) else None, detail))
    if note:
        cells.append(_note_cell(note))
    head = f"<h3>{html.escape(title)}</h3>" if title else ""
    if running or note:
        head += _status_line(len(snapshots), running, detail, note)
    return f'<div style="width:100%;font-size:15px">{head}{"".join(cells)}</div>'


def _step_cell(i: int, c: dict, pictures: PictureSource) -> str:
    """Finished step ``i`` as a notebook cell: ``In [i]:``, the agent and its time, its summary and
    bullet points, then the page after it and its cards (a skipped step greyed out)."""
    skipped = c.get("skipped")
    return (
        f'<div style="display:flex;gap:10px;margin:0 0 14px 0;opacity:{0.55 if skipped else 1}">'
        f'<div style="min-width:64px;text-align:right;font-family:monospace;color:#1f6feb;padding-top:6px">In&nbsp;[{i}]:</div>'
        f'<div style="flex:1;border-left:3px solid {"#bbb" if skipped else "#1f6feb"};padding:4px 10px;background:rgba(127,127,127,0.06)">'
        f'<div style="font-family:monospace"><b>{html.escape(c["agent"])}</b>'
        f' <span style="color:#888">· {c.get("seconds", 0):.2f}s</span></div>'
        f'<div style="margin-top:2px">{html.escape(c.get("summary", ""))}</div>{_points(c)}{_detail(c)}'
        f'{_zoomable(c.get("image"), CELL_PICTURE, pictures)}{_cards(c, pictures)}</div></div>'
    )


# A small image viewer for the notebook: click a picture to open it full screen; the mouse wheel
# (or + / -) zooms at the pointer, dragging moves it, a double-click switches between fit and
# 100 %, Esc or the close button closes it. ``element`` is the notebook's container: in the UI the
# gr.HTML component (js_on_load), in a saved page the body. One listener on the container also
# covers pictures that arrive with later analyses.
ZOOM_JS = r"""
element.addEventListener('click', function (ev) {
  var pic = ev.target.closest && ev.target.closest('img.dz-zoom');
  if (!pic) return;
  ev.preventDefault();
  var ov = document.createElement('div');
  ov.setAttribute('style', 'position:fixed;inset:0;z-index:99999;background:#1b1b1b;display:flex;flex-direction:column;font:14px system-ui,sans-serif;color:#eee');
  var btn = 'background:#333;color:#eee;border:1px solid #555;border-radius:4px;padding:4px 10px;cursor:pointer;font-size:14px';
  ov.innerHTML =
    '<div style="display:flex;gap:8px;align-items:center;padding:8px 12px;flex-wrap:wrap">' +
    '<button data-a="in" style="' + btn + '" title="Zoom in (+)">+</button>' +
    '<button data-a="out" style="' + btn + '" title="Zoom out (-)">&minus;</button>' +
    '<button data-a="fit" style="' + btn + '" title="Fit to the window (0)">Fit</button>' +
    '<button data-a="one" style="' + btn + '" title="Actual pixels (1)">100%</button>' +
    '<span data-z style="min-width:52px;text-align:right"></span>' +
    '<span style="opacity:.7">wheel: zoom &middot; drag: move &middot; double-click: fit / 100% &middot; Esc: close</span>' +
    '<button data-a="close" style="' + btn + ';margin-left:auto" title="Close (Esc)">&#x2715;</button></div>' +
    '<div data-stage style="position:relative;flex:1;overflow:hidden;cursor:grab;touch-action:none">' +
    '<img draggable="false" style="position:absolute;left:0;top:0;transform-origin:0 0;max-width:none;user-select:none"></div>';
  document.body.appendChild(ov);
  var stage = ov.querySelector('[data-stage]'), img = stage.querySelector('img'), label = ov.querySelector('[data-z]');
  var s = 1, x = 0, y = 0;
  function draw() { img.style.transform = 'translate(' + x + 'px,' + y + 'px) scale(' + s + ')'; label.textContent = Math.round(s * 100) + '%'; }
  function fit() {
    var W = stage.clientWidth, H = stage.clientHeight, w = img.naturalWidth || 1, h = img.naturalHeight || 1;
    s = Math.min(W / w, H / h); x = (W - w * s) / 2; y = (H - h * s) / 2; draw();
  }
  function zoomAt(f, cx, cy) {
    var n = Math.min(16, Math.max(0.05, s * f)); f = n / s;
    x = cx - (cx - x) * f; y = cy - (cy - y) * f; s = n; draw();
  }
  function centre() { return [stage.clientWidth / 2, stage.clientHeight / 2]; }
  function oneToOne(cx, cy) { zoomAt(1 / s, cx, cy); }
  img.onload = fit;
  img.src = pic.src;
  if (img.complete) fit();
  function close() { document.removeEventListener('keydown', key); ov.remove(); }
  function key(e) {
    var c = centre();
    if (e.key === 'Escape') close();
    else if (e.key === '+' || e.key === '=') zoomAt(1.25, c[0], c[1]);
    else if (e.key === '-') zoomAt(0.8, c[0], c[1]);
    else if (e.key === '0') fit();
    else if (e.key === '1') oneToOne(c[0], c[1]);
    else return;
    e.preventDefault();
  }
  document.addEventListener('keydown', key);
  ov.querySelector('[data-a="close"]').onclick = close;
  ov.querySelector('[data-a="fit"]').onclick = fit;
  ov.querySelector('[data-a="one"]').onclick = function () { var c = centre(); oneToOne(c[0], c[1]); };
  ov.querySelector('[data-a="in"]').onclick = function () { var c = centre(); zoomAt(1.25, c[0], c[1]); };
  ov.querySelector('[data-a="out"]').onclick = function () { var c = centre(); zoomAt(0.8, c[0], c[1]); };
  stage.addEventListener('wheel', function (e) {
    e.preventDefault();
    var r = stage.getBoundingClientRect();
    zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top);
  }, { passive: false });
  var drag = null;
  stage.addEventListener('pointerdown', function (e) { drag = [e.clientX - x, e.clientY - y]; stage.setPointerCapture(e.pointerId); stage.style.cursor = 'grabbing'; });
  stage.addEventListener('pointermove', function (e) { if (drag) { x = e.clientX - drag[0]; y = e.clientY - drag[1]; draw(); } });
  stage.addEventListener('pointerup', function () { drag = null; stage.style.cursor = 'grab'; });
  stage.addEventListener('dblclick', function (e) {
    var r = stage.getBoundingClientRect(), fitS = Math.min(stage.clientWidth / img.naturalWidth, stage.clientHeight / img.naturalHeight);
    if (Math.abs(s - fitS) < 1e-3) oneToOne(e.clientX - r.left, e.clientY - r.top); else fit();
  });
});
"""


def steps_page(snapshots: list[dict], title: str) -> str:
    """A standalone HTML file of the notebook."""
    return (
        '<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{html.escape(title)}</title></head>"
        '<body style="font-family:system-ui,sans-serif;margin:16px;background:#fff;color:#222">'
        + steps_html(snapshots, title)
        + "<script>(function (element) {"
        + ZOOM_JS
        + "})(document.body);</script></body></html>"
    )
