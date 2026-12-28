// The region pad: the whole working page with the diagram rectangles triage found (D1, D2…) drawn
// over it, to correct them by hand before triage is run again with them.
//
// * Click a rectangle to pick it; drag it to move it; drag one of its handles to resize it.
// * "Draw rectangle", then drag on the page: a new rectangle where you dragged.
// * Delete (the key or the button) removes the picked rectangle; Ctrl+Z / Ctrl+Y undo and redo.
//
// The rectangles are in pixels of the working page (the picture's own pixels), [x0, y0, x1, y1].
// Every finished change is handed to the page (onCommit), which tells the server so that the table
// beside the pad follows.

import React, { useEffect, useMemo, useRef, useState } from "react";
import { resizedBox } from "./geometry.js";

const COLOR = "#c87800";
const PICKED = "#e0218a";
const HANDLE = 6; // handle half-size, screen pixels
const MIN_SIDE = 6; // a rectangle is never smaller than this (page pixels)
const ZOOMS = [1, 1.5, 2, 3];
const FIT_HEIGHT = 700;
const HISTORY = 100;

const round = (v) => Math.round(v);
const boxOf = ([x0, y0, x1, y1]) => ({ x0, y0, x1, y1 });
const rectOf = (b) => [round(b.x0), round(b.y0), round(b.x1), round(b.y1)];

/** A rectangle with its corners in order, inside the page (W x H), at least MIN_SIDE a side. */
export function normalised([x0, y0, x1, y1], W, H) {
  const [a, c] = [Math.min(x0, x1), Math.max(x0, x1)];
  const [b, d] = [Math.min(y0, y1), Math.max(y0, y1)];
  const cx0 = Math.min(Math.max(a, 0), W - MIN_SIDE);
  const cy0 = Math.min(Math.max(b, 0), H - MIN_SIDE);
  return [round(cx0), round(cy0), round(Math.min(Math.max(c, cx0 + MIN_SIDE), W)), round(Math.min(Math.max(d, cy0 + MIN_SIDE), H))];
}

/** The rectangle moved by (dx, dy), as a whole, never off the page. */
export function movedRect([x0, y0, x1, y1], dx, dy, W, H) {
  dx = Math.min(Math.max(dx, -x0), W - x1);
  dy = Math.min(Math.max(dy, -y0), H - y1);
  return [round(x0 + dx), round(y0 + dy), round(x1 + dx), round(y1 + dy)];
}

export default function RegionPad({ value, onCommit }) {
  const [W, H] = value.size;
  const start = useMemo(() => (value.rects || []).map((r) => normalised(r, W, H)), [value, W, H]);
  const [rects, setRects] = useState(start);
  const [picked, setPicked] = useState(null);
  const [past, setPast] = useState([]);
  const [future, setFuture] = useState([]);
  const [mode, setMode] = useState("select");
  const [zoom, setZoom] = useState(1);
  const [scale, setScale] = useState(1); // page pixels per screen pixel
  const [fitWidth, setFitWidth] = useState(null);
  const [draft, setDraft] = useState(null); // the rectangle being drawn
  const svgRef = useRef(null);
  const canvasRef = useRef(null);
  const drag = useRef(null);

  useEffect(() => { setRects(start); setPicked(null); setPast([]); setFuture([]); setDraft(null); drag.current = null; }, [start]);

  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return undefined;
    const measure = () => { const w = svg.getBoundingClientRect().width; if (w > 0) setScale(W / w); };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(svg);
    return () => ro.disconnect();
  }, [W, zoom]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const measure = () => { const w = canvas.clientWidth; if (w > 0) setFitWidth(Math.min(w - 2, (FIT_HEIGHT * W) / H)); };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [W, H]);

  /** A finished change: kept for undo, then handed on. */
  const change = (next, pick = picked) => {
    setPast([...past.slice(-HISTORY + 1), rects]);
    setFuture([]);
    setRects(next);
    setPicked(pick);
    onCommit(next);
  };
  const undo = () => {
    if (!past.length) return;
    const prev = past[past.length - 1];
    setPast(past.slice(0, -1));
    setFuture([rects, ...future]);
    setRects(prev);
    setPicked(null);
    onCommit(prev);
  };
  const redo = () => {
    if (!future.length) return;
    const next = future[0];
    setFuture(future.slice(1));
    setPast([...past, rects]);
    setRects(next);
    setPicked(null);
    onCommit(next);
  };
  const remove = () => {
    if (picked === null) return;
    change(rects.filter((_, i) => i !== picked), null);
  };

  const point = (ev) => {
    const svg = svgRef.current;
    const pt = svg.createSVGPoint();
    pt.x = ev.clientX;
    pt.y = ev.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    return [Math.min(Math.max(p.x, 0), W), Math.min(Math.max(p.y, 0), H)];
  };
  const begin = (ev, how) => {
    ev.stopPropagation();
    ev.preventDefault();
    canvasRef.current?.focus({ preventScroll: true });
    svgRef.current.setPointerCapture(ev.pointerId);
    drag.current = { ...how, from: point(ev) };
  };

  const onBackgroundDown = (ev) => {
    if (ev.button !== 0) return;
    if (mode === "select") { setPicked(null); canvasRef.current?.focus({ preventScroll: true }); return; }
    begin(ev, { type: "draw" });
    const p = point(ev);
    setDraft([p[0], p[1], p[0], p[1]]);
  };
  const onRectDown = (ev, i) => {
    if (ev.button !== 0) return;
    if (mode !== "select") return onBackgroundDown(ev);
    setPicked(i);
    begin(ev, { type: "move", index: i, orig: rects[i] });
  };
  const onHandleDown = (ev, i, handle) => {
    if (ev.button !== 0) return;
    begin(ev, { type: "resize", index: i, orig: rects[i], handle });
  };

  const onMove = (ev) => {
    const d = drag.current;
    if (!d) return;
    const p = point(ev);
    if (d.type === "draw") { setDraft((r) => (r ? [r[0], r[1], p[0], p[1]] : r)); return; }
    const r = d.type === "move"
      ? movedRect(d.orig, p[0] - d.from[0], p[1] - d.from[1], W, H)
      : normalised(rectOf(resizedBox(boxOf(d.orig), d.handle, p[0], p[1], MIN_SIDE)), W, H);
    d.now = r;
    setRects((cur) => cur.map((x, i) => (i === d.index ? r : x)));
  };

  const onUp = (ev) => {
    const d = drag.current;
    if (!d) return;
    drag.current = null;
    try { svgRef.current.releasePointerCapture(ev.pointerId); } catch (_) { /* already released */ }
    if (d.type === "draw") {
      const r = draft;
      setDraft(null);
      if (!r || (Math.abs(r[2] - r[0]) < 8 * scale && Math.abs(r[3] - r[1]) < 8 * scale)) return; // a slip of the mouse
      change([...rects, normalised(r, W, H)], rects.length);
      setMode("select");
      return;
    }
    if (!d.now || d.now.every((v, k) => v === d.orig[k])) return;
    const before = rects.map((x, i) => (i === d.index ? d.orig : x));
    setPast([...past.slice(-HISTORY + 1), before]);
    setFuture([]);
    onCommit(rects);
  };

  const onKey = (ev) => {
    const mod = ev.ctrlKey || ev.metaKey;
    if (mod && ev.key.toLowerCase() === "z") { ev.preventDefault(); return ev.shiftKey ? redo() : undo(); }
    if (mod && ev.key.toLowerCase() === "y") { ev.preventDefault(); return redo(); }
    if (ev.key === "Escape") { setMode("select"); setPicked(null); return; }
    if (picked === null) return;
    if (ev.key === "Delete" || ev.key === "Backspace") { ev.preventDefault(); remove(); return; }
    const dirs = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    if (dirs[ev.key]) {
      ev.preventDefault();
      const step = ev.shiftKey ? 10 : 1;
      change(rects.map((x, i) => (i === picked ? movedRect(x, dirs[ev.key][0] * step, dirs[ev.key][1] * step, W, H) : x)));
    }
  };

  const font = 15 * scale;
  const p = picked !== null ? rects[picked] : null;
  const handles = p ? handlesOf(p) : [];

  return (
    <div className="ep rp">
      <div className="ep-toolbar">
        <button type="button" className={mode === "select" ? "ep-on" : ""} onClick={() => setMode("select")}
          title="Pick a rectangle, drag it to move it, drag its handles to resize it">☝ Pick &amp; move</button>
        <button type="button" className={mode === "draw" ? "ep-on" : ""} onClick={() => setMode("draw")}
          title="Drag on the page to draw a new rectangle round a diagram triage missed">▭ Draw rectangle</button>
        <button type="button" disabled={picked === null} onClick={remove} title="Delete the picked rectangle (Delete key)">
          🗑 Delete {picked !== null ? `D${picked + 1}` : ""}</button>
        <span className="ep-gap" />
        <button type="button" title="Undo (Ctrl+Z)" disabled={!past.length} onClick={undo}>↶ Undo</button>
        <button type="button" title="Redo (Ctrl+Y)" disabled={!future.length} onClick={redo}>↷ Redo</button>
        <span className="ep-gap" />
        <label className="ep-zoom">Zoom{" "}
          <select value={zoom} onChange={(ev) => setZoom(Number(ev.target.value))}>
            {ZOOMS.map((z) => <option key={z} value={z}>{z === 1 ? "fit" : `${z * 100}%`}</option>)}
          </select>
        </label>
      </div>
      <div className="ep-canvas" ref={canvasRef} tabIndex={0} onKeyDown={onKey}>
        <div className="ep-stage" style={{ width: fitWidth ? `${zoom * fitWidth}px` : `${zoom * 100}%` }}>
          <img src={value.picture} alt="the working page" draggable={false} />
          <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none"
            className={mode === "select" ? "ep-svg" : "ep-svg ep-drawing"}
            onPointerDown={onBackgroundDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp}>
            {rects.map((r, i) => (
              <g key={i} className="ep-el" onPointerDown={(ev) => onRectDown(ev, i)}>
                <rect x={r[0]} y={r[1]} width={r[2] - r[0]} height={r[3] - r[1]} fill="rgba(200,120,0,0.06)"
                  stroke={i === picked ? PICKED : COLOR} strokeWidth={i === picked ? 3.5 : 2.5} vectorEffect="non-scaling-stroke" />
                <text x={r[0] + 3 * scale} y={Math.max(font, r[1] - 4 * scale)} fontSize={font} fontWeight="700"
                  fill={i === picked ? PICKED : COLOR} className="rp-name">D{i + 1}</text>
              </g>
            ))}
            {handles.map((h) => (
              <rect key={h.id} className="ep-handle" x={h.x - HANDLE * scale} y={h.y - HANDLE * scale}
                width={2 * HANDLE * scale} height={2 * HANDLE * scale} style={{ cursor: h.cursor }}
                onPointerDown={(ev) => onHandleDown(ev, picked, h.id)} />
            ))}
            {draft && (
              <rect x={Math.min(draft[0], draft[2])} y={Math.min(draft[1], draft[3])} width={Math.abs(draft[2] - draft[0])}
                height={Math.abs(draft[3] - draft[1])} fill="none" stroke={PICKED} strokeDasharray="6 4" strokeWidth={2}
                vectorEffect="non-scaling-stroke" />
            )}
          </svg>
        </div>
      </div>
      <div className="ep-hint">
        {mode === "select"
          ? "Click a rectangle to pick it · drag it to move it · drag a handle to resize it · arrows move it (Shift ×10) · Delete removes it"
          : "Drag on the page to draw a new rectangle · Esc goes back to picking"}
        {p ? ` · D${picked + 1}: x ${p[0]}, y ${p[1]}, ${p[2] - p[0]} × ${p[3] - p[1]} px` : ""}
      </div>
    </div>
  );
}

function handlesOf([x0, y0, x1, y1]) {
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  return [
    { id: "nw", x: x0, y: y0, cursor: "nwse-resize" }, { id: "n", x: cx, y: y0, cursor: "ns-resize" },
    { id: "ne", x: x1, y: y0, cursor: "nesw-resize" }, { id: "e", x: x1, y: cy, cursor: "ew-resize" },
    { id: "se", x: x1, y: y1, cursor: "nwse-resize" }, { id: "s", x: cx, y: y1, cursor: "ns-resize" },
    { id: "sw", x: x0, y: y1, cursor: "nesw-resize" }, { id: "w", x: x0, y: cy, cursor: "ew-resize" },
  ];
}
