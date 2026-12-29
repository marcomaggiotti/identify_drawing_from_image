// The element pad: the diagram's picture with its expected elements (ovals, heavy and thin lines, and
// texts: a box with its words) drawn over it, the list of the elements, and the values of the one picked.
//
// * Click an element (on the picture or in the list) to pick it: its values (centre and size of an
//   oval, ends of a line, in the image file's pixels) appear beside the picture and can be typed in.
// * Drag a picked element to move it; drag its handles to resize an oval or move a line's end.
// * Choose a pen (oval, heavy line, thin line, text box) and draw by hand: the stroke becomes an element. A
//   line keeps the stroke freehand (its path, simplified); moving it moves the whole stroke, and
//   moving one of its ends bends the whole stroke along.
// * Arrow keys move the picked element (Shift: ten times more), Delete removes it, Ctrl+Z / Ctrl+Y
//   undo and redo, Esc goes back to picking.
//
// The pad keeps its own state while the person works and hands every finished change to the page
// (onCommit), which passes it to the server with the next action (Add to the test case, another
// diagram…). A new value from the server (another diagram, a turn, an undo there) replaces it all.

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  COLORS, KIND_NAMES, added, describe, fields, fileDirection, fromPicture, fromStroke, isBox, isOval, isText, listed, moved,
  names, onPicture, ordered, resizedBox, retyped, sameElements, shifted, shownSize, withField,
} from "./geometry.js";

const PENS = [
  ["select", "☝ Pick & move", "Pick an element, drag it to move it, drag its handles to resize it"],
  ["oval", "◯ Draw oval", "Draw an oval (a cut) by hand: its box is where you draw"],
  ["heavy", "━ Draw heavy line", "Draw a heavy line (line of identity) freehand: it follows your stroke, curves included"],
  ["thin", "─ Draw thin line", "Draw a thin line freehand: it follows your stroke, curves included"],
  ["text", "▭ Draw text box", "Draw the box round a word or a group of words; then type what it says beside the pad"],
];
const ZOOMS = [1, 1.5, 2, 3];
const FIT_HEIGHT = 620; // "fit": the whole picture shows in this height (the canvas is 640 px high at most)
const HANDLE = 7; // handle half-size, screen pixels
const HISTORY = 100; // undo steps kept

/** The pad's state from a value the server sent. */
function fromValue(value) {
  return {
    elements: (value.elements || []).map(ordered),
    selected: value.selected ?? null,
    nextUid: value.next_uid || 1 + Math.max(0, ...(value.elements || []).map((e) => e.uid)),
  };
}

export default function ElementPad({ value, onCommit }) {
  const view = value.view;
  const [W, H] = shownSize(view);
  const start = useMemo(() => fromValue(value), [value]);
  const [state, setState] = useState(start);
  const [past, setPast] = useState([]);
  const [future, setFuture] = useState([]);
  const [pen, setPen] = useState("select");
  const [zoom, setZoom] = useState(1);
  const [stroke, setStroke] = useState(null); // the points of the stroke being drawn
  const [scale, setScale] = useState(1); // picture pixels per screen pixel
  const [fitWidth, setFitWidth] = useState(null); // the picture's width on screen at "fit": all of it shows
  const svgRef = useRef(null);
  const canvasRef = useRef(null);
  const drag = useRef(null);
  const lastKey = useRef(null);

  // a new value from the server: start again from it
  useEffect(() => {
    setState(start);
    setPast([]);
    setFuture([]);
    setStroke(null);
    drag.current = null;
    lastKey.current = null;
  }, [start]);

  // how many picture pixels one screen pixel is (handles and labels keep their size on screen)
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return undefined;
    const measure = () => {
      const width = svg.getBoundingClientRect().width;
      if (width > 0) setScale(W / width);
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(svg);
    return () => ro.disconnect();
  }, [W, zoom]);

  // "fit": as wide as the canvas, but no higher than FIT_HEIGHT, so a tall picture shows whole too
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const measure = () => {
      const width = canvas.clientWidth;
      if (width > 0) setFitWidth(Math.min(width - 2, (FIT_HEIGHT * W) / H));
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [W, H]);

  const nameOf = useMemo(() => names(state.elements), [state.elements]);
  const picked = state.elements.find((e) => e.uid === state.selected) || null;
  const changed = !sameElements(state.elements, start.elements);

  /** Make a change: kept for undo (changes with the same key in a row are one step), then handed on. */
  const change = (next, key = null) => {
    if (sameElements(state.elements, next.elements) && state.selected === next.selected) return;
    if (key === null || key !== lastKey.current) setPast([...past.slice(-HISTORY + 1), state]);
    lastKey.current = key;
    setFuture([]);
    setState(next);
    onCommit(next);
  };

  /** Pick an element (null: none). Picking is no change of the drawing: it is not undone. */
  const pick = (uid) => {
    lastKey.current = null;
    if (state.selected === uid) return;
    const next = { ...state, selected: uid };
    setState(next);
    onCommit(next);
  };

  const setElement = (e, key = null) => change({ ...state, elements: state.elements.map((x) => (x.uid === e.uid ? e : x)) }, key);
  const remove = () => {
    if (!picked) return;
    change({ ...state, elements: state.elements.filter((x) => x.uid !== picked.uid), selected: null });
  };
  const add = (kind) => {
    const e = added(view, value.bbox, kind, state.nextUid);
    change({ elements: [...state.elements, e], selected: e.uid, nextUid: state.nextUid + 1 });
  };
  const undo = () => {
    if (!past.length) return;
    const prev = past[past.length - 1];
    setPast(past.slice(0, -1));
    setFuture([state, ...future]);
    setState(prev);
    lastKey.current = null;
    onCommit(prev);
  };
  const redo = () => {
    if (!future.length) return;
    const next = future[0];
    setFuture(future.slice(1));
    setPast([...past, state]);
    setState(next);
    lastKey.current = null;
    onCommit(next);
  };

  // ------------------------------------------------------------------- pointer on the picture
  const point = (ev) => {
    const svg = svgRef.current;
    const pt = svg.createSVGPoint();
    pt.x = ev.clientX;
    pt.y = ev.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    return [Math.min(Math.max(p.x, 0), W - 1), Math.min(Math.max(p.y, 0), H - 1)];
  };

  const begin = (ev, how) => {
    ev.stopPropagation();
    ev.preventDefault();
    canvasRef.current?.focus({ preventScroll: true });
    svgRef.current.setPointerCapture(ev.pointerId);
    drag.current = { ...how, from: point(ev), before: state };
  };

  const onBackgroundDown = (ev) => {
    if (ev.button !== 0) return;
    if (pen === "select") {
      canvasRef.current?.focus({ preventScroll: true });
      pick(null);
      return;
    }
    begin(ev, { type: "draw" });
    setStroke([point(ev)]);
  };

  const onElementDown = (ev, e) => {
    if (ev.button !== 0) return;
    if (pen !== "select") return onBackgroundDown(ev); // drawing over an element: a new stroke
    pick(e.uid);
    begin(ev, { type: "move", uid: e.uid, orig: e });
  };

  const onHandleDown = (ev, e, handle) => {
    if (ev.button !== 0) return;
    begin(ev, { type: "resize", uid: e.uid, orig: e, handle });
  };

  const onMove = (ev) => {
    const d = drag.current;
    if (!d) return;
    const p = point(ev);
    if (d.type === "draw") {
      setStroke((s) => (s ? [...s, p] : [p]));
      return;
    }
    let e;
    if (d.type === "move") {
      e = moved(view, d.orig, p[0] - d.from[0], p[1] - d.from[1], value.bounds);
    } else if (isBox(d.orig)) {
      const box = resizedBox(onPicture(view, d.orig), d.handle, p[0], p[1], 6 * scale);
      e = fromPicture(view, d.orig, box, value.bounds);
    } else {
      const ends = onPicture(view, d.orig);
      e = fromPicture(view, d.orig, { ...ends, [d.handle]: p }, value.bounds);
    }
    d.now = e; // where the element is now: the drop uses it, whether or not the screen caught up
    setState((cur) => ({ ...cur, elements: cur.elements.map((x) => (x.uid === e.uid ? e : x)) }));
  };

  const onUp = (ev) => {
    const d = drag.current;
    if (!d) return;
    drag.current = null;
    try { svgRef.current.releasePointerCapture(ev.pointerId); } catch (_) { /* already released */ }
    if (d.type === "draw") {
      const points = stroke || [];
      setStroke(null);
      const e = fromStroke(view, points, pen, state.nextUid, value.bounds, 8 * scale);
      if (e) change({ elements: [...state.elements, e], selected: e.uid, nextUid: state.nextUid + 1 });
      return;
    }
    if (!d.now || sameElements([d.now], [d.orig])) return;
    const next = { ...d.before, elements: d.before.elements.map((x) => (x.uid === d.now.uid ? d.now : x)), selected: d.uid };
    setPast([...past.slice(-HISTORY + 1), d.before]);
    setFuture([]);
    lastKey.current = null;
    setState(next);
    onCommit(next);
  };

  // ------------------------------------------------------------------- keys
  const onKey = (ev) => {
    const mod = ev.ctrlKey || ev.metaKey;
    if (mod && ev.key.toLowerCase() === "z") { ev.preventDefault(); return ev.shiftKey ? redo() : undo(); }
    if (mod && ev.key.toLowerCase() === "y") { ev.preventDefault(); return redo(); }
    if (ev.key === "Escape") { setPen("select"); pick(null); return; }
    if (!picked) return;
    if (ev.key === "Delete" || ev.key === "Backspace") { ev.preventDefault(); remove(); return; }
    const dirs = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    if (dirs[ev.key]) {
      ev.preventDefault();
      const step = ev.shiftKey ? 10 : 1;
      const [fx, fy] = fileDirection(view, ...dirs[ev.key]);
      setElement(shifted(picked, fx * step, fy * step, value.bounds), `keys:${picked.uid}`);
    }
  };

  // ------------------------------------------------------------------- drawing
  const width = (e) => (e.kind === "heavy" ? 4.5 : 2.5);
  const drawn = [...state.elements].sort((a, b) => order(view, b) - order(view, a)); // big ovals under small ones, lines on top
  const handles = picked ? handlesOf(view, picked) : [];

  return (
    <div className="ep">
      <div className="ep-main">
        <div className="ep-toolbar">
          {PENS.map(([id, label, title]) => (
            <button key={id} type="button" title={title} className={pen === id ? "ep-on" : ""} onClick={() => setPen(id)}>
              {id !== "select" && <span className="ep-dot" style={{ background: COLORS[id] }} />}{label}
            </button>
          ))}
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
            <img src={value.picture} alt={value.title || "diagram"} draggable={false} />
            <svg
              ref={svgRef} viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none"
              className={pen === "select" ? "ep-svg" : "ep-svg ep-drawing"}
              onPointerDown={onBackgroundDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp}
            >
              {drawn.map((e) => (
                <Shape key={e.uid} e={e} view={view} name={nameOf[e.uid]} picked={e.uid === state.selected}
                  width={width(e)} scale={scale} onDown={(ev) => onElementDown(ev, e)} />
              ))}
              {handles.map((h) => (
                <rect key={h.id} className="ep-handle" x={h.x - HANDLE * scale} y={h.y - HANDLE * scale}
                  width={2 * HANDLE * scale} height={2 * HANDLE * scale} style={{ cursor: h.cursor }}
                  onPointerDown={(ev) => onHandleDown(ev, picked, h.id)} />
              ))}
              {stroke && stroke.length > 1 && (
                <polyline points={stroke.map((p) => p.join(",")).join(" ")} fill="none" stroke={COLORS[pen]}
                  strokeWidth={pen === "heavy" ? 4.5 : 2.5} vectorEffect="non-scaling-stroke" strokeLinecap="round" strokeLinejoin="round" />
              )}
            </svg>
          </div>
        </div>
        <div className="ep-hint">
          {pen === "select"
            ? "Click an element to see and change its values · drag it to move it · drag a handle to resize · arrows move it (Shift ×10) · Delete removes it"
            : pen === "oval"
              ? "Draw the oval by hand on the picture · Esc goes back to picking"
              : pen === "text"
                ? "Drag round a word or a group of words: its box · then type the words beside the pad · Esc goes back to picking"
              : `Draw the ${KIND_NAMES[pen]} freehand on the picture: it keeps the path you draw · Esc goes back to picking`}
        </div>
      </div>

      <div className="ep-side">
        <div className="ep-title">
          <b>{value.title || "Diagram"}</b> · {describe(state.elements)}{changed && <span className="ep-changed"> · ✏️ changed, not saved yet</span>}
        </div>
        <div className="ep-list" role="listbox" aria-label="Elements">
          {state.elements.length === 0 && <div className="ep-empty">No element yet: draw one or add one below.</div>}
          {listed(state.elements).map((e) => (
            <button key={e.uid} type="button" role="option" aria-selected={e.uid === state.selected}
              className={e.uid === state.selected ? "ep-item ep-on" : "ep-item"} onClick={() => { pick(e.uid); canvasRef.current?.focus({ preventScroll: true }); }}>
              <span className="ep-dot" style={{ background: COLORS[e.kind] }} />
              <b>{nameOf[e.uid]}</b> · {KIND_NAMES[e.kind]}{isText(e) ? <span className="ep-words"> “{e.text || "…"}”</span> : null}{e.source ? <span className="ep-source"> · the app's {e.source}</span> : null}
            </button>
          ))}
        </div>

        {picked ? (
          <Properties key={picked.uid} e={picked} name={nameOf[picked.uid]} onChange={setElement} onDelete={remove} />
        ) : (
          <div className="ep-empty">Pick an element to see and change its values.</div>
        )}

        <div className="ep-add">
          <div className="ep-label">Add an element in the middle of the diagram</div>
          <div className="ep-row">
            {["oval", "heavy", "thin", "text"].map((k) => (
              <button key={k} type="button" onClick={() => add(k)}><span className="ep-dot" style={{ background: COLORS[k] }} />{KIND_NAMES[k]}</button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

/** One element on the picture: its outline in its kind's colour, a glow when picked, its name. */
function Shape({ e, view, name, picked, width, scale, onDown }) {
  const s = onPicture(view, e);
  const font = 14 * scale;
  if (isText(e)) {
    return (
      <g className="ep-el" onPointerDown={onDown}>
        {picked && <rect x={s.x0} y={s.y0} width={s.x1 - s.x0} height={s.y1 - s.y0} className="ep-glow" vectorEffect="non-scaling-stroke" />}
        <rect x={s.x0} y={s.y0} width={Math.max(0.5, s.x1 - s.x0)} height={Math.max(0.5, s.y1 - s.y0)} fill="rgba(138,43,226,0.06)"
          stroke={COLORS.text} strokeWidth={2} strokeDasharray="6 3" vectorEffect="non-scaling-stroke" />
        <text x={s.x0} y={Math.max(font, s.y0 - 3 * scale)} fontSize={font} className="ep-name">{name}{e.text ? ` “${e.text}”` : ""}</text>
      </g>
    );
  }
  if (isOval(e)) {
    const cx = (s.x0 + s.x1) / 2;
    const cy = (s.y0 + s.y1) / 2;
    const rx = Math.max(0.5, (s.x1 - s.x0) / 2);
    const ry = Math.max(0.5, (s.y1 - s.y0) / 2);
    return (
      <g className="ep-el" onPointerDown={onDown}>
        {picked && <ellipse cx={cx} cy={cy} rx={rx} ry={ry} className="ep-glow" vectorEffect="non-scaling-stroke" />}
        <ellipse cx={cx} cy={cy} rx={rx} ry={ry} fill="rgba(0,0,0,0.001)" stroke={COLORS[e.kind]} strokeWidth={width} vectorEffect="non-scaling-stroke" />
        <text x={s.x0} y={Math.max(font, s.y0 - 3 * scale)} fontSize={font} className="ep-name">{name}</text>
      </g>
    );
  }
  const pts = s.path.map((p) => p.join(",")).join(" ");
  const [mx, my] = s.path[Math.floor(s.path.length / 2)]; // the name by the middle of the stroke
  return (
    <g className="ep-el" onPointerDown={onDown}>
      <polyline points={pts} fill="none" className="ep-hit" vectorEffect="non-scaling-stroke" />
      {picked && <polyline points={pts} fill="none" className="ep-glow" vectorEffect="non-scaling-stroke" />}
      <polyline points={pts} fill="none" stroke={COLORS[e.kind]} strokeWidth={width} strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
      <text x={mx + 4 * scale} y={my - 4 * scale} fontSize={font} className="ep-name">{name}</text>
    </g>
  );
}

/** The values of the picked element, in the image file's pixels: typed values apply at once. */
function Properties({ e, name, onChange, onDelete }) {
  const f = fields(e);
  const rows = isBox(e)
    ? [["cx", "Centre x"], ["cy", "Centre y"], ["w", "Width"], ["h", "Height"]]
    : [["x1", "Start x"], ["y1", "Start y"], ["x2", "End x"], ["y2", "End y"]];
  return (
    <div className="ep-props">
      <div className="ep-label"><b>{name}</b>: its values (pixels of the scanned image)</div>
      <label className="ep-field">Kind
        <select value={e.kind} onChange={(ev) => onChange(retyped(e, ev.target.value))}>
          {["oval", "heavy", "thin", "text", ...(e.kind === "line" ? ["line"] : [])].map((k) => <option key={k} value={k}>{KIND_NAMES[k]}</option>)}
        </select>
      </label>
      {isText(e) && (
        <label className="ep-field">Words (what is written there)
          <input type="text" value={e.text || ""} placeholder="type what it says"
            onChange={(ev) => onChange({ ...e, text: ev.target.value }, `text:${e.uid}`)}
            onKeyDown={(ev) => { ev.stopPropagation(); if (ev.key === "Enter") ev.currentTarget.blur(); }} />
        </label>
      )}
      <div className="ep-grid">
        {rows.map(([key, label]) => (
          <NumberField key={key} label={label} value={f[key]} onValue={(v) => onChange(withField(e, key, v), `field:${e.uid}:${key}`)} />
        ))}
      </div>
      {!isBox(e) && <div className="ep-note">Length {f.length} px{f.points > 2 ? ` · drawn freehand, ${f.points} points (moving an end bends the whole line)` : " · straight"}</div>}
      {e.source && <div className="ep-note">Found by the app as {e.source}</div>}
      <button type="button" className="ep-delete" onClick={onDelete}>🗑 Delete {name}</button>
    </div>
  );
}

/** A number typed freely (an unfinished number is left as typed), handed on when it is a number. */
function NumberField({ label, value, onValue }) {
  const [text, setText] = useState(String(value));
  const focused = useRef(false);
  useEffect(() => { if (!focused.current) setText(String(value)); }, [value]);
  return (
    <label className="ep-field">{label}
      <input
        type="number" step="1" value={text}
        onFocus={() => { focused.current = true; }}
        onBlur={() => { focused.current = false; setText(String(value)); }}
        onChange={(ev) => {
          setText(ev.target.value);
          const v = parseFloat(ev.target.value);
          if (Number.isFinite(v)) onValue(v);
        }}
        onKeyDown={(ev) => { if (ev.key === "Enter") ev.currentTarget.blur(); }}
      />
    </label>
  );
}

/** Where the picked element's handles are on the picture: a box's corners and sides, a line's ends. */
function handlesOf(view, e) {
  const s = onPicture(view, e);
  if (!isBox(e)) {
    return [{ id: "a", x: s.a[0], y: s.a[1], cursor: "crosshair" }, { id: "b", x: s.b[0], y: s.b[1], cursor: "crosshair" }];
  }
  const cx = (s.x0 + s.x1) / 2;
  const cy = (s.y0 + s.y1) / 2;
  return [
    { id: "nw", x: s.x0, y: s.y0, cursor: "nwse-resize" }, { id: "n", x: cx, y: s.y0, cursor: "ns-resize" },
    { id: "ne", x: s.x1, y: s.y0, cursor: "nesw-resize" }, { id: "e", x: s.x1, y: cy, cursor: "ew-resize" },
    { id: "se", x: s.x1, y: s.y1, cursor: "nwse-resize" }, { id: "s", x: cx, y: s.y1, cursor: "ns-resize" },
    { id: "sw", x: s.x0, y: s.y1, cursor: "nesw-resize" }, { id: "w", x: s.x0, y: cy, cursor: "ew-resize" },
  ];
}

/** Drawing order: the area of a box (big ones first, so small ones inside stay clickable); lines last. */
function order(view, e) {
  if (!isBox(e)) return -1;
  const s = onPicture(view, e);
  return (s.x1 - s.x0) * (s.y1 - s.y0);
}
