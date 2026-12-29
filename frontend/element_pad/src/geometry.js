// Geometry of the element pad: the picture of a diagram, its elements, and the way between the
// image file's pixels (where the elements are kept and saved) and the picture on screen (enlarged,
// then turned a quarter turn when the page was scanned on its side).
//
// It mirrors drawing_identifier/testcases/view.py (View.to_picture / View.to_file) and the element
// changes of testcases/editor.py, so the pad and the server always agree on where an element is.

export const KINDS = ["oval", "heavy", "thin", "line", "text"];
export const KIND_NAMES = { oval: "oval", heavy: "heavy line", thin: "thin line", line: "line (either weight)", text: "text" };
export const COLORS = { oval: "#14a028", heavy: "#dc1e1e", thin: "#1e5ae6", line: "#1e5ae6", text: "#8a2be2" };
export const NEW_SHARE = 0.4; // a new element spans this share of the diagram (as the server's Draft.add)
export const MIN_SIZE = 4; // an element is never smaller than this (file pixels)

export const isOval = (e) => e.kind === "oval";
export const isText = (e) => e.kind === "text";
/** Whether the element is kept as a box (an oval or a text: a upper left, b lower right); else a line. */
export const isBox = (e) => isOval(e) || isText(e);

// ----------------------------------------------------------------------------- file <-> picture
// view: {x, y, w, h, k, rot, size: [W, H]}: the box x, y, w, h of the file, enlarged k times into a
// W x H picture, then turned rot degrees clockwise (as cv2.rotate turns it).

/** The picture's size as shown (turned). */
export function shownSize(view) {
  const [W, H] = view.size;
  return view.rot === 90 || view.rot === 270 ? [H, W] : [W, H];
}

function turned(rot, x, y, W, H) {
  if (rot === 90) return [H - 1 - y, x];
  if (rot === 180) return [W - 1 - x, H - 1 - y];
  if (rot === 270) return [y, W - 1 - x];
  return [x, y];
}

function unturned(rot, x, y, W, H) {
  if (rot === 90) return [y, H - 1 - x];
  if (rot === 180) return [W - 1 - x, H - 1 - y];
  if (rot === 270) return [W - 1 - y, x];
  return [x, y];
}

/** A point of the file on the picture. */
export function toPicture(view, [x, y]) {
  const [W, H] = view.size;
  return turned(view.rot, (x - view.x) * view.k, (y - view.y) * view.k, W, H);
}

/** A point of the picture in the file's pixels, to a tenth of a pixel (as View.to_file). */
export function toFile(view, [px, py]) {
  const [W, H] = view.size;
  const [ux, uy] = unturned(view.rot, px, py, W, H);
  return [round1(view.x + ux / view.k), round1(view.y + uy / view.k)];
}

/** A direction on the screen (sx right, sy down) as a direction in the file. */
export function fileDirection(view, sx, sy) {
  if (view.rot === 90) return [sy, -sx];
  if (view.rot === 180) return [-sx, -sy];
  if (view.rot === 270) return [-sy, sx];
  return [sx, sy];
}

export const round1 = (v) => Math.round(v * 10) / 10;

// ----------------------------------------------------------------------------- elements
// An element: {uid, kind, a: [x, y], b: [x, y], path, text, source}. A line goes from a to b; an oval
// and a text fill the box with a as its upper left corner and b as its lower right one (file pixels);
// a text also has its words (text). A line drawn by
// hand also keeps its path: the points of the stroke, from a to b (first and last point), simplified;
// a straight line has none (or an empty one).

/** Whether the element is a line drawn freehand (it has a path of more than its two ends). */
export const hasPath = (e) => !isBox(e) && Array.isArray(e.path) && e.path.length > 2;

/** The points of a line, from a to b: its path, or just its two ends. */
export const linePoints = (e) => (hasPath(e) ? e.path : [e.a, e.b]);

/** The line with new ends; a freehand path follows them, turned, stretched and moved as a whole
 * (the same similarity that takes the old ends to the new ones), so it keeps its shape. */
export function withEnds(e, a, b) {
  if (!hasPath(e)) return { ...e, a, b };
  const [ux, uy] = [e.b[0] - e.a[0], e.b[1] - e.a[1]];
  const [vx, vy] = [b[0] - a[0], b[1] - a[1]];
  const lu = Math.hypot(ux, uy);
  let map;
  if (lu < 1e-6) {
    map = ([x, y]) => [x + a[0] - e.a[0], y + a[1] - e.a[1]];
  } else {
    const s = Math.hypot(vx, vy) / lu;
    const t = Math.atan2(vy, vx) - Math.atan2(uy, ux);
    const [c, n] = [s * Math.cos(t), s * Math.sin(t)];
    map = ([x, y]) => {
      const [dx, dy] = [x - e.a[0], y - e.a[1]];
      return [a[0] + c * dx - n * dy, a[1] + n * dx + c * dy];
    };
  }
  const path = e.path.map((p) => map(p).map(round1));
  path[0] = [...a];
  path[path.length - 1] = [...b];
  return { ...e, a, b, path };
}

/** The points kept of a hand-drawn stroke (Ramer-Douglas-Peucker): every point that moves the line
 * by more than eps from the straight way between those kept around it. */
export function simplified(points, eps) {
  if (points.length <= 2) return points.slice();
  const [a, b] = [points[0], points[points.length - 1]];
  const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
  let far = -1;
  let at = 0;
  for (let i = 1; i < points.length - 1; i++) {
    const [x, y] = points[i];
    const d = len < 1e-9 ? Math.hypot(x - a[0], y - a[1])
      : Math.abs((b[0] - a[0]) * (a[1] - y) - (a[0] - x) * (b[1] - a[1])) / len;
    if (d > far) { far = d; at = i; }
  }
  if (far <= eps) return [a, b];
  const left = simplified(points.slice(0, at + 1), eps);
  return [...left.slice(0, -1), ...simplified(points.slice(at), eps)];
}

/** A line's length along its path (or between its ends). */
export function lineLength(e) {
  const pts = linePoints(e);
  let sum = 0;
  for (let i = 1; i < pts.length; i++) sum += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
  return sum;
}

/** O1, O2… for the ovals, L1, L2… for the lines and T1, T2… for the texts, each kind counted in the
 * elements' order. */
export function names(elements) {
  const n = { O: 0, L: 0, T: 0 };
  const out = {};
  for (const e of elements) {
    const k = isOval(e) ? "O" : isText(e) ? "T" : "L";
    out[e.uid] = `${k}${++n[k]}`;
  }
  return out;
}

/** The elements as the list shows them: ovals first, then lines, then texts, each kind in its order. */
export function listed(elements) {
  const lines = (e) => !isBox(e);
  return [...elements.filter(isOval), ...elements.filter(lines), ...elements.filter(isText)];
}

/** "2 line(s) (1 heavy, 1 thin), 1 oval(s), 2 text(s)", as the server's describe(). */
export function describe(elements) {
  const lines = elements.filter((e) => !isBox(e));
  const heavy = lines.filter((e) => e.kind === "heavy").length;
  const thin = lines.filter((e) => e.kind === "thin").length;
  const weights = [heavy && `${heavy} heavy`, thin && `${thin} thin`].filter(Boolean).join(", ");
  const ovals = elements.filter(isOval).length;
  const texts = elements.filter(isText).length;
  return `${lines.length} line(s)${weights ? ` (${weights})` : ""}, ${ovals} oval(s), ${texts} text(s)`;
}

/** A box (an oval or a text) with its corners in order (a upper left, b lower right). */
export function ordered(e) {
  if (!isBox(e)) return e;
  return { ...e, a: [Math.min(e.a[0], e.b[0]), Math.min(e.a[1], e.b[1])], b: [Math.max(e.a[0], e.b[0]), Math.max(e.a[1], e.b[1])] };
}

/** The element on the picture: an oval's box {x0, y0, x1, y1}, or a line's two ends and its points. */
export function onPicture(view, e) {
  const p = toPicture(view, e.a);
  const q = toPicture(view, e.b);
  if (!isBox(e)) return { a: p, b: q, path: linePoints(e).map((pt) => toPicture(view, pt)) };
  return { x0: Math.min(p[0], q[0]), y0: Math.min(p[1], q[1]), x1: Math.max(p[0], q[0]), y1: Math.max(p[1], q[1]) };
}

/** An element placed from where it is on the picture (the inverse of onPicture), kept inside bounds. */
export function fromPicture(view, e, shape, bounds) {
  const keep = (pt) => clampPoint(toFile(view, pt), bounds);
  if (!isBox(e)) return withEnds(e, keep(shape.a), keep(shape.b));
  return ordered({ ...e, a: keep([shape.x0, shape.y0]), b: keep([shape.x1, shape.y1]) });
}

export function clampPoint([x, y], bounds) {
  if (!bounds) return [x, y];
  const [x0, y0, x1, y1] = bounds;
  return [round1(Math.min(Math.max(x, x0), x1)), round1(Math.min(Math.max(y, y0), y1))];
}

/** The element moved by (dx, dy) picture pixels, as a whole: never partly off the bounds. A move on
 * screen is the same move in the file, turned back and shrunk by the zoom. */
export function moved(view, e, dx, dy, bounds) {
  const [fx, fy] = fileDirection(view, dx, dy);
  return shifted(e, fx / view.k, fy / view.k, bounds);
}

/** The element moved by (dx, dy) file pixels (the arrow keys move along the screen: see fileDirection). */
export function shifted(e, dx, dy, bounds) {
  const pts = isBox(e) ? [e.a, e.b] : linePoints(e);
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  if (bounds) {
    dx = Math.min(Math.max(dx, bounds[0] - Math.min(...xs)), bounds[2] - Math.max(...xs));
    dy = Math.min(Math.max(dy, bounds[1] - Math.min(...ys)), bounds[3] - Math.max(...ys));
  }
  const move = (p) => [round1(p[0] + dx), round1(p[1] + dy)];
  const out = { ...e, a: move(e.a), b: move(e.b) };
  if (hasPath(e)) out.path = e.path.map(move);
  return out;
}

/** An oval's box on the picture with one handle dragged to (px, py): n, s, e, w or a corner. */
export function resizedBox(box, handle, px, py, minSide) {
  let { x0, y0, x1, y1 } = box;
  if (handle.includes("w")) x0 = Math.min(px, x1 - minSide);
  if (handle.includes("e")) x1 = Math.max(px, x0 + minSide);
  if (handle.includes("n")) y0 = Math.min(py, y1 - minSide);
  if (handle.includes("s")) y1 = Math.max(py, y0 + minSide);
  return { x0, y0, x1, y1 };
}

/** A box's (an oval's or a text's) centre and size, or the line's ends, as the fields show them (file pixels). */
export function fields(e) {
  if (isBox(e)) {
    return { cx: round1((e.a[0] + e.b[0]) / 2), cy: round1((e.a[1] + e.b[1]) / 2), w: round1(e.b[0] - e.a[0]), h: round1(e.b[1] - e.a[1]) };
  }
  return { x1: e.a[0], y1: e.a[1], x2: e.b[0], y2: e.b[1], length: round1(lineLength(e)), points: linePoints(e).length };
}

/** The element with one field typed in (a box keeps its centre when its size changes). */
export function withField(e, name, value) {
  if (!Number.isFinite(value)) return e;
  if (isBox(e)) {
    const f = { ...fields(e), [name]: value };
    const w = Math.max(MIN_SIZE, f.w) / 2;
    const h = Math.max(MIN_SIZE, f.h) / 2;
    return { ...e, a: [round1(f.cx - w), round1(f.cy - h)], b: [round1(f.cx + w), round1(f.cy + h)] };
  }
  const at = { x1: ["a", 0], y1: ["a", 1], x2: ["b", 0], y2: ["b", 1] }[name];
  if (!at) return e;
  const ends = { a: [...e.a], b: [...e.b] };
  ends[at[0]][at[1]] = round1(value);
  return withEnds(e, ends.a, ends.b);
}

/** The element of another kind (as Draft.retype): heavy and thin lines only change weight, an oval and
 * a text keep their box; a box becomes the line along its longer side, a line the box round it. */
export function retyped(e, kind) {
  if (kind === e.kind || !KINDS.includes(kind)) return e;
  const toBox = kind === "oval" || kind === "text";
  if (isBox(e) === toBox) return { ...e, kind }; // heavy <-> thin, oval <-> text: the same place
  const pts = isBox(e) ? [e.a, e.b] : linePoints(e);
  const [x0, x1] = [Math.min(...pts.map((p) => p[0])), Math.max(...pts.map((p) => p[0]))];
  const [y0, y1] = [Math.min(...pts.map((p) => p[1])), Math.max(...pts.map((p) => p[1]))];
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  if (isBox(e)) {
    const [a, b] = x1 - x0 >= y1 - y0 ? [[x0, cy], [x1, cy]] : [[cx, y0], [cx, y1]];
    return { ...e, kind, a, b, path: [], source: "" };
  }
  const thick = (0.3 * Math.hypot(e.b[0] - e.a[0], e.b[1] - e.a[1])) / 2;
  const hw = Math.max((x1 - x0) / 2, thick, MIN_SIZE / 2);
  const hh = Math.max((y1 - y0) / 2, thick, MIN_SIZE / 2);
  return { ...e, kind, a: [round1(cx - hw), round1(cy - hh)], b: [round1(cx + hw), round1(cy + hh)], path: [], source: "" };
}

/** A new element of kind in the middle of the diagram (as Draft.add): an oval over the middle, a
 * small text box there, or a line across the screen. */
export function added(view, bbox, kind, uid) {
  const [x0, y0, x1, y1] = bbox;
  const cx = (x0 + x1) / 2;
  const cy = (y0 + y1) / 2;
  if (kind === "oval" || kind === "text") {
    const share = kind === "text" ? NEW_SHARE / 2 : NEW_SHARE;
    const hw = Math.max(MIN_SIZE, share * (x1 - x0)) / 2;
    const hh = Math.max(MIN_SIZE, share * (y1 - y0)) / 2;
    const e = { uid, kind, a: [round1(cx - hw), round1(cy - hh)], b: [round1(cx + hw), round1(cy + hh)], source: "" };
    return kind === "text" ? { ...e, text: "" } : e;
  }
  const [ux, uy] = fileDirection(view, 1, 0);
  const half = Math.max(MIN_SIZE, NEW_SHARE * (Math.abs(ux) * (x1 - x0) + Math.abs(uy) * (y1 - y0))) / 2;
  return { uid, kind, a: [round1(cx - ux * half), round1(cy - uy * half)], b: [round1(cx + ux * half), round1(cy + uy * half)], source: "" };
}

/** The element a hand-drawn stroke stands for (picture points): an oval or a text box fills the box
 * round the stroke; a line follows the stroke freehand, from where it starts to where it ends (its path keeps
 * the points that matter, those more than eps picture pixels off the straight way). Null for a slip
 * of the mouse. */
export function fromStroke(view, points, kind, uid, bounds, minLength = 8, eps = 1.5) {
  if (points.length < 2) return null;
  if (kind === "oval" || kind === "text") {
    const xs = points.map((p) => p[0]);
    const ys = points.map((p) => p[1]);
    const box = { x0: Math.min(...xs), y0: Math.min(...ys), x1: Math.max(...xs), y1: Math.max(...ys) };
    if (box.x1 - box.x0 < minLength && box.y1 - box.y0 < minLength) return null;
    const e = { uid, kind, a: [0, 0], b: [0, 0], source: "", ...(kind === "text" ? { text: "" } : {}) };
    return fromPicture(view, e, box, bounds);
  }
  const kept = simplified(points, eps);
  const span = Math.max(...kept.map((p) => Math.hypot(p[0] - kept[0][0], p[1] - kept[0][1])));
  if (span < minLength) return null;
  const path = kept.map((p) => clampPoint(toFile(view, p), bounds));
  const line = { uid, kind, a: path[0], b: path[path.length - 1], path: path.length > 2 ? path : [], source: "" };
  return line;
}

/** Whether two lists of elements are the same (places, kinds and order). */
export function sameElements(x, y) {
  return JSON.stringify(x) === JSON.stringify(y);
}
