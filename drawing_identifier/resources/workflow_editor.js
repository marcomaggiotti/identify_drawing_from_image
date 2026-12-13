// Graphical workflow editor (runs inside a gradio gr.HTML component).
// In scope: element, props, trigger, watch. CATALOG is injected by ui_workflow.py.
// The workflow JSON lives in props.value; every edit writes it back and fires 'change'.
const CATALOG = __CATALOG__;
const TOOLS = __TOOLS__;   // agent -> [{name, kind, file, line, summary, note, settings: [{key, name, kind, default, help, choices}], source}]
const NODE_W = 150, NODE_H = 58, PAD = 40;
const COLORS = { prepare: "#2f80ed", perception: "#27ae60", reasoning: "#9b51e0", logic: "#e67e22", other: "#7b8794" };
const SVGNS = "http://www.w3.org/2000/svg";

let wf = parse(props.value);
let sel = null;          // {kind: "node"|"edge", id}
let drag = null;         // {id, dx, dy, moved}
let link = null;         // {from, line}

function parse(v) {
  try { const w = JSON.parse(v || "{}"); w.nodes = w.nodes || []; w.edges = w.edges || []; return w; }
  catch (e) { return { name: "custom", nodes: [], edges: [] }; }
}
function commit() {
  props.value = JSON.stringify(wf);
  trigger("change");
}
function el(tag, attrs, parent) {
  const n = document.createElementNS(SVGNS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(n);
  return n;
}
function h(tag, attrs, parent, text) {
  const n = document.createElement(tag);
  for (const k in attrs || {}) n.setAttribute(k, attrs[k]);
  if (text !== undefined) n.textContent = text;
  if (parent) parent.appendChild(n);
  return n;
}
function node(id) { return wf.nodes.find(n => n.id === id); }
function color(n) { return COLORS[(CATALOG[n.agent] || {}).category] || COLORS.other; }
function uniqueId(base) {
  let id = base, k = 2;
  while (node(id)) id = `${base}_${k++}`;
  return id;
}

// ---------------------------------------------------------------- order (same rule as workflow.py)
function runOrder() {
  const indeg = {}, succ = {};
  wf.nodes.forEach(n => { indeg[n.id] = 0; succ[n.id] = []; });
  wf.edges.forEach(e => { if (e.source in indeg && e.target in indeg) { succ[e.source].push(e.target); indeg[e.target]++; } });
  const key = id => { const n = node(id); return [n.x, n.y, id]; };
  const cmp = (a, b) => { const A = key(a), B = key(b); return A[0] - B[0] || A[1] - B[1] || (A[2] < B[2] ? -1 : 1); };
  let ready = Object.keys(indeg).filter(i => indeg[i] === 0).sort(cmp);
  const out = [];
  while (ready.length) {
    const i = ready.shift(); out.push(i);
    succ[i].forEach(t => { if (--indeg[t] === 0) ready.push(t); });
    ready.sort(cmp);
  }
  return out.length === wf.nodes.length ? out : null;
}

// ---------------------------------------------------------------- layout skeleton
const root = element.querySelector(".wf-root") || element;
root.innerHTML = "";
const bar = h("div", { class: "wf-bar" }, root);
const pick = h("select", { class: "wf-pick", title: "agent to add" }, bar);
Object.keys(CATALOG).forEach(a => h("option", { value: a }, pick, a));
const addBtn = h("button", { class: "wf-btn" }, bar, "+ Add step");
const delBtn = h("button", { class: "wf-btn" }, bar, "Delete selected");
const layoutBtn = h("button", { class: "wf-btn" }, bar, "Auto-layout");
const orderTxt = h("span", { class: "wf-order" }, bar);
const body = h("div", { class: "wf-body" }, root);
const canvas = h("div", { class: "wf-canvas", tabindex: "0" }, body);
const svg = el("svg", { class: "wf-svg" }, canvas);
const panel = h("div", { class: "wf-panel" }, body);
const help = h("div", { class: "wf-help" }, root,
  "Drag a step to move it · drag from its right-hand dot onto another step to connect them (\"runs after\") · click a line to select it · double-click a step to switch it on/off · Delete key removes the selection.");

// ---------------------------------------------------------------- drawing
function render() {
  svg.innerHTML = "";
  const defs = el("defs", {}, svg);
  const mk = el("marker", { id: "wf-arrow", viewBox: "0 0 10 10", refX: "9", refY: "5", markerWidth: "7", markerHeight: "7", orient: "auto-start-reverse" }, defs);
  el("path", { d: "M 0 0 L 10 5 L 0 10 z", fill: "#7b8794" }, mk);
  const maxX = Math.max(600, ...wf.nodes.map(n => n.x + NODE_W)) + PAD;
  const maxY = Math.max(260, ...wf.nodes.map(n => n.y + NODE_H)) + PAD;
  // zoom to fit the canvas width (never above 100%); pt() maps the mouse back through the viewBox
  svg.setAttribute("viewBox", `0 0 ${maxX} ${maxY}`);
  svg.style.width = "100%"; svg.style.maxWidth = maxX + "px"; svg.style.height = "auto";

  wf.edges.forEach((e, i) => {
    const a = node(e.source), b = node(e.target);
    if (!a || !b) return;
    const x1 = a.x + NODE_W, y1 = a.y + NODE_H / 2, x2 = b.x, y2 = b.y + NODE_H / 2;
    let d;
    if (x2 >= x1 + 20) {
      const dx = Math.max(40, (x2 - x1) / 2);
      d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
    } else {
      // target to the left (next lane, or drawn backwards): leave right, run back between the rows, enter left
      const ym = y2 > y1 ? Math.max(y1 + NODE_H / 2 + 14, (y1 + y2) / 2) : Math.min(y1 - NODE_H / 2 - 14, (y1 + y2) / 2);
      d = `M ${x1} ${y1} C ${x1 + 50} ${y1}, ${x1 + 50} ${ym}, ${x1} ${ym} L ${x2} ${ym} C ${x2 - 50} ${ym}, ${x2 - 50} ${y2}, ${x2} ${y2}`;
    }
    const selected = sel && sel.kind === "edge" && sel.id === i;
    el("path", { d, class: "wf-edge" + (selected ? " sel" : ""), "marker-end": "url(#wf-arrow)" }, svg);
    const hit = el("path", { d, class: "wf-edge-hit" }, svg);
    hit.addEventListener("mousedown", ev => { ev.stopPropagation(); sel = { kind: "edge", id: i }; render(); });
  });

  const order = runOrder();
  wf.nodes.forEach(n => {
    const g = el("g", { class: "wf-node" + (n.enabled === false ? " off" : "") + (sel && sel.kind === "node" && sel.id === n.id ? " sel" : ""), transform: `translate(${n.x},${n.y})`, "data-node": n.id }, svg);
    el("rect", { width: NODE_W, height: NODE_H, rx: 9, fill: "#fff", stroke: color(n), "stroke-width": 2.2 }, g);
    el("rect", { width: 6, height: NODE_H, rx: 3, fill: color(n) }, g);
    const t1 = el("text", { x: 14, y: 23, class: "wf-t1" }, g); t1.textContent = n.agent;
    const meta = [];
    if (n.id !== n.agent) meta.push(n.id);
    const ps = Object.keys(n.params || {}).filter(k => k !== "settings");
    if (ps.length) meta.push(ps.join(", "));
    const ns = Object.keys((n.params || {}).settings || {}).length;
    if (ns) meta.push(`${ns} setting${ns > 1 ? "s" : ""}`);
    if ((CATALOG[n.agent] || {}).needs_vlm) meta.push("VLM");
    const t2 = el("text", { x: 14, y: 42, class: "wf-t2" }, g); t2.textContent = meta.join(" · ").slice(0, 26);
    if (order) {
      const k = order.indexOf(n.id) + 1;
      const c = el("circle", { cx: NODE_W - 16, cy: 16, r: 10, fill: color(n) }, g);
      const tk = el("text", { x: NODE_W - 16, y: 20, class: "wf-k" }, g); tk.textContent = k;
    }
    const port = el("circle", { cx: NODE_W, cy: NODE_H / 2, r: 7, class: "wf-port" }, g);
    el("circle", { cx: 0, cy: NODE_H / 2, r: 4, class: "wf-in" }, g);

    g.addEventListener("mousedown", ev => {
      if (ev.target === port) return;
      ev.stopPropagation();
      sel = { kind: "node", id: n.id };
      const p = pt(ev);
      drag = { id: n.id, dx: p.x - n.x, dy: p.y - n.y, moved: false };
      markSelection();  // no full redraw: the element under the pointer must survive for dblclick
      canvas.focus();
    });
    g.addEventListener("dblclick", ev => { ev.stopPropagation(); n.enabled = n.enabled === false; commit(); render(); });
    port.addEventListener("mousedown", ev => {
      ev.stopPropagation();
      const p = pt(ev);
      link = { from: n.id, line: el("path", { class: "wf-edge temp", d: `M ${n.x + NODE_W} ${n.y + NODE_H / 2} L ${p.x} ${p.y}` }, svg) };
    });
  });
  orderTxt.textContent = order ? `${order.length} steps, run order shown by the numbers` : "⚠ cycle: the steps cannot be ordered";
  orderTxt.className = "wf-order" + (order ? "" : " bad");
  renderPanel();
}

function markSelection() {
  svg.querySelectorAll("[data-node]").forEach(g => g.classList.toggle("sel", !!sel && sel.kind === "node" && g.getAttribute("data-node") === sel.id));
  renderPanel();
}

function pt(ev) {
  const r = svg.getBoundingClientRect();
  const vb = svg.viewBox.baseVal;
  return { x: (ev.clientX - r.left) * (vb.width / r.width), y: (ev.clientY - r.top) * (vb.height / r.height) };
}

svg.addEventListener("mousemove", ev => {
  const p = pt(ev);
  if (drag) {
    const n = node(drag.id);
    n.x = Math.max(0, Math.round(p.x - drag.dx)); n.y = Math.max(0, Math.round(p.y - drag.dy));
    drag.moved = true;
    render();  // connections follow the step while it moves
  } else if (link) {
    const a = node(link.from);
    link.line.setAttribute("d", `M ${a.x + NODE_W} ${a.y + NODE_H / 2} L ${p.x} ${p.y}`);
  }
});
window.addEventListener("mouseup", ev => {
  if (drag) { const moved = drag.moved; drag = null; if (moved) commit(); }
  if (link) {
    const target = document.elementFromPoint(ev.clientX, ev.clientY);
    const g = target && target.closest ? target.closest("[data-node]") : null;
    const to = g ? g.getAttribute("data-node") : null;
    const from = link.from;
    link = null;
    if (to && to !== from && !wf.edges.some(e => e.source === from && e.target === to)) {
      wf.edges.push({ source: from, target: to });
      sel = { kind: "edge", id: wf.edges.length - 1 };
      commit();
    }
    render();
  }
});
svg.addEventListener("mousedown", () => { sel = null; render(); });

// ---------------------------------------------------------------- side panel
function renderPanel() {
  panel.innerHTML = "";
  if (!sel) {
    h("div", { class: "wf-ph" }, panel, "Select a step or a connection to edit it.");
    const legend = h("div", { class: "wf-legend" }, panel);
    Object.entries(COLORS).filter(([k]) => k !== "other").forEach(([k, c]) => {
      const row = h("div", {}, legend); const sw = h("span", { class: "wf-sw" }, row); sw.style.background = c; h("span", {}, row, k);
    });
    return;
  }
  if (sel.kind === "edge") {
    const e = wf.edges[sel.id];
    if (!e) { sel = null; return renderPanel(); }
    h("div", { class: "wf-title" }, panel, "Connection");
    h("div", { class: "wf-desc" }, panel, `${e.target} runs after ${e.source}`);
    const b = h("button", { class: "wf-btn danger" }, panel, "Delete connection");
    b.onclick = () => deleteSelected();
    return;
  }
  const n = node(sel.id);
  if (!n) { sel = null; return renderPanel(); }
  const spec = CATALOG[n.agent] || {};
  h("div", { class: "wf-title" }, panel, n.agent);
  h("div", { class: "wf-desc" }, panel, spec.description || "");
  h("label", {}, panel, "Step id");
  const idIn = h("input", { class: "wf-in-text", value: n.id }, panel);
  const enRow = h("label", { class: "wf-check" }, panel);
  const en = h("input", { type: "checkbox" }, enRow); en.checked = n.enabled !== false;
  h("span", {}, enRow, " enabled");
  h("label", {}, panel, "Parameters (JSON)");
  const pa = h("textarea", { class: "wf-params", rows: "3" }, panel);
  const plain = Object.assign({}, n.params || {}); delete plain.settings;
  pa.value = JSON.stringify(plain, null, 1);
  const hints = spec.params || {};
  if (Object.keys(hints).length) {
    const ul = h("ul", { class: "wf-hints" }, panel);
    Object.entries(hints).forEach(([k, v]) => h("li", {}, ul, `${k}: ${v}`));
  } else h("div", { class: "wf-desc" }, panel, "This step takes no parameters.");
  const readTools = toolsSection(n);
  h("label", {}, panel, "Note");
  const note = h("input", { class: "wf-in-text", value: n.note || "" }, panel);
  const err = h("div", { class: "wf-err" }, panel);
  const row = h("div", { class: "wf-row" }, panel);
  const ok = h("button", { class: "wf-btn primary" }, row, "Apply");
  const del = h("button", { class: "wf-btn danger" }, row, "Delete step");
  ok.onclick = () => {
    let params;
    try { params = JSON.parse(pa.value || "{}"); if (typeof params !== "object" || Array.isArray(params)) throw 0; }
    catch (e) { err.textContent = "Parameters must be a JSON object, e.g. {\"relax\": true}"; return; }
    let settings;
    try { settings = readTools(); } catch (e) { err.textContent = String(e.message || e); return; }
    delete params.settings;
    if (Object.keys(settings).length) params.settings = settings;
    const newId = idIn.value.trim();
    if (!newId) { err.textContent = "The step id cannot be empty"; return; }
    if (newId !== n.id && node(newId)) { err.textContent = `There is already a step called ${newId}`; return; }
    wf.edges.forEach(e => { if (e.source === n.id) e.source = newId; if (e.target === n.id) e.target = newId; });
    n.id = newId; n.enabled = en.checked; n.params = params; n.note = note.value;
    sel = { kind: "node", id: newId };
    commit(); render();
  };
  del.onclick = () => deleteSelected();
}

// ---------------------------------------------------------------- tools of a step and their settings
function fmt(v) { return typeof v === "object" && v !== null ? JSON.stringify(v) : String(v); }
function settingInput(s, current, parent) {
  const box = h("div", { class: "wf-set" }, parent);
  const top = h("div", { class: "wf-set-top" }, box);
  h("span", { class: "wf-set-name", title: s.key }, top, s.name);
  let inp;
  if (s.kind === "bool") {
    inp = h("input", { type: "checkbox", class: "wf-set-in" }, top);
    inp.checked = current === undefined ? !!s.default : !!current;
  } else if (s.kind === "choice") {
    inp = h("select", { class: "wf-set-in" }, top);
    s.choices.forEach(c => h("option", { value: c }, inp, c));
    inp.value = current === undefined ? s.default : String(current);
  } else {
    inp = h("input", { class: "wf-set-in", type: s.kind === "int" || s.kind === "float" ? "number" : "text" }, top);
    if (s.kind === "float") inp.step = "any";
    inp.value = current === undefined ? fmt(s.default) : fmt(current);
  }
  const reset = h("button", { class: "wf-set-reset", title: `back to the default (${fmt(s.default)})` }, top, "↺");
  if (s.help) h("div", { class: "wf-set-help" }, box, s.help);
  const value = () => {
    if (s.kind === "bool") return inp.checked;
    const t = inp.value.trim();
    if (s.kind === "int" || s.kind === "float") {
      if (t === "" || isNaN(Number(t))) throw new Error(`${s.key}: a number is needed`);
      return s.kind === "int" ? Math.round(Number(t)) : Number(t);
    }
    if (s.kind === "json" || /^[\[{]/.test(t)) {
      try { return JSON.parse(t); } catch (e) { if (s.kind === "json") throw new Error(`${s.key}: not valid JSON`); }
    }
    return t;
  };
  const changed = () => { try { return fmt(value()) !== fmt(s.default); } catch (e) { return true; } };
  const mark = () => box.classList.toggle("mod", changed());
  inp.addEventListener("input", mark); inp.addEventListener("change", mark);
  reset.onclick = ev => {
    ev.preventDefault();
    if (s.kind === "bool") inp.checked = !!s.default; else inp.value = fmt(s.default);
    mark();
  };
  mark();
  return { key: s.key, value, changed };
}

function toolsSection(n) {
  const tools = TOOLS[n.agent] || [];
  const fields = [];
  if (!tools.length) return () => ({});
  const current = (n.params || {}).settings || {};
  h("label", {}, panel, `Tools (${tools.length})`);
  h("div", { class: "wf-desc" }, panel, "What this step is made of. Settings changed here apply to this step only; ↺ restores the default.");
  tools.forEach(t => {
    const card = h("details", { class: "wf-tool" }, panel);
    const sum = h("summary", {}, card);
    h("span", { class: "wf-tool-name" }, sum, t.name);
    h("span", { class: "wf-tool-kind" }, sum, t.kind);
    const nSet = t.settings.filter(s => s.key in current).length;
    if (t.settings.length) h("span", { class: "wf-tool-count" + (nSet ? " mod" : "") }, sum, nSet ? `${nSet}/${t.settings.length} changed` : `${t.settings.length} setting${t.settings.length > 1 ? "s" : ""}`);
    if (nSet) card.open = true;
    h("div", { class: "wf-tool-sum" }, card, t.summary);
    if (t.file) h("div", { class: "wf-tool-file" }, card, `${t.file}:${t.line}`);
    if (t.note) h("div", { class: "wf-tool-note" }, card, t.note);
    t.settings.forEach(s => fields.push(settingInput(s, current[s.key], card)));
    if (t.source) {
      const code = h("details", { class: "wf-code" }, card);
      h("summary", {}, code, "Show code");
      h("pre", {}, code, t.source);
    }
  });
  // only what differs from the default is stored
  return () => {
    const out = {};
    fields.forEach(f => { if (f.changed()) out[f.key] = f.value(); });
    return out;
  };
}

function deleteSelected() {
  if (!sel) return;
  if (sel.kind === "edge") wf.edges.splice(sel.id, 1);
  else {
    wf.nodes = wf.nodes.filter(n => n.id !== sel.id);
    wf.edges = wf.edges.filter(e => e.source !== sel.id && e.target !== sel.id);
  }
  sel = null; commit(); render();
}

// ---------------------------------------------------------------- toolbar
addBtn.onclick = () => {
  const agent = pick.value;
  const sx = canvas.scrollLeft + 30, sy = canvas.scrollTop + 30;
  let x = sx, y = sy;
  while (wf.nodes.some(n => Math.abs(n.x - x) < NODE_W && Math.abs(n.y - y) < NODE_H)) { y += NODE_H + 20; if (y > sy + 400) { y = sy; x += NODE_W + 25; } }
  const n = { id: uniqueId(agent), agent, enabled: true, params: {}, x, y, note: "" };
  wf.nodes.push(n);
  sel = { kind: "node", id: n.id };
  commit(); render();
};
delBtn.onclick = deleteSelected;
layoutBtn.onclick = () => {
  // layered layout: column = longest path from a start step
  const order = runOrder();
  if (!order) return;
  const col = {};
  order.forEach(id => {
    const preds = wf.edges.filter(e => e.target === id).map(e => col[e.source] ?? 0);
    col[id] = preds.length ? Math.max(...preds) + 1 : 0;
  });
  // wrap long chains into lanes of PER_LANE columns so the graph stays readable
  const PER_LANE = 6, rows = {};
  order.forEach(id => { rows[col[id]] = (rows[col[id]] || 0) + 1; });
  const laneH = Math.max(...Object.values(rows)) * (NODE_H + 30) + 40;
  const used = {};
  order.forEach(id => {
    const c = col[id], k = used[c] || 0;
    const n = node(id);
    n.x = 30 + (c % PER_LANE) * (NODE_W + 30);
    n.y = 30 + Math.floor(c / PER_LANE) * laneH + k * (NODE_H + 30);
    used[c] = k + 1;
  });
  commit(); render();
};
canvas.addEventListener("keydown", ev => {
  if ((ev.key === "Delete" || ev.key === "Backspace") && sel) { ev.preventDefault(); deleteSelected(); }
});

// Python replaced the workflow (reset / load file / apply JSON): redraw
watch("value", () => {
  const v = JSON.stringify(wf);
  if (props.value !== v) { wf = parse(props.value); sel = null; render(); }
});
render();
