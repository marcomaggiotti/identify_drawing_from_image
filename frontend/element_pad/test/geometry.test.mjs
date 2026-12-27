// The pad's geometry agrees with the server's (views.json is made with testcases/view.py's View).
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  added, describe, fields, fromStroke, moved, names, onPicture, retyped, shownSize, toFile, toPicture, withField,
} from "../src/geometry.js";

const VIEWS = JSON.parse(readFileSync(new URL("./views.json", import.meta.url)));
const close = (a, b, eps = 1e-6) => a.every((v, i) => Math.abs(v - b[i]) <= eps);

test("file points land where the server puts them, and come back, at every turn", () => {
  for (const c of VIEWS) {
    c.points.forEach((p, i) => {
      assert.ok(close(toPicture(c.view, p), c.picture[i]), `rot ${c.view.rot}: ${toPicture(c.view, p)} vs ${c.picture[i]}`);
      assert.ok(close(toFile(c.view, toPicture(c.view, p)), c.back[i], 0.051));
    });
  }
});

test("a drag moves the element the way the pointer went, however the page is turned", () => {
  for (const c of VIEWS) {
    const e = { uid: 1, kind: "oval", a: [250, 170], b: [300, 220], source: "" };
    const before = onPicture(c.view, e);
    const after = onPicture(c.view, moved(c.view, e, 30, -12, null));
    assert.ok(Math.abs(after.x0 - before.x0 - 30) < 1 && Math.abs(after.y0 - before.y0 + 12) < 1, `rot ${c.view.rot}`);
  }
});

test("a move never takes the element off the diagram's bounds", () => {
  const view = VIEWS[0].view;
  const e = { uid: 1, kind: "oval", a: [250, 170], b: [300, 220], source: "" };
  const m = moved(view, e, -100000, 0, [180, 130, 520, 320]);
  assert.deepEqual([m.a[0], m.b[0]], [180, 230]);
});

test("a stroke drawn by hand becomes an oval round it, or a line from its start to its end", () => {
  const view = VIEWS[1].view; // turned 90°
  const stroke = [[100, 100], [160, 90], [200, 130], [150, 170], [100, 140]];
  const o = fromStroke(view, stroke, "oval", 5, null);
  const box = onPicture(view, o);
  assert.ok(close([box.x0, box.y0, box.x1, box.y1], [100, 90, 200, 170], 0.5));
  const l = fromStroke(view, [[10, 10], [60, 15], [120, 20]], "heavy", 6, null);
  assert.ok(close(onPicture(view, l).a, [10, 10], 0.5) && close(onPicture(view, l).b, [120, 20], 0.5));
  assert.equal(fromStroke(view, [[10, 10], [12, 11]], "thin", 7, null), null); // a slip of the mouse
});

test("typed values: an oval keeps its centre, a line its other end", () => {
  const o = { uid: 1, kind: "oval", a: [100, 100], b: [200, 160], source: "" };
  assert.deepEqual(fields(o), { cx: 150, cy: 130, w: 100, h: 60 });
  assert.deepEqual(withField(o, "w", 40), { ...o, a: [130, 100], b: [170, 160] });
  assert.deepEqual(withField(o, "cx", 300).a, [250, 100]);
  const l = { uid: 2, kind: "thin", a: [0, 0], b: [30, 40], source: "" };
  assert.equal(fields(l).length, 50);
  assert.deepEqual(withField(l, "y2", 10).b, [30, 10]);
});

test("kinds, names and the summary follow the server's", () => {
  const els = [
    { uid: 3, kind: "heavy", a: [0, 0], b: [10, 0], source: "" },
    { uid: 1, kind: "oval", a: [0, 0], b: [10, 10], source: "S2 ellipse" },
    { uid: 2, kind: "thin", a: [0, 5], b: [9, 5], source: "" },
  ];
  assert.deepEqual(names(els), { 3: "L1", 1: "O1", 2: "L2" });
  assert.equal(describe(els), "2 line(s) (1 heavy, 1 thin), 1 oval(s)");
  const line = retyped(els[1], "heavy");
  assert.deepEqual([line.kind, line.a, line.b, line.source], ["heavy", [0, 5], [10, 5], ""]);
  assert.equal(retyped(els[0], "thin").kind, "thin");
  const n = added(VIEWS[1].view, [200, 150, 500, 300], "thin", 9);
  assert.ok(Math.abs(n.a[0] - n.b[0]) < 1e-9, "turned 90°: a line across the screen runs along the file's y"); 
  assert.deepEqual(shownSize(VIEWS[1].view), [VIEWS[1].view.size[1], VIEWS[1].view.size[0]]);
});
