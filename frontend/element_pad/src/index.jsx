// The element pad's entry point: window.ElementPad.mount(element, props, watch), called by the
// gr.HTML component that hosts the pad (see drawing_identifier/ui_element_pad.py).
//
// props.value is the pad's value, a JSON string, both ways:
// * from the server: the diagram's picture, how it maps to the image file, and its elements;
// * to the server: the same, with the elements as the person left them. It is sent with the next
//   action that reads the pad (Add to the test case, another diagram, a turn…).

import React from "react";
import { createRoot } from "react-dom/client";
import ElementPad from "./ElementPad.jsx";
import CSS from "./style.css";

function parse(text) {
  try {
    const v = JSON.parse(text || "null");
    return v && v.view && v.picture ? v : null;
  } catch (_) {
    return null;
  }
}

function addStyle() {
  if (document.getElementById("element-pad-style")) return;
  const style = document.createElement("style");
  style.id = "element-pad-style";
  style.textContent = CSS;
  document.head.appendChild(style);
}

function mount(element, props, watch) {
  addStyle();
  const host = element.querySelector(".ep-root") || element;
  const root = createRoot(host);
  let value = parse(props.value);
  const commit = (state) => {
    if (!value) return;
    props.value = JSON.stringify({ ...value, elements: state.elements, selected: state.selected, next_uid: state.nextUid, edited: true });
  };
  const render = () => root.render(
    value
      ? <ElementPad value={value} onCommit={commit} />
      : <div className="ep-placeholder">Pick a diagram first: it opens here, with its elements to correct.</div>,
  );
  render();
  watch("value", () => { value = parse(props.value); render(); });
  return root;
}

window.ElementPad = { mount };
