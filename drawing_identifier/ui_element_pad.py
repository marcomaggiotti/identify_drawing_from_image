"""The drawing pad of the test case editors: a React component inside the Gradio page.

The pad shows the diagram enlarged and upright with its expected elements drawn over it, the list
of those elements, and the values of the picked one. The person clicks an element to see its values
(an oval's centre and size, a line's ends, in the image file's pixels) and types new ones, drags it
to move it, drags its handles to resize it, draws new elements by hand, deletes them, and undoes.
Everything happens in the browser, at once; the server learns the result with the next action
that reads the pad (*Add to the test case*, another diagram, a turn...).

The component is written in React (``frontend/element_pad``) and bundled, React included, into
``resources/element_pad.js``, which the app serves; nothing has to be installed to use it. It lives in
a ``gr.HTML`` whose value is the pad's state as JSON, both ways (:func:`pad_value` gives it,
:meth:`~drawing_identifier.testcases.editor.Draft.absorb` reads it back).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from urllib.parse import quote

from .testcases.editor import Draft
from .ui_pictures import picture_file

BUNDLE = Path(__file__).with_name("resources") / "element_pad.js"
TEMPLATE = '<div class="ep-root"></div>'  # never changes, so Gradio never redraws it over React's pad
MOUNT = "ElementPad.mount(element, props, watch);"


def serve_element_pad(gr) -> None:
    """Let Gradio serve the pad's script (that file only)."""
    gr.set_static_paths([BUNDLE])


def element_pad(gr, elem_id: str | None = None):
    """The pad's component: empty until a diagram is opened in it (:func:`pad_value`)."""
    return gr.HTML(
        "", html_template=TEMPLATE, js_on_load=MOUNT, head=f'<script src="{_bundle_url()}"></script>',
        elem_id=elem_id, elem_classes=["element-pad"], padding=False, container=False,
    )


def pad_value(draft: Draft | None) -> str:
    """The pad's value for ``draft``: its state (:meth:`Draft.pad_state`) and its picture's URL, as JSON;
    empty without a diagram."""
    if draft is None:
        return ""
    state = draft.pad_state()
    v = state["view"]
    key = json.dumps([draft.image, os.path.getmtime(draft.image), v], sort_keys=True)
    state["picture"] = picture_file(key, draft.picture)
    return json.dumps(state)


def _bundle_url() -> str:
    """The script's URL, with its content's hash, so a browser never runs an older copy after an update."""
    stamp = hashlib.sha256(BUNDLE.read_bytes()).hexdigest()[:12] if BUNDLE.exists() else "missing"
    return "gradio_api/file=" + quote(BUNDLE.resolve().as_posix(), safe="/:") + f"?v={stamp}"
