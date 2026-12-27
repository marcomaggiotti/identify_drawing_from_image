"""The drawing pad with its element list beside it: the editor both test case editors share.

The Analyse tab's *Add this diagram to a test case* and the Test cases tab each lay one out
(:meth:`ElementEditor.layout`) and wire it (:meth:`ElementEditor.connect`):

* **the pad** (left) shows the diagram upright, its expected elements drawn in the brushes'
  colours and named on the picture (L1, O1…). Under it, ⟲ and ⟳ turn the picture a quarter turn
  when the page is still on its side;
* **the element list** (right) has one entry per element (``🟢 O1 · oval · the app's S1 ellipse``).
  Picking one makes it glow yellow on the pad; the controls under the list change it: its kind,
  ← ↑ ↓ → to move it, Smaller / Bigger, Delete. **Add** puts a new element of the chosen kind in
  the middle of the diagram, ready to be moved; an element can also simply be drawn on the pad.

Every change first reads what was drawn or erased on the pad (:meth:`Draft.absorb`), then makes its
change and draws the pad again, so strokes and list always agree. A stroke drawn on the pad shows
up in the list at once, but the pad is not drawn again then, so a stroke being drawn is never lost.
Gradio also reports a pad it has only just loaded, or one it no longer shows: those change nothing
(:meth:`Draft.version`).
The changes themselves are in :mod:`drawing_identifier.testcases.editor`; this module lays them out
and wires them.
"""

from __future__ import annotations

from typing import Any, Callable

from .testcases.drawing_pad import pad
from .testcases.editor import GROW, KIND_CHOICES, Draft
from .testcases.pad_version import drawn_on, lost_version

NO_DIAGRAM = "Pick a diagram first: it opens in the drawing pad."
NO_ELEMENT = "Pick an element in the list beside the pad first."
UNREADABLE = "⚠️ What is drawn on the pad cannot be read. Turn it (⟲, then ⟳) and draw your last stroke again, or use the list."


class ElementEditor:
    """The pad, its element list and their controls. ``gr`` is the Gradio module; ``name`` keeps
    the changes of two editors apart (each editor makes one change at a time)."""

    OUTPUTS = ("draft", "pad", "items", "kind", "info")  # what every change sets, in this order

    def __init__(self, gr, name: str):
        """Keep Gradio and the editor's name (the components come with :meth:`layout`)."""
        self.gr, self.name = gr, name

    # ------------------------------------------------------------ layout and wiring
    def layout(self, pad_label: str, height: int = 560) -> None:
        """Lay out the pad (with the turn buttons and a line on the draft under it) and, on its
        right, the element list with its controls; the draft is kept in a ``State``."""
        gr = self.gr
        self.draft = gr.State(None)
        with gr.Row(equal_height=False):
            with gr.Column(scale=3, min_width=360):
                self.pad = pad(gr, pad_label, height=height)
                with gr.Row():
                    self.turn_left = gr.Button("⟲ Turn left", size="sm", scale=0, min_width=120)
                    self.turn_right = gr.Button("⟳ Turn right", size="sm", scale=0, min_width=120)
                    self.info = gr.Markdown("")
            with gr.Column(scale=1, min_width=260):
                self.items = gr.Radio([], value=None, label="Elements: pick one (it glows yellow on the pad)")
                self.kind = gr.Radio(KIND_CHOICES, value=None, label="Its kind")
                with gr.Row():
                    self.left = gr.Button("←", size="sm", min_width=44)
                    self.up = gr.Button("↑", size="sm", min_width=44)
                    self.down = gr.Button("↓", size="sm", min_width=44)
                    self.right = gr.Button("→", size="sm", min_width=44)
                with gr.Row():
                    self.smaller = gr.Button("－ Smaller", size="sm", min_width=90)
                    self.bigger = gr.Button("＋ Bigger", size="sm", min_width=90)
                self.delete = gr.Button("🗑 Delete it", size="sm", variant="stop")
                gr.Markdown("**Add an element** (or draw it on the pad in its colour)")
                with gr.Row():
                    self.new_kind = gr.Dropdown(KIND_CHOICES, value="oval", show_label=False, container=False, scale=2, min_width=120)
                    self.add = gr.Button("➕ Add", size="sm", scale=1, min_width=70)

    def outputs(self) -> list:
        """The components every change sets (:data:`OUTPUTS`)."""
        return [getattr(self, n) for n in self.OUTPUTS]

    def in_turn(self, *progress_on, **settings) -> dict:
        """The settings of every event that reads or sets the draft, with ``settings`` of its own.
        These events run one after another, so each reads the draft the last one left.

        That the app is working shows on the element list (or on ``progress_on``), never on the pad.
        Gradio reads a component before it shows a state on it; the pad takes a while to be read, so
        "working" may come after "done", and would then cover the pad for good."""
        in_order = {"concurrency_id": f"elements-{self.name}", "concurrency_limit": 1}
        return {**in_order, "show_progress_on": list(progress_on) or [self.items], **settings}

    def connect(self) -> list:
        """Wire the list, its controls, the turn buttons and the pad. Returns the two turn events, so
        a tab can do more after a turn (the Test cases tab saves the case's turn)."""
        one_at_a_time = self.in_turn()
        last_one = self.in_turn(trigger_mode="always_last")  # picked again before the first pick was shown: the last pick counts
        base, out = [self.draft, self.pad], self.outputs()
        self.items.input(self.on_pick, [*base, self.items], out, **last_one)
        self.kind.input(self.on_kind, [*base, self.kind], out, **last_one)
        for button, (sx, sy) in ((self.left, (-1, 0)), (self.up, (0, -1)), (self.down, (0, 1)), (self.right, (1, 0))):
            button.click(self.changer(lambda d, sx=sx, sy=sy: d.move(sx, sy)), base, out, **one_at_a_time)
        self.smaller.click(self.changer(lambda d: d.resize(1 / GROW)), base, out, **one_at_a_time)
        self.bigger.click(self.changer(lambda d: d.resize(GROW)), base, out, **one_at_a_time)
        self.delete.click(self.changer(lambda d: d.delete()), base, out, **one_at_a_time)
        self.add.click(self.on_add, [*base, self.new_kind], out, **one_at_a_time)
        turns = [
            self.turn_left.click(self.changer(lambda d: d.turn(-90), needs_element=False), base, out, **one_at_a_time),
            self.turn_right.click(self.changer(lambda d: d.turn(90), needs_element=False), base, out, **one_at_a_time),
        ]
        self.pad.input(self.on_drawn, base, [self.draft, self.items, self.info], show_progress="hidden", **last_one)  # the list stays usable
        self.pad.clear(self.on_cleared, self.draft, out, **one_at_a_time)
        return turns

    # ------------------------------------------------------------ what the editor shows
    def show(self, draft: Draft | None) -> tuple:
        """The outputs (:data:`OUTPUTS`) that show ``draft``: the draft itself, its pad, the list with
        its picked element, that element's kind and the line on the draft. ``None`` empties the editor."""
        gr = self.gr
        if draft is None:
            return None, None, gr.update(choices=[], value=None), gr.update(value=None), ""
        e = draft.picked()
        offered = {kind for _, kind in KIND_CHOICES}  # a line of either weight (typed on the command line) has no choice of its own
        return (
            draft, draft.pad(), gr.update(choices=draft.choices(), value=draft.picked_value()),
            gr.update(value=e.kind if e is not None and e.kind in offered else None), draft.summary(),
        )

    def keep(self, draft: Draft) -> tuple:
        """The outputs when the editor already shows ``draft`` (the same :meth:`Draft.version`): only
        the draft is set, so a stroke drawn this very moment stays."""
        return (draft, *self.unchanged()[1:])

    def unchanged(self) -> tuple:
        """The outputs left as they are (a warning was shown instead)."""
        return tuple(self.gr.update() for _ in self.OUTPUTS)

    # ------------------------------------------------------------ changes
    def changer(self, change: Callable[[Draft], Draft], needs_element: bool = True) -> Callable:
        """A handler ``(draft, pad) -> outputs`` that reads the pad, makes ``change`` and shows the
        result; when the change needs a picked element and none is, it warns instead."""

        def handler(draft: Draft | None, value: Any) -> tuple:
            """Read the pad, change the draft, show it."""
            if draft is None:
                self.gr.Warning(NO_DIAGRAM)
                return self.unchanged()
            draft = draft.absorb(value)
            if needs_element and draft.picked() is None:
                self.gr.Warning(NO_ELEMENT)
                return self.show(draft)
            return self.show(change(draft))

        return handler

    def on_pick(self, draft: Draft | None, value: Any, item: str | None) -> tuple:
        """An element was picked in the list: it glows on the pad and its kind is shown. The pad
        is read first, so an element drawn a moment ago can be picked too (its uid is the same)."""
        if draft is None:
            return self.unchanged()
        return self.show(draft.absorb(value).select(item))

    def on_kind(self, draft: Draft | None, value: Any, kind: str | None) -> tuple:
        """Another kind was chosen for the picked element (heavy, thin or oval)."""
        return self.changer(lambda d: d.retype(kind or ""))(draft, value)

    def on_add(self, draft: Draft | None, value: Any, kind: str | None) -> tuple:
        """Add a new element of the chosen kind in the middle of the diagram, picked."""
        return self.changer(lambda d: d.add(kind or "oval"), needs_element=False)(draft, value)

    def on_drawn(self, draft: Draft | None, value: Any) -> tuple:
        """Something was drawn or erased on the pad: the list and the line on the draft show it at
        once. The draft itself is left as the pad was drawn (``gr.update()`` keeps a ``State``) and
        the pad is not drawn again, so a stroke being drawn is never lost; the next change reads the
        strokes for good. A pad the draft was not drawn on leaves the list as it is."""
        gr = self.gr
        if draft is None or not drawn_on(value, draft.version()):
            return gr.update(), gr.update(), UNREADABLE if draft is not None and lost_version(value) else gr.update()
        seen = draft.absorb(value)
        return gr.update(), gr.update(choices=seen.choices(), value=seen.picked_value()), seen.summary()

    def on_cleared(self, draft: Draft | None) -> tuple:
        """The pad's own 🗑 was pressed, which takes the diagram away with the strokes: every element
        goes, and the diagram is drawn again."""
        return self.unchanged() if draft is None else self.show(draft.emptied())
