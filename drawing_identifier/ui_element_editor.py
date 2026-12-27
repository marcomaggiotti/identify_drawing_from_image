"""The element editor both test case editors share: the drawing pad, and the turn buttons under it.

The Analyse tab's *Add this diagram to a test case* and the Test cases tab each lay one out
(:meth:`ElementEditor.layout`) and wire it (:meth:`ElementEditor.connect`):

* **the pad** (:mod:`drawing_identifier.ui_element_pad`, a React component) shows the diagram
  upright with its expected elements drawn over it in their colours and named (O1, L1…), the list
  of the elements beside it, and the values of the picked one. Click an element to see its values
  and type new ones; drag it to move it; drag its handles to resize it; draw new ones by hand;
  delete them; undo. All of it happens in the browser, at once;
* **⟲ and ⟳** under the pad turn the picture a quarter turn when the page is still on its side.

Every action that reads the pad (a turn, another diagram, *Add*, *Save*) first takes the elements as
the person left them (:meth:`Draft.absorb`), then gives the pad the new draft. A pad showing another
diagram, or an earlier state of this one, changes nothing (:meth:`Draft.version`).
"""

from __future__ import annotations

from typing import Any, Callable

from .testcases.editor import Draft
from .ui_element_pad import element_pad, pad_value

NO_DIAGRAM = "Pick a diagram first: it opens in the drawing pad."


class ElementEditor:
    """The pad and its turn buttons. ``gr`` is the Gradio module; ``name`` keeps the changes of two
    editors apart (each editor makes one change at a time)."""

    OUTPUTS = ("draft", "pad", "info")  # what every change sets, in this order

    def __init__(self, gr, name: str):
        """Keep Gradio and the editor's name (the components come with :meth:`layout`)."""
        self.gr, self.name = gr, name

    # ------------------------------------------------------------ layout and wiring
    def layout(self, pad_label: str, height: int = 560) -> None:
        """Lay out the pad under its label, the turn buttons and a line on the turn under it; the
        draft is kept in a ``State``. ``height`` is kept for the callers: the pad sizes itself."""
        gr = self.gr
        self.draft = gr.State(None)
        gr.Markdown(f"**{pad_label}**")
        self.pad = element_pad(gr, elem_id=f"pad-{self.name}")
        with gr.Row():
            self.turn_left = gr.Button("⟲ Turn left", size="sm", scale=0, min_width=120)
            self.turn_right = gr.Button("⟳ Turn right", size="sm", scale=0, min_width=120)
            self.info = gr.Markdown("")

    def outputs(self) -> list:
        """The components every change sets (:data:`OUTPUTS`)."""
        return [getattr(self, n) for n in self.OUTPUTS]

    def in_turn(self, *progress_on, **settings) -> dict:
        """The settings of every event that reads or sets the draft, with ``settings`` of its own.
        These events run one after another, so each reads the draft the last one left.

        That the app is working shows on the line under the pad (or on ``progress_on``), never on
        the pad itself, which must stay usable."""
        in_order = {"concurrency_id": f"elements-{self.name}", "concurrency_limit": 1}
        return {**in_order, "show_progress_on": list(progress_on) or [self.info], **settings}

    def connect(self) -> list:
        """Wire the turn buttons. Returns their events, so a tab can do more after a turn (the Test
        cases tab saves the case's turn)."""
        one_at_a_time = self.in_turn()
        base, out = [self.draft, self.pad], self.outputs()
        return [
            self.turn_left.click(self.changer(lambda d: d.turn(-90)), base, out, **one_at_a_time),
            self.turn_right.click(self.changer(lambda d: d.turn(90)), base, out, **one_at_a_time),
        ]

    # ------------------------------------------------------------ what the editor shows
    def show(self, draft: Draft | None) -> tuple:
        """The outputs (:data:`OUTPUTS`) that show ``draft``: the draft itself, the pad's value and
        the line under the pad. ``None`` empties the editor."""
        if draft is None:
            return None, "", ""
        return draft, pad_value(draft), _turn_line(draft)

    def keep(self, draft: Draft) -> tuple:
        """The outputs when the pad already shows ``draft`` (the same :meth:`Draft.version`): only the
        draft is set, so what the person is doing on the pad stays."""
        return (draft, *self.unchanged()[1:])

    def unchanged(self) -> tuple:
        """The outputs left as they are (a warning was shown instead)."""
        return tuple(self.gr.update() for _ in self.OUTPUTS)

    # ------------------------------------------------------------ changes
    def changer(self, change: Callable[[Draft], Draft]) -> Callable:
        """A handler ``(draft, pad) -> outputs`` that takes the pad's elements, makes ``change`` and
        shows the result."""

        def handler(draft: Draft | None, value: Any) -> tuple:
            """Take the pad's elements, change the draft, show it."""
            if draft is None:
                self.gr.Warning(NO_DIAGRAM)
                return self.unchanged()
            return self.show(change(draft.absorb(value)))

        return handler


def _turn_line(draft: Draft) -> str:
    """The line under the pad: which diagram, and how it is turned."""
    how = f"shown turned {draft.rotation}°" if draft.rotation else "shown as scanned"
    return f"**{draft.title or draft.key}** · {how} (⟲ / ⟳ if it is not upright)"
