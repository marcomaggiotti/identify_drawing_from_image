"""The expected elements of one diagram, edited one at a time: the list beside the drawing pad.

A :class:`Draft` is one diagram being edited in a test case editor (the Analyse tab's *Add this
diagram to a test case* and the Test cases tab): where the diagram is in its image file, how it
is turned to show upright, and its expected elements (an oval, that is a cut; a heavy line, that
is a line of identity; or a thin line), in the image file's pixels. The person changes them in two
ways that always agree:

* **by hand on the drawing pad** (:mod:`drawing_identifier.testcases.strokes`): what is erased is
  removed, what is drawn is added. :meth:`Draft.absorb` reads the pad before any other change, so
  no stroke is lost when the pad is drawn again (and it never reads a pad the draft was not drawn
  on: :meth:`Draft.version`);
* **in the element list beside the pad**: pick an element (it glows yellow on the pad), then change
  its kind, move it, make it bigger or smaller, or delete it; or add a new one.

Moves follow the screen: → moves an element right on the pad, however the page is turned. Every
change returns a new draft (the one given is never changed), so a Gradio ``State`` can hold it.
:class:`Drafts` keeps the drafts of the diagrams the person moved away from, so each diagram keeps
its changes until they are saved. Nothing is saved here: the editors save :meth:`Draft.expected`
into the test case.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from typing import Iterable, Literal

import numpy as np
from pydantic import BaseModel, Field

from .model import ExpectedLine, ExpectedOval, box_iou
from .pad_version import drawn_on
from .strokes import describe, editor_value, read_edits
from .view import View, quarter_turn


Kind = Literal["oval", "heavy", "thin", "line"]  # "line": a line whose weight was not given (typed on the command line)
KIND_NAMES = {"oval": "oval", "heavy": "heavy line", "thin": "thin line", "line": "line (either weight)"}
KIND_CHOICES = [(KIND_NAMES[k], k) for k in ("oval", "heavy", "thin")]  # what the list offers: (shown, value)
DOTS = {"oval": "🟢", "heavy": "🔴", "thin": "🔵", "line": "🔵"}  # each kind's brush colour
MOVE_SHARE = 0.03  # one press of an arrow moves the picked element by this share of the diagram's longer side
GROW = 1.15  # one press of Bigger multiplies the picked element's size by this (Smaller divides)
NEW_SHARE = 0.4  # a new element spans this share of the diagram
MIN_SIZE = 4.0  # an element is never made smaller than this (file pixels)
SAME_DIAGRAM = 0.5  # two readings' boxes that overlap by this (IoU) are the same diagram of the page
SAME_ELEMENT = 1.0  # two readings' elements whose ends are this close (file pixels) are the same element


class Element(BaseModel):
    """One expected element, in the image file's pixels. A line goes from ``a`` to ``b``; an oval
    fills the box with ``a`` as its upper left corner and ``b`` as its lower right one. ``source`` is
    what the app called it when it came from the app's reading (e.g. ``S1 ellipse``). ``uid`` names
    it in the list for as long as the draft lives (its name, L1 or O1, changes when an element
    before it is deleted; its uid never does)."""

    kind: Kind
    a: list[float]
    b: list[float]
    source: str = ""
    uid: int = 0

    @property
    def is_oval(self) -> bool:
        """Whether the element is an oval (otherwise it is a line)."""
        return self.kind == "oval"

    def centre(self) -> tuple[float, float]:
        """The middle of a line, or the centre of an oval's box."""
        return (self.a[0] + self.b[0]) / 2, (self.a[1] + self.b[1]) / 2

    def extent(self) -> tuple[float, float, float, float]:
        """The box round the element: ``x0, y0, x1, y1``."""
        xs, ys = (self.a[0], self.b[0]), (self.a[1], self.b[1])
        return min(xs), min(ys), max(xs), max(ys)

    def same_place(self, other: "Element") -> bool:
        """Whether both are ovals, or both lines, with their corners or ends at the same place."""
        ends = zip([*self.a, *self.b], [*other.a, *other.b])
        return self.is_oval == other.is_oval and all(abs(p - q) <= SAME_ELEMENT for p, q in ends)


def oval_element(o: ExpectedOval, source: str = "") -> Element:
    """An expected oval as an element (its box's corners in order)."""
    x0, y0, x1, y1 = o.bbox
    return Element(kind="oval", a=[min(x0, x1), min(y0, y1)], b=[max(x0, x1), max(y0, y1)], source=source)


def line_element(ln: ExpectedLine, source: str = "") -> Element:
    """An expected line as an element: heavy, thin, or ``line`` when its weight was not given."""
    kind = "line" if ln.heavy is None else ("heavy" if ln.heavy else "thin")
    return Element(kind=kind, a=list(ln.a), b=list(ln.b), source=source)


def elements_of(lines: Iterable[ExpectedLine] = (), ovals: Iterable[ExpectedOval] = ()) -> list[Element]:
    """The elements of a saved diagram: its ovals, then its lines, in their saved order."""
    return [oval_element(o) for o in ovals] + [line_element(ln) for ln in lines]


@lru_cache(maxsize=4)
def _image(path: str, modified: float) -> np.ndarray:
    """The image file (BGR), read once per version of the file."""
    from ..vision.image_utils import load_image

    return load_image(path)


def page_image(path: str) -> np.ndarray:
    """The image file as the editors show it (BGR, not to be changed): kept for the next action,
    since every change draws the pad again from the file."""
    return _image(str(path), os.path.getmtime(path))


class Draft(BaseModel):
    """One diagram being edited: where it is, how it is shown, its elements and the picked one.

    ``key`` tells the diagrams apart in :class:`Drafts` (the diagram's place in the gallery in the
    Diagrams tab; the case and the label in the Test cases tab). ``title`` names it in messages
    (D1). ``case`` is the test case the diagram is saved in, when it already is. ``selected`` is
    the uid of the picked element. ``changed`` says whether the elements changed since the draft was
    loaded or last saved. ``fields`` keeps the form's other fields (label, words, EGIF) with the
    drawing, and ``typed`` names those the person changed since then.

    The draft always matches the pad as the editor last drew it; strokes drawn since are read by
    the next change (:meth:`absorb`), which then draws the pad again from the draft.
    """

    key: str
    title: str = ""
    case: str = ""
    image: str
    width: int
    height: int
    bbox: list[float]
    rotation: int = 0  # the turn that shows the diagram upright (clockwise degrees)
    elements: list[Element] = Field(default_factory=list)
    selected: int | None = None
    fields: dict[str, str] = Field(default_factory=dict)
    changed: bool = False
    typed: list[str] = Field(default_factory=list)
    next_uid: int = 1

    @classmethod
    def start(cls, key: str, image: str, bbox: list[float], elements: Iterable[Element] = (), **kw) -> "Draft":
        """A draft of the diagram at ``bbox`` of the image file ``image`` (its size read from the
        file), its elements numbered with uids from 1."""
        h, w = page_image(image).shape[:2]
        kw["rotation"] = quarter_turn(kw.get("rotation", 0))
        numbered = [e.model_copy(update={"uid": i}) for i, e in enumerate(elements, 1)]
        return cls(key=key, image=str(image), width=w, height=h, bbox=[float(v) for v in bbox], elements=numbered,
                   next_uid=len(numbered) + 1, **kw)

    # ------------------------------------------------------------ what it holds
    def view(self) -> View:
        """The pad's view of the diagram: enlarged, with room round it, turned upright."""
        return View.on_pad(self.bbox, self.width, self.height, self.rotation)

    def version(self) -> int:
        """A number for exactly what the editor shows for this draft: the diagram, its place and
        turn, its elements and the picked one. The pad's strokes carry it, so :meth:`absorb` can tell
        this draft's pad from an earlier one or another diagram's."""
        shown = self.model_dump_json(include={"key", "title", "image", "bbox", "rotation", "elements", "selected", "next_uid"})
        return int.from_bytes(hashlib.sha256(shown.encode()).digest()[:4], "big")

    @property
    def edited(self) -> bool:
        """Whether the person changed anything that is not saved yet: an element or a field."""
        return self.changed or bool(self.typed)

    def lines(self) -> list[ExpectedLine]:
        """The expected lines, in order (L1, L2…)."""
        return [
            ExpectedLine(a=e.a, b=e.b, heavy=None if e.kind == "line" else e.kind == "heavy")
            for e in self.elements if not e.is_oval
        ]

    def ovals(self) -> list[ExpectedOval]:
        """The expected ovals, in order (O1, O2…)."""
        return [ExpectedOval(bbox=[*e.a, *e.b]) for e in self.elements if e.is_oval]

    def expected(self) -> tuple[list[ExpectedLine], list[ExpectedOval]]:
        """What the test case will expect of the diagram: its lines and its ovals."""
        return self.lines(), self.ovals()

    def names(self) -> list[str]:
        """Each element's name, as the pad and the case's page write it: O1, O2… for the ovals and
        L1, L2… for the lines, each kind counted in the elements' order."""
        count = {True: 0, False: 0}
        out = []
        for e in self.elements:
            count[e.is_oval] += 1
            out.append(f"{'O' if e.is_oval else 'L'}{count[e.is_oval]}")
        return out

    def choices(self) -> list[tuple[str, str]]:
        """The element list: one entry per element, ovals first, as ``(what is shown, its uid)``.
        An entry says the element's colour, name and kind, and what the app called it."""
        names = self.names()
        order = sorted(range(len(self.elements)), key=lambda i: (not self.elements[i].is_oval, i))
        out = []
        for i in order:
            e = self.elements[i]
            text = f"{DOTS[e.kind]} {names[i]} · {KIND_NAMES[e.kind]}" + (f" · the app's {e.source}" if e.source else "")
            out.append((text, str(e.uid)))
        return out

    def picked_value(self) -> str | None:
        """The list's value for the picked element (its uid), or ``None``."""
        e = self.picked()
        return str(e.uid) if e is not None else None

    def picked(self) -> Element | None:
        """The element picked in the list, if any."""
        i = self._picked_index()
        return self.elements[i] if i is not None else None

    def _picked_index(self) -> int | None:
        """Where the picked element is in the list of elements."""
        if self.selected is None:
            return None
        return next((i for i, e in enumerate(self.elements) if e.uid == self.selected), None)

    def summary(self) -> str:
        """One line on the draft: which diagram, what it holds, how it is turned, whether it changed."""
        parts = [f"**{self.title or self.key}**", describe(*self.expected())]
        if self.rotation:
            parts.append(f"shown turned {self.rotation}°")
        if self.edited:
            parts.append("✏️ changed, not saved yet")
        return " · ".join(parts)

    def pad(self) -> dict:
        """The drawing pad's value: the diagram upright, its elements drawn and named, the picked
        one glowing yellow."""
        value, _ = editor_value(
            page_image(self.image), self.bbox, self.lines(), self.ovals(), self.rotation, self._picked_ref(), self.version(),
        )
        return value

    def _picked_ref(self) -> tuple[str, int] | None:
        """The picked element as the pad counts it: ``("oval", i)`` or ``("line", i)``, from 0 among its kind."""
        at = self._picked_index()
        if at is None:
            return None
        e = self.elements[at]
        return ("oval" if e.is_oval else "line", sum(1 for x in self.elements[:at] if x.is_oval == e.is_oval))

    # ------------------------------------------------------------ changes (each returns a new draft)
    def absorb(self, value: dict | None) -> "Draft":
        """This draft with what was drawn or erased on the pad since it was drawn: the elements
        mostly erased are removed, the new strokes added at the end of the list (ovals, then lines,
        with the next uids). The elements left alone keep their exact place, their uid and what the
        app called them. The same pad read twice gives the same draft (and the same uids). A pad this
        draft was not drawn on changes nothing (see :mod:`~drawing_identifier.testcases.pad_version`)."""
        if not drawn_on(value, self.version()):
            return self
        keep_lines, keep_ovals, new_lines, new_ovals = read_edits(value, self.view(), self.lines(), self.ovals())
        kept = self._still_there(keep_lines, keep_ovals)
        if len(kept) == len(self.elements) and not new_lines and not new_ovals:
            return self
        new = self._numbered([oval_element(o) for o in new_ovals] + [line_element(ln) for ln in new_lines])
        elements = [*kept, *new]
        selected = self.selected if any(e.uid == self.selected for e in elements) else None
        return self.model_copy(update={"elements": elements, "selected": selected, "changed": True, "next_uid": self.next_uid + len(new)})

    def select(self, item: str | int | None) -> "Draft":
        """This draft with the element ``item`` picked (its uid, as the list gives it); none when
        ``item`` is empty or no element has it."""
        try:
            uid = int(item) if item is not None and str(item) != "" else None
        except ValueError:
            uid = None
        return self.model_copy(update={"selected": uid if any(e.uid == uid for e in self.elements) else None})

    def retype(self, kind: str) -> "Draft":
        """This draft with the picked element of another kind. Heavy and thin lines only change
        weight; an oval becomes the line along its longer side, a line the oval round it (and the
        app's name for it no longer applies)."""
        e = self.picked()
        if e is None or kind == e.kind or kind not in KIND_NAMES:
            return self
        if e.is_oval == (kind == "oval"):
            return self._replace(e.model_copy(update={"kind": kind}))
        return self._replace(_reshaped(e, kind))

    def move(self, sx: int, sy: int) -> "Draft":
        """This draft with the picked element moved one step in a direction of the screen
        (``(1, 0)`` is right on the pad, however the page is turned); it stays on the pad."""
        e = self.picked()
        if e is None:
            return self
        step = max(1.0, MOVE_SHARE * self._side())
        dx, dy = (v * step for v in self.view().file_direction(sx, sy))
        dx, dy = self._kept_on_pad(e, dx, dy)
        return self._replace(e.model_copy(update={"a": [e.a[0] + dx, e.a[1] + dy], "b": [e.b[0] + dx, e.b[1] + dy]}))

    def resize(self, factor: float) -> "Draft":
        """This draft with the picked element ``factor`` times as big, round its centre: a line
        longer or shorter, an oval wider and taller (never under :data:`MIN_SIZE`, never off the pad)."""
        e = self.picked()
        if e is None:
            return self
        cx, cy = e.centre()
        half = [(e.b[0] - e.a[0]) / 2 * factor, (e.b[1] - e.a[1]) / 2 * factor]
        size = max(abs(half[0]), abs(half[1])) * 2
        if size < MIN_SIZE:  # too small: grow it back to the least size, keeping its shape
            half = [h * MIN_SIZE / max(size, 1e-6) for h in half]
        x0, y0, x1, y1 = self.view().box
        a = [min(max(cx - half[0], x0), x1), min(max(cy - half[1], y0), y1)]
        b = [min(max(cx + half[0], x0), x1), min(max(cy + half[1], y0), y1)]
        return self._replace(e.model_copy(update={"a": a, "b": b}))

    def delete(self) -> "Draft":
        """This draft without the picked element (nothing is picked afterwards)."""
        if self.picked() is None:
            return self
        elements = [e for e in self.elements if e.uid != self.selected]
        return self.model_copy(update={"elements": elements, "selected": None, "changed": True})

    def emptied(self) -> "Draft":
        """This draft without any element."""
        return self.model_copy(update={"elements": [], "selected": None, "changed": self.changed or bool(self.elements)})

    def add(self, kind: str) -> "Draft":
        """This draft with a new element of ``kind`` in the middle of the diagram, picked so the
        arrows and Bigger/Smaller can place it: an oval over the middle of the diagram, or a line
        across the screen."""
        if kind not in KIND_NAMES:
            return self
        x0, y0, x1, y1 = self.bbox
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if kind == "oval":
            hw, hh = max(MIN_SIZE, NEW_SHARE * (x1 - x0)) / 2, max(MIN_SIZE, NEW_SHARE * (y1 - y0)) / 2
            e = Element(kind="oval", a=[cx - hw, cy - hh], b=[cx + hw, cy + hh])
        else:
            ux, uy = self.view().file_direction(1, 0)  # across the screen, left to right
            half = max(MIN_SIZE, NEW_SHARE * (abs(ux) * (x1 - x0) + abs(uy) * (y1 - y0))) / 2
            e = Element(kind=kind, a=[cx - ux * half, cy - uy * half], b=[cx + ux * half, cy + uy * half])
        e = self._numbered([e])[0]
        return self.model_copy(update={
            "elements": [*self.elements, e], "selected": e.uid, "changed": True, "next_uid": self.next_uid + 1,
        })

    def turn(self, by: int) -> "Draft":
        """This draft shown turned ``by`` more degrees clockwise. Only the picture turns: the
        elements stay where they are in the file, and the draft is not changed by it."""
        return self.model_copy(update={"rotation": quarter_turn(self.rotation + by)})

    def with_fields(self, fields: dict[str, str]) -> "Draft":
        """This draft with the form's fields as the person left them, those they changed noted in
        ``typed``."""
        typed = {k for k, v in fields.items() if v != self.fields.get(k, "")}
        if not typed:
            return self
        return self.model_copy(update={"fields": {**self.fields, **fields}, "typed": sorted({*self.typed, *typed})})

    def saved(self, **fields: str) -> "Draft":
        """This draft once saved: unchanged since, with the form's fields as they were saved."""
        return self.model_copy(update={"changed": False, "typed": [], "fields": {**self.fields, **fields}})

    def read_again(self, now: "Draft") -> "Draft":
        """This draft after the app read the page again and now reads the diagram as ``now``: what the
        person changed (or saved in a case) stays, everything else is as the app reads it now.

        The app may have numbered its shapes and lines anew, so the elements that stay take the
        app's names from ``now``; one the app has nothing at the place of has no such name."""
        fields = self.fields if self.case else {**now.fields, **{k: self.fields[k] for k in self.typed}}
        if not self.changed and not self.case:
            selected = self.selected if now.elements == self.elements else None
            return now.model_copy(update={"fields": fields, "typed": self.typed, "selected": selected})
        elements = [
            e.model_copy(update={"source": next((n.source for n in now.elements if n.same_place(e)), "")}) for e in self.elements
        ]
        return self.model_copy(update={
            "key": now.key, "title": now.title, "bbox": now.bbox, "rotation": now.rotation, "elements": elements, "fields": fields,
        })

    # ------------------------------------------------------------ helpers
    def _still_there(self, keep_lines: list[bool], keep_ovals: list[bool]) -> list[Element]:
        """The elements still on the pad, in their order: ``keep_lines`` says which of the lines
        (L1, L2…) are, ``keep_ovals`` which of the ovals (O1, O2…)."""
        keep = {False: iter(keep_lines), True: iter(keep_ovals)}
        return [e for e in self.elements if next(keep[e.is_oval], False)]

    def _numbered(self, elements: list[Element]) -> list[Element]:
        """New elements given the next uids, in their order."""
        return [e.model_copy(update={"uid": self.next_uid + i}) for i, e in enumerate(elements)]

    def _replace(self, e: Element) -> "Draft":
        """This draft with the picked element replaced by ``e``, which keeps its uid (an oval's
        corners put in order)."""
        if e.is_oval:
            x0, y0, x1, y1 = e.extent()
            e = e.model_copy(update={"a": [x0, y0], "b": [x1, y1]})
        e = e.model_copy(update={"uid": self.selected})
        elements = [e if x.uid == self.selected else x for x in self.elements]
        return self.model_copy(update={"elements": elements, "changed": True})

    def _side(self) -> float:
        """The diagram's longer side (file pixels)."""
        return max(1.0, self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1])

    def _kept_on_pad(self, e: Element, dx: float, dy: float) -> tuple[float, float]:
        """A move cut short where it would take the element off the pad."""
        x0, y0, x1, y1 = self.view().box
        ex0, ey0, ex1, ey1 = e.extent()
        return min(max(dx, x0 - ex0), max(0.0, x1 - ex1)), min(max(dy, y0 - ey0), max(0.0, y1 - ey1))


def _reshaped(e: Element, kind: str) -> Element:
    """An oval made a line (along the longer side of its box, through its centre), or a line made
    an oval (the box round its ends, at least 30 % as thick as it is long)."""
    cx, cy = e.centre()
    x0, y0, x1, y1 = e.extent()
    if e.is_oval:
        a, b = ([x0, cy], [x1, cy]) if x1 - x0 >= y1 - y0 else ([cx, y0], [cx, y1])
        return Element(kind=kind, a=a, b=b)
    thick = 0.3 * float(np.hypot(e.b[0] - e.a[0], e.b[1] - e.a[1])) / 2
    hw, hh = max((x1 - x0) / 2, thick, MIN_SIZE / 2), max((y1 - y0) / 2, thick, MIN_SIZE / 2)
    return Element(kind="oval", a=[cx - hw, cy - hh], b=[cx + hw, cy + hh])


class Drafts(BaseModel):
    """The drafts of the diagrams the person moved away from, by key, so each diagram keeps its
    changes until they are saved; and the last turn chosen, which every diagram of the page then
    shows (a page turned once is turned for all its diagrams). ``run`` names the analysis that read
    the diagrams (in the Diagrams tab)."""

    items: dict[str, Draft] = Field(default_factory=dict)
    rotation: int | None = None
    run: str = ""

    def put(self, draft: Draft | None) -> "Drafts":
        """These drafts with ``draft`` kept under its key (replacing an older one)."""
        if draft is None:
            return self
        return self.model_copy(update={"items": {**self.items, draft.key: draft}})

    def get(self, key: str) -> Draft | None:
        """The draft kept for ``key``, shown with the last turn chosen."""
        d = self.items.get(key)
        if d is not None and self.rotation is not None and d.rotation != self.rotation:
            d = d.model_copy(update={"rotation": self.rotation})
        return d

    def drop(self, key: str) -> "Drafts":
        """These drafts without the one kept for ``key`` (it was saved, undone or unmarked)."""
        return self.model_copy(update={"items": {k: d for k, d in self.items.items() if k != key}})

    def turned(self, rotation: int) -> "Drafts":
        """These drafts with the turn every diagram is now shown with."""
        return self.model_copy(update={"rotation": quarter_turn(rotation)})

    def read_again(self, now: list[Draft]) -> tuple["Drafts", list[str]]:
        """These drafts after the app read the page again, ``now`` being its diagrams as it reads them:
        each draft goes to the diagram at its place (:meth:`Draft.read_again`), which may have another
        number. Also the titles of the drafts changed but no longer at the place of any diagram."""
        items, lost = {}, []
        for d in self.items.values():
            there = at_place(d.bbox, now)
            if there is not None:
                items[there.key] = d.read_again(there)
            elif d.edited:
                lost.append(d.title or d.key)
        return self.model_copy(update={"items": items}), lost

    def unsaved(self, but: str | None = None) -> list[str]:
        """The titles of the kept drafts changed and not saved (leaving out the key ``but``)."""
        return [d.title or d.key for k, d in self.items.items() if d.edited and k != but]


def at_place(bbox: list[float], drafts: list[Draft]) -> Draft | None:
    """The draft whose diagram is at ``bbox`` of the page, if any."""
    best = max(drafts, key=lambda d: box_iou(d.bbox, bbox), default=None)
    return best if best is not None and box_iou(best.bbox, bbox) >= SAME_DIAGRAM else None


def as_drafts(value) -> Drafts:
    """A ``State``'s drafts (an empty set before the first change)."""
    return value if isinstance(value, Drafts) else Drafts()
