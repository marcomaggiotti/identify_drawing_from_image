"""The expected elements of one diagram, as the drawing pad edits them.

A :class:`Draft` is one diagram being edited in a test case editor (the Analyse tab's *Add this
diagram to a test case* and the Test cases tab): where the diagram is in its image file, how it
is turned to show upright, and its expected elements (an oval, that is a cut; a heavy line, that
is a line of identity; a thin line; or a text, its box and its words), in the image file's pixels.

The person changes them on the drawing pad (:mod:`drawing_identifier.ui_element_pad`, a React
component): pick an element to see and type its values, drag it, resize it, draw new ones by hand,
delete them. The pad works on its own and keeps the elements as the person left them in its value;
:meth:`Draft.absorb` takes them from there before any other change, and never from a pad showing
another diagram or an earlier state of this one (:meth:`Draft.version`). :meth:`Draft.pad_state` is
what the pad is given.

Every change returns a new draft (the one given is never changed), so a Gradio ``State`` can hold
it. :class:`Drafts` keeps the drafts of the diagrams the person moved away from, so each diagram
keeps its changes until they are saved. Nothing is saved here: the editors save
:meth:`Draft.expected` into the test case.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from functools import lru_cache
from typing import Any, Iterable, Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from .legend import describe
from .model import ExpectedLine, ExpectedOval, ExpectedText, box_iou
from .view import View, quarter_turn


Kind = Literal["oval", "heavy", "thin", "line", "text"]  # "line": a line whose weight was not given (typed on the command line)
BOXES = ("oval", "text")  # the kinds kept as a box (a upper left, b lower right); the others are lines
SAME_DIAGRAM = 0.5  # two readings' boxes that overlap by this (IoU) are the same diagram of the page
SAME_ELEMENT = 1.0  # two readings' elements whose ends are this close (file pixels) are the same element


class Element(BaseModel):
    """One expected element, in the image file's pixels. A line goes from ``a`` to ``b``; an oval
    fills the box with ``a`` as its upper left corner and ``b`` as its lower right one. ``source`` is
    what the app called it when it came from the app's reading (e.g. ``S1 ellipse``). ``uid`` names
    it in the list for as long as the draft lives (its name, L1, O1 or T1, changes when an element
    before it is deleted; its uid never does). ``path``: a line drawn freehand, point by point from
    ``a`` to ``b`` (empty for a straight line or a box). ``text``: a text's words (a text is a box,
    like an oval)."""

    kind: Kind
    a: list[float]
    b: list[float]
    path: list[list[float]] = Field(default_factory=list)
    text: str = ""
    source: str = ""
    uid: int = 0

    @property
    def is_oval(self) -> bool:
        """Whether the element is an oval."""
        return self.kind == "oval"

    @property
    def is_text(self) -> bool:
        """Whether the element is a text (its box and its words)."""
        return self.kind == "text"

    @property
    def is_box(self) -> bool:
        """Whether the element is kept as a box (an oval or a text); otherwise it is a line."""
        return self.kind in BOXES

    def centre(self) -> tuple[float, float]:
        """The middle of a line, or the centre of an oval's box."""
        return (self.a[0] + self.b[0]) / 2, (self.a[1] + self.b[1]) / 2

    def extent(self) -> tuple[float, float, float, float]:
        """The box round the element (a freehand line's whole path included): ``x0, y0, x1, y1``."""
        points = [self.a, self.b, *([] if self.is_box else self.path)]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        return min(xs), min(ys), max(xs), max(ys)

    def same_place(self, other: "Element") -> bool:
        """Whether both are ovals, both texts or both lines, with their corners or ends at the same place."""
        ends = zip([*self.a, *self.b], [*other.a, *other.b])
        same_sort = (self.is_oval, self.is_text) == (other.is_oval, other.is_text)
        return same_sort and all(abs(p - q) <= SAME_ELEMENT for p, q in ends)


def oval_element(o: ExpectedOval, source: str = "") -> Element:
    """An expected oval as an element (its box's corners in order)."""
    x0, y0, x1, y1 = o.bbox
    return Element(kind="oval", a=[min(x0, x1), min(y0, y1)], b=[max(x0, x1), max(y0, y1)], source=source)


def line_element(ln: ExpectedLine, source: str = "") -> Element:
    """An expected line as an element: heavy, thin, or ``line`` when its weight was not given."""
    kind = "line" if ln.heavy is None else ("heavy" if ln.heavy else "thin")
    return Element(kind=kind, a=list(ln.a), b=list(ln.b), path=[list(p) for p in ln.path], source=source)


def text_element(t: ExpectedText, source: str = "") -> Element:
    """An expected text as an element: its box (corners in order) and its words."""
    x0, y0, x1, y1 = t.bbox
    return Element(kind="text", a=[min(x0, x1), min(y0, y1)], b=[max(x0, x1), max(y0, y1)], text=t.text, source=source)


def elements_of(
    lines: Iterable[ExpectedLine] = (), ovals: Iterable[ExpectedOval] = (), texts: Iterable[ExpectedText] = (),
) -> list[Element]:
    """The elements of a saved diagram: its ovals, then its lines, then its texts, in their saved order."""
    return [oval_element(o) for o in ovals] + [line_element(ln) for ln in lines] + [text_element(t) for t in texts]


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

    The draft is what the pad was last given; what the person did on the pad since is taken by the
    next change (:meth:`absorb`), which then gives the pad the new draft.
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
            ExpectedLine(a=e.a, b=e.b, heavy=None if e.kind == "line" else e.kind == "heavy", path=e.path)
            for e in self.elements if not e.is_box
        ]

    def ovals(self) -> list[ExpectedOval]:
        """The expected ovals, in order (O1, O2…)."""
        return [ExpectedOval(bbox=[*e.a, *e.b]) for e in self.elements if e.is_oval]

    def texts(self) -> list[ExpectedText]:
        """The expected texts, in order (T1, T2…): each box with its words."""
        return [ExpectedText(bbox=[*e.a, *e.b], text=e.text.strip()) for e in self.elements if e.is_text]

    def expected(self) -> tuple[list[ExpectedLine], list[ExpectedOval], list[ExpectedText]]:
        """What the test case will expect of the diagram: its lines, its ovals and its texts."""
        return self.lines(), self.ovals(), self.texts()

    def picked(self) -> Element | None:
        """The element picked on the pad, if any."""
        return next((e for e in self.elements if e.uid == self.selected), None)

    def summary(self) -> str:
        """One line on the draft: which diagram, what it holds, how it is turned, whether it changed."""
        parts = [f"**{self.title or self.key}**", describe(*self.expected())]
        if self.rotation:
            parts.append(f"shown turned {self.rotation}°")
        if self.edited:
            parts.append("✏️ changed, not saved yet")
        return " · ".join(parts)

    def pad_view(self) -> View:
        """The view the pad shows: :meth:`view`, the picture on its own (not placed on a larger canvas)."""
        return replace(self.view(), left=0, top=0)

    def picture(self) -> np.ndarray:
        """The pad's picture: the diagram enlarged and turned upright, nothing drawn on it (BGR)."""
        return self.pad_view().picture(page_image(self.image))

    def pad_state(self) -> dict[str, Any]:
        """What the pad is given (with the picture's URL, added by the page): the view that maps the
        image file onto the picture, the part of the file shown (elements stay inside it), the
        diagram's box, the elements in the file's pixels, the picked one, and the version that
        :meth:`absorb` checks."""
        v = self.pad_view()
        return {
            "version": self.version(), "title": self.title or self.key, "rotation": self.rotation,
            "view": {"x": v.x, "y": v.y, "w": v.w, "h": v.h, "k": v.k, "rot": v.rot, "size": list(v.size)},
            "bounds": list(v.box), "bbox": list(self.bbox),
            "elements": [e.model_dump() for e in self.elements], "selected": self.selected, "next_uid": self.next_uid,
        }

    # ------------------------------------------------------------ changes (each returns a new draft)
    def absorb(self, value: str | dict | None) -> "Draft":
        """This draft with the elements as the pad holds them (``value``: the pad's value, JSON).

        A pad showing another diagram, or an earlier state of this one, changes nothing: its version
        is not this draft's (the browser may send the pad a moment behind). Nor does a value that
        cannot be read. The same pad read twice gives the same draft."""
        pad = _pad_value(value)
        if pad is None or pad.get("version") != self.version():
            return self
        try:
            elements = [_in_order(Element.model_validate(e)) for e in pad.get("elements") or []]
        except (ValidationError, TypeError, ValueError):
            return self
        if len({e.uid for e in elements}) != len(elements):
            return self
        uids = {e.uid for e in elements}
        selected = pad.get("selected") if pad.get("selected") in uids else None
        if elements == self.elements and selected == self.selected:
            return self
        next_uid = max(self.next_uid, int(pad.get("next_uid") or 0), 1 + max(uids, default=0))
        changed = self.changed or elements != self.elements
        return self.model_copy(update={"elements": elements, "selected": selected, "next_uid": next_uid, "changed": changed})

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
def _pad_value(value: str | dict | None) -> dict | None:
    """The pad's value as a dict (it comes as JSON text), or None when there is none or it cannot be read."""
    if isinstance(value, str):
        try:
            value = json.loads(value) if value.strip() else None
        except ValueError:
            return None
    return value if isinstance(value, dict) else None


def _in_order(e: Element) -> Element:
    """A box (an oval or a text) with its corners in order (``a`` upper left, ``b`` lower right); a
    line as it is."""
    if not e.is_box:
        return e
    x0, y0, x1, y1 = e.extent()
    return e.model_copy(update={"a": [x0, y0], "b": [x1, y1], "path": []})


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
