"""The documents of a test case: the page and the diagrams a person marked on it, each with what it is
expected to hold (its words, its EGIF, its lines, ovals and texts).

Every box and point is in the pixels of the image file itself (after its EXIF turn). The lines and
ovals can also be written as text, one per row, for the command line; the boxes are compared by
their overlap.
"""

from __future__ import annotations

import re
from typing import Iterable

from pydantic import BaseModel, Field

from ..schema import BBox


NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class ExpectedLine(BaseModel):
    """One line of a diagram as the person drew it, roughly: its two ends in the image file's pixels.

    ``heavy`` says whether it is a heavy line (a line of identity) or a thin one; ``None`` when the
    person did not say, and then either kind counts. ``path``: the line as the person drew it
    freehand, point by point from ``a`` to ``b`` (empty for a straight line). The comparison with
    the app's lines goes by the ends; the path keeps the line's shape for the pictures and the pad.
    """

    a: list[float]
    b: list[float]
    heavy: bool | None = None
    path: list[list[float]] = Field(default_factory=list)


class ExpectedOval(BaseModel):
    """One oval (a cut) of a diagram as the person drew it, roughly: the box round it, in the image
    file's pixels. Any closed shape of the app there counts (in an existential graph every closed
    curve is a cut, whatever its outline)."""

    bbox: list[float]


class ExpectedText(BaseModel):
    """One piece of writing in a diagram as the person marked it: the box round it, in the image
    file's pixels, and the words it says (empty when the person did not write them). The app's text
    there counts when their boxes overlap enough; its words are then compared with these."""

    bbox: list[float]
    text: str = ""


class ExpectedDiagram(BaseModel):
    """One diagram as the person marked it: a box on the image file, and optionally what it says."""

    label: str = ""  # D1, D2…: a diagram given to the store without one gets the next free label
    bbox: list[float]  # x0, y0, x1, y1 in the image file's pixels
    egif: str = ""  # the existential graph as EGIF, when the person wrote it
    text: str = ""  # the words of the diagram, when the person wrote them
    lines: list[ExpectedLine] = Field(default_factory=list)  # its lines, roughly, when the person drew them
    ovals: list[ExpectedOval] = Field(default_factory=list)  # its ovals (cuts), roughly, when the person drew them
    texts: list[ExpectedText] = Field(default_factory=list)  # its pieces of writing (box and words), when the person marked them


class TestCase(BaseModel):
    """A page and the diagrams a person marked on it."""

    __test__ = False  # not a pytest test class, despite the name

    name: str
    image: str  # file name inside the case folder
    width: int = 0
    height: int = 0
    diagrams: list[ExpectedDiagram] = Field(default_factory=list)
    notes: str = ""
    rotation: int = 0  # how the page is shown upright: clockwise degrees (0, 90, 180, 270); display only
    created: str = ""
    updated: str = ""

    def next_label(self) -> str:
        """The first free label D1, D2...: what a new box is called unless the person names it."""
        used = {d.label for d in self.diagrams}
        return next(f"D{i}" for i in range(1, len(used) + 2) if f"D{i}" not in used)


LINE_RE = re.compile(
    r"^\s*\(?\s*(-?[\d.]+)\s*[, ]\s*(-?[\d.]+)\s*\)?\s*(?:->|→|-|to)\s*\(?\s*(-?[\d.]+)\s*[, ]\s*(-?[\d.]+)\s*\)?\s*(heavy|thin)?\s*$",
    re.IGNORECASE,
)


def lines_text(lines: Iterable[ExpectedLine]) -> str:
    """The lines as editable text, one per row: ``x0,y0 -> x1,y1 heavy`` (or ``thin``, or nothing)."""
    rows = []
    for ln in lines:
        kind = "" if ln.heavy is None else (" heavy" if ln.heavy else " thin")
        rows.append(f"{ln.a[0]:.0f},{ln.a[1]:.0f} -> {ln.b[0]:.0f},{ln.b[1]:.0f}{kind}")
    return "\n".join(rows)


def parse_lines(text: str) -> list[ExpectedLine]:
    """The lines written as :func:`lines_text` writes them; empty rows and ``#`` comments are skipped.

    Raises ``ValueError`` naming the first row it cannot read, so the person can correct it.
    """
    out = []
    for n, row in enumerate((text or "").splitlines(), 1):
        row = row.split("#", 1)[0].strip()
        if not row:
            continue
        m = LINE_RE.match(row)
        if not m:
            raise ValueError(f"line {n} is not 'x0,y0 -> x1,y1' (optionally followed by heavy or thin): {row!r}")
        x0, y0, x1, y1 = (float(v) for v in m.groups()[:4])
        kind = (m.group(5) or "").lower()
        out.append(ExpectedLine(a=[x0, y0], b=[x1, y1], heavy=None if not kind else kind == "heavy"))
    return out


def ovals_text(ovals: Iterable[ExpectedOval]) -> str:
    """The ovals as editable text, one per row: the two corners of the box round each, ``x0,y0 -> x1,y1``."""
    return "\n".join(f"{o.bbox[0]:.0f},{o.bbox[1]:.0f} -> {o.bbox[2]:.0f},{o.bbox[3]:.0f}" for o in ovals)


def parse_ovals(text: str) -> list[ExpectedOval]:
    """The ovals written as :func:`ovals_text` writes them (two opposite corners per row, in any order).

    Raises ``ValueError`` naming the first row it cannot read.
    """
    try:
        lines = parse_lines(text)
    except ValueError as e:
        raise ValueError(str(e).replace("(optionally followed by heavy or thin)", "(two opposite corners of the oval's box)")) from None
    return [ExpectedOval(bbox=clip_box([*ln.a, *ln.b], 0, 0)) for ln in lines]


def safe_name(name: str) -> str:
    """A case name usable as a folder name: letters, digits, dot, dash and underscore only."""
    out = NAME_RE.sub("-", (name or "").strip()).strip("-.")
    if not out:
        raise ValueError("a test case needs a name")
    return out


def clip_box(bbox: Iterable[float], width: int, height: int) -> list[float]:
    """Two corners in any order as ``[x0, y0, x1, y1]``, kept inside the image."""
    x0, y0, x1, y1 = (float(v) for v in bbox)
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    W, H = (width or 10**9), (height or 10**9)
    return [round(max(0.0, x0), 1), round(max(0.0, y0), 1), round(min(float(W), x1), 1), round(min(float(H), y1), 1)]


def box_iou(a: list[float], b: list[float]) -> float:
    """Intersection over union of two ``[x0, y0, x1, y1]`` boxes."""
    return BBox.from_xyxy(*a).iou(BBox.from_xyxy(*b))


def inside_share(inner: list[float], outer: list[float]) -> float:
    """The share of ``inner``'s area that lies inside ``outer``."""
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = max(1e-9, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return ix * iy / area
