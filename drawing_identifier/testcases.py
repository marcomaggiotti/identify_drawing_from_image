"""Test cases made by a person: they mark the diagrams on a page, the app is checked against them.

A test case is a folder ``<root>/<name>/`` with the page image and ``case.json``:

    {"name": "peirce-p12", "image": "image.jpg", "width": 2400, "height": 3200,
     "diagrams": [{"label": "D1", "bbox": [x0, y0, x1, y1], "egif": "...", "text": "...",
                   "lines": [{"a": [x, y], "b": [x, y], "heavy": true}],
                   "ovals": [{"bbox": [x0, y0, x1, y1]}]}],
     "notes": "..."}

The boxes and line ends are in the pixels of the image file itself (after its EXIF turn), so a
case does not depend on how the analysis crops, scales or rotates the page. The EGIF, the text and
the lines of each diagram are optional: when given, the reading of the matching diagram is compared
too. The lines and ovals are approximate: a line of the app counts as the expected one when both
its ends lie within ``line_tolerance`` (a share of the diagram's longer side) of the expected
ends, and a shape of the app counts as an expected oval when their boxes overlap by ``oval_iou``.

Running a case analyses the page, maps every diagram the app found back onto the image file's
pixels and pairs them one-to-one with the marked diagrams by box overlap (IoU):

* ``found``: IoU of at least ``found_iou``;
* ``similar``: IoU between ``similar_iou`` and ``found_iou`` (the right place, the wrong extent);
* ``merged``: the marked diagram lies inside a diagram of the app that was already paired with
  another marked diagram (two diagrams cropped as one);
* ``missed``: nothing of the app there.

The app's diagrams left over are ``extra``. The case's score is an F1 where a similar diagram
counts half. It passes with ``min_score`` or more and no diagram missed or merged: a few extra or
slightly-off boxes are tolerated, losing one of the person's diagrams is not. Where the person
wrote the words or drew the lines or ovals of a diagram, the case also needs the words read with a
similarity of at least ``min_text_similarity``, the lines found with a score of at least
``min_line_score`` and the ovals with ``min_oval_score``; ``CaseResult.reasons`` says what made a
case fail.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from pydantic import BaseModel, Field

from .config import AppConfig, TestCasesConfig
from .schema import BBox, DiagramGraph

CASE_FILE = "case.json"
NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
MERGED_INSIDE = 0.7  # share of a marked box inside an already-paired app diagram that counts as "merged"


# ------------------------------------------------------------------ the case documents
class ExpectedLine(BaseModel):
    """One line of a diagram as the person drew it, roughly: its two ends in the image file's pixels.

    ``heavy`` says whether it is a heavy line (a line of identity) or a thin one; ``None`` when the
    person did not say, and then either kind counts.
    """

    a: list[float]
    b: list[float]
    heavy: bool | None = None


class ExpectedOval(BaseModel):
    """One oval (a cut) of a diagram as the person drew it, roughly: the box round it, in the image
    file's pixels. Any closed shape of the app there counts (in an existential graph every closed
    curve is a cut, whatever its outline)."""

    bbox: list[float]


class ExpectedDiagram(BaseModel):
    """One diagram as the person marked it: a box on the image file, and optionally what it says."""

    label: str
    bbox: list[float]  # x0, y0, x1, y1 in the image file's pixels
    egif: str = ""  # the existential graph as EGIF, when the person wrote it
    text: str = ""  # the words of the diagram, when the person wrote them
    lines: list[ExpectedLine] = Field(default_factory=list)  # its lines, roughly, when the person drew them
    ovals: list[ExpectedOval] = Field(default_factory=list)  # its ovals (cuts), roughly, when the person drew them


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


def _now() -> str:
    """The current UTC time as ISO text, for the created/updated stamps."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ the store (one folder per case)
class TestCaseStore:
    """Reads and writes the case folders under ``root``.

    A plain folder of JSON and images on purpose: cases can be committed with the code, shared, and
    edited by hand; nothing else in the app depends on them.
    """

    __test__ = False

    def __init__(self, root: str | Path):
        """Keep the root folder; it is created when the first case is saved."""
        self.root = Path(root)

    def names(self) -> list[str]:
        """Every case name, sorted."""
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if (p / CASE_FILE).is_file())

    def folder(self, name: str) -> Path:
        """The folder of one case."""
        return self.root / safe_name(name)

    def load(self, name: str) -> TestCase:
        """One case, read from its ``case.json``."""
        return TestCase.model_validate_json((self.folder(name) / CASE_FILE).read_text(encoding="utf-8"))

    def all(self) -> list[TestCase]:
        """Every case."""
        return [self.load(n) for n in self.names()]

    def image_path(self, case: TestCase) -> Path:
        """Where the case's page image is."""
        return self.folder(case.name) / case.image

    def create(self, name: str, image_path: str | Path, notes: str = "") -> TestCase:
        """A new case: copy the page into its folder and record its size. Refuses an existing name."""
        from .vision.image_utils import load_image

        name = safe_name(name)
        folder = self.folder(name)
        if (folder / CASE_FILE).exists():
            raise FileExistsError(f"test case {name!r} already exists")
        folder.mkdir(parents=True, exist_ok=True)
        src = Path(image_path)
        image = "image" + (src.suffix.lower() or ".png")
        shutil.copyfile(src, folder / image)
        h, w = load_image(str(folder / image)).shape[:2]
        case = TestCase(name=name, image=image, width=w, height=h, notes=notes, created=_now())
        return self.save(case)

    def save(self, case: TestCase) -> TestCase:
        """Write ``case.json`` (stamping ``updated``) and return the case."""
        case.updated = _now()
        folder = self.folder(case.name)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / CASE_FILE).write_text(case.model_dump_json(indent=2), encoding="utf-8")
        return case

    def delete(self, name: str) -> None:
        """Remove a case folder with its image."""
        shutil.rmtree(self.folder(name), ignore_errors=True)

    def add_diagram(
        self, name: str, bbox: Iterable[float], label: str = "", egif: str = "", text: str = "",
        lines: Iterable[ExpectedLine] = (), ovals: Iterable[ExpectedOval] = (),
    ) -> TestCase:
        """Mark one more diagram on a case (the box is put in order and clipped to the image)."""
        case = self.load(name)
        box = clip_box(bbox, case.width, case.height)
        label = (label or "").strip() or case.next_label()
        if any(d.label == label for d in case.diagrams):
            raise ValueError(f"{case.name} already has a diagram called {label}")
        case.diagrams.append(
            ExpectedDiagram(label=label, bbox=box, egif=egif.strip(), text=text.strip(), lines=list(lines), ovals=list(ovals))
        )
        return self.save(case)

    def update_diagram(
        self, name: str, label: str, egif: str | None = None, text: str | None = None,
        lines: Iterable[ExpectedLine] | None = None, ovals: Iterable[ExpectedOval] | None = None,
    ) -> TestCase:
        """Change what a marked diagram is expected to say; a value left ``None`` stays as it is."""
        case = self.load(name)
        d = self._diagram(case, label)
        if egif is not None:
            d.egif = egif.strip()
        if text is not None:
            d.text = text.strip()
        if lines is not None:
            d.lines = list(lines)
        if ovals is not None:
            d.ovals = list(ovals)
        return self.save(case)

    def add_oval(self, name: str, label: str, a: Iterable[float], b: Iterable[float]) -> TestCase:
        """Add one expected oval to a marked diagram: the box with opposite corners ``a`` and ``b``."""
        case = self.load(name)
        self._diagram(case, label).ovals.append(ExpectedOval(bbox=clip_box([*a, *b], case.width, case.height)))
        return self.save(case)

    def add_line(self, name: str, label: str, a: Iterable[float], b: Iterable[float], heavy: bool | None = None) -> TestCase:
        """Add one expected line, drawn from end ``a`` to end ``b``, to a marked diagram."""
        case = self.load(name)
        self._diagram(case, label).lines.append(ExpectedLine(a=[round(float(v), 1) for v in a], b=[round(float(v), 1) for v in b], heavy=heavy))
        return self.save(case)

    def put_diagram(
        self, name: str, bbox: Iterable[float], label: str, egif: str, text: str,
        lines: Iterable[ExpectedLine], ovals: Iterable[ExpectedOval] = (),
    ) -> tuple[TestCase, str]:
        """Mark a diagram, or replace the marked one at the same place (IoU of 0.5 or more).

        What the Diagrams tab uses: adding the same diagram of the app twice corrects the mark
        instead of making a second one. Returns the case and the label the diagram ended with.
        """
        case = self.load(name)
        box = clip_box(bbox, case.width, case.height)
        same = max(case.diagrams, key=lambda d: box_iou(d.bbox, box), default=None)
        if same is not None and box_iou(same.bbox, box) >= 0.5:
            label = (label or "").strip() or same.label
            case.diagrams.remove(same)
            self.save(case)
        case = self.add_diagram(name, box, label, egif, text, lines, ovals)
        return case, case.diagrams[-1].label

    @staticmethod
    def _diagram(case: TestCase, label: str) -> ExpectedDiagram:
        """The marked diagram called ``label``; ``ValueError`` when there is none."""
        for d in case.diagrams:
            if d.label == label:
                return d
        raise ValueError(f"{case.name} has no diagram called {label}")

    def set_rotation(self, name: str, rotation: int) -> TestCase:
        """Remember how the case's page is shown upright (clockwise degrees, rounded to a quarter turn).

        Only the pictures turn: every box and line end stays in the image file's pixels, so turning a
        case never changes what it expects."""
        case = self.load(name)
        case.rotation = quarter_turn(rotation)
        return self.save(case)

    def remove_diagram(self, name: str, label: str) -> TestCase:
        """Unmark one diagram of a case."""
        case = self.load(name)
        case.diagrams = [d for d in case.diagrams if d.label != label]
        return self.save(case)


def clip_box(bbox: Iterable[float], width: int, height: int) -> list[float]:
    """Two corners in any order as ``[x0, y0, x1, y1]``, kept inside the image."""
    x0, y0, x1, y1 = (float(v) for v in bbox)
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    W, H = (width or 10**9), (height or 10**9)
    return [round(max(0.0, x0), 1), round(max(0.0, y0), 1), round(min(float(W), x1), 1), round(min(float(H), y1), 1)]


# ------------------------------------------------------------------ what the app found
class FoundLine(BaseModel):
    """One line of the analysis, its two ends in the image file's pixels."""

    id: str
    a: list[float]
    b: list[float]
    heavy: bool = False


class FoundShape(BaseModel):
    """One closed shape of the analysis (a cut): its box in the image file's pixels and its kind."""

    id: str
    bbox: list[float]
    type: str = ""


class FoundDiagram(BaseModel):
    """One diagram of the analysis, in the image file's pixels, with its reading."""

    id: str
    bbox: list[float]
    egif: str = ""
    text: str = ""
    lines: list[FoundLine] = Field(default_factory=list)
    shapes: list[FoundShape] = Field(default_factory=list)


def found_diagrams(g: DiagramGraph, config: AppConfig | None = None) -> list[FoundDiagram]:
    """The analysis's diagrams mapped back onto the image file, each read as an existential graph.

    The analysis works on a cropped, scaled and turned copy of the page; the boxes are mapped back
    with the same transform the evaluation uses, so they compare with the person's boxes directly.
    Each diagram is interpreted on its own (its shapes, texts and lines only), as the database does.
    """
    from .db.interpret import subgraph
    from .eg import interpret_with
    from .evaluation import _ToOriginal

    to_file = _ToOriginal(g.image)
    eg_cfg = (config or AppConfig()).eg
    texts = {t.id: t for t in g.texts}
    conns = {c.id: c for c in g.connections}
    shapes = {s.id: s for s in g.shapes}
    out = []
    for d in g.diagrams:
        box = to_file.box(BBox.from_xyxy(*[float(v) for v in d["bbox"]]))
        part = subgraph(g, d.get("shape_ids", []), d.get("text_ids", []), d.get("connection_ids", []))
        try:
            egif = interpret_with(part, eg_cfg).egif
        except Exception:  # a diagram the interpreter cannot read still counts for the boxes
            egif = ""
        words = " ".join(texts[i].text for i in d.get("text_ids", []) if i in texts and texts[i].text)
        lines = [_found_line(conns[i], to_file) for i in d.get("connection_ids", []) if i in conns]
        cuts = [_found_shape(shapes[i], to_file) for i in d.get("shape_ids", []) if i in shapes and shapes[i].type.value != "scribble"]
        out.append(FoundDiagram(
            id=str(d["id"]), bbox=[round(v, 1) for v in box.xyxy], egif=egif or "", text=words,
            lines=[ln for ln in lines if ln], shapes=cuts,
        ))
    return out


def _found_shape(s, to_file) -> FoundShape:
    """A closed shape of the analysis by its box, mapped onto the image file."""
    return FoundShape(id=s.id, bbox=[round(v, 1) for v in to_file.box(s.bbox).xyxy], type=s.type.value)


def _found_line(c, to_file) -> FoundLine | None:
    """A line of the analysis by its two ends (the ends of its path), mapped onto the image file."""
    pts = list(c.path) or [ep.point for ep in c.endpoints]
    if len(pts) < 2:
        return None
    return FoundLine(id=c.id, a=list(to_file.point(pts[0])), b=list(to_file.point(pts[-1])), heavy=bool(c.heavy))


# ------------------------------------------------------------------ comparing
class DiagramResult(BaseModel):
    """How one marked diagram fared: which diagram of the app it was paired with, and how well."""

    label: str
    status: str  # found | similar | merged | missed
    found_id: str | None = None
    iou: float = 0.0
    expected_bbox: list[float]
    found_bbox: list[float] | None = None
    egif_expected: str = ""
    egif_found: str = ""
    egif_same: bool | None = None  # None when the person gave no EGIF
    egif_similarity: float | None = None
    text_expected: str = ""
    text_found: str = ""
    text_similarity: float | None = None  # 1 - character error rate, None when no text was given
    lines_expected: int = 0
    lines_matched: int = 0  # expected lines with an app line at both ends (within the tolerance)
    lines_found: int = 0  # the app's lines in the paired diagram
    lines_wrong_weight: int = 0  # matched, but heavy where the person said thin or the other way round
    lines_missing: list[int] = Field(default_factory=list)  # 1-based numbers of the expected lines not found
    line_score: float | None = None  # F1 of the lines, None when the person drew none
    ovals_expected: int = 0
    ovals_matched: int = 0  # expected ovals with a shape of the app overlapping by oval_iou or more
    ovals_found: int = 0  # the app's closed shapes in the paired diagram
    ovals_missing: list[int] = Field(default_factory=list)  # 1-based numbers of the expected ovals not found
    oval_score: float | None = None  # F1 of the ovals, None when the person drew none


class CaseResult(BaseModel):
    """The outcome of one test case."""

    name: str
    diagrams: list[DiagramResult] = Field(default_factory=list)
    extra: list[FoundDiagram] = Field(default_factory=list)  # diagrams of the app no marked diagram matched
    precision: float = 0.0
    recall: float = 0.0
    score: float = 0.0  # F1, a similar diagram counting half
    mean_iou: float = 0.0  # over the found and similar ones
    passed: bool = False
    reasons: list[str] = Field(default_factory=list)  # why the case failed, one short sentence each
    seconds: float = 0.0
    error: str = ""

    def counts(self) -> dict[str, int]:
        """How many marked diagrams ended in each status, plus the extras."""
        out = {s: 0 for s in ("found", "similar", "merged", "missed")}
        for d in self.diagrams:
            out[d.status] += 1
        out["extra"] = len(self.extra)
        return out


def box_iou(a: list[float], b: list[float]) -> float:
    """Intersection over union of two ``[x0, y0, x1, y1]`` boxes."""
    return BBox.from_xyxy(*a).iou(BBox.from_xyxy(*b))


def inside_share(inner: list[float], outer: list[float]) -> float:
    """The share of ``inner``'s area that lies inside ``outer``."""
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = max(1e-9, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return ix * iy / area


def _pairs(expected: list[ExpectedDiagram], found: list[FoundDiagram], min_iou: float) -> dict[int, tuple[int, float]]:
    """The best one-to-one pairing by IoU (Hungarian), keeping pairs with at least ``min_iou``."""
    from scipy.optimize import linear_sum_assignment

    if not expected or not found:
        return {}
    iou = np.array([[box_iou(e.bbox, f.bbox) for f in found] for e in expected])
    rows, cols = linear_sum_assignment(-iou)
    return {int(i): (int(j), float(iou[i, j])) for i, j in zip(rows, cols) if iou[i, j] >= min_iou}


def compare(case: TestCase, found: list[FoundDiagram], params: TestCasesConfig | None = None) -> CaseResult:
    """Score the app's diagrams against the diagrams the person marked (see the module docstring)."""
    from .db.consensus import canonical_egif
    from .evaluation import cer

    p = params or TestCasesConfig()
    pairs = _pairs(case.diagrams, found, p.similar_iou)
    used = {j for j, _ in pairs.values()}
    results = []
    for i, e in enumerate(case.diagrams):
        r = DiagramResult(label=e.label, status="missed", expected_bbox=e.bbox, egif_expected=e.egif, text_expected=e.text)
        if i in pairs:
            j, v = pairs[i]
            f = found[j]
            r.status = "found" if v >= p.found_iou else "similar"
            r.found_id, r.iou, r.found_bbox = f.id, round(v, 3), f.bbox
            r.egif_found, r.text_found = f.egif, f.text
        else:
            host = max((f for f in found if f.id in {found[k].id for k in used}), key=lambda f: inside_share(e.bbox, f.bbox), default=None)
            if host is not None and inside_share(e.bbox, host.bbox) >= MERGED_INSIDE:
                r.status, r.found_id, r.found_bbox = "merged", host.id, host.bbox
                r.iou = round(box_iou(e.bbox, host.bbox), 3)
        if e.egif and r.status != "missed":
            a, b = canonical_egif(e.egif), canonical_egif(r.egif_found)
            r.egif_same = bool(a) and a == b
            r.egif_similarity = round(SequenceMatcher(None, a, b).ratio(), 3)
        if e.text and r.status != "missed":
            r.text_similarity = round(max(0.0, 1.0 - cer(e.text.lower(), r.text_found.lower())), 3)
        if e.lines:
            host = next((f for f in found if f.id == r.found_id), None) if r.status != "missed" else None
            compare_lines(r, e, host.lines if host else [], p.line_tolerance)
        if e.ovals:
            host = next((f for f in found if f.id == r.found_id), None) if r.status != "missed" else None
            compare_ovals(r, e, host.shapes if host else [], p.oval_iou)
        results.append(r)
    extra = [f for j, f in enumerate(found) if j not in used]
    return _scored(case.name, results, extra, len(found), p)


def line_distance(e: ExpectedLine, f: FoundLine) -> float:
    """How far a line of the app is from an expected one: the farther of the two ends, taking the
    ends in whichever order fits better (a line has no direction)."""
    def d(p, q):
        return float(np.hypot(p[0] - q[0], p[1] - q[1]))

    return min(max(d(e.a, f.a), d(e.b, f.b)), max(d(e.a, f.b), d(e.b, f.a)))


def compare_lines(r: DiagramResult, e: ExpectedDiagram, found: list[FoundLine], tolerance: float) -> None:
    """Pair the expected lines of a diagram with the app's lines, one to one (Hungarian on the end
    distance), and fill the line counts and score of ``r``.

    A pair counts when both ends are within ``tolerance`` times the diagram's longer side (at
    least 8 px): the person draws the lines roughly, so only where they start and end matters.
    """
    from scipy.optimize import linear_sum_assignment

    side = max(e.bbox[2] - e.bbox[0], e.bbox[3] - e.bbox[1])
    limit = max(8.0, tolerance * side)
    r.lines_expected, r.lines_found = len(e.lines), len(found)
    matched: dict[int, int] = {}
    if found:
        cost = np.array([[line_distance(x, f) for f in found] for x in e.lines])
        rows, cols = linear_sum_assignment(cost)
        matched = {int(i): int(j) for i, j in zip(rows, cols) if cost[i, j] <= limit}
    r.lines_matched = len(matched)
    r.lines_missing = [i + 1 for i in range(len(e.lines)) if i not in matched]
    r.lines_wrong_weight = sum(1 for i, j in matched.items() if e.lines[i].heavy is not None and e.lines[i].heavy != found[j].heavy)
    hits = r.lines_matched - 0.5 * r.lines_wrong_weight
    precision = hits / len(found) if found else 0.0
    recall = hits / len(e.lines)
    r.line_score = round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0


def compare_ovals(r: DiagramResult, e: ExpectedDiagram, found: list[FoundShape], min_iou: float) -> None:
    """Pair the expected ovals of a diagram with the app's closed shapes, one to one (Hungarian on
    the box overlap), and fill the oval counts and score of ``r``.

    A pair counts when the boxes overlap by ``min_iou`` or more: the person draws the oval roughly
    and the app's outline is never exactly the drawn one, so only where it is and how big matters.
    """
    from scipy.optimize import linear_sum_assignment

    r.ovals_expected, r.ovals_found = len(e.ovals), len(found)
    matched: set[int] = set()
    if found:
        iou = np.array([[box_iou(o.bbox, f.bbox) for f in found] for o in e.ovals])
        rows, cols = linear_sum_assignment(-iou)
        matched = {int(i) for i, j in zip(rows, cols) if iou[i, j] >= min_iou}
    r.ovals_matched = len(matched)
    r.ovals_missing = [i + 1 for i in range(len(e.ovals)) if i not in matched]
    precision = len(matched) / len(found) if found else 0.0
    recall = len(matched) / len(e.ovals)
    r.oval_score = round(2 * precision * recall / (precision + recall), 3) if precision + recall else 0.0


def _scored(name: str, results: list[DiagramResult], extra: list[FoundDiagram], n_found: int, p: TestCasesConfig) -> CaseResult:
    """Precision, recall, F1 score (a similar diagram counts half), mean IoU and pass/fail."""
    hits = sum(1.0 if r.status == "found" else 0.5 if r.status == "similar" else 0.0 for r in results)
    precision = hits / n_found if n_found else (1.0 if not results else 0.0)
    recall = hits / len(results) if results else (1.0 if not n_found else 0.0)
    score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    ious = [r.iou for r in results if r.status in ("found", "similar")]
    reasons = _reasons(results, score, p)
    return CaseResult(
        name=name, diagrams=results, extra=extra,
        precision=round(precision, 3), recall=round(recall, 3), score=round(score, 3),
        mean_iou=round(float(np.mean(ious)), 3) if ious else 0.0,
        passed=not reasons, reasons=reasons,
    )


def _reasons(results: list[DiagramResult], score: float, p: TestCasesConfig) -> list[str]:
    """Why a case fails, one short sentence each; empty when it passes.

    The boxes come first (a missed or merged diagram, a low score); then, for each diagram the
    person described, the words read too differently and the lines not found.
    """
    out = [f"{r.label} {r.status}" for r in results if r.status in ("missed", "merged")]
    if score < p.min_score:
        out.append(f"score {score:.2f} below {p.min_score:.2f}")
    for r in results:
        if r.text_similarity is not None and r.text_similarity < p.min_text_similarity:
            out.append(f"{r.label}: words read {r.text_similarity:.2f} alike, below {p.min_text_similarity:.2f}")
        if r.line_score is not None and r.status != "missed" and r.line_score < p.min_line_score:
            out.append(f"{r.label}: lines {r.lines_matched}/{r.lines_expected} found (score {r.line_score:.2f}, below {p.min_line_score:.2f})")
        if r.oval_score is not None and r.status != "missed" and r.oval_score < p.min_oval_score:
            out.append(f"{r.label}: ovals {r.ovals_matched}/{r.ovals_expected} found (score {r.oval_score:.2f}, below {p.min_oval_score:.2f})")
    return out


# ------------------------------------------------------------------ running
def run_case(store: TestCaseStore, case: TestCase, config: AppConfig, orchestrator=None) -> tuple[CaseResult, Any]:
    """Analyse the case's page and compare; returns the result and the analysis (``None`` on error).

    An analysis that fails does not stop a run of many cases: the case fails with the error.
    """
    import time

    from .agents import Orchestrator

    t0 = time.time()
    try:
        res = (orchestrator or Orchestrator(config)).analyze(str(store.image_path(case)))
    except Exception as e:  # one broken page must not hide the other cases' results
        out = compare(case, [], config.testcases)
        out.passed, out.error = False, f"{type(e).__name__}: {e}"
        return out, None
    out = compare(case, found_diagrams(res.graph, config), config.testcases)
    out.seconds = round(time.time() - t0, 2)
    return out, res


def run_cases(store: TestCaseStore, config: AppConfig, names: Iterable[str] | None = None, progress=None) -> list[CaseResult]:
    """Run several cases (all of them by default) with one orchestrator; ``progress(i, n, name)`` is told each step."""
    from .agents import Orchestrator

    cases = [store.load(n) for n in names] if names else store.all()
    orch = Orchestrator(config)
    out = []
    for i, case in enumerate(cases):
        if progress:
            progress(i, len(cases), case.name)
        out.append(run_case(store, case, config, orch)[0])
    return out


# ------------------------------------------------------------------ reporting
STATUS_ICON = {"found": "✅", "similar": "🟡", "merged": "🟠", "missed": "❌"}


def result_markdown(r: CaseResult) -> str:
    """One case's outcome: the summary line and a table with one row per marked diagram."""
    c = r.counts()
    head = f"### {'✅ passed' if r.passed else '❌ failed'} · {r.name} · score {r.score:.2f}"
    if r.error:
        return head + f"\n\nThe analysis failed: `{r.error}`"
    lines = [
        head,
        f"{c['found']} found, {c['similar']} similar, {c['merged']} merged, {c['missed']} missed, "
        f"{c['extra']} extra · precision {r.precision:.2f} · recall {r.recall:.2f} · mean IoU {r.mean_iou:.2f}"
        + (f" · {r.seconds:.1f} s" if r.seconds else ""),
    ]
    if r.reasons:
        lines.append("\n**Why it failed:** " + "; ".join(r.reasons) + ".")
    lines += [
        "",
        "| marked | result | app's diagram | IoU | EGIF | words | lines | ovals |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for d in r.diagrams:
        lines.append(
            f"| {d.label} | {STATUS_ICON[d.status]} {d.status} | {d.found_id or '—'} | {d.iou:.2f} | {_egif_cell(d)} | "
            f"{_text_cell(d)} | {_lines_cell(d)} | {_ovals_cell(d)} |"
        )
    for f in r.extra:
        lines.append(f"| — | ➕ extra | {f.id} | — | — | — | — | — |")
    return "\n".join(lines)


def _egif_cell(d: DiagramResult) -> str:
    """The EGIF comparison of one diagram: same, how similar, or not given."""
    if d.egif_same is None:
        return "—"
    return "same" if d.egif_same else f"differs ({d.egif_similarity:.2f}): `{d.egif_found or 'nothing'}`"


def _text_cell(d: DiagramResult) -> str:
    """The text comparison of one diagram: similarity and what the app read."""
    if d.text_similarity is None:
        return "—"
    return f"{d.text_similarity:.2f}: “{d.text_found or 'nothing read'}”"


def _lines_cell(d: DiagramResult) -> str:
    """The line comparison of one diagram: how many expected lines were found, which were not,
    how many the app drew, and the weights that differ."""
    if d.line_score is None:
        return "—"
    out = f"{d.lines_matched}/{d.lines_expected} found ({d.line_score:.2f}); the app has {d.lines_found}"
    if d.lines_missing:
        out += "; missing line " + ", ".join(str(i) for i in d.lines_missing)
    if d.lines_wrong_weight:
        out += f"; {d.lines_wrong_weight} heavy/thin wrong"
    return out


def _ovals_cell(d: DiagramResult) -> str:
    """The oval comparison of one diagram: how many expected ovals were found, which were not, and
    how many closed shapes the app has there."""
    if d.oval_score is None:
        return "—"
    out = f"{d.ovals_matched}/{d.ovals_expected} found ({d.oval_score:.2f}); the app has {d.ovals_found}"
    if d.ovals_missing:
        out += "; missing oval " + ", ".join(str(i) for i in d.ovals_missing)
    return out


def summary_markdown(results: list[CaseResult]) -> str:
    """All cases at a glance: passed count, mean score, one line per case."""
    if not results:
        return "No test cases yet."
    n_pass = sum(r.passed for r in results)
    lines = [f"**{n_pass}/{len(results)} passed** · mean score {np.mean([r.score for r in results]):.2f}", ""]
    lines += [f"- {'✅' if r.passed else '❌'} **{r.name}** · score {r.score:.2f} · {_counts_text(r)}" for r in results]
    return "\n".join(lines)


def _counts_text(r: CaseResult) -> str:
    """The non-zero counts of a case, e.g. ``2 found, 1 missed``."""
    if r.error:
        return f"error: {r.error}"
    return ", ".join(f"{v} {k}" for k, v in r.counts().items() if v) or "nothing marked, nothing found"


FOCUS_SIDE = 900  # the longer side, in screen pixels, of a diagram shown zoomed in
FOCUS_MAX_ZOOM = 6.0
FOCUS_MARGIN = 0.25  # room round the zoomed diagram, as a share of its size


def quarter_turn(degrees: float | int | None) -> int:
    """A turn in degrees rounded to the nearest quarter turn: 0, 90, 180 or 270."""
    return int(round(float(degrees or 0) / 90.0) * 90) % 360


def page_view(case: TestCase) -> dict:
    """The whole page, turned upright as the case says: the view the page starts with."""
    return {"x": 0.0, "y": 0.0, "w": float(case.width), "h": float(case.height), "k": 1.0, "rot": quarter_turn(case.rotation)}


def focus_view(case: TestCase, label: str | None) -> dict:
    """The view zoomed on one marked diagram (with some room round it), so its lines and ovals can
    be drawn precisely; the whole page when there is no such diagram."""
    d = next((d for d in case.diagrams if d.label == label), None) if label else None
    if d is None:
        return page_view(case)
    return focus_box(d.bbox, case.width, case.height, case.rotation)


def focus_box(bbox: list[float], width: int, height: int, rotation: int = 0) -> dict:
    """The view of a box of a ``width`` × ``height`` page, with some room round it, enlarged so its
    longer side is about :data:`FOCUS_SIDE` screen pixels, and turned ``rotation`` degrees clockwise
    (a page scanned on its side is shown upright)."""
    x0, y0, x1, y1 = bbox
    m = max(20.0, FOCUS_MARGIN * max(x1 - x0, y1 - y0))
    # whole pixels, so the picture cut from the page and the click mapping agree exactly
    x0, y0 = float(max(0, int(np.floor(x0 - m)))), float(max(0, int(np.floor(y0 - m))))
    x1, y1 = float(min(width, int(np.ceil(x1 + m)))), float(min(height, int(np.ceil(y1 + m))))
    k = min(FOCUS_MAX_ZOOM, max(1.0, FOCUS_SIDE / max(1.0, x1 - x0, y1 - y0)))
    return {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "k": k, "rot": quarter_turn(rotation)}


def picture_size(view: dict) -> tuple[int, int]:
    """The width and height of the view's picture before it is turned (screen pixels)."""
    return max(1, int(round(view["w"] * view["k"]))), max(1, int(round(view["h"] * view["k"])))


def turn_point(rot: int, x: float, y: float, w: int, h: int) -> tuple[float, float]:
    """A pixel of a ``w`` × ``h`` picture, in the same picture turned ``rot`` degrees clockwise
    (the same pixel mapping as ``cv2.rotate``)."""
    if rot == 90:
        return h - 1 - y, x
    if rot == 180:
        return w - 1 - x, h - 1 - y
    if rot == 270:
        return y, w - 1 - x
    return x, y


def unturn_point(rot: int, x: float, y: float, w: int, h: int) -> tuple[float, float]:
    """The inverse of :func:`turn_point`: a pixel of the turned picture, in the ``w`` × ``h`` picture
    before the turn."""
    if rot == 90:
        return y, h - 1 - x
    if rot == 180:
        return w - 1 - x, h - 1 - y
    if rot == 270:
        return w - 1 - y, x
    return x, y


def turn_picture(img: np.ndarray, rot: int) -> np.ndarray:
    """A picture turned ``rot`` degrees clockwise (0, 90, 180 or 270)."""
    import cv2

    codes = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return cv2.rotate(img, codes[rot]) if rot in codes else img


def picture_of(image_bgr: np.ndarray, view: dict) -> np.ndarray:
    """The view's part of the page, enlarged and turned (BGR), with nothing drawn on it."""
    return _Canvas(image_bgr, view).img


def file_to_view(view: dict | None, x: float, y: float) -> tuple[float, float]:
    """A point of the image file on the shown picture (enlarged, then turned)."""
    if not view:
        return (float(x), float(y))
    w, h = picture_size(view)
    return turn_point(view.get("rot", 0), (x - view["x"]) * view["k"], (y - view["y"]) * view["k"], w, h)


def view_to_file(view: dict | None, x: float, y: float) -> tuple[float, float]:
    """A click on the shown picture, in the image file's pixels (the turn undone, then the zoom)."""
    if not view:
        return (round(x, 1), round(y, 1))
    w, h = picture_size(view)
    ux, uy = unturn_point(view.get("rot", 0), x, y, w, h)
    return (round(view["x"] + ux / view["k"], 1), round(view["y"] + uy / view["k"], 1))


class _Canvas:
    """The picture being drawn: the view's part of the page, enlarged and turned, and the
    file-to-picture mapping."""

    def __init__(self, image_bgr: np.ndarray, view: dict | None):
        """Cut, enlarge and turn the view's part of the page."""
        import cv2

        full = {"x": 0.0, "y": 0.0, "w": float(image_bgr.shape[1]), "h": float(image_bgr.shape[0]), "k": 1.0, "rot": 0}
        self.v = {**full, **(view or {})}
        x0, y0 = int(self.v["x"]), int(self.v["y"])
        part = image_bgr[y0 : int(np.ceil(self.v["y"] + self.v["h"])), x0 : int(np.ceil(self.v["x"] + self.v["w"]))]
        size = picture_size(self.v)
        same = part.shape[1::-1] == size
        img = part.copy() if same else cv2.resize(part, size, interpolation=cv2.INTER_CUBIC)
        self.img = turn_picture(img, self.v["rot"])
        self.w = max(2, round(max(self.img.shape[:2]) / 500))  # the pen width, by the picture's size

    def p(self, x: float, y: float) -> tuple[int, int]:
        """A point of the file in the picture."""
        px, py = file_to_view(self.v, x, y)
        return int(round(px)), int(round(py))

    def box(self, b: list[float]) -> list[int]:
        """A box of the file in the picture (its corners turned, then put in order)."""
        (ax, ay), (bx, by) = self.p(b[0], b[1]), self.p(b[2], b[3])
        return [min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)]


def draw_case(
    image_bgr: np.ndarray, case: TestCase, result: CaseResult | None = None, pending: list | None = None,
    view: dict | None = None, selection: list | None = None,
) -> np.ndarray:
    """The page (or the ``view``'s part of it, enlarged) with the marked diagrams and, after a run,
    the app's diagrams.

    The marked diagrams are green, a missed one red; paired app diagrams are blue, extra ones
    orange. Each marked diagram's expected lines and ovals are drawn over it, named (L1, L2… and
    O1, O2…, as in the drawing pad's element list), green (red when the last run did not find them);
    a heavy line is drawn thicker. ``pending`` is a first corner (or line end) clicked, drawn as a
    dot; ``selection`` a box selected for marking, in red. Without a ``view`` the whole page is
    drawn, turned upright as the case says (:func:`page_view`).
    """
    import cv2

    c = _Canvas(image_bgr, view or page_view(case))
    w = c.w
    status = {d.label: d.status for d in result.diagrams} if result else {}
    lost_lines = {d.label: set(d.lines_missing) for d in result.diagrams} if result else {}
    lost_ovals = {d.label: set(d.ovals_missing) for d in result.diagrams} if result else {}
    green, red = (0, 170, 0), (0, 0, 220)
    for d in case.diagrams:
        missed = status.get(d.label) == "missed"
        _box(c.img, c.box(d.bbox), red if missed else green, w, d.label, above=True)
        for k, ln in enumerate(d.lines, 1):
            _line(c.img, c.p(*ln.a), c.p(*ln.b), bool(ln.heavy), red if missed or k in lost_lines.get(d.label, ()) else green, w, f"L{k}")
        for k, o in enumerate(d.ovals, 1):
            _oval(c.img, c.box(o.bbox), red if missed or k in lost_ovals.get(d.label, ()) else green, w, f"O{k}")
    if result:
        for d in result.diagrams:
            if d.found_bbox and d.status in ("found", "similar"):
                _box(c.img, c.box(d.found_bbox), (220, 120, 0), w, d.found_id or "", above=False)
        for f in result.extra:
            _box(c.img, c.box(f.bbox), (0, 140, 255), w, f"{f.id} extra", above=False)
    if selection:
        x0, y0, x1, y1 = c.box(selection)
        cv2.rectangle(c.img, (x0, y0), (x1, y1), (0, 0, 255), w)
    if pending:
        cv2.circle(c.img, c.p(pending[0], pending[1]), 3 * w, (0, 0, 255), -1)
    return c.img


def _line(img: np.ndarray, a: tuple, b: tuple, heavy: bool, colour: tuple, width: int, number: str) -> None:
    """One expected line (picture points) with a dot at each end and its number by its middle."""
    import cv2

    cv2.line(img, a, b, colour, width * (2 if heavy else 1), cv2.LINE_AA)
    for p in (a, b):
        cv2.circle(img, p, 2 * width, colour, -1)
    mid = ((a[0] + b[0]) // 2 + width, (a[1] + b[1]) // 2 - 2 * width)
    cv2.putText(img, number, mid, cv2.FONT_HERSHEY_SIMPLEX, max(0.4, width / 4), colour, max(1, width // 2), cv2.LINE_AA)


def _oval(img: np.ndarray, box: list[int], colour: tuple, width: int, label: str) -> None:
    """One expected oval: the ellipse that fills the box (picture pixels), labelled at its top."""
    import cv2

    x0, y0, x1, y1 = box
    centre, axes = ((x0 + x1) // 2, (y0 + y1) // 2), (max(1, (x1 - x0) // 2), max(1, (y1 - y0) // 2))
    cv2.ellipse(img, centre, axes, 0, 0, 360, colour, width, cv2.LINE_AA)
    cv2.putText(img, label, (centre[0] - 3 * width, y0 + 5 * width), cv2.FONT_HERSHEY_SIMPLEX, max(0.4, width / 4), colour, max(1, width // 2), cv2.LINE_AA)


def _box(img: np.ndarray, box: list[int], colour: tuple, width: int, label: str, above: bool) -> None:
    """One labelled rectangle (picture pixels); the label goes above the box (marked) or inside its
    bottom (the app's)."""
    import cv2

    x0, y0, x1, y1 = box
    cv2.rectangle(img, (x0, y0), (x1, y1), colour, width)
    scale = max(0.5, width / 3)
    y = y0 - 2 * width if above and y0 > 20 * width else (y1 - 2 * width if not above else y0 + 12 * width)
    cv2.putText(img, label, (x0 + width, max(12, y)), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, max(1, width // 2 + 1), cv2.LINE_AA)


def save_results(path: str | Path, results: list[CaseResult]) -> None:
    """Write the results as JSON (for a script or a CI job to read)."""
    Path(path).write_text(json.dumps([r.model_dump() for r in results], indent=2), encoding="utf-8")


def store_for(config: AppConfig) -> TestCaseStore:
    """The store at the config's ``testcases.root``."""
    return TestCaseStore(config.testcases.root)

