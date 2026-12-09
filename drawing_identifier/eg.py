"""Peirce's existential graphs (alpha + beta) from a detected diagram.

The perception agents already find everything an existential graph is made of;
this module gives it the logical reading:

=====================  ===========================================================
detected               existential graph
=====================  ===========================================================
page outside all cuts  sheet of assertion (depth 0)
closed curve           cut = negation of what it encloses
word in an area        spot (predicate); its *hooks* are where lines touch it
(heavy) line           line of identity = one individual
joined/branching lines ligature: still one individual
outermost area reached where that individual is quantified ("something ...")
=====================  ===========================================================

Output: the graph in **EGIF** (Sowa's linear form, ISO 24707 Annex B), e.g.
``~[ (man x) ~[ (mortal x) ] ]`` for ``[*x] ...``-style quantification, the equivalent
**first-order formula** (a double cut with something in the outer area reads as
*if ... then ...*), and the **well-formedness issues** that usually mean a detection
error (overlapping cuts, unread spots, empty cuts...).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from .schema import DiagramGraph, ShapeType, TextPlacement
from .vision.geometry import as_contour, resample_polyline

CUT_TYPES = {
    ShapeType.ELLIPSE,
    ShapeType.CIRCLE,
    ShapeType.ROUNDED_RECTANGLE,
    ShapeType.RECTANGLE,
    ShapeType.POLYGON,
    ShapeType.REGION,
    ShapeType.DIAMOND,
    ShapeType.TRIANGLE,
}
SHEET = "SA"  # id of the sheet of assertion


@dataclass
class Spot:
    id: str  # text id
    area: str
    name: str  # predicate name as written
    hooks: list[str] = field(default_factory=list)  # line ids, in hook order
    read: bool = True


@dataclass
class Line:
    id: str  # L1, L2 ... (one per ligature)
    connections: list[str]
    area: str  # where it is quantified
    var: str
    spots: list[str] = field(default_factory=list)


@dataclass
class Area:
    id: str  # SA or a shape id
    depth: int
    parent: str | None
    cuts: list[str] = field(default_factory=list)
    spots: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)  # lines quantified here


@dataclass
class Issue:
    kind: str
    severity: str  # error | warning | info
    message: str
    ids: list[str] = field(default_factory=list)


@dataclass
class ExistentialGraph:
    areas: dict[str, Area]
    spots: dict[str, Spot]
    lines: dict[str, Line]
    issues: list[Issue]
    ignored_texts: list[str]
    egif: str = ""
    fol: str = ""
    reading: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "egif": self.egif,
            "fol": self.fol,
            "reading": self.reading,
            "areas": {k: asdict(v) for k, v in self.areas.items()},
            "spots": {k: asdict(v) for k, v in self.spots.items()},
            "lines": {k: asdict(v) for k, v in self.lines.items()},
            "issues": [asdict(i) for i in self.issues],
            "ignored_texts": self.ignored_texts,
        }

    def summary(self) -> str:
        cuts = len(self.areas) - 1
        errs = sum(1 for i in self.issues if i.severity == "error")
        return f"{cuts} cut(s), {len(self.spots)} spot(s), {len(self.lines)} line(s) of identity" + (f", {errs} error(s)" if errs else "")


# ------------------------------------------------------------------ helpers
class _Cuts:
    """Point -> innermost cut containing it."""

    def __init__(self, g: DiagramGraph, cut_ids: list[str]):
        self.by_id = {s.id: s for s in g.shapes}
        self.ids = sorted(cut_ids, key=lambda i: -self.by_id[i].depth)  # innermost first
        self.contours = {i: as_contour(self.by_id[i].polygon) for i in cut_ids}

    def area_of(self, p) -> str:
        for i in self.ids:
            if cv2.pointPolygonTest(self.contours[i], (float(p[0]), float(p[1])), False) > 0:
                return i
        return SHEET


def predicate_name(text: str | None) -> str:
    t = re.sub(r"\s+", " ", (text or "").strip())
    return t


def _egif_name(name: str) -> str:
    """EGIF names are identifiers; anything else is quoted."""
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        return name
    return '"' + name.replace('"', "'") + '"'


def _fol_name(name: str) -> str:
    if name.startswith("?"):
        return "UNREAD_" + name[1:]
    n = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    return n or "P"


def _union_find(n: int):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        parent[find(a)] = find(b)

    return find, union


# ------------------------------------------------------------------ interpretation
def interpret(
    g: DiagramGraph,
    line_mode: str = "auto",
    join_scale: float = 4.0,
    sheet_text: str = "attached",
    max_spot_words: int = 4,
) -> ExistentialGraph:
    """Read ``g`` (after topology) as an existential graph.

    line_mode: ``heavy`` = only heavy strokes are lines of identity (Peirce's notebooks),
    ``all`` = every connector, ``auto`` = heavy ones when there are any.
    sheet_text: text on the sheet (outside every cut) is a spot only when ``attached`` to a
    line of identity or written near a cut (otherwise it is prose); ``all`` keeps every text.
    """
    sw = float(g.image.stroke_width or 3.0)
    issues: list[Issue] = []
    by_id = {s.id: s for s in g.shapes}

    # ---- cuts and areas
    cut_ids = [s.id for s in g.shapes if s.type in CUT_TYPES and not s.crossed_out and len(s.polygon) >= 3]
    cut_set = set(cut_ids)

    def cut_parent(sid: str) -> str:
        p = by_id[sid].parent_id
        while p and p not in cut_set:
            p = by_id[p].parent_id if p in by_id else None
        return p or SHEET

    areas: dict[str, Area] = {SHEET: Area(SHEET, 0, None)}
    for sid in sorted(cut_ids, key=lambda i: by_id[i].depth):
        par = cut_parent(sid)
        areas[sid] = Area(sid, areas[par].depth + 1 if par in areas else 1, par)
    for sid in cut_ids:
        areas[areas[sid].parent].cuts.append(sid)
    finder = _Cuts(g, cut_ids)
    for s in g.shapes:
        if s.type == ShapeType.SCRIBBLE or s.crossed_out:
            issues.append(Issue("erased", "info", f"{s.id} is scribbled / crossed out: left out of the graph", [s.id]))
    for r in g.relations:
        if r.type.value == "overlaps" and r.subject in cut_set and r.object in cut_set:
            issues.append(Issue("cuts_overlap", "error", f"cuts {r.subject} and {r.object} overlap: cuts must nest or be apart (probably a missed or merged outline)", [r.subject, r.object]))

    # ---- lines of identity and ligatures
    conns = list(g.connections)
    if line_mode == "heavy" or (line_mode == "auto" and any(c.heavy for c in conns)):
        conns = [c for c in conns if c.heavy]
    find, union = _union_find(len(conns))
    tol = join_scale * sw
    dense = [resample_polyline(c.path, max(2.0, sw)) if len(c.path) >= 2 else np.array([ep.point for ep in c.endpoints], float).reshape(-1, 2) for c in conns]
    for i, c in enumerate(conns):
        for ep in c.endpoints:
            if ep.text_id:
                continue  # an end on a spot is a hook, not a junction
            p = np.asarray(ep.point, float)
            for j in range(len(conns)):
                if j != i and len(dense[j]) and float(np.min(np.hypot(*(dense[j] - p).T))) <= tol:
                    union(i, j)  # end meets another line (or its end): a branch of one ligature
    groups: dict[int, list[int]] = {}
    for i in range(len(conns)):
        groups.setdefault(find(i), []).append(i)

    # ---- spots (texts that belong to the graph)
    attached_texts = {ep.text_id for c in conns for ep in c.endpoints if ep.text_id}
    spots: dict[str, Spot] = {}
    ignored: list[str] = []
    for t in g.texts:
        if t.crossed_out:
            ignored.append(t.id)
            continue
        area = t.inside_shape_id if t.inside_shape_id in cut_set else (finder.area_of(t.bbox.center) if cut_ids else SHEET)
        if area == SHEET and sheet_text != "all" and t.id not in attached_texts and not (set(t.near_shape_ids) & cut_set):
            ignored.append(t.id)  # prose around the figure
            continue
        if area == SHEET and t.id not in attached_texts and len((t.text or "").split()) > max_spot_words:
            ignored.append(t.id)  # a sentence beside the figure, not a predicate
            continue
        if t.placement == TextPlacement.ON_LINE and t.id not in attached_texts:
            ignored.append(t.id)
            continue
        name = predicate_name(t.text)
        spots[t.id] = Spot(t.id, area, name or f"?{t.id}", read=bool(name))
        areas[area].spots.append(t.id)
        if not name:
            issues.append(Issue("unread_spot", "warning", f"spot {t.id} has no reading yet (run text reading / correct it)", [t.id]))

    # ---- quantification area of every line + hooks
    def ancestors(a: str) -> list[str]:
        out = [a]
        while areas[out[-1]].parent:
            out.append(areas[out[-1]].parent)
        return out

    lines: dict[str, Line] = {}
    hooks: dict[str, list[tuple[float, float, str]]] = {sid: [] for sid in spots}
    for n, (_, idx) in enumerate(sorted(groups.items(), key=lambda kv: min(conns[i].bbox.x for i in kv[1])), 1):
        lid = f"L{n}"
        touched: list[str] = []
        for i in idx:
            pts = list(dense[i]) + [ep.point for ep in conns[i].endpoints]
            for p in pts[:: max(1, len(pts) // 60)] + [ep.point for ep in conns[i].endpoints]:
                a = finder.area_of(p) if cut_ids else SHEET
                if a not in touched:
                    touched.append(a)
            for ep in conns[i].endpoints:
                if ep.text_id in spots:
                    hooks[ep.text_id].append((ep.point[0], ep.point[1], lid))
                    # the spot's own area counts as touched, even if the end stops short of it
                    if spots[ep.text_id].area not in touched:
                        touched.append(spots[ep.text_id].area)
        # outermost area every part of the ligature lies in = lowest common ancestor
        chains = [ancestors(a) for a in touched] or [[SHEET]]
        common = [a for a in chains[0] if all(a in ch for ch in chains[1:])]
        area = common[0] if common else SHEET
        lines[lid] = Line(lid, [conns[i].id for i in idx], area, "")
        areas[area].lines.append(lid)
        free_ends = [ep for i in idx for ep in conns[i].endpoints if not ep.text_id and ep.attachment == "free"]
        if not any(ep.text_id for i in idx for ep in conns[i].endpoints):
            issues.append(Issue("bare_line", "info", f"{lid} touches no spot: it only asserts that something exists", [conns[i].id for i in idx]))
        elif len(free_ends) > 1:
            issues.append(Issue("loose_ends", "info", f"{lid} has {len(free_ends)} loose ends (a missed spot or a broken line?)", [conns[i].id for i in idx]))
    for sid, hs in hooks.items():
        # Peirce's hooks: read the attachment points left to right around the word
        cx = g.text(sid).bbox.center[0]
        # a line may fill two hooks of one spot ("x loves x"), so duplicates are kept
        seen = [lid for _, _, lid in sorted(hs, key=lambda h: (h[0] - cx, h[1]))]
        spots[sid].hooks = seen
        for lid in dict.fromkeys(seen):
            lines[lid].spots.append(sid)

    crossed = set().union(*[_areas_crossed(ln, conns, finder) for ln in lines.values()]) if lines else set()
    for aid, a in areas.items():
        if aid != SHEET and not (a.cuts or a.spots or a.lines) and aid not in crossed:
            issues.append(Issue("empty_cut", "warning", f"cut {aid} is empty: it asserts a falsehood (often a missed word inside it)", [aid]))

    _name_vars(areas, lines)
    eg = ExistentialGraph(areas, spots, lines, issues, ignored)
    eg.egif = to_egif(eg)
    eg.fol = to_fol(eg)
    eg.reading = eg.fol
    return eg


def _areas_crossed(line: Line, conns, finder) -> set[str]:
    out = set()
    for c in conns:
        if c.id in line.connections:
            for p in c.path[:: max(1, len(c.path) // 30)] or [ep.point for ep in c.endpoints]:
                out.add(finder.area_of(p))
    return out


def _name_vars(areas: dict[str, Area], lines: dict[str, Line]) -> None:
    pool = list("xyzuvw") + [f"x{i}" for i in range(1, 200)]
    order: list[str] = []

    def walk(aid: str):
        order.extend(areas[aid].lines)
        for c in areas[aid].cuts:
            walk(c)

    walk(SHEET)
    for v, lid in zip(pool, order):
        lines[lid].var = v


# ------------------------------------------------------------------ EGIF
def to_egif(eg: ExistentialGraph) -> str:
    def area(aid: str) -> str:
        a = eg.areas[aid]
        parts = [f"[*{eg.lines[lid].var}]" for lid in a.lines]
        for sid in a.spots:
            s = eg.spots[sid]
            args = " ".join(eg.lines[lid].var for lid in s.hooks)
            parts.append(f"({_egif_name(s.name)}{(' ' + args) if args else ''})")
        for cid in a.cuts:
            parts.append(f"~[{(' ' + area(cid) + ' ') if _nonempty(eg, cid) else ''}]")
        return " ".join(parts)

    return area(SHEET)


def _nonempty(eg: ExistentialGraph, aid: str) -> bool:
    a = eg.areas[aid]
    return bool(a.lines or a.spots or a.cuts)


# ------------------------------------------------------------------ first-order logic
def to_fol(eg: ExistentialGraph) -> str:
    """Existential graph -> first-order formula, with scrolls read as implications."""

    def atoms(aid: str) -> list[str]:
        out = []
        for sid in eg.areas[aid].spots:
            s = eg.spots[sid]
            args = ", ".join(eg.lines[lid].var for lid in s.hooks)
            name = _fol_name(s.name)
            if not args and re.fullmatch(r"[xyzuvw]\d*", name):
                name = f"'{name}'"  # a word that looks like a variable
            out.append(f"{name}({args})" if args else name)
        return out

    def conj(items: list[str]) -> str:
        items = [i for i in items if i != "⊤"]
        if not items:
            return "⊤"
        return items[0] if len(items) == 1 else " ∧ ".join(_paren(i) for i in items)

    def body(aid: str) -> str:
        """The area's content without its own quantifiers."""
        return conj(atoms(aid) + [neg(c) for c in eg.areas[aid].cuts])

    def exists(aid: str, inner: str) -> str:
        vs = [eg.lines[lid].var for lid in eg.areas[aid].lines]
        if not vs:
            return inner
        return "∃" + " ∃".join(vs) + " " + _paren(inner)

    def neg(cid: str) -> str:
        a = eg.areas[cid]
        # scroll: ~[ A ~[ B ] ] with exactly one inner cut  ==  ∀(A -> ∃B)
        if len(a.cuts) == 1 and (a.spots or a.lines):
            inner = a.cuts[0]
            ante = conj(atoms(cid))
            cons = exists(inner, body(inner))
            vs = [eg.lines[lid].var for lid in a.lines]
            imp = f"{_paren(ante)} → {_paren(cons)}"
            return ("∀" + " ∀".join(vs) + " " + f"({imp})") if vs else f"({imp})"
        if not _nonempty(eg, cid):
            return "⊥"
        return "¬" + _paren(exists(cid, body(cid)), always=True)

    return exists(SHEET, body(SHEET))


def _paren(s: str, always: bool = False) -> str:
    core = s.lstrip("¬")
    if core.startswith("(") and _balanced_outer(core):
        return s  # already one unit
    if always or any(op in s for op in (" ∧ ", " → ", " ∨ ")):
        return f"({s})"
    return s


def _balanced_outer(s: str) -> bool:
    depth = 0
    for i, ch in enumerate(s):
        depth += ch == "("
        depth -= ch == ")"
        if depth == 0 and i < len(s) - 1:
            return False
    return depth == 0


def describe(eg: ExistentialGraph) -> str:
    """Markdown block for reports."""
    lines = ["## Existential graph", "", f"*{eg.summary()}*", "", "EGIF:", "", "```", eg.egif or "(empty sheet)", "```", "", "First-order logic:", "", "```", eg.fol, "```"]
    if eg.issues:
        lines += ["", "Issues:", ""] + [f"* **{i.severity}** {i.kind}: {i.message}" for i in eg.issues]
    return "\n".join(lines)
