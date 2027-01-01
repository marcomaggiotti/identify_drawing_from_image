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

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict form of the reading (EGIF, logic formula, areas, spots, lines, issues) for the JSON output."""
        return {
            "egif": self.egif,
            "fol": self.fol,
            "areas": {k: asdict(v) for k, v in self.areas.items()},
            "spots": {k: asdict(v) for k, v in self.spots.items()},
            "lines": {k: asdict(v) for k, v in self.lines.items()},
            "issues": [asdict(i) for i in self.issues],
            "ignored_texts": self.ignored_texts,
        }

    def egif_file(self) -> str:
        return egif_file(self.egif, self.fol)

    def summary(self) -> str:
        """One-line count of cuts, spots and lines of identity, plus the number of errors when there are any."""
        cuts = len(self.areas) - 1
        errs = sum(1 for i in self.issues if i.severity == "error")
        return f"{cuts} cut(s), {len(self.spots)} spot(s), {len(self.lines)} line(s) of identity" + (f", {errs} error(s)" if errs else "")


# ------------------------------------------------------------------ helpers
class _Cuts:
    """Point -> innermost cut containing it."""

    def __init__(self, g: DiagramGraph, cut_ids: list[str]):
        """Index the cut shapes and order them innermost first, so the first cut containing a point is the
        deepest area it lies in."""
        self.by_id = {s.id: s for s in g.shapes}
        self.ids = sorted(cut_ids, key=lambda i: -self.by_id[i].depth)  # innermost first
        self.contours = {i: as_contour(self.by_id[i].polygon) for i in cut_ids}

    def area_of(self, p) -> str:
        """Id of the innermost cut that contains point ``p``, or the sheet of assertion when no cut does."""
        for i in self.ids:
            if cv2.pointPolygonTest(self.contours[i], (float(p[0]), float(p[1])), False) > 0:
                return i
        return SHEET


def predicate_name(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _egif_name(name: str) -> str:
    """EGIF names are identifiers; anything else is quoted."""
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        return name
    return '"' + name.replace('"', "'") + '"'


def _fol_name(name: str) -> str:
    """A predicate name usable in first-order logic: letters, digits and underscores."""
    if name.startswith("?"):
        return "UNREAD_" + name[1:]
    n = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    return n or "P"


def _union_find(n: int):
    """``find`` and ``union`` functions over the items 0..n-1 (disjoint sets with path halving)."""
    parent = list(range(n))

    def find(a):
        """The representative of ``a``'s set."""
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        """Merge the sets of ``a`` and ``b``."""
        parent[find(a)] = find(b)

    return find, union


def egif_file(egif: str, fol: str) -> str:
    """Content of a ``.egif`` file: the graph, then its first-order reading as a comment."""
    return f"{egif}\n# {fol}\n"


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
    join_scale: line ends this many stroke widths from another line belong to the same ligature.
    sheet_text: text on the sheet (outside every cut) is a spot only when ``attached`` to a
    line of identity or written near a cut (otherwise it is prose); ``all`` keeps every text.
    max_spot_words: longer free text on the sheet is prose, not a predicate.
    """
    return _Reader(g, line_mode, join_scale, sheet_text, max_spot_words).read()


def interpret_with(g: DiagramGraph, cfg: Any) -> ExistentialGraph:
    """:func:`interpret` with the settings of an ``EGConfig`` (the ``eg:`` config section)."""
    return interpret(g, cfg.line_mode, cfg.join_scale, cfg.sheet_text, cfg.max_spot_words)


def diagram_egif(g: DiagramGraph, d: dict, cfg: Any = None) -> str:
    """Diagram ``d`` of the page graph read on its own (its shapes, texts and lines only) as EGIF.

    Empty when the interpreter cannot read it: callers show or store the diagram anyway (its boxes,
    words and lines still count), so a failure here is defined away instead of raised.
    ``cfg``: an ``EGConfig``; the default settings when None."""
    if cfg is None:
        from .config import EGConfig

        cfg = EGConfig()
    try:
        return interpret_with(g.diagram_part(d), cfg).egif or ""
    except Exception:
        return ""


class _Reader:
    """One interpretation, step by step: areas -> ligatures -> spots -> lines -> checks."""

    def __init__(self, g: DiagramGraph, line_mode: str, join_scale: float, sheet_text: str, max_spot_words: int):
        """Keep the settings (see :func:`interpret`); nothing is read yet."""
        self.g = g
        self.line_mode = line_mode
        self.tol = join_scale * float(g.image.stroke_width or 3.0)
        self.sheet_text = sheet_text
        self.max_spot_words = max_spot_words
        self.issues: list[Issue] = []
        self.areas: dict[str, Area] = {}
        self.spots: dict[str, Spot] = {}
        self.lines: dict[str, Line] = {}
        self.ignored: list[str] = []
        self.touched: dict[str, list[str]] = {}  # line id -> areas it passes through

    def read(self) -> ExistentialGraph:
        """Run the steps in order and write the result as EGIF and first-order logic."""
        self._areas()
        ligatures = self._ligatures()
        self._spots({ep.text_id for lig in ligatures for c in lig for ep in c.endpoints if ep.text_id})
        self._lines(ligatures)
        self._empty_cuts()
        _name_vars(self.areas, self.lines)
        eg = ExistentialGraph(self.areas, self.spots, self.lines, self.issues, self.ignored)
        eg.egif, eg.fol = to_egif(eg), to_fol(eg)
        return eg

    def issue(self, kind: str, severity: str, message: str, ids: list[str]) -> None:
        """Record a problem found while reading (``info``, ``warning`` or ``error``)."""
        self.issues.append(Issue(kind, severity, message, ids))

    # ---- 1. cuts nest into areas; the sheet of assertion is the root
    def _areas(self) -> None:
        """Turn the uncrossed closed outlines into nested cuts; flag erased shapes and overlapping cuts."""
        cuts = [s.id for s in self.g.shapes if s.type in CUT_TYPES and not s.crossed_out and len(s.polygon) >= 3]
        self.cut_set = set(cuts)
        self.areas = self._nested(cuts)
        self.finder = _Cuts(self.g, cuts)
        self._note_erased()
        self._note_overlapping_cuts()

    def _nested(self, cuts: list[str]) -> dict[str, Area]:
        """The sheet and the cuts as areas, each cut in the nearest cut round it (a shape round it
        that is not a cut, such as a scribble, is passed over)."""
        by_id = {s.id: s for s in self.g.shapes}

        def enclosing_cut(sid: str) -> str:
            """The nearest cut around shape ``sid`` (the sheet when none)."""
            p = by_id[sid].parent_id
            while p and p not in self.cut_set:  # skip non-cut containers (scribbles...)
                p = by_id[p].parent_id if p in by_id else None
            return p or SHEET

        areas = {SHEET: Area(SHEET, 0, None)}
        for sid in sorted(cuts, key=lambda i: by_id[i].depth):
            parent = enclosing_cut(sid)
            areas[sid] = Area(sid, areas[parent].depth + 1 if parent in areas else 1, parent)
        for sid in cuts:
            areas[areas[sid].parent].cuts.append(sid)
        return areas

    def _note_erased(self) -> None:
        """Note the scribbled and crossed-out shapes: they are left out of the graph."""
        for s in self.g.shapes:
            if s.type == ShapeType.SCRIBBLE or s.crossed_out:
                self.issue("erased", "info", f"{s.id} is scribbled / crossed out: left out of the graph", [s.id])

    def _note_overlapping_cuts(self) -> None:
        """Note the cuts that overlap: cuts must nest or be apart."""
        for r in self.g.relations:
            if r.type.value == "overlaps" and r.subject in self.cut_set and r.object in self.cut_set:
                self.issue("cuts_overlap", "error", f"cuts {r.subject} and {r.object} overlap: cuts must nest or be apart (probably a missed or merged outline)", [r.subject, r.object])

    def area_of(self, p) -> str:
        """The innermost cut containing point ``p`` (the sheet when none)."""
        return self.finder.area_of(p) if self.cut_set else SHEET

    # ---- 2. lines of identity; lines whose ends meet another line form one ligature
    def _ligatures(self) -> list[list]:
        """Group the lines of identity into ligatures: lines whose free ends meet another line.

        Heavy strokes only when ``line_mode`` says so; ligatures are ordered left to right."""
        conns = self._identity_lines()
        step = max(2.0, float(self.g.image.stroke_width or 3.0))
        self.samples = {c.id: _sampled(c, step) for c in conns}
        find, union = _union_find(len(conns))
        for i in range(len(conns)):
            for j in self._met_by_ends(i, conns):
                union(i, j)
        groups: dict[int, list] = {}
        for i, c in enumerate(conns):
            groups.setdefault(find(i), []).append(c)
        return sorted(groups.values(), key=lambda lig: min(c.bbox.x for c in lig))

    def _identity_lines(self) -> list:
        """The lines that can be lines of identity: only the heavy ones when ``line_mode`` is
        ``heavy``, or ``auto`` on a page with heavy lines; else every line."""
        conns = list(self.g.connections)
        if self.line_mode == "heavy" or (self.line_mode == "auto" and any(c.heavy for c in conns)):
            return [c for c in conns if c.heavy]
        return conns

    def _met_by_ends(self, i: int, conns: list) -> list[int]:
        """The other lines (their indices in ``conns``) that a free end of line ``i`` meets, within
        the join tolerance. An end on a spot is a hook, not a junction."""
        met = []
        for ep in conns[i].endpoints:
            if ep.text_id:
                continue
            p = np.asarray(ep.point, float)
            met += [j for j, other in enumerate(conns) if j != i and self._reaches(p, other)]
        return met

    def _reaches(self, p: np.ndarray, line) -> bool:
        """Whether the point ``p`` is within the join tolerance of ``line``."""
        pts = self.samples[line.id]
        return bool(len(pts)) and float(np.min(np.hypot(*(pts - p).T))) <= self.tol

    # ---- 3. spots: the texts that belong to the graph
    def _spots(self, attached: set[str]) -> None:
        """Make each text that belongs to the graph a spot (predicate) in its area; the rest is ignored."""
        for t in self.g.texts:
            area = t.inside_shape_id if t.inside_shape_id in self.cut_set else self.area_of(t.bbox.center)
            if not self._is_spot(t, area, t.id in attached):
                self.ignored.append(t.id)
                continue
            name = predicate_name(t.text)
            self.spots[t.id] = Spot(t.id, area, name or f"?{t.id}", read=bool(name))
            self.areas[area].spots.append(t.id)
            if not name:
                self.issue("unread_spot", "warning", f"spot {t.id} has no reading yet (run text reading / correct it)", [t.id])

    def _is_spot(self, t, area: str, attached: bool) -> bool:
        """Whether a text is a predicate: not crossed out, not a line label, and inside a cut,
        on a line, or (by ``sheet_text``) short and near a cut. Text from the text channel (the
        prose the ``separate`` step set aside) is never part of a graph."""
        if t.crossed_out or t.attributes.get("channel") == "text":
            return False
        if t.placement == TextPlacement.ON_LINE and not attached:
            return False  # a label written along a line
        if area != SHEET or attached:
            return True
        if len((t.text or "").split()) > self.max_spot_words:
            return False  # a sentence beside the figure, not a predicate
        return self.sheet_text == "all" or bool(set(t.near_shape_ids) & self.cut_set)

    # ---- 4. each ligature: where it is quantified, which hooks it fills
    def _lines(self, ligatures: list[list]) -> None:
        """Make each ligature a line of identity in its outermost area and fill the spots' hooks."""
        hooks: dict[str, list[tuple[float, float, str]]] = {sid: [] for sid in self.spots}
        for n, lig in enumerate(ligatures, 1):
            self._line(f"L{n}", lig, hooks)
        self._fill_hooks(hooks)

    def _line(self, lid: str, lig: list, hooks: dict[str, list[tuple[float, float, str]]]) -> None:
        """The ligature ``lig`` as the line of identity ``lid``, in the outermost of the areas it
        passes through; its ends on spots are added to ``hooks``."""
        touched: list[str] = []
        for c in lig:
            pts = list(self.samples[c.id])
            for p in pts[:: max(1, len(pts) // 60)] + [ep.point for ep in c.endpoints]:
                touched.append(self.area_of(p))
            for ep in c.endpoints:
                if ep.text_id in self.spots:
                    hooks[ep.text_id].append((ep.point[0], ep.point[1], lid))
                    touched.append(self.spots[ep.text_id].area)  # even if the end stops short of the word
        self.touched[lid] = list(dict.fromkeys(touched))
        area = self._outermost(self.touched[lid])
        self.lines[lid] = Line(lid, [c.id for c in lig], area, "")
        self.areas[area].lines.append(lid)
        self._check_ends(lid, lig)

    def _fill_hooks(self, hooks: dict[str, list[tuple[float, float, str]]]) -> None:
        """Fill each spot's hooks with the lines that end on it, and note the spots on each line.

        Peirce's hooks are read left to right around the word; one line may fill two hooks of the
        same spot ("x loves x"), so repeats are kept."""
        for sid, hs in hooks.items():
            cx = self.g.text(sid).bbox.center[0]
            self.spots[sid].hooks = [lid for _, _, lid in sorted(hs, key=lambda h: (h[0] - cx, h[1]))]
            for lid in dict.fromkeys(self.spots[sid].hooks):
                self.lines[lid].spots.append(sid)

    def _outermost(self, touched: list[str]) -> str:
        """Lowest common ancestor of the areas a ligature reaches = where it is quantified."""

        def chain(a: str) -> list[str]:
            """Area ``a`` and every area round it, out to the sheet."""
            out = [a]
            while self.areas[out[-1]].parent:
                out.append(self.areas[out[-1]].parent)
            return out

        chains = [chain(a) for a in touched] or [[SHEET]]
        common = [a for a in chains[0] if all(a in ch for ch in chains[1:])]
        return common[0] if common else SHEET

    def _check_ends(self, lid: str, lig: list) -> None:
        """Note a line that touches no spot, or has several loose ends."""
        ids = [c.id for c in lig]
        ends = [ep for c in lig for ep in c.endpoints]
        loose = [ep for ep in ends if not ep.text_id and ep.attachment == "free"]
        if not any(ep.text_id for ep in ends):
            self.issue("bare_line", "info", f"{lid} touches no spot: it only asserts that something exists", ids)
        elif len(loose) > 1:
            self.issue("loose_ends", "info", f"{lid} has {len(loose)} loose ends (a missed spot or a broken line?)", ids)

    # ---- 5. an empty cut asserts a falsehood: usually a word inside it was missed
    def _empty_cuts(self) -> None:
        """Warn about cuts with nothing in them and no line crossing them."""
        crossed = {a for areas in self.touched.values() for a in areas}
        for aid, a in self.areas.items():
            if aid != SHEET and not (a.cuts or a.spots or a.lines) and aid not in crossed:
                self.issue("empty_cut", "warning", f"cut {aid} is empty: it asserts a falsehood (often a missed word inside it)", [aid])


def _sampled(c, step: float) -> np.ndarray:
    """A line's path as points about ``step`` apart; its ends when it has no path."""
    if len(c.path) >= 2:
        return resample_polyline(c.path, step)
    return np.array([ep.point for ep in c.endpoints], float).reshape(-1, 2)


def _name_vars(areas: dict[str, Area], lines: dict[str, Line]) -> None:
    """Name the lines x, y, z, ... in reading order: the sheet first, then each cut depth first."""
    pool = list("xyzuvw") + [f"x{i}" for i in range(1, 200)]
    order: list[str] = []

    def walk(aid: str):
        """Add the area's lines, then those of its cuts."""
        order.extend(areas[aid].lines)
        for c in areas[aid].cuts:
            walk(c)

    walk(SHEET)
    for v, lid in zip(pool, order):
        lines[lid].var = v


# ------------------------------------------------------------------ EGIF
def to_egif(eg: ExistentialGraph) -> str:
    """The graph in EGIF (Existential Graph Interchange Format), e.g. ``[*x] (man x) ~[ (mortal x) ]``."""

    def area(aid: str) -> str:
        """An area's lines, spots and cuts, the cuts written recursively."""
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
    """Whether the area holds any line, spot or cut."""
    a = eg.areas[aid]
    return bool(a.lines or a.spots or a.cuts)


# ------------------------------------------------------------------ first-order logic
def to_fol(eg: ExistentialGraph) -> str:
    """Existential graph -> first-order formula, with scrolls read as implications."""
    return _FolWriter(eg).formula()


class _FolWriter:
    """Writes an existential graph as first-order logic, area by area from the sheet inwards.

    The sheet's lines are quantified existentially; a cut is a negation; a scroll
    (a cut holding exactly one cut, with something beside it) is an implication.
    """

    def __init__(self, eg: ExistentialGraph):
        """Write the formula of ``eg``."""
        self.eg = eg

    def formula(self) -> str:
        """The whole graph: the sheet's content under its existential quantifiers."""
        return self._exists(SHEET, self._body(SHEET))

    def _vars(self, aid: str) -> list[str]:
        """The variables of the lines quantified in this area."""
        return [self.eg.lines[lid].var for lid in self.eg.areas[aid].lines]

    def _atoms(self, aid: str) -> list[str]:
        """The area's spots as atoms, e.g. ``loves(x, y)``; a bare word that looks like a variable is quoted."""
        out = []
        for sid in self.eg.areas[aid].spots:
            s = self.eg.spots[sid]
            args = ", ".join(self.eg.lines[lid].var for lid in s.hooks)
            name = _fol_name(s.name)
            if not args and re.fullmatch(r"[xyzuvw]\d*", name):
                name = f"'{name}'"  # a word that looks like a variable
            out.append(f"{name}({args})" if args else name)
        return out

    @staticmethod
    def _conj(items: list[str]) -> str:
        """The conjunction of the items (``⊤`` when there are none)."""
        items = [i for i in items if i != "⊤"]
        if not items:
            return "⊤"
        return items[0] if len(items) == 1 else " ∧ ".join(_paren(i) for i in items)

    def _body(self, aid: str) -> str:
        """The area's content without its own quantifiers."""
        return self._conj(self._atoms(aid) + [self._neg(c) for c in self.eg.areas[aid].cuts])

    def _exists(self, aid: str, inner: str) -> str:
        """``inner`` under the existential quantifiers of the area's lines."""
        vs = self._vars(aid)
        if not vs:
            return inner
        return "∃" + " ∃".join(vs) + " " + _paren(inner)

    def _neg(self, cid: str) -> str:
        """A cut: a scroll as an implication, an empty cut as ``⊥``, otherwise a negation."""
        a = self.eg.areas[cid]
        if len(a.cuts) == 1 and (a.spots or a.lines):
            return self._scroll(cid)
        if not _nonempty(self.eg, cid):
            return "⊥"
        return "¬" + _paren(self._exists(cid, self._body(cid)), always=True)

    def _scroll(self, cid: str) -> str:
        """``~[ A ~[ B ] ]`` with exactly one inner cut, read as ``∀(A → ∃B)``."""
        inner = self.eg.areas[cid].cuts[0]
        ante = self._conj(self._atoms(cid))
        cons = self._exists(inner, self._body(inner))
        vs = self._vars(cid)
        imp = f"{_paren(ante)} → {_paren(cons)}"
        return ("∀" + " ∀".join(vs) + " " + f"({imp})") if vs else f"({imp})"


def _paren(s: str, always: bool = False) -> str:
    """``s`` in parentheses when it is a compound formula (or ``always``), unless it already is one unit."""
    core = s.lstrip("¬")
    if core.startswith("(") and _balanced_outer(core):
        return s  # already one unit
    if always or any(op in s for op in (" ∧ ", " → ", " ∨ ")):
        return f"({s})"
    return s


def _balanced_outer(s: str) -> bool:
    """Whether the first parenthesis of ``s`` closes at its very end."""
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
