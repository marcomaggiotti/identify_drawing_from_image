"""Graph exports: Graphviz DOT (nested clusters), Mermaid flowchart and a plain-English description."""

from __future__ import annotations

from ..schema import DiagramGraph, RelationType, TextPlacement


def _q(s: str) -> str:
    """``s`` escaped for a double-quoted DOT string."""
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _texts_by_shape(g: DiagramGraph) -> dict[str | None, list]:
    """Texts grouped by the shape they are inside (``None``: on the sheet)."""
    out: dict[str | None, list] = {}
    for t in g.texts:
        out.setdefault(t.inside_shape_id, []).append(t)
    return out


def to_dot(g: DiagramGraph) -> str:
    """Graphviz DOT: each shape a nested cluster holding its texts; connections as edges."""
    lines = ["digraph drawing {", "  compound=true; rankdir=LR; node [fontname=Helvetica];"]
    texts_by_shape = _texts_by_shape(g)

    def emit(sid: str | None, indent: str):
        """The texts and child clusters of shape ``sid``, recursively."""
        for t in texts_by_shape.get(sid, []):
            label = t.text or t.id
            style = ' fontcolor="gray40" style="dashed"' if t.crossed_out else ""
            lines.append(f'{indent}{t.id} [label="{_q(label)}" shape=plaintext{style}];')
        for s in g.children(sid):
            lines.append(f"{indent}subgraph cluster_{s.id} {{")
            lines.append(f'{indent}  label="{s.id} ({s.type.value})"; style=rounded;')
            lines.append(f'{indent}  {s.id} [label="" shape=point width=0.05];')
            emit(s.id, indent + "  ")
            lines.append(f"{indent}}}")

    emit(None, "  ")
    for c in g.connections:
        ids = c.attached_ids()
        attr = ' penwidth=3' if c.heavy else ""
        arrow = "" if c.type.value == "arrow" else " dir=none"
        for a, b in zip(ids, ids[1:]):
            lines.append(f'  {a} -> {b} [label="{c.id}"{attr}{arrow}];')
    for r in g.relations:
        if r.type == RelationType.OVERLAPS:
            lines.append(f'  {r.subject} -> {r.object} [style=dotted dir=none label="overlaps"];')
    lines.append("}")
    return "\n".join(lines)


def to_mermaid(g: DiagramGraph) -> str:
    """Mermaid flowchart: shapes as nested subgraphs with their texts; connections as links."""
    lines = ["flowchart TB"]
    texts_by_shape = _texts_by_shape(g)

    def emit(sid: str | None, indent: str):
        """The texts and child subgraphs of shape ``sid``, recursively (an empty shape gets an anchor)."""
        for t in texts_by_shape.get(sid, []):
            lines.append(f'{indent}{t.id}["{_mermaid_text(t)}"]')
        for s in g.children(sid):
            lines.append(f'{indent}subgraph {s.id}["{s.id}: {s.type.value}"]')
            if not texts_by_shape.get(s.id) and not g.children(s.id):
                lines.append(f"{indent}  {s.id}_anchor(( ))")
            emit(s.id, indent + "  ")
            lines.append(f"{indent}end")

    emit(None, "  ")
    for c in g.connections:
        ids = c.attached_ids()
        link = "==>" if c.type.value == "arrow" else ("===" if c.heavy else "---")
        for a, b in zip(ids, ids[1:]):
            lines.append(f"  {a} {link} {b}")
    return "\n".join(lines)


def _mermaid_text(t) -> str:
    """A text's label for Mermaid (its id when unread; double quotes become single)."""
    return (t.text or t.id).replace('"', "'")


MAX_FREE_TEXTS = 20


def describe(g: DiagramGraph, max_items: int = 60, collapsible: bool = False) -> str:
    """Deterministic plain-English description of the structure.

    ``collapsible`` puts long lists of problems in HTML ``<details>`` blocks, closed by default,
    for Markdown shown in the web UI or a Markdown viewer; plain text (the terminal) leaves it off.
    """
    if not g.shapes and not g.texts:
        return "No shapes or text were found."
    d = _Description(g, max_items, collapsible)
    d.overview()
    d.page()
    for s in g.roots()[:max_items]:
        d.shape(s, "")
    d.connections()
    d.overlaps()
    d.free_text()
    d.existential_graph()
    return "\n".join(d.out)


class _Description:
    """Builds the lines of :func:`describe`, one section per method."""

    def __init__(self, g: DiagramGraph, max_items: int, collapsible: bool = False):
        """Start an empty description of ``g``; lists stop after ``max_items`` entries."""
        self.g, self.max_items, self.collapsible = g, max_items, collapsible
        self.out: list[str] = []

    def _labels(self, ids) -> str:
        """The labels of these items, comma-separated."""
        return ", ".join(self.g.label(i) for i in ids)

    def overview(self) -> None:
        """Counts of shapes by type, connections and texts, and the nesting depth."""
        st = self.g.stats()
        kinds = ", ".join(f"{n} {k.replace('_', ' ')}{'s' if n > 1 else ''}" for k, n in sorted(st["shape_types"].items()))
        self.out.append(
            f"Found {st['shapes']} shape(s) ({kinds or 'none'}), {st['connections']} connection(s) and {st['texts']} text item(s);"
            f" nesting depth {st['max_depth']}."
        )

    def page(self) -> None:
        """The page survey: how much is prose / diagram, and the kinds of diagram."""
        page = self.g.page
        if not (page and page.get("contents")):
            return
        mix = ", ".join(f"{k} {v:.0%}" for k, v in page["contents"].items() if v >= 0.01)
        kinds = page.get("diagram_kinds")
        self.out.append(
            f"Page: {mix or 'no ink'}; {len(page.get('diagram_regions', []))} diagram region(s)" + (f" ({', '.join(kinds)})" if kinds else "") + "."
        )

    def shape(self, s, indent: str) -> None:
        """One shape with the text inside and near it, then its children indented below it."""
        bits = [f"{indent}- {s.id}: {s.type.value}"]
        if s.crossed_out:
            bits.append(" (crossed out)")
        if s.text_inside:
            bits.append(f" containing text {self._labels(s.text_inside)}")
        if s.text_near:
            bits.append(f"; text nearby {self._labels(s.text_near)}")
        self.out.append("".join(bits))
        for ch in self.g.children(s.id):
            self.shape(ch, indent + "  ")

    def connections(self) -> None:
        """Each connection: its kind, what it joins, what it crosses and its labels."""
        for c in self.g.connections[: self.max_items]:
            ends = [self.g.label(i) for i in c.attached_ids()]
            kind = "heavy line" if c.heavy else c.type.value
            what = " and ".join(ends) if ends else "nothing identified"
            extra = f", crossing {', '.join(c.crosses)}" if c.crosses else ""
            lab = f", labelled {self._labels(c.label_ids)}" if c.label_ids else ""
            self.out.append(f"- {c.id}: {kind} connecting {what}{extra}{lab}")

    def overlaps(self) -> None:
        """Pairs of shapes that overlap."""
        for r in self.g.relations:
            if r.type == RelationType.OVERLAPS:
                self.out.append(f"- {r.subject} overlaps {r.object}")

    def free_text(self) -> None:
        """Read text that belongs to no shape."""
        free = [t for t in self.g.texts if t.placement == TextPlacement.FREE and t.text]
        if free:
            self.out.append(f"Free text: {self._labels([t.id for t in free[:MAX_FREE_TEXTS]])}")

    def existential_graph(self) -> None:
        """The existential-graph reading (EGIF and first-order logic) and its warnings."""
        eg = self.g.eg
        if not eg:
            return
        self.out += ["", "Existential graph (EGIF):", "", "    " + (eg.get("egif") or "(empty sheet)"), "", "First-order logic:", "", "    " + eg.get("fol", "")]
        issues = [i for i in eg.get("issues", []) if i["severity"] != "info"]
        if not self.collapsible:
            self.out += [f"- {i['severity']}: {i['message']}" for i in issues[: self.max_items]]
            return
        for severity, icon, name in (("error", "⛔", "error"), ("warning", "⚠️", "warning")):
            self._collapsed([i["message"] for i in issues if i["severity"] == severity], f"{icon} {{n}} {name}(s) in the existential-graph reading")

    def _collapsed(self, messages: list[str], title: str) -> None:
        """A closed ``<details>`` block: the count in its title, the messages inside (at most ``max_items``)."""
        if not messages:
            return
        shown = messages[: self.max_items]
        more = [f"- … and {len(messages) - len(shown)} more"] if len(messages) > len(shown) else []
        self.out += ["", f"<details><summary>{title.format(n=len(messages))} (click to show)</summary>", "",
                     *(f"- {m}" for m in shown), *more, "", "</details>"]
