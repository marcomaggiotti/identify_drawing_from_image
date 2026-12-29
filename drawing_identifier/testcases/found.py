"""What the app found: the analysis's diagrams mapped back onto the image file's pixels, each with its
lines, its closed shapes and its reading as an existential graph, ready to compare with the
diagrams a person marked.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..config import AppConfig, EGConfig
from ..schema import BBox, DiagramGraph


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


class FoundText(BaseModel):
    """One text of the analysis: its box in the image file's pixels and the words read there (empty
    when the app could not read it)."""

    id: str
    bbox: list[float]
    text: str = ""


class FoundDiagram(BaseModel):
    """One diagram of the analysis, in the image file's pixels, with its reading."""

    id: str
    bbox: list[float]
    egif: str = ""
    text: str = ""
    lines: list[FoundLine] = Field(default_factory=list)
    shapes: list[FoundShape] = Field(default_factory=list)
    texts: list[FoundText] = Field(default_factory=list)


def found_diagrams(g: DiagramGraph, config: AppConfig | None = None) -> list[FoundDiagram]:
    """The analysis's diagrams mapped back onto the image file, each read as an existential graph.

    The analysis works on a cropped, scaled and turned copy of the page; the boxes are mapped back
    with the same transform the evaluation uses, so they compare with the person's boxes directly.
    Each diagram is interpreted on its own (its shapes, texts and lines only), as the database does.
    """
    page = _AnalysedPage(g, (config or AppConfig()).eg)
    return [page.diagram(d) for d in g.diagrams]


class _AnalysedPage:
    """The analysis of one page: its texts, lines and shapes by id, and the way back onto the
    image file's pixels."""

    def __init__(self, g: DiagramGraph, eg_config: EGConfig):
        """Index the page's parts by id, once for all its diagrams."""
        from ..evaluation import _ToOriginal

        self.g, self.eg_config = g, eg_config
        self.to_file = _ToOriginal(g.image)
        self.texts = {t.id: t for t in g.texts}
        self.connections = {c.id: c for c in g.connections}
        self.shapes = {s.id: s for s in g.shapes}

    def diagram(self, d: dict) -> FoundDiagram:
        """One diagram of the analysis in the file's pixels, with its EGIF, words, lines and cuts."""
        box = self.to_file.box(BBox.from_xyxy(*[float(v) for v in d["bbox"]]))
        return FoundDiagram(
            id=str(d["id"]), bbox=[round(v, 1) for v in box.xyxy],
            egif=self._egif(d), text=self._words(d), lines=self._lines(d), shapes=self._cuts(d), texts=self._texts(d),
        )

    def _texts(self, d: dict) -> list[FoundText]:
        """The diagram's texts by their boxes, mapped onto the file, with the words read there."""
        texts = (self.texts[i] for i in d.get("text_ids", []) if i in self.texts)
        return [FoundText(id=t.id, bbox=[round(v, 1) for v in self.to_file.box(t.bbox).xyxy], text=t.text or "") for t in texts]

    def _egif(self, d: dict) -> str:
        """The diagram read as an existential graph on its own (its shapes, texts and lines only);
        empty when the interpreter cannot read it."""
        from ..db.interpret import subgraph
        from ..eg import interpret_with

        part = subgraph(self.g, d.get("shape_ids", []), d.get("text_ids", []), d.get("connection_ids", []))
        try:
            return interpret_with(part, self.eg_config).egif or ""
        except Exception:  # a diagram the interpreter cannot read still counts for the boxes
            return ""

    def _words(self, d: dict) -> str:
        """The diagram's words, in the order the analysis lists them."""
        texts = (self.texts[i].text for i in d.get("text_ids", []) if i in self.texts)
        return " ".join(t for t in texts if t)

    def _lines(self, d: dict) -> list[FoundLine]:
        """The diagram's lines that have two ends, mapped onto the file."""
        lines = (_found_line(self.connections[i], self.to_file) for i in d.get("connection_ids", []) if i in self.connections)
        return [ln for ln in lines if ln]

    def _cuts(self, d: dict) -> list[FoundShape]:
        """The diagram's closed shapes (the scribbles left out), mapped onto the file."""
        shapes = (self.shapes[i] for i in d.get("shape_ids", []) if i in self.shapes)
        return [_found_shape(s, self.to_file) for s in shapes if s.type.value != "scribble"]


def _found_shape(s, to_file) -> FoundShape:
    """A closed shape of the analysis by its box, mapped onto the image file."""
    return FoundShape(id=s.id, bbox=[round(v, 1) for v in to_file.box(s.bbox).xyxy], type=s.type.value)


def _found_line(c, to_file) -> FoundLine | None:
    """A line of the analysis by its two ends (the ends of its path), mapped onto the image file."""
    pts = list(c.path) or [ep.point for ep in c.endpoints]
    if len(pts) < 2:
        return None
    return FoundLine(id=c.id, a=list(to_file.point(pts[0])), b=list(to_file.point(pts[-1])), heavy=bool(c.heavy))
