"""Which part of the page is read: the diagrams (the default) or the whole page.

Reading handwriting is the slow part of an analysis (OCR engines, VLMs), and on a manuscript page
most of the writing is prose around the diagrams. With ``text.scope: diagrams`` the readers stay on
the diagrams:

* the text reader transcribes only the texts lying in a diagram's box;
* the VLM analyst is shown each diagram's crop instead of the whole page, so it cannot place prose
  lines inside a figure, and it sees the diagram larger.

The prose is read only when asked: ``text.scope: page`` (the Analyse tab's "Read the text outside
the diagrams too", ``drawid analyze --read-all-text``). A single zone can always be read on demand
in the Database tab.

The diagrams come from the ``diagrams`` step, which runs before the readers in the default
workflow. When that step did not run (switched off, or failed) nothing tells a diagram from prose,
so the whole page is read as before.
"""

from __future__ import annotations

from typing import Any

from ..schema import BBox
from .base import AnalysisContext

SCOPES = ("diagrams", "page")
UNREAD_KEY = "unread"  # TextItem.attributes key: why a text was left unread
UNREAD_OUTSIDE = "outside the diagrams (text.scope: page reads it)"


def diagrams_ran(ctx: AnalysisContext) -> bool:
    """True when the ``diagrams`` step has run in this analysis (whether or not it found any).

    The step's fact is dropped as soon as a later step changes the graph, so its report is what
    tells that the diagrams on the page are known.
    """
    return any(r.agent == "diagrams" and not r.skipped for r in ctx.reports)


def reading_zones(ctx: AnalysisContext, config: Any) -> list[dict] | None:
    """The diagrams whose text is read, or ``None`` to read the whole page.

    ``None`` with ``text.scope: page``, and when the diagrams step did not run. An empty list means
    the step ran and found no diagram: then there is nothing to read.
    """
    scope = str(getattr(config.text, "scope", "diagrams") or "diagrams").lower()
    if scope not in SCOPES:
        raise ValueError(f"text.scope must be one of {', '.join(SCOPES)}, not {scope!r}")
    if scope == "page" or not diagrams_ran(ctx):
        return None
    return list(ctx.graph.diagrams)


def in_zones(box: BBox, zones: list[dict]) -> bool:
    """True when the box's centre lies in one of the diagrams' boxes.

    The centre decides, so a prose line that only brushes a diagram's box stays outside it, while
    a label written across a diagram's edge belongs to the diagram.
    """
    cx, cy = box.center
    return any(z["bbox"][0] <= cx <= z["bbox"][2] and z["bbox"][1] <= cy <= z["bbox"][3] for z in zones)
