"""How the expected elements are named and coloured, in words (the pad itself draws them the same way)."""

from __future__ import annotations

from .model import ExpectedLine, ExpectedOval

LEGEND = "🟥 **red**: a heavy line (line of identity) · 🟦 **blue**: a thin line · 🟩 **green**: an oval or any closed shape (a cut)"


def describe(lines: list[ExpectedLine], ovals: list[ExpectedOval]) -> str:
    """The expected elements in words: ``2 line(s) (1 heavy, 1 thin), 1 oval(s)``."""
    heavy = sum(1 for ln in lines if ln.heavy)
    kinds = [f"{heavy} heavy"] if heavy else []
    if len(lines) - heavy:
        kinds.append(f"{len(lines) - heavy} thin")
    text = f"{len(lines)} line(s)" + (f" ({', '.join(kinds)})" if kinds else "")
    return f"{text}, {len(ovals)} oval(s)"
