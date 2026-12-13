"""Logic agents: read the finished diagram as a formal notation."""

from __future__ import annotations

from typing import Any

from ..eg import CUT_TYPES, interpret_with
from .base import Agent, AgentReport, AnalysisContext


class ExistentialGraphAgent(Agent):
    name = "eg"
    description = (
        "Read the diagram as one of Peirce's existential graphs: cuts (negation), spots (predicates) and lines of identity "
        "-> EGIF and first-order logic, plus well-formedness issues that usually mean a detection error."
    )
    requires = ("topology",)
    provides = ("eg",)

    def run(self, ctx: AnalysisContext, force: bool = False, **_: Any) -> AgentReport:
        """Interpret the graph as EGIF and first-order logic, when enabled (``auto``: the page has a cut)."""
        cfg = self.config.eg
        g = ctx.graph
        if not (_enabled(cfg.enabled, g) or force):
            g.eg = None
            return AgentReport(self.name, "skipped: no cut on the page (eg.enabled: auto)", skipped=True)
        eg = interpret_with(g, cfg)
        g.eg = eg.to_dict()
        errors = [i for i in eg.issues if i.severity == "error"]
        return AgentReport(
            self.name,
            f"{eg.summary()}: {eg.egif[:160] or '(empty sheet)'}",
            {"egif": eg.egif, "fol": eg.fol, "n_issues": len(eg.issues), "n_errors": len(errors)},
        )


def _enabled(setting: bool | str, g) -> bool:
    """``eg.enabled``: true / false (also as text), or ``auto`` = only when an uncrossed cut is on the page."""
    if not isinstance(setting, str):
        return bool(setting)
    if setting == "auto":
        return any(s.type in CUT_TYPES and not s.crossed_out for s in g.shapes)
    return setting.lower() not in ("false", "no", "off", "0")
