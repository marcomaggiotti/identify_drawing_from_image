"""Logic agents: read the finished diagram as a formal notation."""

from __future__ import annotations

from typing import Any

from ..eg import CUT_TYPES, interpret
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
        cfg = self.config.eg
        g = ctx.graph
        enabled = cfg.enabled
        if isinstance(enabled, str):
            enabled = enabled.lower() not in ("false", "no", "off", "0")
            if cfg.enabled == "auto":
                enabled = any(s.type in CUT_TYPES and not s.crossed_out for s in g.shapes)
        if not (enabled or force):
            g.eg = None
            return AgentReport(self.name, "skipped: no cut on the page (eg.enabled: auto)", skipped=True)
        eg = interpret(g, line_mode=cfg.line_mode, join_scale=cfg.join_scale, sheet_text=cfg.sheet_text, max_spot_words=cfg.max_spot_words)
        g.eg = eg.to_dict()
        errors = [i for i in eg.issues if i.severity == "error"]
        return AgentReport(
            self.name,
            f"{eg.summary()}: {eg.egif[:160] or '(empty sheet)'}",
            {"egif": eg.egif, "fol": eg.fol, "n_issues": len(eg.issues), "n_errors": len(errors)},
        )
