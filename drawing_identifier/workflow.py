"""Workflow graph: which agents run, in what order, with which parameters.

A workflow is a small directed graph. A node runs one agent (the same agent may
appear several times, e.g. ``topology`` after every step that changes the
graph); an edge ``A -> B`` means "B runs after A". The run order is a
topological sort, ties broken by position on the canvas (left to right, then
top to bottom), so the graph drawn in the UI's Workflow tab *is* the program.

The node ``verifier`` runs the whole verification loop (verify, re-run what
the verifier asks for, verify again) up to ``max_rounds`` times.

    drawid workflow --out my_flow.json        # export the default, edit it (or draw it in the UI)
    drawid analyze page.jpg --workflow my_flow.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

# parameters each agent accepts from a workflow node (shown as hints in the editor)
AGENT_PARAMS: dict[str, dict[str, str]] = {
    "preprocess": {"rotation": "force a rotation: 0 | 90 | 180 | 270"},
    "shapes": {
        "mode": "replace | merge (keep shapes found earlier)",
        "relax": "true = lower thresholds (finds more, less precise)",
        "min_shape_scale": "smallest shape, in stroke widths",
        "fit_threshold": "how well an outline must fit a regular shape",
        "gap_close_scale": "pen gaps to close, in stroke widths",
    },
    "text_reader": {"force": "re-read texts that already have a reading", "ids": "only these text ids"},
    "verifier": {"max_rounds": "verification rounds (default: verifier.max_rounds)"},
    "eg": {"force": "read the page as an existential graph even without a cut"},
}

CATEGORY = {
    "preprocess": "prepare",
    "triage": "prepare",
    "separate": "prepare",
    "shapes": "perception",
    "connections": "perception",
    "text_layout": "perception",
    "topology": "perception",
    "vlm_analyst": "reasoning",
    "text_reader": "reasoning",
    "verifier": "reasoning",
    "eg": "logic",
    "text_blocks": "perception",
    "diagrams": "perception",
    "diagram_check": "reasoning",
}


def _cycle_nodes(succ: dict[str, list[str]], stuck: set[str]) -> set[str]:
    """The nodes of the cycle itself: peel off unordered nodes that only lead out of the loop."""
    stuck = set(stuck)
    changed = True
    while changed:
        changed = False
        for i in list(stuck):
            if not any(t in stuck for t in succ[i]):
                stuck.discard(i)
                changed = True
    return stuck


def _missing_inputs(order: list, catalog: dict[str, dict]) -> list[tuple[str, str]]:
    """Enabled steps that need a result no earlier enabled step provides (they will be skipped)."""
    problems: list[tuple[str, str]] = []
    facts: set[str] = set()
    for n in order:
        spec = catalog.get(n.agent)
        if spec is None or not n.enabled:
            continue
        missing = [r for r in spec["requires"] if r not in facts]
        if missing:
            problems.append(("warning", f"'{n.id}' needs {', '.join(missing)} from an earlier step: it will be skipped"))
        facts |= set(spec["provides"])
    return problems


class WorkflowError(ValueError):
    pass


class WorkflowNode(BaseModel):
    id: str
    agent: str
    enabled: bool = True
    params: dict[str, Any] = Field(default_factory=dict)
    x: float = 0.0
    y: float = 0.0
    note: str = ""


class WorkflowEdge(BaseModel):
    source: str
    target: str


class Workflow(BaseModel):
    name: str = "custom"
    nodes: list[WorkflowNode] = Field(default_factory=list)
    edges: list[WorkflowEdge] = Field(default_factory=list)

    # ---------------------------------------------------------------- I/O
    @classmethod
    def parse(cls, data: "str | dict | Path | Workflow") -> "Workflow":
        """A Workflow from a JSON string, a dict, or a path to a JSON file."""
        if isinstance(data, Workflow):
            return data
        if isinstance(data, Path) or (isinstance(data, str) and not data.lstrip().startswith("{")):
            data = Path(data).read_text(encoding="utf-8")
        if isinstance(data, str):
            data = json.loads(data)
        return cls.model_validate(data)

    def to_json(self, indent: int | None = 2) -> str:
        return self.model_dump_json(indent=indent)

    def save(self, path: str | Path) -> Path:
        """Write the workflow as JSON; returns the path."""
        p = Path(path)
        p.write_text(self.to_json(), encoding="utf-8")
        return p

    # ---------------------------------------------------------------- order
    def node(self, nid: str) -> WorkflowNode | None:
        """The node with this id, or ``None``."""
        return next((n for n in self.nodes if n.id == nid), None)

    def _successors(self) -> tuple[dict[str, list[str]], dict[str, int]]:
        """Each node's successors and number of predecessors (edges to missing nodes ignored)."""
        ids = {n.id for n in self.nodes}
        indeg = {n.id: 0 for n in self.nodes}
        succ: dict[str, list[str]] = {n.id: [] for n in self.nodes}
        for e in self.edges:
            if e.source in ids and e.target in ids:
                succ[e.source].append(e.target)
                indeg[e.target] += 1
        return succ, indeg

    def order(self) -> list[WorkflowNode]:
        """Topological order (every node after its predecessors); ties left to right, top to bottom."""
        succ, indeg = self._successors()
        pos = {n.id: (n.x, n.y, n.id) for n in self.nodes}
        ready = sorted((i for i, d in indeg.items() if d == 0), key=pos.get)
        out: list[str] = []
        while ready:
            nid = ready.pop(0)
            out.append(nid)
            for t in succ[nid]:
                indeg[t] -= 1
                if indeg[t] == 0:
                    ready.append(t)
            ready.sort(key=pos.get)
        if len(out) != len(self.nodes):
            stuck = _cycle_nodes(succ, {i for i, d in indeg.items() if d > 0})
            raise WorkflowError(f"the workflow has a cycle through: {', '.join(sorted(stuck, key=pos.get))}")
        by_id = {n.id: n for n in self.nodes}
        return [by_id[i] for i in out]

    # ---------------------------------------------------------------- checks
    def _node_problems(self, catalog: dict[str, dict]) -> list[tuple[str, str]]:
        """Duplicate ids, unknown agents, parameters an agent ignores and bad tool settings."""
        problems: list[tuple[str, str]] = []
        seen: set[str] = set()
        for n in self.nodes:
            if n.id in seen:
                problems.append(("error", f"two nodes are called '{n.id}'"))
            seen.add(n.id)
            if n.agent not in catalog:
                problems.append(("error", f"node '{n.id}': unknown agent '{n.agent}'"))
                continue
            unknown = sorted(set(n.params) - set(AGENT_PARAMS.get(n.agent, {})) - {"settings"})
            if unknown:
                problems.append(("warning", f"node '{n.id}': {n.agent} ignores parameter(s) {', '.join(unknown)}"))
            problems += _check_settings(n)
        return problems

    def _edge_problems(self) -> list[tuple[str, str]]:
        """Edges to missing nodes and edges from a node to itself."""
        ids = {n.id for n in self.nodes}
        problems: list[tuple[str, str]] = []
        for e in self.edges:
            if e.source not in ids or e.target not in ids:
                problems.append(("error", f"edge {e.source} -> {e.target} refers to a missing node"))
            elif e.source == e.target:
                problems.append(("error", f"edge {e.source} -> {e.target} points to itself"))
        return problems


    def validate(self, catalog: dict[str, dict] | None = None) -> list[tuple[str, str]]:
        """[(severity, message)], severity = error | warning | info. Errors stop a run."""
        catalog = catalog if catalog is not None else agent_catalog()
        problems = self._node_problems(catalog) + self._edge_problems()
        try:
            order = self.order()
        except WorkflowError as ex:
            return problems + [("error", str(ex))]
        problems += _missing_inputs(order, catalog)
        off = [n.id for n in self.nodes if not n.enabled]
        if off:
            problems.append(("info", f"disabled: {', '.join(off)}"))
        if not any(n.enabled for n in self.nodes):
            problems.append(("error", "no enabled step"))
        return problems

    def run_order_text(self) -> str:
        """The run order as one line ("preprocess → triage → ..."), or why there is none."""
        try:
            return " → ".join(n.id + ("" if n.enabled else " (off)") for n in self.order())
        except WorkflowError as ex:
            return f"(no order: {ex})"


def _check_settings(n: WorkflowNode) -> list[tuple[str, str]]:
    """A node's tool settings (params.settings): known to its tools and valid for the config."""
    from .config import config_with, load_config
    from .step_tools import known_settings

    settings = n.params.get("settings")
    if not settings:
        return []
    if not isinstance(settings, dict):
        return [("error", f"node '{n.id}': settings must be an object of dotted config keys")]
    out = []
    unknown = sorted(set(settings) - known_settings(n.agent))
    if unknown:
        out.append(("warning", f"node '{n.id}': {n.agent} does not use the setting(s) {', '.join(unknown)}"))
    try:
        config_with(load_config(), settings)
    except Exception as e:  # pydantic validation error: wrong type
        out.append(("error", f"node '{n.id}': invalid setting value ({str(e).splitlines()[0]})"))
    return out


def agent_catalog() -> dict[str, dict]:
    """name -> {description, requires, provides, invalidates, uses_vlm, needs_vlm, params, category}."""
    from .agents.orchestrator import AGENT_CLASSES

    return {
        c.name: {
            "description": c.description,
            "requires": list(c.requires),
            "provides": list(c.provides),
            "invalidates": list(c.invalidates),
            "uses_vlm": c.uses_vlm,
            "needs_vlm": c.needs_vlm,
            "params": AGENT_PARAMS.get(c.name, {}),
            "category": CATEGORY.get(c.name, "other"),
        }
        for c in AGENT_CLASSES
    }


def default_workflow() -> Workflow:
    """The built-in analysis, as a graph: diagrams first, then the three perception steps.

    Triage finds the hand-drawn diagrams on the whole page; ``separate`` then sets the text not
    related to them aside (the text channel), so shapes, lines and text layout see only the
    diagram channel.

    The diagrams are found right after the first topology, before anything reads handwriting: with
    ``text.scope: diagrams`` the VLM analyst and the text reader read only what lies in them. The
    list is refreshed once more at the end (the ids change when the graph is renumbered).
    """
    col, row = 175, 95
    # two lanes, like the workflow figure: perception on top, reasoning and logic below
    spec = [
        ("preprocess", "preprocess", 0, 1),
        ("triage", "triage", 1, 1),
        ("separate", "separate", 1, 2.45),
        ("shapes", "shapes", 2, 0),
        ("connections", "connections", 3, 1),
        ("text_layout", "text_layout", 4, 2),
        ("topology", "topology", 5, 1),
        ("diagrams", "diagrams", 5, 2.45),
        ("vlm_analyst", "vlm_analyst", 0, 3.9),
        ("topology_2", "topology", 1, 3.9),
        ("text_reader", "text_reader", 2, 3.9),
        ("topology_3", "topology", 3, 3.9),
        ("verifier", "verifier", 4, 3.9),
        ("eg", "eg", 5, 3.9),
        ("text_blocks", "text_blocks", 5, 4.9),
        ("diagram_check", "diagram_check", 4, 4.9),
    ]
    nodes = [WorkflowNode(id=i, agent=a, x=30 + c * col, y=30 + r * row) for i, a, c, r in spec]
    edges = [
        ("preprocess", "triage"),
        ("triage", "separate"),  # diagrams first: the prose is set aside before any shape is looked for
        ("separate", "shapes"),
        ("shapes", "connections"),  # lines are traced after the outlines are erased
        ("connections", "text_layout"),  # text is the ink left over
        ("text_layout", "topology"),
        ("topology", "diagrams"),  # the diagrams first: the readers stay on them (text.scope)
        ("diagrams", "vlm_analyst"),
        ("vlm_analyst", "topology_2"),
        ("topology_2", "text_reader"),
        ("text_reader", "topology_3"),
        ("topology_3", "verifier"),
        ("verifier", "eg"),
        ("verifier", "text_blocks"),
        ("eg", "diagram_check"),  # the last word: every VLM checks each diagram's final reading
    ]
    return Workflow(name="default", nodes=nodes, edges=[WorkflowEdge(source=s, target=t) for s, t in edges])
