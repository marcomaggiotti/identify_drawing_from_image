"""Agents tab: every agent, what it needs and produces, its VLM and its settings.

The table follows the graph in the Workflow tab, so it shows the run position of each
agent in the workflow that Analyse will actually run.
"""

from __future__ import annotations

from typing import Any

import yaml

from .config import AppConfig, load_config
from .ui_components import Components
from .workflow import Workflow, WorkflowError, agent_catalog, default_workflow

COLUMNS = ["#", "agent", "kind", "needs", "gives", "VLM", "parameters", "what it does"]

# config sections that tune each agent (``drawid --set section.key=value`` / YAML)
CONFIG_SECTIONS: dict[str, list[str]] = {
    "preprocess": ["preprocess"],
    "shapes": ["shapes"],
    "connections": ["connections"],
    "text_layout": ["text"],
    "text_reader": ["text", "consensus"],
    "vlm_analyst": ["vlm_analyst"],
    "verifier": ["verifier"],
    "eg": ["eg"],
    "diagrams": ["diagrams"],
    "diagram_check": ["diagram_check", "consensus"],
}


def vlm_status(config: AppConfig, catalog: dict[str, dict] | None = None) -> dict[str, str]:
    """agent -> which VLM it would use with this config (and whether that model is reachable)."""
    from .vlm import VLMRegistry

    catalog = catalog or agent_catalog()
    registry = VLMRegistry(config)
    labels: dict[str, str] = {}  # one availability check per selector, shared by the agents using it
    out = {}
    for name, info in catalog.items():
        if not info["uses_vlm"]:
            out[name] = "not used"
            continue
        selector = config.vlm_for(name)
        if selector not in labels:
            labels[selector] = _vlm_label(config, registry, selector)
        need = "required" if info["needs_vlm"] else "optional"
        out[name] = f"{need}: {labels[selector]}"
    return out


def _vlm_label(config: AppConfig, registry, selector: str) -> str:
    """The model a selector resolves to ("x (auto)" when chosen by ``auto``), or why it cannot run."""
    from .vlm import build_backend

    is_auto = selector.lower() == "auto"
    resolved = registry.resolve_name(selector)
    if resolved is None:
        return "none" + (" (auto: nothing available)" if is_auto else "")
    prof = config.vlms.get(resolved)
    ok, why = build_backend(prof, resolved).is_available() if prof else (True, "ad-hoc spec")
    label = f"{resolved} (auto)" if is_auto else resolved
    return label + ("" if ok else f" (unavailable: {why})")


def run_positions(workflow: Any) -> dict[str, str]:
    """agent -> its step number(s) in the workflow, or 'off' / '–' (not in the graph)."""
    try:
        wf = Workflow.parse(workflow) if workflow else default_workflow()
        order = wf.order()
    except (WorkflowError, ValueError):
        return {}
    pos: dict[str, list[str]] = {}
    step = 0
    for node in order:
        steps = pos.setdefault(node.agent, [])
        if node.enabled:
            step += 1
            steps.append(str(step))
    return {a: ", ".join(p) if p else "off" for a, p in pos.items()}


def agent_rows(config: AppConfig, workflow: Any = None, catalog: dict[str, dict] | None = None, vlms: dict[str, str] | None = None) -> list[list[str]]:
    """One table row per agent (see ``COLUMNS``), in run order; agents not run come last, by name."""
    catalog = catalog or agent_catalog()
    vlms = vlms if vlms is not None else vlm_status(config, catalog)
    pos = run_positions(workflow)
    rows = [_agent_row(name, info, pos.get(name, "–"), vlms.get(name, "")) for name, info in catalog.items()]
    return sorted(rows, key=_run_order)


def _agent_row(name: str, info: dict, position: str, vlm: str) -> list[str]:
    """An agent's row: step, name, kind, needs, gives, VLM, parameters and description."""
    return [
        position,
        name,
        info["category"],
        ", ".join(info["requires"]) or "—",
        ", ".join(info["provides"]) or "—",
        vlm,
        ", ".join(info["params"]) or "—",
        info["description"],
    ]


def _run_order(row: list[str]) -> tuple:
    """Sort key: agents by their first step number, then the ones not run, by name."""
    first = row[0].split(",")[0]
    return (0, int(first)) if first.isdigit() else (1, row[1])


def agent_detail(name: str | None, config: AppConfig, workflow: Any = None, catalog: dict[str, dict] | None = None, vlms: dict[str, str] | None = None) -> str:
    """Markdown for one agent: its step, the agents it depends on and feeds, its VLM, parameters and settings."""
    catalog = catalog or agent_catalog()
    if not name or name not in catalog:
        return "Pick an agent to see its details."
    info = catalog[name]
    vlms = vlms if vlms is not None else vlm_status(config, catalog)
    md = [
        f"### `{name}` · {info['category']}",
        info["description"],
        "",
        *_facts(name, info, catalog, run_positions(workflow).get(name, "not in the workflow"), vlms.get(name, "not used")),
    ]
    md += _parameters(info["params"])
    md += _settings(config, CONFIG_SECTIONS.get(name, []))
    return "\n".join(md)


def _facts(name: str, info: dict, catalog: dict[str, dict], position: str, vlm: str) -> list[str]:
    """The bullet list: step, what it needs (and from whom), what it gives (and to whom), what it makes stale, VLM."""
    producers = sorted(a for a, i in catalog.items() if set(info["requires"]) & set(i["provides"]))
    consumers = sorted(a for a, i in catalog.items() if set(info["provides"]) & set(i["requires"]))
    return [
        f"- **Step in the current workflow:** {position}",
        f"- **Needs:** {_facts_list(info['requires'])}" + (f" (from {', '.join(producers)})" if producers else ""),
        f"- **Gives:** {_facts_list(info['provides'])}" + (f" (used by {', '.join(consumers)})" if consumers else ""),
        f"- **Makes stale when re-run:** {_facts_list(info['invalidates'])}",
        f"- **VLM:** {vlm}" + (" · change it in *Edit this agent* above, in the Analyse tab (per-agent VLM) or with `agent_vlms` in the config" if info["uses_vlm"] else ""),
    ]


def _facts_list(facts: list[str]) -> str:
    """Facts as code, comma separated ("nothing" when there are none)."""
    return ", ".join(f"`{f}`" for f in facts) or "nothing"


def _parameters(params: dict[str, str]) -> list[str]:
    """The agent's step parameters with their meaning (none: nothing)."""
    if not params:
        return []
    return ["", "**Parameters** (edit them above, or on the step in the Workflow tab):", "", *(f"- `{k}`: {v}" for k, v in params.items())]


def _settings(config: AppConfig, sections: list[str]) -> list[str]:
    """The config sections that tune the agent, as YAML with their current values."""
    values = {s: getattr(config, s).model_dump(mode="json") for s in sections}
    if not values:
        return []
    return ["", "**Settings** (edit them above for this workflow, or in the config file / `--set section.key=value`):", "", "```yaml", yaml.safe_dump(values, sort_keys=False).strip(), "```"]


INTRO = (
    "### Agents\n"
    "Each agent does one job and records what it found on a shared graph. "
    "**#** is its step in the workflow drawn in the Workflow tab (`off` = switched off there); "
    "**needs / gives** are the facts that decide which agent can run when."
)


def build_agents_tab(gr, config_path: str | None = None, workflow=None, vlm_dropdowns: dict | None = None) -> None:
    """Create the Agents tab.

    ``workflow`` is the Workflow tab's editor: the table follows its run order and the edit form
    writes into it. ``vlm_dropdowns`` (agent -> the Analyse tab's per-agent VLM dropdown) lets the
    form set the VLM the Analyse tab uses for that agent.
    """
    from .ui_agent_edit import AgentEditor

    cfg = load_config(config_path)
    catalog = agent_catalog()
    vlms = vlm_status(cfg, catalog)
    with gr.Tab("Agents"):
        gr.Markdown(INTRO)
        ui = Components(state=gr.State(vlms), workflow=workflow if workflow is not None else gr.State(None))
        ui.table = gr.Dataframe(
            agent_rows(cfg, None, catalog, vlms),
            headers=COLUMNS, interactive=False, wrap=True, label="Agents (click a row for details)",
            column_widths=["5%", "9%", "7%", "9%", "9%", "15%", "14%", "32%"], max_height=900,
        )
        with gr.Row():
            ui.pick = gr.Dropdown(list(catalog), value=None, label="Details for", scale=3)
            ui.refresh = gr.Button("↻ re-check VLMs", scale=1)
        editor = AgentEditor(gr, config_path, ui.workflow, vlm_dropdowns)
        editor.build()
        with gr.Accordion("Details", open=True):
            ui.detail = gr.Markdown(agent_detail(None, cfg))
        _AgentsActions(gr, config_path, catalog, ui).connect(follow_workflow=workflow is not None)
        editor.connect(ui.pick)


class _AgentsActions:
    """What the Agents tab does when an agent is picked, the VLMs re-checked or the workflow edited.

    The config is re-read on every event, so a changed config file shows without a restart;
    the VLM labels are kept in a ``State`` because checking the models can take a while.
    """

    def __init__(self, gr, config_path: str | None, catalog: dict[str, dict], ui: Components):
        """Keep Gradio, the config path, the agent catalogue and the tab's components."""
        self.gr, self.config_path, self.catalog, self.ui = gr, config_path, catalog, ui

    def connect(self, follow_workflow: bool) -> None:
        """Wire the tab's events; with ``follow_workflow`` the table follows the Workflow tab's edits."""
        ui = self.ui
        ui.pick.input(self.on_pick, [ui.pick, ui.workflow, ui.state], [ui.detail])
        ui.table.select(self._select_handler(), [ui.workflow, ui.state], [ui.pick, ui.detail])
        ui.refresh.click(self.on_refresh, [ui.pick, ui.workflow], [ui.state, ui.table, ui.detail])
        if follow_workflow:
            ui.workflow.change(self.on_workflow, [ui.workflow, ui.state, ui.pick], [ui.table, ui.detail])

    def _select_handler(self):
        """``on_select`` with the clicked row: Gradio passes it to an argument annotated ``SelectData``."""
        def handler(evt, wf, v):
            return self.on_select(evt, wf, v)

        handler.__annotations__["evt"] = self.gr.SelectData
        return handler

    def _detail(self, name, wf, vlms) -> str:
        """The picked agent's details with the current config and workflow."""
        return agent_detail(name, load_config(self.config_path), wf, self.catalog, vlms)

    def on_pick(self, name, wf, vlms):
        """An agent was picked in the list: show its details."""
        return self._detail(name, wf, vlms)

    def on_select(self, evt, wf, vlms):
        """A table row was clicked: pick that agent and show its details."""
        row = evt.row_value if evt is not None and getattr(evt, "row_value", None) else None
        name = row[1] if row else None
        return (self.gr.update(value=name) if name else self.gr.update()), self._detail(name, wf, vlms)

    def on_refresh(self, name, wf):
        """Check the VLMs again (e.g. after starting Ollama) and redraw the table and the details."""
        config = load_config(self.config_path)
        vlms = vlm_status(config, self.catalog)
        return vlms, agent_rows(config, wf, self.catalog, vlms), agent_detail(name, config, wf, self.catalog, vlms)

    def on_workflow(self, wf, vlms, name):
        """The workflow was edited: renumber the steps in the table and the details."""
        return agent_rows(load_config(self.config_path), wf, self.catalog, vlms), self._detail(name, wf, vlms)
