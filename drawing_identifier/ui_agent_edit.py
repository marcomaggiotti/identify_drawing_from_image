"""Editing one agent from the Agents tab.

The edits are written into the workflow that the Analyse tab runs (the same graph as the
Workflow tab), so the Agents tab, the Workflow tab and the analysis always agree:

* **run this step**: the workflow node is switched on or off;
* **parameters** (``AGENT_PARAMS``, e.g. ``relax`` for ``shapes``): stored in ``node.params``;
* **settings** (the dotted config keys the agent's tools read, e.g. ``shapes.fit_threshold``):
  stored in ``node.params.settings`` and applied to that step only, as the Workflow tab does;
* **VLM**: the Analyse tab's per-agent VLM choice for that agent.

Only values that differ from the default are stored, so "reset" simply removes them.
The functions here take and return plain values (workflow JSON, table rows); the Gradio
wiring is in :class:`AgentEditor`.
"""

from __future__ import annotations

import json
from typing import Any

import yaml

from .config import AppConfig, load_config
from .step_tools import describe_setting, known_settings
from .ui_components import Components
from .workflow import AGENT_PARAMS, Workflow, WorkflowError, default_workflow

ALL_STEPS = "all steps of this agent"
EDIT_COLUMNS = ["setting", "value", "default", "what it does"]
PARAM_KIND = "parameter"  # a step parameter (AGENT_PARAMS); everything else is a config setting
DEFAULT_VLM = "(default)"  # the Analyse tab's per-agent choice meaning "the VLM for all agents / the config"


# ---------------------------------------------------------------- reading the current values
def parse_workflow(value: str | dict | None) -> Workflow:
    """The workflow being edited; an empty value means the built-in default."""
    return Workflow.parse(value) if value else default_workflow()


def agent_steps(wf: Workflow, agent: str) -> list[str]:
    """The ids of the workflow nodes that run ``agent``, in run order."""
    return [n.id for n in wf.order() if n.agent == agent]


def step_choices(wf: Workflow, agent: str) -> list[str]:
    """What the step list offers: every node of the agent, plus "all" when there are several."""
    steps = agent_steps(wf, agent)
    return ([ALL_STEPS] if len(steps) > 1 else []) + steps


def _target_nodes(wf: Workflow, agent: str, step: str | None) -> list:
    """The nodes an edit applies to: the chosen one, or every node of the agent."""
    nodes = [n for n in wf.nodes if n.agent == agent]
    if step and step != ALL_STEPS:
        nodes = [n for n in nodes if n.id == step]
    return nodes


def _as_text(value: Any) -> str:
    """A value as typed in the table: JSON for lists and dicts, lower-case for booleans."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (list, dict)):
        return json.dumps(value)
    return "" if value is None else str(value)


def edit_rows(agent: str, wf: Workflow, step: str | None, config: AppConfig) -> list[list[str]]:
    """The table of what can be edited: the agent's parameters, then the settings of its tools.

    Each row is (key, current value, default, help); the current value is the one stored on
    the step (the first node when editing all of them), else the default.
    """
    nodes = _target_nodes(wf, agent, step)
    params = nodes[0].params if nodes else {}
    settings = params.get("settings") or {}
    rows = [[k, _as_text(params.get(k, "")), "", f"({PARAM_KIND}) {help_}"] for k, help_ in AGENT_PARAMS.get(agent, {}).items()]
    for key in sorted(known_settings(agent)):
        s = describe_setting(key, config)
        current = settings.get(key, s["default"])
        choices = f" [{' | '.join(s['choices'])}]" if s.get("choices") else ""
        rows.append([key, _as_text(current), _as_text(s["default"]), f"{s['help']}{choices}".strip()])
    return rows


def is_enabled(wf: Workflow, agent: str, step: str | None) -> bool:
    """Whether the step (or any step of the agent) is switched on."""
    return any(n.enabled for n in _target_nodes(wf, agent, step))


# ---------------------------------------------------------------- writing the edits
def _typed(text: str, kind: str) -> Any:
    """A table cell as the value it stands for, following the setting's kind (as the Workflow tab does)."""
    t = str(text).strip()
    if kind == "bool":
        if t.lower() not in ("true", "false", "1", "0", "yes", "no"):
            raise ValueError("true or false is needed")
        return t.lower() in ("true", "1", "yes")
    if kind in ("int", "float"):
        number = float(t)  # ValueError for text
        return int(round(number)) if kind == "int" else number
    if kind == "json" or t[:1] in "[{":
        return json.loads(t)
    return t


def _param_value(text: str) -> Any:
    """A step parameter as typed (YAML rules: ``true`` -> True, ``0.5`` -> 0.5, ``[T1, T2]`` -> list)."""
    return yaml.safe_load(text)


def _edited_params(agent: str, rows: list[list[Any]], config: AppConfig) -> dict[str, Any]:
    """The step's new ``params``: parameters that are filled in, settings that differ from the default."""
    params: dict[str, Any] = {}
    settings: dict[str, Any] = {}
    allowed = known_settings(agent)
    for row in rows:
        key, text = str(row[0]).strip(), "" if row[1] is None else str(row[1])
        if key in AGENT_PARAMS.get(agent, {}):
            if text.strip():
                params[key] = _param_value(text)
        elif key in allowed:
            s = describe_setting(key, config)
            if not text.strip() and s["default"] is None:
                continue  # an optional setting left empty (e.g. no detector weights)
            try:
                value = _typed(text, s["kind"])
            except ValueError as e:
                raise WorkflowError(f"{key}: {e}") from e
            if _as_text(value) != _as_text(s["default"]):
                settings[key] = value
    if settings:
        params["settings"] = settings
    return params


def apply_edit(workflow: str | None, agent: str, step: str | None, enabled: bool, rows: list[list[Any]], config: AppConfig) -> tuple[str, str]:
    """Write the edit into the workflow; returns (new workflow JSON, what changed).

    Raises :class:`WorkflowError` when a value is invalid or the edited workflow has an error,
    so a bad edit never reaches the analysis.
    """
    wf = parse_workflow(workflow)
    nodes = _target_nodes(wf, agent, step)
    if not nodes:
        raise WorkflowError(f"{agent} is not in the workflow: add it in the Workflow tab first")
    params = _edited_params(agent, rows, config)
    for n in nodes:
        n.enabled = bool(enabled)
        n.params = json.loads(json.dumps(params))  # an independent copy per node
    errors = [m for s, m in wf.validate() if s == "error"]
    if errors:
        raise WorkflowError("; ".join(errors))
    return wf.to_json(indent=None), _summary(agent, nodes, params, enabled)


def reset_agent(workflow: str | None, agent: str, step: str | None) -> str:
    """The workflow with the agent's step(s) switched on and back to their defaults."""
    wf = parse_workflow(workflow)
    for n in _target_nodes(wf, agent, step):
        n.enabled, n.params = True, {}
    return wf.to_json(indent=None)


def _summary(agent: str, nodes: list, params: dict[str, Any], enabled: bool) -> str:
    """One line on what the edit did, for the status under the form."""
    changed = [k for k in params if k != "settings"] + list(params.get("settings", {}))
    where = ", ".join(n.id for n in nodes)
    state = "on" if enabled else "**off**"
    what = f"changed: {', '.join(f'`{k}`' for k in changed)}" if changed else "all values at their defaults"
    return f"✅ `{agent}` updated in the workflow ({where}): {state}; {what}. Analyse runs it like this."


# ---------------------------------------------------------------- Gradio wiring
class AgentEditor:
    """The "Edit this agent" form of the Agents tab and what its buttons do.

    ``workflow`` is the Workflow tab's editor (or a State); ``vlm_dropdowns`` maps an agent to
    the Analyse tab's per-agent VLM dropdown, so the VLM chosen here is the one Analyse uses.
    """

    def __init__(self, gr, config_path: str | None, workflow, vlm_dropdowns: dict[str, Any] | None):
        """Keep Gradio, the config path, the shared workflow and the Analyse tab's VLM dropdowns."""
        self.gr, self.config_path, self.workflow = gr, config_path, workflow
        self.vlm_dropdowns = vlm_dropdowns or {}
        self.ui = Components()

    def build(self) -> Components:
        """Lay out the form (empty until an agent is picked)."""
        gr, ui = self.gr, self.ui
        with gr.Accordion("Edit this agent", open=True):
            ui.title = gr.Markdown("Pick an agent above to edit it.")
            with gr.Row():
                ui.step = gr.Dropdown([], label="Workflow step", scale=2)
                ui.enabled = gr.Checkbox(value=True, label="Run this step", scale=1)
                ui.vlm = gr.Dropdown([], label="VLM for this agent", visible=False, scale=2)
            ui.table = gr.Dataframe(
                [], headers=EDIT_COLUMNS, type="array", interactive=True, wrap=True,
                static_columns=[0, 2, 3], column_widths=["24%", "18%", "14%", "44%"], max_height=420,
                label="Parameters and settings (edit the value column; empty parameter = not set)",
            )
            with gr.Row():
                ui.apply = gr.Button("Apply to the workflow", variant="primary")
                ui.reset = gr.Button("Reset this agent to the defaults")
            ui.status = gr.Markdown("")
        return ui

    def connect(self, pick) -> None:
        """Wire the form: picking an agent or a step fills it; the buttons write the workflow."""
        ui = self.ui
        dropdowns = list(self.vlm_dropdowns.values())
        form = [ui.title, ui.step, ui.enabled, ui.vlm, ui.table, ui.status]
        pick.change(self.on_agent, [pick, self.workflow, *dropdowns], form)
        ui.step.input(self.on_step, [pick, ui.step, self.workflow], [ui.enabled, ui.table])
        ui.apply.click(self.on_apply, [pick, ui.step, ui.enabled, ui.table, ui.vlm, self.workflow], [self.workflow, ui.status, *dropdowns])
        ui.reset.click(self.on_reset, [pick, ui.step, self.workflow], [self.workflow, ui.enabled, ui.table, ui.status])

    # ------------------------------------------------------------ handlers
    def _config(self) -> AppConfig:
        """The config, re-read so a changed file shows without a restart."""
        return load_config(self.config_path)

    def on_agent(self, agent, workflow, *vlm_values):
        """An agent was picked: fill the form with its step(s), state, VLM and values."""
        gr = self.gr
        if not agent:
            return "Pick an agent above to edit it.", gr.update(choices=[], value=None), True, gr.update(visible=False), [], ""
        wf = parse_workflow(workflow)
        steps = step_choices(wf, agent)
        step = steps[0] if steps else None
        title = f"#### Edit `{agent}`" + ("" if steps else " · not in the workflow (add it in the Workflow tab)")
        return (
            title,
            gr.update(choices=steps, value=step),
            is_enabled(wf, agent, step) if steps else False,
            self._vlm_update(agent, vlm_values),
            edit_rows(agent, wf, step, self._config()),
            "",
        )

    def _vlm_update(self, agent: str, vlm_values: tuple):
        """The VLM choice, shown only for agents that have a per-agent VLM in the Analyse tab."""
        if agent not in self.vlm_dropdowns:
            return self.gr.update(visible=False, value=None)
        current = dict(zip(self.vlm_dropdowns, vlm_values)).get(agent)
        choices = [DEFAULT_VLM, "none", *self._config().vlms]
        return self.gr.update(visible=True, choices=choices, value=current if current in choices else DEFAULT_VLM)

    def on_step(self, agent, step, workflow):
        """Another step of the same agent was picked: show its own values."""
        wf = parse_workflow(workflow)
        return is_enabled(wf, agent, step), edit_rows(agent, wf, step, self._config())

    def on_apply(self, agent, step, enabled, rows, vlm, workflow):
        """Write the form into the workflow (and the VLM into the Analyse tab)."""
        if not agent:
            raise self.gr.Error("Pick an agent first.")
        try:
            new_workflow, message = apply_edit(workflow, agent, step, enabled, rows or [], self._config())
        except (WorkflowError, ValueError) as e:
            raise self.gr.Error(str(e))
        vlm_updates = [self.gr.update(value=vlm) if a == agent and vlm else self.gr.update() for a in self.vlm_dropdowns]
        if agent in self.vlm_dropdowns and vlm:
            message += f" VLM: `{vlm}`."
        return (new_workflow, message, *vlm_updates)

    def on_reset(self, agent, step, workflow):
        """Put the agent's step(s) back to their defaults and show the form again."""
        if not agent:
            raise self.gr.Error("Pick an agent first.")
        new_workflow = reset_agent(workflow, agent, step)
        wf = parse_workflow(new_workflow)
        return new_workflow, is_enabled(wf, agent, step), edit_rows(agent, wf, step, self._config()), f"↺ `{agent}` is back to its defaults."
