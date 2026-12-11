"""Agents tab: every agent, what it needs and produces, its VLM and its settings.

The table follows the graph in the Workflow tab, so it shows the run position of each
agent in the workflow that Analyse will actually run.
"""

from __future__ import annotations

import json
from typing import Any

import yaml

from .config import AppConfig, load_config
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
}


def vlm_status(config: AppConfig, catalog: dict[str, dict] | None = None) -> dict[str, str]:
    """agent -> which VLM it would use with this config (and whether that model is reachable)."""
    from .vlm import VLMRegistry, build_backend

    catalog = catalog or agent_catalog()
    reg = VLMRegistry(config)
    seen: dict[str, str] = {}
    out = {}
    for name, info in catalog.items():
        if not info["uses_vlm"]:
            out[name] = "not used"
            continue
        selector = config.vlm_for(name)
        if selector not in seen:
            resolved = reg.resolve_name(selector)
            if resolved is None:
                seen[selector] = "none" + (" (auto: nothing available)" if selector.lower() == "auto" else "")
            else:
                prof = config.vlms.get(resolved)
                ok, why = build_backend(prof, resolved).is_available() if prof else (True, "ad-hoc spec")
                label = f"{resolved} (auto)" if selector.lower() == "auto" else resolved
                seen[selector] = label + ("" if ok else f" (unavailable: {why})")
        need = "required" if info["needs_vlm"] else "optional"
        out[name] = f"{need}: {seen[selector]}"
    return out


def run_positions(workflow: Any) -> dict[str, str]:
    """agent -> its step number(s) in the workflow, or 'off' / '–' (not in the graph)."""
    try:
        wf = Workflow.parse(workflow) if workflow else default_workflow()
        order = wf.order()
    except (WorkflowError, ValueError):
        return {}
    pos: dict[str, list[str]] = {}
    n = 0
    for node in order:
        if node.enabled:
            n += 1
            pos.setdefault(node.agent, []).append(str(n))
        else:
            pos.setdefault(node.agent, [])
    return {a: ", ".join(p) if p else "off" for a, p in pos.items()}


def agent_rows(config: AppConfig, workflow: Any = None, catalog: dict[str, dict] | None = None, vlms: dict[str, str] | None = None) -> list[list[str]]:
    catalog = catalog or agent_catalog()
    vlms = vlms if vlms is not None else vlm_status(config, catalog)
    pos = run_positions(workflow)
    rows = []
    for name, info in catalog.items():
        rows.append(
            [
                pos.get(name, "–"),
                name,
                info["category"],
                ", ".join(info["requires"]) or "—",
                ", ".join(info["provides"]) or "—",
                vlms.get(name, ""),
                ", ".join(info["params"]) or "—",
                info["description"],
            ]
        )

    def key(r):
        first = r[0].split(",")[0]
        return (0, int(first)) if first.isdigit() else (1, r[1])

    return sorted(rows, key=key)


def agent_detail(name: str | None, config: AppConfig, workflow: Any = None, catalog: dict[str, dict] | None = None, vlms: dict[str, str] | None = None) -> str:
    catalog = catalog or agent_catalog()
    if not name or name not in catalog:
        return "Pick an agent to see its details."
    info = catalog[name]
    vlms = vlms if vlms is not None else vlm_status(config, catalog)
    consumers = sorted(a for a, i in catalog.items() if set(info["provides"]) & set(i["requires"]))
    producers = sorted(a for a, i in catalog.items() if set(info["requires"]) & set(i["provides"]))
    pos = run_positions(workflow).get(name, "not in the workflow")
    md = [
        f"### `{name}` · {info['category']}",
        info["description"],
        "",
        f"- **Step in the current workflow:** {pos}",
        f"- **Needs:** {', '.join(f'`{f}`' for f in info['requires']) or 'nothing'}" + (f" (from {', '.join(producers)})" if producers else ""),
        f"- **Gives:** {', '.join(f'`{f}`' for f in info['provides']) or 'nothing'}" + (f" (used by {', '.join(consumers)})" if consumers else ""),
        f"- **Makes stale when re-run:** {', '.join(f'`{f}`' for f in info['invalidates']) or 'nothing'}",
        f"- **VLM:** {vlms.get(name, 'not used')}" + (" · change it in the Analyse tab (per-agent VLM) or with `agent_vlms` in the config" if info["uses_vlm"] else ""),
    ]
    if info["params"]:
        md += ["", "**Parameters** (set them on the step in the Workflow tab):", ""]
        md += [f"- `{k}`: {v}" for k, v in info["params"].items()]
    sections = {s: getattr(config, s).model_dump(mode="json") for s in CONFIG_SECTIONS.get(name, [])}
    if sections:
        md += ["", "**Settings** (config file, or `--set section.key=value`):", "", "```yaml", yaml.safe_dump(sections, sort_keys=False).strip(), "```"]
    return "\n".join(md)


def build_agents_tab(gr, config_path: str | None = None, workflow=None) -> None:
    """Create the Agents tab; ``workflow`` is the Workflow tab's editor, to follow its run order."""
    cfg = load_config(config_path)
    catalog = agent_catalog()
    vlms = vlm_status(cfg, catalog)
    state = gr.State(vlms)

    with gr.Tab("Agents"):
        gr.Markdown(
            "### Agents\n"
            "Each agent does one job and records what it found on a shared graph. "
            "**#** is its step in the workflow drawn in the Workflow tab (`off` = switched off there); "
            "**needs / gives** are the facts that decide which agent can run when."
        )
        table = gr.Dataframe(
            agent_rows(cfg, None, catalog, vlms),
            headers=COLUMNS, interactive=False, wrap=True, label="Agents (click a row for details)",
            column_widths=["5%", "9%", "7%", "9%", "9%", "15%", "14%", "32%"], max_height=900,
        )
        with gr.Row():
            pick = gr.Dropdown(list(catalog), value=None, label="Details for", scale=3)
            refresh = gr.Button("↻ re-check VLMs", scale=1)
        detail = gr.Markdown(agent_detail(None, cfg))

        def on_pick(name, wf, v):
            return agent_detail(name, load_config(config_path), wf, catalog, v)

        def on_refresh(name, wf):
            c = load_config(config_path)
            v = vlm_status(c, catalog)
            return v, agent_rows(c, wf, catalog, v), agent_detail(name, c, wf, catalog, v)

        def on_select(evt, wf, v):
            row = evt.row_value if evt is not None and getattr(evt, "row_value", None) else None
            name = row[1] if row else None
            return (gr.update(value=name) if name else gr.update()), agent_detail(name, load_config(config_path), wf, catalog, v)

        on_select.__annotations__["evt"] = gr.SelectData  # gradio injects the event by annotation
        wf_inputs = [workflow] if workflow is not None else [gr.State(None)]
        pick.input(on_pick, [pick, *wf_inputs, state], [detail])
        table.select(on_select, [*wf_inputs, state], [pick, detail])
        refresh.click(on_refresh, [pick, *wf_inputs], [state, table, detail])
        if workflow is not None:
            workflow.change(lambda wf, v, name: (agent_rows(load_config(config_path), wf, catalog, v), agent_detail(name, load_config(config_path), wf, catalog, v)), [workflow, state, pick], [table, detail])


def catalog_json() -> str:
    return json.dumps(agent_catalog(), indent=2)
