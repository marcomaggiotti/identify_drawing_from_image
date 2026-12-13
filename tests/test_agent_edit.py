"""Editing an agent from the Agents tab writes the right workflow."""

import json

import pytest

from drawing_identifier.config import load_config
from drawing_identifier.ui_agent_edit import ALL_STEPS, apply_edit, edit_rows, reset_agent, step_choices
from drawing_identifier.workflow import Workflow, WorkflowError, default_workflow


def _rows(agent, wf=None, step=None):
    """The form's table for ``agent`` on the default workflow."""
    return edit_rows(agent, wf or default_workflow(), step, load_config())


def _set(rows, key, value):
    """The table with one value changed, as typed by a person."""
    return [[r[0], value if r[0] == key else r[1], r[2], r[3]] for r in rows]


def test_form_lists_parameters_then_settings_with_their_defaults():
    rows = _rows("shapes")
    keys = [r[0] for r in rows]
    assert keys[:5] == ["mode", "relax", "min_shape_scale", "fit_threshold", "gap_close_scale"]
    assert "shapes.fit_threshold" in keys
    fit = next(r for r in rows if r[0] == "shapes.fit_threshold")
    assert fit[1] == fit[2]  # nothing changed yet: value = default


def test_only_changed_values_are_stored_on_the_step():
    rows = _set(_set(_rows("shapes"), "relax", "true"), "shapes.fit_threshold", "0.5")
    out, message = apply_edit(None, "shapes", "shapes", True, rows, load_config())
    node = next(n for n in Workflow.parse(out).nodes if n.id == "shapes")
    assert node.params == {"relax": True, "settings": {"shapes.fit_threshold": 0.5}}
    assert "shapes.fit_threshold" in message and "relax" in message


def test_switching_off_every_step_of_an_agent():
    wf = default_workflow()
    assert step_choices(wf, "topology") == [ALL_STEPS, "topology", "topology_2", "topology_3"]
    out, _ = apply_edit(wf.to_json(), "topology", ALL_STEPS, False, _rows("topology"), load_config())
    assert [n.enabled for n in Workflow.parse(out).nodes if n.agent == "topology"] == [False, False, False]


def test_a_wrong_value_is_refused_and_reset_restores_the_defaults():
    with pytest.raises(WorkflowError):
        apply_edit(None, "shapes", "shapes", True, _set(_rows("shapes"), "shapes.fit_threshold", "high"), load_config())
    out, _ = apply_edit(None, "eg", "eg", False, _set(_rows("eg"), "force", "true"), load_config())
    back = json.loads(reset_agent(out, "eg", "eg"))
    node = next(n for n in back["nodes"] if n["id"] == "eg")
    assert node["enabled"] is True and node["params"] == {}
