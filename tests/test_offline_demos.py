"""The four built-in workflows, run offline with simulated services."""

import pytest

from agentic_workflow.demos import build_engine
from agentic_workflow.offline_plans import offline_plan
from agentic_workflow.simulated.services import SAMPLES, SimulatedServices
from agentic_workflow.workflows.definitions import BUILT_IN_WORKFLOWS
from agentic_workflow.workflows.state import StepStatus, WorkflowStatus


def run(tmp_path, name, services=None, document=""):
    workflow = BUILT_IN_WORKFLOWS[name]
    engine = build_engine(str(tmp_path), services or SimulatedServices())
    context = dict(workflow["context"])
    if document:
        context["document"] = (SAMPLES / document).read_text()
    state = engine.run(workflow["objective"], context=context, workflow_name=name)
    if state.status == WorkflowStatus.PAUSED:
        state = engine.resume(state.workflow_id, approved=True)
    return state


@pytest.mark.parametrize("name", list(BUILT_IN_WORKFLOWS))
def test_each_workflow_has_its_own_plan_and_completes(tmp_path, name):
    plan = offline_plan(BUILT_IN_WORKFLOWS[name]["objective"])["steps"]
    assert 5 <= len(plan) <= 7
    state = run(tmp_path, name)
    assert state.status == WorkflowStatus.COMPLETED, state.error_message
    assert "mock_output" not in str(state.to_dict())


def test_plans_differ():
    plans = {tuple(s["name"] for s in offline_plan(w["objective"])["steps"]) for w in BUILT_IN_WORKFLOWS.values()}
    assert len(plans) == 4


def test_results_come_from_the_tools(tmp_path):
    services = SimulatedServices()
    state = run(tmp_path, "data_pipeline", services)
    assert state.step_records[3].output["body"]["duplicates_removed"] == 1
    assert state.step_records[5].output["body"]["record_count"] == 4


def test_wrong_total_stops_before_the_erp_post(tmp_path):
    services = SimulatedServices()
    state = run(tmp_path, "invoice_processing", services, "invoice_wrong_total.json")
    assert state.status == WorkflowStatus.FAILED
    assert "4500.00" in state.error_message and "4950.00" in state.error_message
    assert state.step_records[4].status == StepStatus.FAILED
    assert services.erp == {} and 6 not in state.step_records
