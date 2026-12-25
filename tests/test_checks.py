"""The line-item rule and the human approval step."""

import pytest

from agentic_workflow.agents.validation_agent import ValidationAgent
from agentic_workflow.tools.data_validator import DataValidator
from agentic_workflow.workflows.engine import WorkflowEngine
from agentic_workflow.workflows.state import StepStatus, WorkflowStatus
from tests.helpers import StaticPlanner, step

SUM_RULE = [{"field": "line_items", "rule": "sum_equals", "value": "total_amount"}]


def invoice(total, *amounts):
    return {"total_amount": total, "line_items": [{"amount": a} for a in amounts]}


@pytest.mark.parametrize("data", [invoice(0.3, 0.1, 0.2), invoice(4500, 4000, 500)])
def test_line_items_that_add_up_pass(data):
    assert DataValidator().validate(data, rules=SUM_RULE).valid
    assert ValidationAgent().validate(data, SUM_RULE).valid


def test_wrong_total_says_both_numbers():
    result = DataValidator().validate(invoice(4950, 4000, 500), rules=SUM_RULE)
    assert not result.valid
    assert result.violations[0].message == (
        "'line_items' add up to 4500.00 but 'total_amount' is 4950.00"
    )


@pytest.mark.parametrize(
    "data",
    [
        {"total_amount": 1},
        invoice(0),
        invoice("10", 10),
        invoice(10, "10"),
        invoice(10, True),
        invoice(1.005, 1.005),
        {"total_amount": 1, "line_items": [1]},
    ],
)
def test_line_items_that_cannot_be_added_fail(data):
    assert not DataValidator().validate(data, rules=SUM_RULE).valid


def test_unknown_rule_does_not_pass():
    assert not DataValidator().validate({"a": 1}, rules=[{"field": "a", "rule": "sparkles"}]).valid


def approval_engine(tmp_path):
    engine = WorkflowEngine(
        planning_agent=StaticPlanner(
            step(1),
            step(2, "human_approval", depends_on=[1], inputs={"amount": "{{step_1.value}}"}),
            step(3, "post", depends_on=[2]),
        ),
        state_backend="file",
        state_dir=str(tmp_path),
    )
    posted = []
    engine.register_tool("ok", lambda i: {"value": 7})
    engine.register_tool("post", lambda i: posted.append(i) or {})
    return engine, posted


def test_approval_pauses_the_run_before_the_next_step(tmp_path):
    engine, posted = approval_engine(tmp_path)
    state = engine.run("x")
    assert state.status == WorkflowStatus.PAUSED
    assert state.step_records[2].status == StepStatus.WAITING
    assert state.events[-2]["type"] == "approval_requested"
    assert state.events[-2]["request"] == {"amount": 7}
    assert posted == []
    assert engine.resume(state.workflow_id).status == WorkflowStatus.PAUSED


def test_approval_continues_the_run(tmp_path):
    engine, posted = approval_engine(tmp_path)
    paused = engine.run("x")
    state = engine.resume(paused.workflow_id, approved=True)
    assert state.status == WorkflowStatus.COMPLETED
    assert len(posted) == 1


def test_rejection_stops_the_run_for_good(tmp_path):
    engine, posted = approval_engine(tmp_path)
    paused = engine.run("x")
    state = engine.resume(paused.workflow_id, approved=False)
    assert state.status == WorkflowStatus.CANCELLED
    assert state.step_records[2].status == StepStatus.FAILED
    assert engine.resume(state.workflow_id, approved=True).status == WorkflowStatus.CANCELLED
    assert posted == []


def test_an_answer_with_nothing_to_approve_is_an_error(tmp_path):
    engine, _ = approval_engine(tmp_path)
    engine.register_tool("post", lambda i: {"error": "down"})
    failed = engine.resume(engine.run("x").workflow_id, approved=True)
    with pytest.raises(ValueError):
        engine.resume(failed.workflow_id, approved=True)
