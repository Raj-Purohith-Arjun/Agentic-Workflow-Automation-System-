"""Engine behaviour: retries, honest failure, parallelism, timeout, plans, resume."""

import threading
import time

import pytest

from agentic_workflow.agents.execution_agent import ExecutionAgent
from agentic_workflow.agents.planning_agent import PlanStep
from agentic_workflow.agents.validation_agent import ValidationAgent
from agentic_workflow.workflows.engine import WorkflowEngine
from agentic_workflow.workflows.state import StepStatus, WorkflowState, WorkflowStatus
from tests.helpers import StaticPlanner, step


def make_engine(*steps, **kwargs) -> WorkflowEngine:
    kwargs.setdefault("retry_delay", 0)
    engine = WorkflowEngine(planning_agent=StaticPlanner(*steps), **kwargs)
    engine.register_tool("ok", lambda i: {"value": 1})
    return engine


def counting(result):
    calls = []

    def tool(inputs):
        calls.append(inputs)
        return result

    return tool, calls


def test_always_failing_step_stops_at_retry_limit():
    engine = make_engine(step(1, "bad", on_failure="retry"), max_retries=2)
    bad, calls = counting({"error": "boom"})
    engine.register_tool("bad", bad)
    state = engine.run("x")
    assert len(calls) == 3
    assert state.status == WorkflowStatus.FAILED
    assert state.step_records[1].retry_count == 2
    assert "boom" in state.error_message


@pytest.mark.parametrize(
    "result", [{"error": "boom"}, {"ok": False}, {"success": False}, {"valid": False}]
)
def test_reported_failure_is_never_recorded_as_completed(result):
    engine = make_engine(step(1, "bad"))
    engine.register_tool("bad", lambda i: result)
    state = engine.run("x")
    assert state.step_records[1].status == StepStatus.FAILED
    assert state.completed_step_ids == set()
    assert state.status == WorkflowStatus.FAILED


def test_unregistered_tool_fails_the_step():
    result = ExecutionAgent().execute(PlanStep(1, "s", "d", "nope"))
    assert result.status == "failure"
    assert "not registered" in result.notes


def test_step_output_is_the_tools_output():
    agent = ExecutionAgent({"t": lambda i: {"total": 42}})
    assert agent.execute(PlanStep(1, "s", "d", "t")).output == {"total": 42}


def test_nested_and_dotted_references_resolve():
    seen, calls = counting({"ok": True})
    agent = ExecutionAgent({"t": seen})
    agent.execute(
        PlanStep(2, "s", "d", "t", {"body": {"id": "{{step_1.body.id}}"}}),
        previous_outputs={1: {"body": {"id": "V-1"}}},
    )
    assert calls[0] == {"body": {"id": "V-1"}}


def test_unresolved_reference_fails_the_step():
    agent = ExecutionAgent({"t": lambda i: {}})
    result = agent.execute(PlanStep(2, "s", "d", "t", {"a": "{{step_1.missing}}"}))
    assert result.status == "failure"


def test_custom_rule_without_api_key_does_not_pass():
    report = ValidationAgent().validate({"a": 1}, [{"field": "a", "rule": "custom", "value": "is nice"}])
    assert report.valid is False


def test_independent_steps_run_in_parallel():
    engine = make_engine(step(1, "meet"), step(2, "meet"), step(3, depends_on=[1, 2]))
    barrier = threading.Barrier(2, timeout=2)

    def meet(inputs):
        barrier.wait()  # raises unless both steps are running at once
        return {}

    engine.register_tool("meet", meet)
    assert engine.run("x").status == WorkflowStatus.COMPLETED


def test_workflow_timeout_is_enforced():
    engine = make_engine(step(1, "slow"), step(2, depends_on=[1]), timeout_seconds=0.2)
    engine.register_tool("slow", lambda i: time.sleep(3) or {})
    started = time.monotonic()
    state = engine.run("x")
    assert time.monotonic() - started < 1.5
    assert state.status == WorkflowStatus.FAILED
    assert "timed out" in state.error_message
    assert state.step_records[1].status == StepStatus.FAILED
    assert 2 not in state.step_records


@pytest.mark.parametrize(
    "steps,reason",
    [
        ([step(1, depends_on=[2]), step(2, depends_on=[1])], "cycle"),
        ([step(1), step(2, "ghost")], "unknown tool"),
        ([step(1), step(2, depends_on=[9])], "missing dependency"),
        ([step(1), step(1)], "duplicate"),
    ],
)
def test_bad_plans_are_rejected_before_anything_runs(steps, reason):
    engine = make_engine(*steps)
    ran, calls = counting({})
    engine.register_tool("ok", ran)
    state = engine.run("x")
    assert state.status == WorkflowStatus.FAILED
    assert reason in state.error_message.lower()
    assert calls == [] and state.step_records == {}


def test_resume_continues_from_the_saved_plan(tmp_path):
    steps = (step(1, "first"), step(2, "flaky", depends_on=[1]))
    first, first_calls = counting({"v": 1})
    engine = make_engine(*steps, state_backend="file", state_dir=str(tmp_path))
    engine.register_tool("first", first)
    engine.register_tool("flaky", lambda i: {"error": "down"})
    failed = engine.run("x")
    assert failed.status == WorkflowStatus.FAILED

    # A new engine with no planner steps: the plan must come from the checkpoint.
    again = make_engine(state_backend="file", state_dir=str(tmp_path))
    again.register_tool("first", first)
    again.register_tool("flaky", lambda i: {"v": 2})
    done = again.resume(failed.workflow_id)
    assert done.status == WorkflowStatus.COMPLETED
    assert len(first_calls) == 1
    assert done.step_records[2].output == {"v": 2}


def test_resume_picks_up_a_run_killed_midway(tmp_path):
    engine = make_engine(step(1), step(2, depends_on=[1]), state_backend="file", state_dir=str(tmp_path))
    state = engine.run("x")
    # What a killed process leaves behind: still "running", step 2 in flight.
    state.status = WorkflowStatus.RUNNING
    state.step_records[2].status = StepStatus.RUNNING
    state.save(str(tmp_path))
    assert engine.resume(state.workflow_id).status == WorkflowStatus.COMPLETED
    assert WorkflowState.load(str(tmp_path), state.workflow_id).status == WorkflowStatus.COMPLETED
