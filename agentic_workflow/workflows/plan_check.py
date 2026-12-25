"""Reject a plan that could not run, before any of it runs."""

from __future__ import annotations

from agentic_workflow.agents.planning_agent import WorkflowPlan


class PlanError(ValueError):
    """The plan is not safe to start."""


def check_plan(plan: WorkflowPlan, known_tools: set[str]) -> None:
    """Raise ``PlanError`` for duplicate ids, unknown tools, missing dependencies or cycles."""
    if not plan.steps:
        raise PlanError("Plan rejected: it has no steps")
    ids = [s.step_id for s in plan.steps]
    if len(ids) != len(set(ids)):
        raise PlanError("Plan rejected: duplicate step ids")
    for step in plan.steps:
        if step.tool not in known_tools:
            raise PlanError(f"Plan rejected: step {step.step_id} uses unknown tool '{step.tool}'")
        missing = sorted(set(step.depends_on) - set(ids))
        if missing:
            raise PlanError(f"Plan rejected: step {step.step_id} has a missing dependency {missing}")

    done: set[int] = set()
    while len(done) < len(ids):
        ready = plan.get_ready_steps(done)
        if not ready:
            stuck = sorted(set(ids) - done)
            raise PlanError(f"Plan rejected: dependency cycle involving steps {stuck}")
        done.update(s.step_id for s in ready)
