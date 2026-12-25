"""Shared helpers: a planner that returns exactly the steps a test asks for."""

from agentic_workflow.agents.planning_agent import PlanningAgent, PlanStep, WorkflowPlan


class StaticPlanner(PlanningAgent):
    def __init__(self, *steps: dict) -> None:
        super().__init__()
        self._steps = steps

    def plan(self, objective, available_tools, context=None):
        return WorkflowPlan(
            plan_id="test-plan",
            objective=objective,
            steps=[PlanStep.from_dict(s) for s in self._steps],
        )


def step(step_id: int, tool: str = "ok", depends_on=(), **extra) -> dict:
    return {
        "step_id": step_id,
        "name": f"step_{step_id}",
        "description": "test step",
        "tool": tool,
        "depends_on": list(depends_on),
        **extra,
    }
