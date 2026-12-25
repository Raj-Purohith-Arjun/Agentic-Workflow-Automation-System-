"""
Agentic Workflow Automation System
===================================
Runs multi-step business workflows: plan the steps, call the tools, and check
every result against rules. The AI planner needs an API key.
"""

from agentic_workflow.agents import PlanningAgent, ExecutionAgent, ValidationAgent
from agentic_workflow.workflows import WorkflowEngine
from agentic_workflow.config.settings import Settings

__version__ = "1.0.0"
__all__ = [
    "PlanningAgent",
    "ExecutionAgent",
    "ValidationAgent",
    "WorkflowEngine",
    "Settings",
]
