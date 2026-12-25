"""Run the built-in workflows against the simulated services."""

from __future__ import annotations

from typing import Any

from agentic_workflow.agents.planning_agent import PlanningAgent
from agentic_workflow.simulated.services import SimulatedServices
from agentic_workflow.tools.data_validator import DataValidator
from agentic_workflow.tools.document_processor import DocumentProcessor
from agentic_workflow.workflows.engine import WorkflowEngine


def build_engine(
    state_dir: str,
    services: SimulatedServices,
    offline: bool = True,
    **engine_options: Any,
) -> WorkflowEngine:
    """An engine whose api_client is the simulated services and which checkpoints to disk."""
    engine = WorkflowEngine(
        planning_agent=PlanningAgent(offline=offline),
        state_backend="file",
        state_dir=state_dir,
        retry_delay=engine_options.pop("retry_delay", 0.3),
        **engine_options,
    )
    engine.register_tool("api_client", services)
    engine.register_tool("document_processor", DocumentProcessor())
    engine.register_tool("data_validator", DataValidator())
    return engine
