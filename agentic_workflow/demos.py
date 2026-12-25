"""Run the built-in workflows against the simulated services."""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from agentic_workflow.agents.planning_agent import PlanningAgent
from agentic_workflow.simulated.services import SAMPLES, SimulatedServices
from agentic_workflow.tools.data_validator import DataValidator
from agentic_workflow.tools.document_processor import DocumentProcessor
from agentic_workflow.workflows.definitions import BUILT_IN_WORKFLOWS
from agentic_workflow.workflows.engine import WorkflowEngine
from agentic_workflow.workflows.state import WorkflowState, WorkflowStatus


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


# ── Demo cases ────────────────────────────────────────────────────────────────

# name -> (workflow, what it shows)
CASES: dict[str, tuple[str, str]] = {
    "good_invoice": ("invoice_processing", "A correct invoice is approved and posted"),
    "wrong_total": ("invoice_processing", "A wrong total stops the run before the ERP post"),
    "rejected_invoice": ("invoice_processing", "A person rejects the payment"),
    "temporary_failure": ("invoice_processing", "The ERP fails once and the step is retried"),
    "killed_and_resumed": ("invoice_processing", "The process is killed midway, then resumed"),
    "document_review": ("document_review", "A contract is checked and filed"),
    "customer_onboarding": ("customer_onboarding", "An application becomes an account"),
    "data_pipeline": ("data_pipeline", "Two sources are merged and loaded"),
}

_ERP_POST = "POST /erp/invoices"


def run_case(name: str, state_dir: str, latency: float = 0.25) -> WorkflowState:
    """Run one demo case for real and return its final state."""
    workflow_name, _ = CASES[name]
    workflow = BUILT_IN_WORKFLOWS[workflow_name]
    context = dict(workflow["context"])
    if name == "wrong_total":
        context["document"] = (SAMPLES / "invoice_wrong_total.json").read_text()
    faults = {_ERP_POST: 1} if name == "temporary_failure" else None
    engine = build_engine(state_dir, SimulatedServices(latency=latency, faults=faults))
    state = engine.run(workflow["objective"], context=context, workflow_name=workflow_name)

    if state.status != WorkflowStatus.PAUSED:
        return state
    if name == "killed_and_resumed":
        # A separate process approves, then is killed during the ERP post.
        child = subprocess.run(
            [sys.executable, "-m", "agentic_workflow.demos", state_dir, state.workflow_id],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True,
            timeout=60,
        )
        if child.returncode == 0:
            raise RuntimeError("The process that should have been killed finished instead")
        return engine.resume(state.workflow_id)
    return engine.resume(state.workflow_id, approved=name != "rejected_invoice")


def export_run(state: WorkflowState, case: str = "") -> dict[str, Any]:
    """A run's plan and real events, with each event timed from the first."""

    def at(event: dict[str, Any]) -> datetime:
        return datetime.fromisoformat(event["at"])

    start = at(state.events[0])
    return {
        "case": case,
        "description": CASES[case][1] if case else "",
        "workflow": state.workflow_name,
        "workflow_id": state.workflow_id,
        "status": state.status.value,
        "error": state.error_message,
        "note": "Sample data and simulated services",
        "plan": state.plan.get("steps", []),
        "events": [
            {**event, "t_ms": int((at(event) - start).total_seconds() * 1000)}
            for event in state.events
        ],
    }


if __name__ == "__main__":
    # The process that gets killed: approve the paused run and die at the ERP post.
    directory, run_id = sys.argv[1:3]
    build_engine(directory, SimulatedServices(kill_on=_ERP_POST)).resume(run_id, approved=True)
