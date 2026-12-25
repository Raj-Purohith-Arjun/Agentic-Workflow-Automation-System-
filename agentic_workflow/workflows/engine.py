"""
Stateful Workflow Engine – the central orchestrator.

Combines the PlanningAgent, ExecutionAgent, and ValidationAgent to drive a
complete multi-step business workflow from a natural-language objective to
a final validated result.

Key features
------------
* Dynamic planning: objective → WorkflowPlan via LLM
* Dependency-aware step scheduling
* Per-step retry logic (configurable attempts + back-off)
* Validation gate: each step output is validated before proceeding
* Independent steps run in parallel, under one workflow timeout
* The plan and every step are checkpointed (file backend), so a run can resume
* Observability: structured logging at every transition
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any, Callable

from agentic_workflow.agents.execution_agent import ExecutionAgent, StepResult
from agentic_workflow.agents.planning_agent import PlanStep, PlanningAgent, WorkflowPlan
from agentic_workflow.agents.validation_agent import ValidationAgent
from agentic_workflow.config.settings import settings
from agentic_workflow.workflows.plan_check import check_plan
from agentic_workflow.workflows.state import (
    StepStatus,
    WorkflowState,
    WorkflowStatus,
)

logger = logging.getLogger(__name__)

# Default tool descriptors injected into planning prompts
_DEFAULT_TOOLS: list[dict[str, Any]] = [
    {
        "name": "api_client",
        "description": "Make HTTP requests to external REST APIs",
        "parameters": {
            "endpoint": "string – relative URL path",
            "method": "string – GET | POST | PUT | DELETE | PATCH",
            "body": "object – request body (for POST/PUT)",
            "headers": "object – additional HTTP headers",
        },
    },
    {
        "name": "document_processor",
        "description": "Extract structured data from documents (text, JSON, CSV)",
        "parameters": {
            "content": "string – raw document text",
            "schema": "object – field extraction schema",
            "format": "string – text | json | csv | auto",
        },
    },
    {
        "name": "data_validator",
        "description": "Validate data against a JSON schema or business rules",
        "parameters": {
            "data": "object – data to validate",
            "schema": "object – JSON schema",
            "rules": "array – list of business rules",
        },
    },
]


class WorkflowEngine:
    """
    Central orchestrator for LLM-driven workflow automation.

    Usage
    -----
    .. code-block:: python

        engine = WorkflowEngine()
        engine.register_tool("api_client", my_api_client)
        state = engine.run("Process and validate all pending invoices")
        print(state.status)  # WorkflowStatus.COMPLETED
    """

    def __init__(
        self,
        planning_agent: PlanningAgent | None = None,
        execution_agent: ExecutionAgent | None = None,
        validation_agent: ValidationAgent | None = None,
        max_steps: int | None = None,
        max_retries: int = 2,
        state_backend: str | None = None,
        state_dir: str | None = None,
        on_step_complete: Callable[[WorkflowState, StepResult], None] | None = None,
        timeout_seconds: float | None = None,
        retry_delay: float = 1.0,
    ) -> None:
        self._planner = planning_agent or PlanningAgent()
        self._executor = execution_agent or ExecutionAgent()
        self._validator = validation_agent or ValidationAgent()
        self._max_steps = max_steps or settings.workflow_max_steps
        self._max_retries = max_retries
        self._state_backend = state_backend or settings.workflow_state_backend
        self._state_dir = state_dir or settings.workflow_state_dir
        self._on_step_complete = on_step_complete
        self._timeout = timeout_seconds or settings.workflow_timeout_seconds
        self._retry_delay = retry_delay

    # ── Public tool registration ──────────────────────────────────────────────

    def register_tool(self, name: str, callable_tool: Any) -> None:
        """Register an external tool/callable with the execution agent."""
        self._executor.register_tool(name, callable_tool)

    # ── Main entry point ──────────────────────────────────────────────────────

    def run(
        self,
        objective: str,
        context: dict[str, Any] | None = None,
        workflow_name: str = "workflow",
        available_tools: list[dict[str, Any]] | None = None,
        workflow_id: str | None = None,
    ) -> WorkflowState:
        """
        Execute a full workflow for the given objective.

        Parameters
        ----------
        objective:
            Natural-language description of the business goal.
        context:
            Optional additional context (user, environment, input data).
        workflow_name:
            Human-readable name for this workflow run.
        available_tools:
            Override the default tool registry descriptors (used in planning).
        workflow_id:
            Optional explicit workflow ID (auto-generated when omitted).

        Returns
        -------
        WorkflowState
            The final state after the workflow has completed or failed.
        """
        state = WorkflowState(
            workflow_id=workflow_id,
            workflow_name=workflow_name,
            objective=objective,
        )
        state.context = context or {}
        state.transition(WorkflowStatus.PLANNING)
        self._checkpoint(state)

        state.add_event("run_started", workflow=workflow_name, objective=objective)
        try:
            tools = available_tools or [
                t for t in _DEFAULT_TOOLS if t["name"] in self._known_tools()
            ]
            plan = self._plan(state, objective, tools, context)
            check_plan(plan, self._known_tools())
            state.plan = plan.to_dict()
            state.add_event("plan_ready", steps=state.plan["steps"])
            self._execute_plan(state, plan)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Workflow %s stopped: %s", state.workflow_id, exc)
            self._finish(state, WorkflowStatus.FAILED, str(exc))

        return state

    def resume(self, workflow_id: str) -> WorkflowState | None:
        """
        Continue a failed or interrupted run from its checkpoint.

        The saved plan is used as it is, and finished steps are not run again.
        Returns the updated state, or None if no checkpoint is found.
        """
        if self._state_backend != "file":
            logger.warning("resume() is only supported with the file state backend")
            return None
        try:
            state = WorkflowState.load(self._state_dir, workflow_id)
        except FileNotFoundError:
            logger.error("No checkpoint found for workflow %s", workflow_id)
            return None

        if state.status in (WorkflowStatus.COMPLETED, WorkflowStatus.CANCELLED):
            return state
        if not state.plan:
            logger.error("Checkpoint for %s has no plan", workflow_id)
            return state

        plan = WorkflowPlan.from_dict(state.plan)
        check_plan(plan, self._known_tools())
        unfinished = set(state.step_records) - state.completed_step_ids
        for step_id in unfinished:
            del state.step_records[step_id]
        state.error_message = ""
        state.completed_at = ""
        state.add_event("run_resumed", already_done=sorted(state.completed_step_ids))
        self._execute_plan(state, plan)
        return state

    # ── Internal orchestration ────────────────────────────────────────────────

    def _plan(
        self,
        state: WorkflowState,
        objective: str,
        tools: list[dict[str, Any]],
        context: dict[str, Any] | None,
    ) -> WorkflowPlan:
        logger.info("Planning workflow", extra={"workflow_id": state.workflow_id})
        plan = self._planner.plan(
            objective=objective,
            available_tools=tools,
            context=context,
        )
        state.plan_id = plan.plan_id
        state.total_steps = len(plan.steps)
        state.metadata["risk_level"] = plan.risk_level
        return plan

    def _known_tools(self) -> set[str]:
        return self._executor.tool_names

    def _finish(self, state: WorkflowState, status: WorkflowStatus, error: str = "") -> None:
        state.error_message = error
        state.transition(status)
        state.add_event(f"run_{status.value}", **({"error": error} if error else {}))
        self._checkpoint(state)

    def _execute_plan(self, state: WorkflowState, plan: WorkflowPlan) -> None:
        """
        Start every step whose dependencies are done, each on its own thread.

        A step that fails with an abort or retry policy stops new steps from
        starting; steps already running are allowed to finish and are recorded.
        """
        state.transition(WorkflowStatus.RUNNING)
        self._checkpoint(state)

        lock = threading.RLock()
        cancelled = threading.Event()
        finished: queue.Queue[tuple[PlanStep, bool]] = queue.Queue()
        running: dict[int, PlanStep] = {}
        deadline = time.monotonic() + self._timeout
        launched = 0
        failure = ""

        def work(step: PlanStep) -> None:
            success = False
            try:
                success = self._execute_step_with_retry(state, step, lock, cancelled)
            finally:
                finished.put((step, success))

        while True:
            with lock:
                done = state.completed_step_ids
            if not failure:
                for step in plan.get_ready_steps(done):
                    if step.step_id in running or launched >= self._max_steps:
                        continue
                    launched += 1
                    running[step.step_id] = step
                    # Daemon, so a tool that hangs cannot keep the process alive.
                    threading.Thread(target=work, args=(step,), daemon=True).start()
            if not running:
                break
            try:
                step, success = finished.get(timeout=max(deadline - time.monotonic(), 0))
            except queue.Empty:
                with lock:
                    cancelled.set()
                    message = f"Workflow timed out after {self._timeout}s"
                    for step_id in running:
                        state.record_step_failure(step_id, message)
                        state.add_event("step_failed", step_id=step_id, error=message)
                    self._finish(state, WorkflowStatus.FAILED, message)
                return
            del running[step.step_id]
            if success:
                continue
            with lock:
                if step.on_failure == "skip":
                    state.record_step_skip(step.step_id, step.name)
                    state.add_event("step_skipped", step_id=step.step_id)
                    self._checkpoint(state)
                else:
                    record = state.step_records[step.step_id]
                    failure = failure or (
                        f"Step {step.step_id} '{step.name}' failed: {record.error}; aborting"
                    )

        if not failure and state.completed_step_ids >= {s.step_id for s in plan.steps}:
            self._finish(state, WorkflowStatus.COMPLETED)
        else:
            self._finish(
                state,
                WorkflowStatus.FAILED,
                failure or "One or more required steps did not complete",
            )

    def _execute_step_with_retry(
        self,
        state: WorkflowState,
        step: PlanStep,
        lock: threading.RLock,
        cancelled: threading.Event,
    ) -> bool:
        """Run a step, at most ``max_retries`` extra times when its policy is retry."""
        max_attempts = self._max_retries + 1 if step.on_failure == "retry" else 1

        for attempt in range(1, max_attempts + 1):
            if attempt > 1:
                backoff = min(self._retry_delay * 2 ** (attempt - 2), 8)
                if cancelled.wait(backoff):
                    return False
            with lock:
                if cancelled.is_set():
                    return False
                if attempt > 1:
                    state.increment_retry(step.step_id)
                    state.add_event("step_retrying", step_id=step.step_id, attempt=attempt)
                state.record_step_start(step.step_id, step.name)
                state.add_event("step_started", step_id=step.step_id, attempt=attempt)
                previous = state.step_outputs
                self._checkpoint(state)

            result: StepResult = self._executor.execute(step=step, previous_outputs=previous)
            report = self._validator.validate(
                output=result.output,
                rules=[r.to_dict() for r in step.validation_rules],
            )
            # A failed tool call is reported as such; its rules add nothing.
            errors = (
                [result.notes]
                if not result.succeeded
                else [r.message for r in report.failed_rules]
            )
            passed = result.succeeded and report.valid
            result.validation_passed = passed
            result.validation_errors = errors

            with lock:
                if cancelled.is_set():
                    return False
                state.record_step_complete(step.step_id, result.output, passed, errors)
                if not passed:
                    state.step_records[step.step_id].error = "; ".join(errors)
                state.add_event(
                    "step_succeeded" if passed else "step_failed",
                    step_id=step.step_id,
                    attempt=attempt,
                    output={
                        k: v for k, v in result.output.items() if k not in ("raw_text", "chunks")
                    },
                    **({} if passed else {"error": "; ".join(errors)}),
                )
                self._checkpoint(state)
                if self._on_step_complete:
                    try:
                        self._on_step_complete(state, result)
                    except Exception:  # noqa: BLE001
                        pass  # callbacks must not crash the engine

            if passed:
                return True

        return False

    def _checkpoint(self, state: WorkflowState) -> None:
        """Persist state if the file backend is configured."""
        if self._state_backend == "file":
            try:
                state.save(self._state_dir)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to save workflow checkpoint: %s", exc)
