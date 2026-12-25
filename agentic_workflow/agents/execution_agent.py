"""
Execution agent – runs a single workflow step by calling its registered tool.

The step's output is always the tool's own return value. No model call is made
here: a step succeeds or fails based on what the tool reported.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from agentic_workflow.agents.planning_agent import PlanStep

logger = logging.getLogger(__name__)

_REFERENCE = re.compile(r"\{\{step_(\d+)\.([\w.]+)\}\}")


@dataclass
class StepResult:
    """The outcome of executing one workflow step."""

    step_id: int
    status: Literal["success", "failure", "partial"]
    output: dict[str, Any] = field(default_factory=dict)
    validation_passed: bool = True
    validation_errors: list[str] = field(default_factory=list)
    execution_time_ms: int = 0
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StepResult":
        return cls(
            step_id=data.get("step_id", 0),
            status=data.get("status", "failure"),
            output=data.get("output", {}),
            validation_passed=data.get("validation_passed", False),
            validation_errors=data.get("validation_errors", []),
            execution_time_ms=data.get("execution_time_ms", 0),
            notes=data.get("notes", ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "status": self.status,
            "output": self.output,
            "validation_passed": self.validation_passed,
            "validation_errors": self.validation_errors,
            "execution_time_ms": self.execution_time_ms,
            "notes": self.notes,
        }

    @property
    def succeeded(self) -> bool:
        return self.status == "success"


def reported_error(output: dict[str, Any]) -> str:
    """Return why the tool says it failed, or an empty string if it did not."""
    if output.get("error"):
        return str(output["error"])
    if output.get("valid") is False:
        messages = [v.get("message", "") for v in output.get("violations", [])]
        return "; ".join(m for m in messages if m) or "validation failed"
    if output.get("success") is False:
        return "; ".join(output.get("errors", [])) or "tool reported failure"
    if output.get("ok") is False:
        return f"request failed with status {output.get('status_code', 'unknown')}"
    return ""


class ExecutionAgent:
    """Executes a single ``PlanStep`` with the tools registered on it."""

    def __init__(self, tool_registry: dict[str, Any] | None = None) -> None:
        # tool_registry maps tool name -> callable(inputs) -> dict
        self._tools: dict[str, Any] = tool_registry or {}

    def register_tool(self, name: str, callable_tool: Any) -> None:
        """Register a tool callable under the given name."""
        self._tools[name] = callable_tool

    @property
    def tool_names(self) -> set[str]:
        return set(self._tools)

    def execute(
        self,
        step: PlanStep,
        previous_outputs: dict[int, dict[str, Any]] | None = None,
    ) -> StepResult:
        """Call the step's tool and report what it returned."""
        logger.info(
            "Executing step",
            extra={"step_id": step.step_id, "tool": step.tool, "step_name": step.name},
        )
        start = time.monotonic()
        output = self._invoke_tool(step, previous_outputs or {})
        error = reported_error(output)
        return StepResult(
            step_id=step.step_id,
            status="failure" if error else "success",
            output=output,
            execution_time_ms=int((time.monotonic() - start) * 1000),
            notes=error,
        )

    def _invoke_tool(
        self,
        step: PlanStep,
        previous_outputs: dict[int, dict[str, Any]],
    ) -> dict[str, Any]:
        if step.tool not in self._tools:
            return {"error": f"Tool '{step.tool}' is not registered"}
        try:
            inputs = self._resolve_inputs(step.inputs, previous_outputs)
            output = self._tools[step.tool](inputs)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Tool invocation failed: %s: %s", step.tool, exc)
            return {"error": str(exc) or type(exc).__name__}
        return output if isinstance(output, dict) else {"result": output}

    def _resolve_inputs(
        self,
        inputs: dict[str, Any],
        previous_outputs: dict[int, dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Resolve ``{{step_N.path.to.field}}`` references, at any depth, against
        previous step outputs. A reference that points nowhere is an error.
        """

        def lookup(match: re.Match[str]) -> Any:
            current: Any = previous_outputs.get(int(match.group(1)))
            for part in match.group(2).split("."):
                if not isinstance(current, dict) or part not in current:
                    raise ValueError(f"Unresolved reference {match.group(0)}")
                current = current[part]
            return current

        def resolve(value: Any) -> Any:
            if isinstance(value, dict):
                return {k: resolve(v) for k, v in value.items()}
            if isinstance(value, list):
                return [resolve(v) for v in value]
            if not isinstance(value, str):
                return value
            whole = _REFERENCE.fullmatch(value)
            if whole:
                return lookup(whole)
            return _REFERENCE.sub(lambda m: str(lookup(m)), value)

        return resolve(inputs)
