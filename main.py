"""
Agentic Workflow Automation System – command line.

    python main.py                       run the four workflows
    python main.py invoice_processing    run one workflow
    python main.py --list                list the workflows
    python main.py approve <run-id>      answer a paused run (or: reject)
    python main.py resume <run-id>       continue a failed or killed run
    python main.py export <run-id>       print a run's events as JSON
    python main.py export-demos <dir>    run every demo case and export each one

The demos use sample data and simulated services. Without OPENAI_API_KEY (or
with --offline) each workflow uses its fixed plan.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from agentic_workflow.config.settings import settings
from agentic_workflow.demos import CASES, build_engine, export_run, run_case
from agentic_workflow.simulated.services import SimulatedServices
from agentic_workflow.workflows.definitions import BUILT_IN_WORKFLOWS
from agentic_workflow.workflows.state import WorkflowState, WorkflowStatus

console = Console()

COMMANDS = ("approve", "reject", "resume", "export", "export-demos")


def print_run(state: WorkflowState) -> None:
    """Show each step, then what to do next."""
    table = Table(title=f"{state.workflow_name}: {state.status.value.upper()}", title_justify="left")
    for column in ("Step", "Name", "Status", "Retries"):
        table.add_column(column)
    for step in state.plan.get("steps", []):
        record = state.step_records.get(step["step_id"])
        table.add_row(
            str(step["step_id"]),
            step["name"],
            record.status.value if record else "not run",
            str(record.retry_count) if record else "",
        )
    console.print(table)
    if state.error_message:
        console.print(escape(state.error_message))
    console.print(f"Run id: {state.workflow_id}")
    if state.status == WorkflowStatus.PAUSED:
        request = next(e for e in reversed(state.events) if e["type"] == "approval_requested")
        console.print(f"Waiting for approval: {escape(json.dumps(request['request']))}")
        console.print(f"  python main.py approve {state.workflow_id}")
        console.print(f"  python main.py reject {state.workflow_id}")


def _ok(state: WorkflowState) -> int:
    return 0 if state.status in (WorkflowStatus.COMPLETED, WorkflowStatus.PAUSED) else 1


def _write(data: dict, path: str) -> None:
    text = json.dumps(data, indent=2)
    if not path:
        print(text)
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the demo workflows")
    parser.add_argument("command", nargs="?", help=f"a workflow name, or one of {', '.join(COMMANDS)}")
    parser.add_argument("target", nargs="?", help="run id, or the folder for export-demos")
    parser.add_argument("--list", action="store_true", help="list the workflows")
    parser.add_argument("--offline", action="store_true", help="use the fixed plans even if a key is set")
    parser.add_argument("--out", default="", help="file for export (default: print)")
    parser.add_argument("--state-dir", default=settings.workflow_state_dir, help="where runs are saved")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.CRITICAL)

    if args.list:
        for key, workflow in BUILT_IN_WORKFLOWS.items():
            console.print(f"{key} – {workflow['description']}")
        return 0

    if args.command in COMMANDS and not args.target:
        parser.error(f"{args.command} needs a {'folder' if args.command == 'export-demos' else 'run id'}")

    if args.command == "export-demos":
        for name in CASES:
            state = run_case(name, args.state_dir)
            _write(export_run(state, name), str(Path(args.target) / f"{name}.json"))
            console.print(f"{name}: {state.status.value}")
        return 0

    if args.command == "export":
        try:
            state = WorkflowState.load(args.state_dir, args.target)
        except FileNotFoundError as exc:
            console.print(escape(str(exc)))
            return 1
        _write(export_run(state), args.out)
        return 0

    engine = build_engine(args.state_dir, SimulatedServices(), offline=args.offline)

    if args.command in ("approve", "reject", "resume"):
        approved = {"approve": True, "reject": False, "resume": None}[args.command]
        try:
            state = engine.resume(args.target, approved=approved)
        except ValueError as exc:
            console.print(escape(str(exc)))
            return 1
        if state is None:
            console.print(f"No saved run with id {args.target}")
            return 1
        print_run(state)
        return 0 if args.command == "reject" else _ok(state)

    if args.command and args.command not in BUILT_IN_WORKFLOWS:
        console.print(f"Unknown workflow or command: {escape(args.command)}")
        return 1

    if not settings.has_llm_key or args.offline:
        console.print("Offline: fixed plans, sample data, simulated services.\n")
    else:
        console.print("AI planner, sample data, simulated services.\n")

    result = 0
    for name in [args.command] if args.command else BUILT_IN_WORKFLOWS:
        workflow = BUILT_IN_WORKFLOWS[name]
        state = engine.run(workflow["objective"], context=workflow["context"], workflow_name=name)
        print_run(state)
        console.print()
        result = max(result, _ok(state))
    return result


if __name__ == "__main__":
    sys.exit(main())
