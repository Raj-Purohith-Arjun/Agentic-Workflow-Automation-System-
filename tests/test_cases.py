"""The demo cases and the event export."""

import json

import pytest

import main
from agentic_workflow.demos import CASES, export_run, run_case


def types(run):
    return [e["type"] for e in run["events"]]


def of(run, event_type, step_id):
    return [e for e in run["events"] if e["type"] == event_type and e.get("step_id") == step_id]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("runs")
    return {name: export_run(run_case(name, str(folder), latency=0), name) for name in CASES}


def test_good_invoice_is_approved_and_posted(runs):
    run = runs["good_invoice"]
    assert run["status"] == "completed"
    assert "approval_requested" in types(run) and of(run, "step_succeeded", 6)


def test_wrong_total_never_reaches_the_erp(runs):
    run = runs["wrong_total"]
    assert run["status"] == "failed"
    assert "4950.00" in of(run, "step_failed", 4)[0]["error"]
    assert not of(run, "step_started", 6)


def test_rejection_stops_the_run(runs):
    run = runs["rejected_invoice"]
    assert run["status"] == "cancelled" and not of(run, "step_started", 6)


def test_temporary_failure_recovers(runs):
    run = runs["temporary_failure"]
    assert run["status"] == "completed"
    assert "503" in of(run, "step_failed", 6)[0]["error"]
    assert of(run, "step_retrying", 6) and of(run, "step_succeeded", 6)


def test_killed_run_resumes_without_repeating_finished_steps(runs):
    run = runs["killed_and_resumed"]
    assert run["status"] == "completed"
    resumed = types(run).index("run_resumed", types(run).index("approval_answered") + 2)
    assert run["events"][resumed]["already_done"] == [1, 2, 3, 4, 5]
    # step 6 was in flight when the process died: started twice, finished once
    assert len(of(run, "step_started", 6)) == 2 and len(of(run, "step_succeeded", 6)) == 1
    for step_id in (1, 2, 3, 4):
        assert len(of(run, "step_started", step_id)) == 1


def test_export_is_json_with_times_and_plan(runs):
    run = json.loads(json.dumps(runs["good_invoice"]))
    assert len(run["plan"]) == 7
    assert run["events"][0]["t_ms"] == 0
    times = [e["t_ms"] for e in run["events"]]
    assert times == sorted(times)


def test_export_commands(tmp_path, capsys):
    assert main.main(["--state-dir", str(tmp_path), "data_pipeline"]) == 0
    workflow_id = next(tmp_path.glob("*.json")).stem
    out = tmp_path / "out" / "run.json"
    assert main.main(["--state-dir", str(tmp_path), "export", workflow_id, "--out", str(out)]) == 0
    assert json.loads(out.read_text())["status"] == "completed"


def test_approve_command_continues_a_paused_run(tmp_path):
    state_dir = ["--state-dir", str(tmp_path)]
    assert main.main([*state_dir, "invoice_processing"]) == 0
    workflow_id = next(tmp_path.glob("*.json")).stem
    assert main.main([*state_dir, "approve", workflow_id]) == 0
    assert json.loads((tmp_path / f"{workflow_id}.json").read_text())["status"] == "completed"
