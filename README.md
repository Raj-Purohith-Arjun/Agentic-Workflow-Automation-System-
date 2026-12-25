# Agentic Workflow Automation

[![website: live](https://img.shields.io/badge/website-live-brightgreen)](https://raj-purohith-arjun.github.io/portfolio/workflow-automation/)
[![CI](https://img.shields.io/github/actions/workflow/status/Raj-Purohith-Arjun/Agentic-Workflow-Automation-System-/ci.yml?branch=main&label=CI)](https://github.com/Raj-Purohith-Arjun/Agentic-Workflow-Automation-System-/actions/workflows/ci.yml)
[![python: 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/downloads/)
[![license: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

Runs a business task as a plan of dependent steps and checks the result of each one. A failed check stops the run, and a person can be asked before anything important happens.

```mermaid
flowchart LR
    G[Goal] --> P[Planner]
    P --> C{Plan check}
    C -->|cycle, unknown tool,<br>missing dependency| X[Rejected]
    C --> S[Steps run when their<br>dependencies are done]
    S --> V{Rules}
    V -->|fail| F[Run stops]
    V -->|pass| A{Human approval}
    A -->|reject| F
    A -->|approve| R[Result]
```

The diagram follows the invoice workflow. Only that workflow has an approval step.

## Quickstart

Needs Python 3.11 or newer. No API key is needed.

```bash
git clone https://github.com/Raj-Purohith-Arjun/Agentic-Workflow-Automation-System-.git
cd Agentic-Workflow-Automation-System-
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py                          # the four workflows
python main.py export-demos demo-runs   # eight demo cases, one JSON file each
pytest
```

**The offline demos use fixed plans, sample data and simulated services.** The plans are written by hand in [`offline_plans.py`](agentic_workflow/offline_plans.py). The step results are not: they come from running the tools. **The AI planner needs an OpenAI API key** (`OPENAI_API_KEY`, see `.env.example`); without one, only the four built-in goals have real plans.

## Real output

`python main.py invoice_processing` pauses for a person:

```text
Offline: fixed plans, sample data, simulated services.

invoice_processing: PAUSED                        
┏━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┓
┃ Step ┃ Name                ┃ Status  ┃ Retries ┃
┡━━━━━━╇━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━┩
│ 1    │ read_invoice        │ success │ 0       │
│ 2    │ find_vendor         │ success │ 0       │
│ 3    │ find_purchase_order │ success │ 0       │
│ 4    │ check_invoice       │ success │ 0       │
│ 5    │ approve_payment     │ waiting │ 0       │
│ 6    │ post_to_erp         │ not run │         │
│ 7    │ notify_approvers    │ not run │         │
└──────┴─────────────────────┴─────────┴─────────┘
Run id: 3583b050-e3ca-41a3-9fb0-e5180b38384e
Waiting for approval: {"invoice_number": "INV-1042", "vendor": "Example Supplies
Ltd", "total_amount": 4500.0}
  python main.py approve 3583b050-e3ca-41a3-9fb0-e5180b38384e
  python main.py reject 3583b050-e3ca-41a3-9fb0-e5180b38384e
```

Then `python main.py approve <run-id>` finishes it:

```text
invoice_processing: COMPLETED                     
┏━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┓
┃ Step ┃ Name                ┃ Status  ┃ Retries ┃
┡━━━━━━╇━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━┩
│ 1    │ read_invoice        │ success │ 0       │
│ 2    │ find_vendor         │ success │ 0       │
│ 3    │ find_purchase_order │ success │ 0       │
│ 4    │ check_invoice       │ success │ 0       │
│ 5    │ approve_payment     │ success │ 0       │
│ 6    │ post_to_erp         │ success │ 0       │
│ 7    │ notify_approvers    │ success │ 0       │
└──────┴─────────────────────┴─────────┴─────────┘
Run id: 3583b050-e3ca-41a3-9fb0-e5180b38384e
```

## What it does

| | |
|---|---|
| Plans | Plans with cycles, unknown tools, duplicate ids or missing dependencies are rejected before any step runs. |
| Steps | Independent steps run in parallel. A step fails if its tool reports an error or its rules do not pass. |
| Retries | A step marked `retry` is tried at most 3 times, then the run stops. |
| Timeout | `WORKFLOW_TIMEOUT_SECONDS` (default 300) bounds the whole run. |
| Approval | A `human_approval` step pauses the run: `approve` continues it, `reject` cancels it. |
| Resume | The plan and every step are saved. `resume <run-id>` continues without rerunning finished steps. |
| Events | `export <run-id>` prints the plan and what actually happened as JSON. |

## Workflows

| Name | Steps | What it does |
|---|---|---|
| `invoice_processing` | 7 | Checks vendor, purchase order, fields and line-item total, asks for approval, posts, notifies |
| `document_review` | 5 | Extracts key terms from a contract and checks them against rules |
| `customer_onboarding` | 7 | Checks an application, runs identity and credit checks, creates the account |
| `data_pipeline` | 6 | Pulls two sources, removes duplicates, checks and loads them |

## Code

| Path | Contents |
|---|---|
| `agentic_workflow/workflows/engine.py` | Scheduling, retries, timeout, approval, resume |
| `agentic_workflow/workflows/plan_check.py` | Plan rejection |
| `agentic_workflow/tools/data_validator.py` | Rules, including `sum_equals` for line items |
| `agentic_workflow/agents/planning_agent.py` | AI planner, or the fixed plan |
| `agentic_workflow/simulated/services.py` | Simulated ERP, vendor, KYC, credit, compliance, warehouse and notification services |

## Limits

- Every external system in the demos is simulated. Nothing is sent anywhere.
- The AI planner is not covered by an end-to-end test against a real model.
- A timeout stops the run, but cannot cancel a tool call already in progress.
- A step that was in flight when a process died runs again on resume, so tools that write must be safe to repeat.
- Runs are saved as local JSON files. One process should work on a run at a time.

## License

[Apache 2.0](LICENSE)
