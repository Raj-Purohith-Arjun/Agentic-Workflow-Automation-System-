"""
The fixed plan each built-in workflow uses when there is no API key.

The AI planner is not involved: these steps are written by hand. What happens
when they run is not scripted; every result comes from the tools.
"""

from __future__ import annotations

from typing import Any

from agentic_workflow.simulated.services import SAMPLES
from agentic_workflow.workflows.definitions import BUILT_IN_WORKFLOWS


def _step(step_id, name, description, tool, inputs, depends_on=(), rules=(), on_failure="abort"):
    return {
        "step_id": step_id,
        "name": name,
        "description": description,
        "tool": tool,
        "inputs": inputs,
        "depends_on": list(depends_on),
        "validation_rules": [{"value": None, **r} for r in rules],
        "on_failure": on_failure,
    }


def _api(endpoint, body=None):
    if body is None:
        return {"method": "GET", "endpoint": endpoint}
    return {"method": "POST", "endpoint": endpoint, "body": body}


def _status(*allowed):
    return [{"field": "body.status", "rule": "enum", "value": list(allowed)}]


def _invoice(document: str) -> list[dict[str, Any]]:
    fields = "{{step_1.extracted_fields."
    rules = BUILT_IN_WORKFLOWS["invoice_processing"]["validation_rules"]["invoice"]
    return [
        _step(1, "read_invoice", "Read the invoice", "document_processor",
              {"content": document, "format": "json"}),
        _step(2, "find_vendor", "Look up the vendor", "api_client",
              _api("/vendors/" + fields + "vendor_id}}"), [1],
              [{"field": "body.status", "rule": "enum", "value": ["active"]}], "retry"),
        _step(3, "find_purchase_order", "Look up the purchase order", "api_client",
              _api("/purchase-orders/" + fields + "purchase_order}}"), [1],
              [{"field": "body.status", "rule": "enum", "value": ["open"]}], "retry"),
        _step(4, "check_invoice", "Check the invoice against the rules", "data_validator",
              {"data": "{{step_1.extracted_fields}}", "rules": rules}, [1, 2, 3]),
        _step(5, "approve_payment", "A person approves the payment", "human_approval",
              {"invoice_number": fields + "invoice_number}}",
               "vendor": "{{step_2.body.name}}",
               "total_amount": fields + "total_amount}}"}, [4]),
        _step(6, "post_to_erp", "Post the invoice to the ERP", "api_client",
              _api("/erp/invoices", "{{step_1.extracted_fields}}"), [5],
              [{"field": "body.erp_id", "rule": "required"}], "retry"),
        _step(7, "notify_approvers", "Tell the approvers", "api_client",
              _api("/notifications", {
                  "message": "Posted " + fields + "invoice_number}} as {{step_6.body.erp_id}}"}),
              [6], _status("sent"), "retry"),
    ]


def _contract(document: str) -> list[dict[str, Any]]:
    wanted = ["document_type", "parties", "effective_date", "governing_law",
              "liability_cap", "termination_notice_days"]
    return [
        _step(1, "read_contract", "Pull the key terms out of the contract", "document_processor",
              {"content": document, "format": "text", "schema": {f: f for f in wanted}}),
        _step(2, "fetch_rules", "Fetch the compliance rules", "api_client",
              _api("/compliance/rules"), rules=[{"field": "body.rules", "rule": "min_length", "value": 1}],
              on_failure="retry"),
        _step(3, "check_compliance", "Check the terms against the rules", "data_validator",
              {"data": "{{step_1.extracted_fields}}", "rules": "{{step_2.body.rules}}"}, [1, 2]),
        _step(4, "file_review", "File the review summary", "api_client",
              _api("/reviews", {"terms": "{{step_1.extracted_fields}}",
                                "rules_checked": "{{step_3.checked_rules}}"}),
              [3], _status("filed"), "retry"),
        _step(5, "notify_legal", "Tell the legal team", "api_client",
              _api("/notifications", {"message": "Review {{step_4.body.review_id}} is ready"}),
              [4], _status("sent"), "retry"),
    ]


def _onboarding(document: str) -> list[dict[str, Any]]:
    applicant = "{{step_1.extracted_fields}}"
    rules = BUILT_IN_WORKFLOWS["customer_onboarding"]["validation_rules"]["customer"]
    return [
        _step(1, "read_application", "Read the application", "document_processor",
              {"content": document, "format": "json"}),
        _step(2, "check_fields", "Check the form is complete", "data_validator",
              {"data": applicant, "rules": rules[:3]}, [1]),
        _step(3, "kyc_check", "Run the identity check", "api_client",
              _api("/kyc/checks", applicant), [2],
              [{"field": "body.kyc_status", "rule": "required"}], "retry"),
        _step(4, "credit_check", "Run the credit check", "api_client",
              _api("/credit/checks", applicant), [2],
              [{"field": "body.credit_score", "rule": "required"}], "retry"),
        _step(5, "check_eligibility", "Check the results allow an account", "data_validator",
              {"data": {"kyc_status": "{{step_3.body.kyc_status}}",
                        "credit_score": "{{step_4.body.credit_score}}"},
               "rules": rules[3:]}, [3, 4]),
        _step(6, "create_account", "Create the account", "api_client",
              _api("/crm/customers", applicant), [5],
              [{"field": "body.customer_id", "rule": "required"}], "retry"),
        _step(7, "send_welcome", "Send the welcome message", "api_client",
              _api("/notifications", {"message": "Welcome, {{step_1.extracted_fields.first_name}}"}),
              [6], _status("sent"), "retry"),
    ]


def _pipeline(_: str) -> list[dict[str, Any]]:
    return [
        _step(1, "pull_crm", "Pull records from the first source", "api_client",
              _api("/records/crm"), rules=[{"field": "body.record_count", "rule": "min_value", "value": 1}],
              on_failure="retry"),
        _step(2, "pull_billing", "Pull records from the second source", "api_client",
              _api("/records/billing"), rules=[{"field": "body.record_count", "rule": "min_value", "value": 1}],
              on_failure="retry"),
        _step(3, "merge_records", "Merge and remove duplicates", "api_client",
              _api("/transform/merge", {"sources": ["{{step_1.body.records}}", "{{step_2.body.records}}"]}),
              [1, 2], on_failure="retry"),
        _step(4, "check_batch", "Check the merged batch", "data_validator",
              {"data": "{{step_3.body}}", "rules": [
                  {"field": "records", "rule": "min_length", "value": 1},
                  {"field": "ids", "rule": "unique"}]}, [3]),
        _step(5, "load_warehouse", "Load the warehouse", "api_client",
              _api("/warehouse/ingest", {"records": "{{step_3.body.records}}"}), [4],
              [{"field": "body.checksum", "rule": "required"}], "retry"),
        _step(6, "report_run", "Report the run", "api_client",
              _api("/notifications", {"message": "Loaded {{step_5.body.record_count}} records"}),
              [5], _status("sent"), "retry"),
    ]


# workflow -> (plan builder, sample document it reads by default)
_PLANS = {
    "invoice_processing": (_invoice, "invoice_good.json"),
    "document_review": (_contract, "contract.txt"),
    "customer_onboarding": (_onboarding, "application.json"),
    "data_pipeline": (_pipeline, ""),
}


def offline_plan(objective: str, context: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """The fixed plan for a built-in objective, or None for any other objective."""
    for name, definition in BUILT_IN_WORKFLOWS.items():
        if definition["objective"] != objective:
            continue
        build, sample = _PLANS[name]
        document = (context or {}).get("document") or (
            (SAMPLES / sample).read_text() if sample else ""
        )
        return {"plan_id": f"offline-{name}", "objective": objective, "steps": build(document)}
    return None
