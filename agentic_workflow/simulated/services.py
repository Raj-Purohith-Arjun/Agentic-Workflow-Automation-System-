"""
A simulated ERP, vendor directory, KYC, credit, compliance, warehouse and
notification service behind one ``api_client``-shaped callable.

It makes no network calls. It answers from the sample files and keeps what was
posted to it in memory, so the demos can show a tool really reading and writing.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from pathlib import Path
from typing import Any

SAMPLES = Path(__file__).resolve().parent.parent / "samples"

VENDORS = {"V-001": {"name": "Example Supplies Ltd", "status": "active"}}
PURCHASE_ORDERS = {"PO-7781": {"vendor_id": "V-001", "status": "open", "budget": 6000.00}}
COMPLIANCE_RULES = [
    {"field": "document_type", "rule": "required"},
    {"field": "parties", "rule": "required"},
    {"field": "effective_date", "rule": "pattern", "value": "[0-9]{4}-[0-9]{2}-[0-9]{2}"},
    {"field": "governing_law", "rule": "enum", "value": ["England and Wales", "Delaware"]},
    {"field": "liability_cap", "rule": "required"},
    {"field": "termination_notice_days", "rule": "min_value", "value": 30},
]


class SimulatedServices:
    """
    Parameters
    ----------
    latency:
        Seconds each call takes, so parallel steps visibly overlap.
    faults:
        ``{"POST /erp/invoices": n}`` makes the next n such calls return 503.
    kill_on:
        A ``"METHOD /path"`` at which the whole process is killed, to show that
        a run can be resumed.
    """

    def __init__(
        self,
        latency: float = 0.0,
        faults: dict[str, int] | None = None,
        kill_on: str = "",
    ) -> None:
        self.latency = latency
        self.faults = dict(faults or {})
        self.kill_on = kill_on
        self.erp: dict[str, str] = {}  # invoice number -> ERP id
        self.sent: list[dict[str, Any]] = []

    def __call__(self, inputs: dict[str, Any]) -> dict[str, Any]:
        method = str(inputs.get("method", "GET")).upper()
        path = str(inputs.get("endpoint", "/"))
        route = f"{method} {path}"
        if route == self.kill_on:
            os.kill(os.getpid(), getattr(signal, "SIGKILL", signal.SIGTERM))
        time.sleep(self.latency)
        if self.faults.get(route, 0) > 0:
            self.faults[route] -= 1
            return self._reply(path, 503, {}, "503 Service Unavailable (simulated)")
        return self._reply(path, *self._handle(method, path, inputs.get("body") or {}))

    @staticmethod
    def _reply(path: str, status: int, body: dict[str, Any], error: str = "") -> dict[str, Any]:
        return {
            "ok": 200 <= status < 300,
            "status_code": status,
            "body": body,
            "url": f"simulated://{path.lstrip('/')}",
            "error": error,
        }

    def _handle(self, method: str, path: str, body: dict[str, Any]) -> tuple:
        parent, _, item = path.rpartition("/")
        if method == "GET":
            tables = {"/vendors": VENDORS, "/purchase-orders": PURCHASE_ORDERS}
            if parent in tables and item in tables[parent]:
                return 200, tables[parent][item]
            if path == "/compliance/rules":
                return 200, {"rules": COMPLIANCE_RULES}
            if parent == "/records" and (SAMPLES / f"records_{item}.json").exists():
                records = json.loads((SAMPLES / f"records_{item}.json").read_text())
                return 200, {"records": records, "record_count": len(records)}
        if method == "POST":
            if path == "/erp/invoices":
                # Posting the same invoice twice returns the first record.
                number = body["invoice_number"]
                erp_id = self.erp.setdefault(number, f"ERP-{number}")
                return 201, {"erp_id": erp_id, "status": "created"}
            if path == "/notifications":
                self.sent.append(body)
                return 200, {"status": "sent", "message": body.get("message", "")}
            if path == "/kyc/checks":
                return 200, {"kyc_status": "approved", "risk_level": "low"}
            if path == "/credit/checks":
                return 200, {"credit_score": 712}
            if path == "/crm/customers":
                return 201, {"customer_id": "CUS-0001", "status": "created", "email": body["email"]}
            if path == "/reviews":
                return 201, {"review_id": "REV-0001", "status": "filed"}
            if path == "/transform/merge":
                merged = {r["id"]: r for source in body["sources"] for r in source}
                total = sum(len(source) for source in body["sources"])
                return 200, {
                    "records": list(merged.values()),
                    "ids": list(merged),
                    "record_count": len(merged),
                    "duplicates_removed": total - len(merged),
                }
            if path == "/warehouse/ingest":
                payload = json.dumps(body["records"], sort_keys=True).encode()
                return 201, {
                    "status": "loaded",
                    "record_count": len(body["records"]),
                    "checksum": hashlib.sha256(payload).hexdigest()[:12],
                }
        return 404, {}, f"404 {method} {path} (simulated)"
