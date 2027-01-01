#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local checker for AI-03 output (Python 3 standard library only).

Usage:
    python check.py output.json public.json

Checks:
  * output.json has non-empty `decisions` and non-empty `details`
  * decision values are from {clean, review, duplicate}
  * decisions keys match public.json decisions keys and values match
  * every decision is traceable in details.invoices with reasons/evidence
  * clean documents have no errors and do not change balances negatively,
    non-clean documents leave balances unchanged
  * numbers in key fields are JSON numbers (not strings)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ALLOWED = {"clean", "review", "duplicate"}


def fail(msg: str) -> None:
    print(f"FAIL: {msg}")


def check(output_path: Path, public_path: Path) -> bool:
    problems: list[str] = []

    def err(msg: str) -> None:
        problems.append(msg)
        fail(msg)

    try:
        out = json.loads(output_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        err(f"cannot read output JSON: {exc}")
        return False
    try:
        pub = json.loads(public_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        err(f"cannot read public JSON: {exc}")
        return False

    if not isinstance(out, dict):
        err("output root must be an object")
        return False
    decisions = out.get("decisions")
    details = out.get("details")
    if not isinstance(decisions, dict) or not decisions:
        err("`decisions` must be a non-empty object")
        return False
    if not details or not isinstance(details, (dict, list)):
        err("`details` must be a non-empty object or list")
        return False
    if not isinstance(details, dict) or not isinstance(details.get("invoices"), dict):
        err("`details.invoices` must be an object keyed by invoice id")
        return False

    inv_details = details["invoices"]

    # valid enums and basic traceability
    for key, decision in decisions.items():
        if not isinstance(key, str) or not key:
            err(f"invalid decision key: {key!r}")
            continue
        if decision not in ALLOWED:
            err(f"{key}: decision {decision!r} is not one of {sorted(ALLOWED)}")
            continue
        det = inv_details.get(key)
        if not isinstance(det, dict):
            err(f"{key}: missing details.invoices[{key}] evidence")
            continue
        if det.get("decision") != decision:
            err(f"{key}: details decision {det.get('decision')!r} != decisions value {decision!r}")
        reasons = det.get("reasons")
        if not isinstance(reasons, list):
            err(f"{key}: details reasons must be a list")
            continue
        if decision == "clean":
            if reasons:
                err(f"{key}: clean invoice has reasons {reasons}")
            if det.get("errors"):
                err(f"{key}: clean invoice has errors")
            if det.get("total_difference") not in (0, 0.0, None):
                err(f"{key}: clean invoice total_difference must be 0, got {det.get('total_difference')!r}")
            for c in det.get("line_checks") or []:
                if c.get("matched_item_id") is None:
                    err(f"{key}: clean invoice line {c.get('line_no')} has no matched_item_id")
                if c.get("price_match") is False or c.get("qty_within_remaining") is False:
                    err(f"{key}: clean invoice line {c.get('line_no')} failed a check")
        else:
            if not reasons:
                err(f"{key}: {decision} invoice must have at least one reason")
        if decision == "duplicate":
            if "duplicate_vendor_invoice" not in reasons:
                err(f"{key}: duplicate must include duplicate_vendor_invoice reason")
            if not det.get("duplicate_of"):
                err(f"{key}: duplicate must name duplicate_of")
            if not any(e.get("code") == "duplicate_vendor_invoice" and e.get("evidence") is not None for e in det.get("errors") or []):
                err(f"{key}: duplicate error must include evidence")
        # balances: non-clean must not change anything; clean must not increase balance
        before, after = det.get("balance_before"), det.get("balance_after")
        if isinstance(before, dict) and isinstance(after, dict):
            if set(before) != set(after):
                err(f"{key}: balance_before/after keys differ")
            else:
                for item_id in before:
                    b, a = before[item_id], after[item_id]
                    if not isinstance(b, (int, float)) or not isinstance(a, (int, float)):
                        err(f"{key}: balance for {item_id} must be numeric")
                        continue
                    if decision != "clean" and a != b:
                        err(f"{key}: {decision} invoice changed balance for {item_id} ({b} -> {a})")
                    if decision == "clean" and a > b:
                        err(f"{key}: clean invoice increased balance for {item_id} ({b} -> {a})")
                    if a < 0:
                        err(f"{key}: negative balance for {item_id}: {a}")
        elif decision == "clean":
            err(f"{key}: clean invoice missing balances")

    # public label comparison
    pub_decisions = pub.get("decisions") if isinstance(pub, dict) else None
    if not isinstance(pub_decisions, dict) or not pub_decisions:
        err("public.json must contain a non-empty `decisions` object")
    else:
        if set(pub_decisions) != set(decisions):
            missing = sorted(set(pub_decisions) - set(decisions))
            extra = sorted(set(decisions) - set(pub_decisions))
            err(f"decision keys mismatch public: missing={missing} extra={extra}")
        passed = 0
        for key, expected in pub_decisions.items():
            actual = decisions.get(key)
            if actual == expected:
                passed += 1
                print(f"OK   {key}: {actual}")
            else:
                err(f"{key}: expected {expected!r}, got {actual!r}")
        print(f"public decisions: {passed}/{len(pub_decisions)} matched")

    # summary reconstruction check
    summary = details.get("summary") if isinstance(details, dict) else None
    reconstructable = (summary or {}).get("reconstructable_from_clean_items", {})
    if isinstance(reconstructable, dict):
        for oid, info in reconstructable.items():
            if not isinstance(info, dict) or not info.get("ok"):
                err(f"order {oid}: final report is not reconstructable from clean items")

    if problems:
        print(f"RESULT: FAIL ({len(problems)} problem(s))")
        return False
    print(f"RESULT: PASS ({len(decisions)} decisions verified)")
    return True


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("Usage: python check.py output.json public.json")
        return 2
    ok = check(Path(argv[1]), Path(argv[2]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
