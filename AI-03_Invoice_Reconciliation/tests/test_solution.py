#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Automated tests for AI-03 (stdlib unittest).

Covered scenarios required by the shared guide:
  1. normal path (public sample + documented CLI command)
  2. boundary case (invoice qty exactly equals remaining, then exceeds 0)
  3. fresh input with new identifiers / vendors / languages
  4. semantic failure (attribute conflict; unreadable price is not guessed)
  5. important rule (duplicate priority over discrepancies, no balance effect)
  6. suspect invoice has no partial balance effect
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import check as checker  # noqa: E402
import solution  # noqa: E402


def base_order(order_id="ORD-T", vendor="Test Vendor", aliases=None, currency="IRT", items=None):
    return {
        "order_id": order_id,
        "vendor": vendor,
        "vendor_aliases": aliases or [vendor],
        "currency": currency,
        "items": items or [],
    }


def item(item_id, description, aliases, qty, price, sku=None):
    d = {
        "item_id": item_id,
        "description": description,
        "aliases": aliases,
        "quantity": qty,
        "unit_price": price,
    }
    if sku:
        d["sku"] = sku
    return d


def invoice(file_id, vendor, inv_no, order_no, currency, lines, discount=0, tax=0, total="0"):
    text_lines = [
        "Invoice",
        f"Vendor: {vendor}",
        f"Invoice No: {inv_no}",
        f"Order No: {order_no}",
        f"Currency: {currency}",
        "Items:",
    ]
    for desc, q, price in lines:
        text_lines.append(f"- {desc} | Qty: {q} | Unit Price: {price}")
    text_lines += [f"Discount: {discount}", f"Tax: {tax}", f"Total: {total}"]
    return {"file_id": file_id, "text": "\n".join(text_lines)}


def persian_invoice(file_id, vendor, inv_no, order_no, currency, lines, discount="۰", tax="۰", total="۰"):
    text_lines = [
        "فاکتور فروش",
        f"فروشنده: {vendor}",
        f"شماره فاکتور: {inv_no}",
        f"شماره سفارش: {order_no}",
        f"ارز: {currency}",
        "اقلام:",
    ]
    for desc, q, price in lines:
        text_lines.append(f"- {desc} | تعداد: {q} | قیمت واحد: {price}")
    text_lines += [f"تخفیف: {discount}", f"مالیات: {tax}", f"جمع کل: {total}"]
    return {"file_id": file_id, "text": "\n".join(text_lines)}


class TestInvoiceReconciliation(unittest.TestCase):
    def test_1_normal_path_public_sample_and_cli(self):
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "out.json"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "solution.py"), "--input", str(ROOT / "input.json"), "--output", str(out_path)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(out_path.read_text(encoding="utf-8"))
            pub = json.loads((ROOT / "public.json").read_text(encoding="utf-8"))
            self.assertEqual(set(out), {"decisions", "details"})
            self.assertEqual(out["decisions"], pub["decisions"])
            self.assertTrue(checker.check(out_path, ROOT / "public.json"))
            # ML component is documented and actually used in the per-item decision
            ml = out["details"]["semantic_matcher"]["ml_classifier"]
            self.assertEqual(ml["type"], "MultinomialNaiveBayes")
            f1_match = out["details"]["invoices"]["F1"]["extracted"]["items"][0]["match"]
            self.assertEqual(f1_match["method"], "hybrid_embedding_naive_bayes")
            self.assertGreater(f1_match["naive_bayes_posterior"], 0.99)
            self.assertEqual(f1_match["classifier_top"], "P1")
            self.assertEqual(out["decisions"]["F1"], "clean")
            self.assertEqual(out["decisions"]["F3"], "duplicate")
            self.assertEqual(out["decisions"]["F7"], "clean")
            self.assertEqual(out["details"]["invoices"]["F1"]["balance_after"]["P1"], 15)
            # F7 uses exact remaining quantities and must bring them to zero
            self.assertEqual(out["details"]["invoices"]["F7"]["balance_after"]["P3"], 0)
            self.assertEqual(out["details"]["invoices"]["F7"]["balance_after"]["P4"], 0)
            # unreadable price is None and was not copied from the order
            f10_items = out["details"]["invoices"]["F10"]["extracted"]["items"]
            self.assertIsNone(f10_items[0]["unit_price"])
            self.assertIsNone(out["details"]["invoices"]["F10"]["computed_total"])

    def test_2_boundary_exact_remaining_then_zero(self):
        order = base_order(
            "ORD-BND",
            "Boundary Vendor",
            ["Boundary Vendor", "فروشنده مرزی"],
            "USD",
            [item("B1", "Network cable", ["Network cable"], 10, 2.5)],
        )
        inv1 = invoice("BX1", "Boundary Vendor", "BX-1", "ORD-BND", "USD", [("Network cable", 10, "2.50")], 0, 0, "25.00")
        inv2 = invoice("BX2", "Boundary Vendor", "BX-2", "ORD-BND", "USD", [("Network cable", 1, "2.50")], 0, 0, "2.50")
        res = solution.process({"orders": [order], "invoices": [inv1, inv2]})
        self.assertEqual(res["decisions"], {"BX1": "clean", "BX2": "review"})
        d1 = res["details"]["invoices"]["BX1"]
        self.assertEqual(d1["balance_after"]["B1"], 0)
        d2 = res["details"]["invoices"]["BX2"]
        self.assertIn("quantity_exceeds_remaining", d2["reasons"])
        self.assertEqual(d2["balance_before"]["B1"], 0)
        self.assertEqual(d2["balance_after"]["B1"], 0)
        self.assertEqual(d2["line_checks"][0]["qty_within_remaining"], False)

    def test_3_fresh_input_new_ids_vendors_and_languages(self):
        order = base_order(
            "ORDER-77",
            "Delta Supply",
            ["Delta Supply", "دلتا ساپلای"],
            "EUR",
            [item("D1", "Label printer", ["چاپگر برچسب"], 5, 120.0)],
        )
        inv_en = invoice("A-1", "Delta Supply", "A-100", "ORDER-77", "EUR", [("Label printer", 2, "120.00")], 0, 24.00, "264.00")
        inv_fa = persian_invoice(
            "A-2", "دلتا ساپلای", "A-101", "ORDER-77", "یورو",
            [("چاپگر برچسب", "۳", "۱۲۰"), ("چاپگر برچسب", "۰", "۱۲۰")],
            "۰", "۰", "۳۶۰",
        )
        # the zero-quantity line is mathematically valid; remaining after A-2 must be 0
        inv_over = invoice("A-3", "Delta Supply", "A-102", "ORDER-77", "EUR", [("Label printer", 1, "120.00")], 0, 0, "120.00")
        res = solution.process({"orders": [order], "invoices": [inv_en, inv_fa, inv_over]})
        self.assertEqual(res["decisions"], {"A-1": "clean", "A-2": "clean", "A-3": "review"})
        self.assertEqual(res["details"]["invoices"]["A-1"]["balance_after"]["D1"], 3)
        self.assertEqual(res["details"]["invoices"]["A-2"]["balance_after"]["D1"], 0)
        self.assertIn("quantity_exceeds_remaining", res["details"]["invoices"]["A-3"]["reasons"])
        self.assertEqual(res["details"]["summary"]["reconstructable_from_clean_items"]["ORDER-77"]["ok"], True)

    def test_4_semantic_failure_attribute_conflict_and_unreadable_price(self):
        order = base_order(
            "ORD-SEM",
            "TechMart",
            ["TechMart", "تک‌مارت"],
            "IRT",
            [item("M1", "مته الماسه ۶ میلی‌متر", ["Diamond drill bit 6 mm"], 5, 100000)],
        )
        conflict_inv = persian_invoice(
            "S1", "TechMart", "S-1", "ORD-SEM", "تومان",
            [("مته آهنی ۶ میلی‌متر", "۱", "۱۰۰٬۰۰۰")], "۰", "۰", "۱۰۰٬۰۰۰",
        )
        unreadable_inv = persian_invoice(
            "S2", "تک‌مارت", "S-2", "ORD-SEM", "تومان",
            [("Diamond drill bit 6 mm", "۲", "نامشخص")], "۰", "۰", "۲۰۰٬۰۰۰",
        )
        res = solution.process({"orders": [order], "invoices": [conflict_inv, unreadable_inv]})
        self.assertEqual(res["decisions"], {"S1": "review", "S2": "review"})
        d1 = res["details"]["invoices"]["S1"]
        self.assertIn("attribute_conflict", d1["reasons"])
        self.assertIsNone(d1["line_checks"][0]["matched_item_id"])
        self.assertEqual(d1["balance_after"], {"M1": 5})
        d2 = res["details"]["invoices"]["S2"]
        self.assertIn("missing_or_unreadable_unit_price", d2["reasons"])
        self.assertIsNone(d2["extracted"]["items"][0]["unit_price"])
        self.assertEqual(d2["extracted"]["items"][0]["qty"], 2)
        self.assertIsNone(d2["computed_total"])
        self.assertEqual(d2["balance_after"], {"M1": 5})

    def test_5_duplicate_priority_over_discrepancies_and_no_balance_effect(self):
        order = base_order(
            "ORD-DUP",
            "Acme",
            ["Acme", "آکمه"],
            "IRT",
            [
                item("A1", "ورق فولادی", ["Steel sheet"], 10, 1000),
                item("A2", "پیچ", ["Screw"], 20, 100),
            ],
        )
        first = persian_invoice(
            "D1", "Acme", "DUP-1", "ORD-DUP", "تومان",
            [("Steel sheet", "۳", "۱۰۰۰"), ("Screw", "۵", "۱۰۰")],
            "۰", "۰", "۳۵۰۰",
        )
        # second occurrence: vendor with different case, invoice with '#', wrong total and wrong price
        second = invoice(
            "D2", "ACME", "#dup-1", "ORD-DUP", "IRT",
            [("Steel sheet", 4, "1100")], 0, 0, "9999",
        )
        res = solution.process({"orders": [order], "invoices": [first, second]})
        self.assertEqual(res["decisions"], {"D1": "clean", "D2": "duplicate"})
        d1 = res["details"]["invoices"]["D1"]
        d2 = res["details"]["invoices"]["D2"]
        self.assertEqual(d1["balance_after"], {"A1": 7, "A2": 15})
        self.assertEqual(d2["decision"], "duplicate")
        self.assertEqual(d2["duplicate_of"], "D1")
        self.assertIn("duplicate_vendor_invoice", d2["reasons"])
        # priority: even though total and price are wrong, the decision is duplicate
        self.assertIn("total_mismatch", d2["reasons"])
        self.assertIn("unit_price_mismatch", d2["reasons"])
        self.assertEqual(d2["balance_before"], {"A1": 7, "A2": 15})
        self.assertEqual(d2["balance_after"], {"A1": 7, "A2": 15})

    def test_6_suspect_invoice_does_not_partially_reduce_balance(self):
        order = base_order(
            "ORD-6",
            "Vendor Six",
            ["Vendor Six"],
            "USD",
            [
                item("X1", "Cable", ["Cable"], 10, 5.0),
                item("X2", "Adapter", ["Adapter"], 5, 8.0),
            ],
        )
        inv = invoice(
            "R1", "Vendor Six", "R-1", "ORD-6", "USD",
            [("Cable", 2, "5.00"), ("Adapter", 1, "9.00")], 0, 0, "19.00",
        )
        res = solution.process({"orders": [order], "invoices": [inv]})
        self.assertEqual(res["decisions"], {"R1": "review"})
        d = res["details"]["invoices"]["R1"]
        self.assertEqual(d["reasons"], ["unit_price_mismatch"])
        self.assertEqual(d["balance_before"], {"X1": 10, "X2": 5})
        self.assertEqual(d["balance_after"], {"X1": 10, "X2": 5})
        self.assertEqual(d["balance_effect"], "none_review")
        # the good line passed its own check but must still not consume balance
        self.assertTrue(d["line_checks"][0]["price_match"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
