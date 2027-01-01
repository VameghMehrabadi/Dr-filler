#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AI-03: Multi-item, multi-stage invoice reconciliation (pure Python 3).

Usage:
    python solution.py --input input.json --output output.json

Output JSON has two top-level sections:
  decisions : {"F1": "clean" | "review" | "duplicate", ...}
  details   : evidence, extracted fields, errors, totals, remaining balances

Only the Python standard library is used.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from semantic import NaiveBayesClassifier, TfidfEmbedder, attribute_conflict, normalize_text

# ---------------------------------------------------------------------------
# Numeric / text helpers
# ---------------------------------------------------------------------------

PERSIAN_DIGITS = {ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")}
ARABIC_DIGITS = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
FOLD_MAP = {
    **PERSIAN_DIGITS,
    **ARABIC_DIGITS,
    ord("ي"): "ی",
    ord("ى"): "ی",
    ord("ئ"): "ی",
    ord("ك"): "ک",
    ord("ة"): "ه",
    ord("ۀ"): "ه",
    ord("أ"): "ا",
    ord("إ"): "ا",
    ord("آ"): "ا",
    ord("ٱ"): "ا",
    ord("ؤ"): "و",
}
TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640\u200b-\u200f\u202a-\u202e\u2066-\u2069]")
SPACE_RE = re.compile(r"\s+")

UNREADABLE_PHRASES = [
    "نامشخص",
    "نامعلوم",
    "ناخوانا",
    "نخوانا",
    "مبهم",
    "مجهول",
    "نامعتبر",
    "غير واضح",
    "غير مقروء",
    "غير مقروة",
    "غير مقرو",
    "illegible",
    "unreadable",
    "unknown",
    "unclear",
    "missing",
]

CURRENCY_MAP = {
    "irt": "IRT",
    "toman": "IRT",
    "تومان": "IRT",
    "تومن": "IRT",
    "irr": "IRR",
    "rial": "IRR",
    "ریال": "IRR",
    "usd": "USD",
    "dollar": "USD",
    "دلار": "USD",
    "دولار": "USD",
    "$": "USD",
    "eur": "EUR",
    "euro": "EUR",
    "یورو": "EUR",
    "€": "EUR",
    "gbp": "GBP",
    "pound": "GBP",
    "پوند": "GBP",
    "£": "GBP",
}

CURRENCY_WORDS_RE = re.compile(
    r"(تومان|تومن|ریال|دلار|دولار|یورو|پوند|toman|rial|dollar|euro|pound|usd|eur|gbp|irt|irr|[$€£])",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def fold_text(value: object) -> str:
    """Fold Arabic/Persian letters & digits, lower-case Latin, keep punctuation."""
    s = unicodedata.normalize("NFKC", str(value if value is not None else ""))
    s = s.translate(FOLD_MAP)
    s = TASHKEEL_RE.sub("", s)
    s = SPACE_RE.sub(" ", s).strip()
    return s


def fold_label(value: object) -> str:
    return fold_text(value).lower()


def is_unreadable(raw: object) -> bool:
    if raw is None:
        return True
    s = str(raw).strip()
    if not s:
        return True
    if re.fullmatch(r"[\s?؟*\-—_#.]+", s):
        return True
    if "?" in s or "؟" in s:
        return True
    low = fold_label(s)
    for phrase in UNREADABLE_PHRASES:
        if phrase in low:
            return True
    return False


def parse_decimal(raw: object) -> Optional[Decimal]:
    """Parse a numeric amount/quantity; return None for unreadable/invalid."""
    if raw is None or is_unreadable(raw):
        return None
    s = unicodedata.normalize("NFKC", str(raw))
    s = s.translate(PERSIAN_DIGITS).translate(ARABIC_DIGITS)
    s = s.replace("٬", ",").replace("،", ",").replace("٫", ".")
    s = s.strip()
    # strip a trailing/leading currency word or symbol
    s = CURRENCY_WORDS_RE.sub("", s).strip()
    s = s.replace("_", "").replace("'", "").replace("\u00a0", "").replace("\u202f", "")
    s = s.replace(" ", "")
    if not s:
        return None
    # handle thousands/decimal separators
    if "," in s and "." in s:
        s = s.replace(",", "")
    elif "," in s:
        if re.fullmatch(r"\d{1,3}(,\d{3})+", s):
            s = s.replace(",", "")
        elif re.fullmatch(r"\d+,\d+", s):
            s = s.replace(",", ".")
        else:
            return None
    # Reject anything that is not a plain non-negative number now
    if not re.fullmatch(r"\d+(\.\d+)?", s):
        return None
    try:
        return Decimal(s)
    except InvalidOperation:
        return None


def canon_currency(raw: object) -> Optional[str]:
    if raw is None or is_unreadable(raw):
        return None
    s = fold_label(raw)
    s = re.sub(r"[\s.,:;]+", " ", s).strip()
    for token in [s] + s.split():
        token = token.strip()
        if token in CURRENCY_MAP:
            return CURRENCY_MAP[token]
    return s.upper() if s else None


def norm_id(raw: object) -> Optional[str]:
    if raw is None or is_unreadable(raw):
        return None
    s = fold_text(raw)
    s = re.sub(r"^(?:#|no\.?|number)\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", "", s)
    s = s.strip(" .,:;،؛")
    return s.upper() if s else None


def to_num(d: Optional[Decimal]) -> Optional[float | int]:
    if d is None:
        return None
    if d == d.to_integral_value():
        return int(d)
    return float(d)


def q4(x: float) -> float:
    return round(float(x), 4)


# ---------------------------------------------------------------------------
# Field labels (Persian / Arabic / English)
# ---------------------------------------------------------------------------

ITEM_LINE_PREFIX_RE = re.compile(r"^\s*(?:[-–—•*]|\d+[.)])\s+")

LABEL_PATTERNS = {
    "vendor": r"(?:فروشنده|فروشگاه|تامین\s*کننده|تأمین\s*کننده|seller|vendor|supplier|البائع|المورد|بائع|مورد)",
    "invoice_no": r"(?:شماره\s*ی?\s*فاکتور|شماره\s*ی?\s*صورتحساب|شماره\s*ی?\s*صورت\s*حساب|invoice\s*(?:no\.?|number|#)|فاتورة\s*(?:رقم)?|رقم\s*الفاتورة|رقم\s*الفاتوره)",
    "order_no": r"(?:شماره\s*ی?\s*سفارش|شماره\s*ی?\s*سفارش\s*خرید|order\s*(?:no\.?|number|#)|رقم\s*الطلب|رقم\s*طلب|الطلب\s*رقم)",
    "currency": r"(?:ارز|واحد\s*پول|نوع\s*ارز|currency|العملة|العملة\s*المستخدمة)",
    "discount": r"(?:تخفیف(?:\s*کل)?|discount|الخصم|خصم)",
    "tax": r"(?:مالیات(?:\s*بر\s*ارزش\s*افزوده)?|tax|vat|الضريبة|ضريبة)",
    "total": r"(?:جمع\s*کل|جمع\s*نهایی|جمع\s*نهايی|مبلغ\s*کل|مبلغ\s*قابل\s*پرداخت|مبلغ\s*نهایی|grand\s*total|total\s*amount|total|الإجمالي|الاجمالي|المجموع|مجموع\s*کل|المبلغ\s*الإجمالي|المبلغ\s*الاجمالي)",
}

# Fold the label patterns with the same letter normalisation used for the input
# (Arabic yeh/kaf/teh-marbuta -> Persian forms, alef variants -> alef, lower-case).
_FOLDED_LABELS = {key: fold_label(pattern) for key, pattern in LABEL_PATTERNS.items()}

# build exact-label regexes
FIELD_RES: Dict[str, re.Pattern] = {
    key: re.compile(rf"^\s*(?:[-–—•*]\s*)?(?P<label>{pattern})\s*[:：]\s*(?P<value>.*?)\s*$", re.IGNORECASE)
    for key, pattern in _FOLDED_LABELS.items()
}

ITEM_QTY_LABEL = fold_label(r"(?:تعداد|تعداد\s*کل|qty|quantity|count|الكمية|الكميه|العدد)")
ITEM_PRICE_LABEL = fold_label(r"(?:قیمت\s*واحد|قیمت\s*هر\s*واحد|قیمت|unit\s*price|price|سعر\s*الوحدة|سعر\s*الوحده|السعر)")
ITEM_SKU_LABEL = fold_label(r"(?:کد\s*کالا|کد|شناسه\s*کالا|sku|item\s*code|code|كود\s*الصنف|كود|رمز\s*الصنف|رمز)")

QTY_RE = re.compile(rf"^(?P<label>{ITEM_QTY_LABEL})\s*[:：]\s*(?P<value>.*)$", re.IGNORECASE)
PRICE_RE = re.compile(rf"^(?P<label>{ITEM_PRICE_LABEL})\s*[:：]\s*(?P<value>.*)$", re.IGNORECASE)
SKU_RE = re.compile(rf"^(?P<label>{ITEM_SKU_LABEL})\s*[:：]\s*(?P<value>.*)$", re.IGNORECASE)


def extract_invoice_text(text: str) -> Dict[str, Any]:
    """Parse label/value lines and item lines, keeping evidence snippets."""
    raw_lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    lines = [fold_text(ln) for ln in raw_lines]
    fields: Dict[str, Dict[str, Any]] = {}
    items: List[Dict[str, Any]] = []

    for idx, line in enumerate(lines):
        evidence = raw_lines[idx]
        # item lines: contain "|" and a qty/price/sku label in one of the parts
        if "|" in line:
            body = ITEM_LINE_PREFIX_RE.sub("", line).strip()
            parts = [p.strip() for p in body.split("|")]
            if not any(QTY_RE.match(p) or PRICE_RE.match(p) or SKU_RE.match(p) for p in parts[1:]):
                continue
            desc = parts[0].strip() if parts else ""
            qty_raw = None
            price_raw = None
            sku_raw = None
            for part in parts[1:]:
                m = QTY_RE.match(part)
                if m and qty_raw is None:
                    qty_raw = m.group("value").strip()
                    continue
                m = PRICE_RE.match(part)
                if m and price_raw is None:
                    price_raw = m.group("value").strip()
                    continue
                m = SKU_RE.match(part)
                if m and sku_raw is None:
                    sku_raw = m.group("value").strip()
                    continue
            items.append(
                {
                    "line_no": len(items) + 1,
                    "description_raw": desc,
                    "qty_raw": qty_raw,
                    "unit_price_raw": price_raw,
                    "sku_raw": sku_raw,
                    "evidence": evidence,
                }
            )
            continue

        for key, rx in FIELD_RES.items():
            if key in fields:
                continue
            m = rx.match(line)
            if m:
                fields[key] = {"raw": m.group("value").strip(), "evidence": evidence}
                break

    return {"fields": fields, "items": items}


# ---------------------------------------------------------------------------
# Semantic item matching (TF-IDF character/word embeddings)
# ---------------------------------------------------------------------------

class ItemMatcher:
    def __init__(
        self,
        orders: List[Dict[str, Any]],
        threshold: float = 0.50,
        margin: float = 0.02,
        embedding_weight: float = 0.60,
        nb_weight: float = 0.40,
    ) -> None:
        self.threshold = threshold
        self.margin = margin
        self.embedding_weight = embedding_weight
        self.nb_weight = nb_weight
        corpus: List[str] = []
        self.banks: Dict[str, Dict[str, Any]] = {}
        order_training_docs: Dict[str, List[Tuple[str, str]]] = {}
        for order in orders:
            oid = str(order.get("order_id", ""))
            for item in order.get("items", []):
                iid = str(item.get("item_id", ""))
                aliases = [str(item.get("description", ""))]
                for a in item.get("aliases", []) or []:
                    aliases.append(str(a))
                self.banks[f"{oid}::{iid}"] = {
                    "order_id": oid,
                    "item_id": iid,
                    "order_item": item,
                    "aliases": [a for a in aliases if a.strip()],
                    "sku": str(item.get("sku", "")).strip() if item.get("sku") is not None else "",
                }
                for alias in self.banks[f"{oid}::{iid}"]["aliases"]:
                    corpus.append(alias)
                    order_training_docs.setdefault(oid, []).append((iid, alias))
        self.embedder = TfidfEmbedder(corpus if corpus else [""])
        # One Multinomial Naive Bayes item classifier per order, trained at runtime
        # on that order's item descriptions and aliases (pure-Python ML component).
        self.nb_classifiers: Dict[str, NaiveBayesClassifier] = {}
        for oid, docs in order_training_docs.items():
            self.nb_classifiers[oid] = NaiveBayesClassifier(alpha=1.0).fit(docs)

    def match(self, order_id: Optional[str], description: str, sku: Optional[str] = None) -> Dict[str, Any]:
        if not order_id:
            return {
                "matched_item_id": None, "score": 0.0, "margin": 0.0, "method": None,
                "ambiguous": False, "conflict": None, "candidates": [], "raw_top": [],
                "embedding_score": 0.0, "naive_bayes_posterior": 0.0, "classifier_top": None,
                "classifier_probabilities": [],
            }
        order_banks = [b for b in self.banks.values() if b["order_id"] == order_id]
        if not order_banks:
            return {
                "matched_item_id": None, "score": 0.0, "margin": 0.0, "method": None,
                "ambiguous": False, "conflict": None, "candidates": [], "raw_top": [],
                "embedding_score": 0.0, "naive_bayes_posterior": 0.0, "classifier_top": None,
                "classifier_probabilities": [],
            }

        if sku and not is_unreadable(sku):
            sku_norm = fold_label(sku)
            sku_hits = [b for b in order_banks if b["sku"] and fold_label(b["sku"]) == sku_norm]
            if len(sku_hits) == 1:
                b = sku_hits[0]
                return {
                    "matched_item_id": b["item_id"],
                    "score": 1.0,
                    "margin": 1.0,
                    "method": "sku",
                    "ambiguous": False,
                    "candidates": [{"item_id": b["item_id"], "score": 1.0, "embedding_score": 1.0, "naive_bayes_posterior": 1.0}],
                    "raw_top": [{"item_id": b["item_id"], "score": 1.0, "naive_bayes_posterior": 1.0}],
                    "embedding_score": 1.0,
                    "naive_bayes_posterior": 1.0,
                    "classifier_top": b["item_id"],
                    "classifier_probabilities": [{"item_id": b["item_id"], "posterior": 1.0}],
                }
            # explicit but unknown SKU: do not fall back to guessing
            return {
                "matched_item_id": None, "score": 0.0, "margin": 0.0, "method": "sku_not_found",
                "ambiguous": False, "conflict": None, "candidates": [], "raw_top": [],
                "embedding_score": 0.0, "naive_bayes_posterior": 0.0, "classifier_top": None,
                "classifier_probabilities": [],
            }

        qvec = self.embedder.embed(description)
        nb = self.nb_classifiers.get(order_id)
        if nb is not None:
            nb_probs = nb.predict_proba(description)
        else:
            nb_probs = {b["item_id"]: 1.0 / len(order_banks) for b in order_banks}
        nb_probs = {iid: float(nb_probs.get(iid, 0.0)) for iid in (b["item_id"] for b in order_banks)}

        scored: List[Tuple[str, float, float, float]] = []
        raw_scored: List[Tuple[str, float, float]] = []
        conflicts: List[Dict[str, Any]] = []
        for b in order_banks:
            post = nb_probs.get(b["item_id"], 0.0)
            best = 0.0
            best_raw = 0.0
            best_conflict: Optional[Dict[str, Any]] = None
            for alias in b["aliases"]:
                s = self.embedder.cosine(qvec, self.embedder.embed(alias))
                best_raw = max(best_raw, s)
                combined_alias = self.embedding_weight * s + self.nb_weight * post
                conf = attribute_conflict(description, alias)
                if conf is not None:
                    if combined_alias >= self.threshold and (
                        best_conflict is None or combined_alias > best_conflict["alias_combined"]
                    ):
                        best_conflict = {
                            "alias": alias,
                            "query_attribute": conf[0],
                            "candidate_attribute": conf[1],
                            "alias_score": q4(s),
                            "alias_combined": q4(combined_alias),
                            "alias_posterior": q4(post),
                        }
                    continue
                if s > best:
                    best = s
            combined = self.embedding_weight * best + self.nb_weight * post
            raw_scored.append((b["item_id"], best_raw, post))
            scored.append((b["item_id"], combined, best, post))
            if best_conflict is not None:
                conflicts.append({"item_id": b["item_id"], **best_conflict})
        raw_scored.sort(key=lambda t: (-t[1], t[0]))
        scored.sort(key=lambda t: (-t[1], t[0]))
        top_id, top_score, top_embedding, top_post = scored[0]
        second = scored[1][1] if len(scored) > 1 else 0.0
        margin_val = top_score - second
        ambiguous = (len(scored) > 1 and margin_val < self.margin and top_score >= self.threshold)
        matched = top_id if (top_score >= self.threshold and not ambiguous) else None
        conflict_info = None
        if matched is None and conflicts:
            # pick the strongest conflict whose hybrid confidence would otherwise pass
            conflicts.sort(key=lambda c: (-c.get("alias_combined", 0.0), -c["alias_score"], c["item_id"]))
            if conflicts[0].get("alias_combined", 0.0) >= self.threshold or conflicts[0]["alias_score"] >= self.threshold:
                conflict_info = conflicts[0]
        classifier_top = max(nb_probs.items(), key=lambda kv: (kv[1], kv[0]))[0] if nb_probs else None
        method = "attribute_conflict" if conflict_info is not None else (
            "hybrid_embedding_naive_bayes" if matched is not None else "hybrid_below_threshold"
        )
        return {
            "matched_item_id": matched,
            "score": q4(top_score),
            "margin": q4(margin_val),
            "method": method,
            "ambiguous": bool(ambiguous),
            "conflict": conflict_info,
            "embedding_score": q4(top_embedding),
            "naive_bayes_posterior": q4(top_post),
            "classifier_top": classifier_top,
            "classifier_probabilities": [
                {"item_id": i, "posterior": q4(p)}
                for i, p in sorted(nb_probs.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            ],
            "candidates": [
                {"item_id": i, "score": q4(s), "embedding_score": q4(e), "naive_bayes_posterior": q4(p)}
                for i, s, e, p in scored[:3]
            ],
            "raw_top": [{"item_id": i, "score": q4(s), "naive_bayes_posterior": q4(p)} for i, s, p in raw_scored[:3]],
        }


# ---------------------------------------------------------------------------
# Main reconciliation logic
# ---------------------------------------------------------------------------

def canonical_vendor_for_key(raw_vendor: Optional[str], orders: List[Dict[str, Any]], referenced_order: Optional[Dict[str, Any]]) -> Optional[str]:
    if not raw_vendor:
        return None
    norm = normalize_text(raw_vendor)
    # prefer the referenced order's canonical vendor when the vendor matches it
    def aliases_of(order: Dict[str, Any]) -> List[str]:
        names = [str(order.get("vendor", ""))] + [str(a) for a in (order.get("vendor_aliases") or [])]
        return [normalize_text(x) for x in names if str(x).strip()]

    if referenced_order is not None and norm in aliases_of(referenced_order):
        return normalize_text(referenced_order.get("vendor", ""))
    for order in orders:
        if norm in aliases_of(order):
            return normalize_text(order.get("vendor", ""))
    return norm


def process(data: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("input root must be a JSON object")

    orders: List[Dict[str, Any]] = data.get("orders") or []
    invoices: List[Dict[str, Any]] = data.get("invoices") or []

    orders_by_id: Dict[str, Dict[str, Any]] = {}
    for order in orders:
        oid = norm_id(order.get("order_id"))
        if oid:
            orders_by_id[oid] = order

    matcher = ItemMatcher(orders, threshold=0.50, margin=0.02)

    # remaining balances: order_id -> item_id -> Decimal
    remaining: Dict[str, Dict[str, Decimal]] = {}
    for order in orders:
        oid = str(order.get("order_id"))
        remaining[oid] = {}
        for item in order.get("items", []) or []:
            iid = str(item.get("item_id"))
            q = parse_decimal(item.get("quantity"))
            remaining[oid][iid] = q if q is not None else Decimal(0)

    seen_keys: Dict[Tuple[str, str], str] = {}
    details_invoices: Dict[str, Any] = {}
    decisions: Dict[str, str] = {}
    decision_counts = {"clean": 0, "review": 0, "duplicate": 0}

    for idx, inv in enumerate(invoices):
        file_id = str(inv.get("file_id", inv.get("id", f"F{idx + 1}")))
        text = str(inv.get("text", "") or "")
        parsed = extract_invoice_text(text)
        fields = parsed["fields"]
        raw_items = parsed["items"]

        errors: List[Dict[str, Any]] = []

        def add_error(code: str, field: str, message_fa: str, evidence: Optional[str] = None, **extra: Any) -> None:
            e = {"code": code, "field": field, "message_fa": message_fa, "evidence": evidence}
            e.update(extra)
            errors.append(e)

        # ---------- extract scalar fields ----------
        def field_raw(key: str) -> Optional[str]:
            f = fields.get(key)
            return f["raw"] if f else None

        def field_evidence(key: str) -> Optional[str]:
            f = fields.get(key)
            return f["evidence"] if f else None

        vendor_raw = field_raw("vendor")
        invoice_raw = field_raw("invoice_no")
        order_raw = field_raw("order_no")
        currency_raw = field_raw("currency")
        discount_raw = field_raw("discount")
        tax_raw = field_raw("tax")
        total_raw = field_raw("total")

        vendor_val = None if is_unreadable(vendor_raw) else fold_text(vendor_raw).strip()
        invoice_no = norm_id(invoice_raw)
        order_no = norm_id(order_raw)
        currency_val = canon_currency(currency_raw)
        stated_total = parse_decimal(total_raw) if total_raw is not None else None

        # discount / tax: absent => 0; present but unreadable => unknown (None)
        discount_present = "discount" in fields
        tax_present = "tax" in fields
        discount_val: Optional[Decimal]
        tax_val: Optional[Decimal]
        if not discount_present:
            discount_val = Decimal(0)
        else:
            discount_val = parse_decimal(discount_raw)
        if not tax_present:
            tax_val = Decimal(0)
        else:
            tax_val = parse_decimal(tax_raw)

        # ---------- presence / readability errors ----------
        if not field_raw("vendor") or is_unreadable(vendor_raw):
            add_error("missing_or_unreadable_vendor", "vendor", "فروشنده ذکر نشده یا ناخواناست.", field_evidence("vendor"))
        if not field_raw("invoice_no") or invoice_no is None:
            add_error("missing_or_unreadable_invoice_number", "invoice_no", "شماره فاکتور ذکر نشده یا ناخواناست.", field_evidence("invoice_no"))
        if not field_raw("order_no") or order_no is None:
            add_error("missing_or_unreadable_order_number", "order_no", "شماره سفارش ذکر نشده یا ناخواناست.", field_evidence("order_no"))
        if not field_raw("currency") or currency_val is None:
            add_error("missing_or_unreadable_currency", "currency", "ارز ذکر نشده یا ناخواناست.", field_evidence("currency"))
        if discount_present and discount_val is None:
            add_error("missing_or_unreadable_discount", "discount", "مقدار تخفیف ناخواناست؛ به جای آن صفر فرض نشد.", field_evidence("discount"))
        if tax_present and tax_val is None:
            add_error("missing_or_unreadable_tax", "tax", "مقدار مالیات ناخواناست؛ به جای آن صفر فرض نشد.", field_evidence("tax"))
        if "total" not in fields or total_raw is None or stated_total is None:
            add_error("missing_or_unreadable_total", "total", "جمع کل ذکر نشده یا ناخواناست.", field_evidence("total"))

        # ---------- duplicate detection (input order, before balance checks) ----------
        referenced_order = orders_by_id.get(order_no) if order_no else None
        canonical_vendor = canonical_vendor_for_key(vendor_val, orders, referenced_order)
        dup_key: Optional[Tuple[str, str]] = None
        duplicate_of: Optional[str] = None
        is_duplicate = False
        if canonical_vendor and invoice_no:
            dup_key = (canonical_vendor, invoice_no)
            if dup_key in seen_keys:
                is_duplicate = True
                duplicate_of = seen_keys[dup_key]
            else:
                seen_keys[dup_key] = file_id

        if is_duplicate:
            add_error(
                "duplicate_vendor_invoice",
                "vendor+invoice_no",
                "ترکیب فروشنده و شماره فاکتور در سند قبلی تکرار شده است؛ تصمیم بر تکرار اولویت دارد.",
                field_evidence("invoice_no"),
                duplicate_of=duplicate_of,
                duplicate_key={"vendor": canonical_vendor, "invoice_no": invoice_no},
            )

        # ---------- order checks ----------
        if not field_raw("order_no"):
            pass
        elif referenced_order is None:
            add_error("order_not_found", "order_no", "سفارش با این شماره در ورودی وجود ندارد.", field_evidence("order_no"), order_no=order_no)
        else:
            if vendor_val:
                aliases = [str(referenced_order.get("vendor", ""))] + [str(a) for a in (referenced_order.get("vendor_aliases") or [])]
                aliases_norm = {normalize_text(a) for a in aliases if str(a).strip()}
                if normalize_text(vendor_val) not in aliases_norm:
                    add_error(
                        "vendor_mismatch",
                        "vendor",
                        "فروشنده فاکتور با فروشنده سفارش نمی‌خواند.",
                        field_evidence("vendor"),
                        expected=referenced_order.get("vendor"),
                        actual=vendor_val,
                    )
            if currency_val:
                order_currency = canon_currency(referenced_order.get("currency"))
                if currency_val != order_currency:
                    add_error(
                        "currency_mismatch",
                        "currency",
                        "ارز فاکتور با ارز سفارش نمی‌خواند.",
                        field_evidence("currency"),
                        expected=order_currency,
                        actual=currency_val,
                    )

        # ---------- balance snapshot before this invoice ----------
        if referenced_order is not None:
            oid = str(referenced_order.get("order_id"))
            balance_before: Dict[str, Decimal] = dict(remaining.get(oid, {}))
        else:
            oid = None
            balance_before = {}

        # ---------- line items ----------
        line_checks: List[Dict[str, Any]] = []
        parsed_items_internal: List[Dict[str, Any]] = []

        if not raw_items:
            add_error("no_items", "items", "هیچ قلمی در متن فاکتور پیدا نشد.", None)

        order_items_by_id: Dict[str, Dict[str, Any]] = {}
        if referenced_order is not None:
            for item in referenced_order.get("items", []) or []:
                order_items_by_id[str(item.get("item_id"))] = item

        for ri in raw_items:
            line_no = ri["line_no"]
            desc_raw = ri["description_raw"]
            desc_readable = not is_unreadable(desc_raw)
            qty = parse_decimal(ri["qty_raw"]) if ri["qty_raw"] is not None else None
            unit_price = parse_decimal(ri["unit_price_raw"]) if ri["unit_price_raw"] is not None else None
            sku_raw = ri["sku_raw"]

            item_detail: Dict[str, Any] = {
                "line_no": line_no,
                "description": desc_raw if desc_readable else None,
                "description_raw": desc_raw,
                "qty": to_num(qty),
                "unit_price": to_num(unit_price),
                "qty_raw": ri["qty_raw"],
                "unit_price_raw": ri["unit_price_raw"],
                "sku_raw": sku_raw,
                "evidence": ri["evidence"],
                "readable": {
                    "description": desc_readable,
                    "qty": qty is not None,
                    "unit_price": unit_price is not None,
                },
                "matched_item_id": None,
                "match": None,
            }

            if not desc_readable:
                add_error("missing_or_unreadable_item_description", f"items[{line_no}].description", "شرح قلم ناخوانا یا خالی است.", ri["evidence"])
            if ri["qty_raw"] is None or qty is None:
                add_error("missing_or_unreadable_quantity", f"items[{line_no}].qty", "تعداد قلم ناخوانا یا ذکر نشده است؛ از روی سفارش حدس زده نشد.", ri["evidence"])
            if ri["unit_price_raw"] is None or unit_price is None:
                add_error("missing_or_unreadable_unit_price", f"items[{line_no}].unit_price", "قیمت واحد قلم ناخوانا یا ذکر نشده است؛ از روی سفارش حدس زده نشد.", ri["evidence"])

            match_info = {"matched_item_id": None, "score": 0.0, "margin": 0.0, "method": None, "ambiguous": False, "conflict": None, "candidates": [], "raw_top": []}
            if referenced_order is not None and desc_readable:
                match_info = matcher.match(oid, desc_raw, sku_raw)
                item_detail["match"] = {
                    "method": match_info["method"],
                    "score": match_info["score"],
                    "margin": match_info["margin"],
                    "ambiguous": match_info["ambiguous"],
                    "embedding_score": match_info.get("embedding_score"),
                    "naive_bayes_posterior": match_info.get("naive_bayes_posterior"),
                    "classifier_top": match_info.get("classifier_top"),
                    "conflict": match_info.get("conflict"),
                    "top_candidates": match_info["candidates"],
                }
                if match_info["matched_item_id"] is None:
                    if match_info.get("conflict"):
                        c = match_info["conflict"]
                        add_error(
                            "attribute_conflict",
                            f"items[{line_no}].description",
                            "ویژگی قلم (رنگ/جنس/اندازه) با کالای نزدیک در سفارش تضاد دارد؛ تطبیق معنایی رد شد و قیمت/تعداد از سفارش حدس زده نشد.",
                            ri["evidence"],
                            item_id=c.get("item_id"),
                            query_attribute=c.get("query_attribute"),
                            candidate_attribute=c.get("candidate_attribute"),
                            alias_score=c.get("alias_score"),
                            alias_combined=c.get("alias_combined"),
                        )
                    elif match_info["ambiguous"]:
                        add_error(
                            "ambiguous_item_match",
                            f"items[{line_no}].description",
                            "قلم به‌طور معنایی به بیش از یک کالای سفارش نزدیک است؛ قیمت/تعداد از سفارش حدس زده نشد.",
                            ri["evidence"],
                            candidates=match_info["candidates"],
                            threshold=matcher.threshold,
                        )
                    else:
                        add_error(
                            "item_not_found",
                            f"items[{line_no}].description",
                            "قلم در اقلام سفارش پیدا نشد.",
                            ri["evidence"],
                            best_score=match_info["score"],
                            threshold=matcher.threshold,
                            method=match_info["method"],
                            embedding_score=match_info.get("embedding_score"),
                            naive_bayes_posterior=match_info.get("naive_bayes_posterior"),
                        )
                else:
                    item_detail["matched_item_id"] = match_info["matched_item_id"]
            elif referenced_order is None:
                # cannot match without a valid order; only try for reporting if desc readable
                item_detail["match"] = {"method": None, "reason": "order_unavailable"}

            matched_id = match_info.get("matched_item_id")
            order_item = order_items_by_id.get(matched_id) if matched_id else None
            order_price = None
            order_price_dec = None
            if order_item is not None:
                order_price_dec = parse_decimal(order_item.get("unit_price"))
                order_price = to_num(order_price_dec)

            price_match: Optional[bool] = None
            qty_within: Optional[bool] = None
            remaining_before_item: Optional[Decimal] = None
            if matched_id and matched_id in balance_before:
                remaining_before_item = balance_before[matched_id]
                if qty is not None:
                    qty_within = qty <= remaining_before_item
                    if not qty_within:
                        add_error(
                            "quantity_exceeds_remaining",
                            f"items[{line_no}].qty",
                            "تعداد قلم از مانده همان قلم پیش از این فاکتور بیشتر است.",
                            ri["evidence"],
                            item_id=matched_id,
                            requested=to_num(qty),
                            remaining_before=to_num(remaining_before_item),
                            excess=to_num(qty - remaining_before_item),
                        )
                if unit_price is not None and order_price_dec is not None:
                    price_match = unit_price == order_price_dec
                    if not price_match:
                        add_error(
                            "unit_price_mismatch",
                            f"items[{line_no}].unit_price",
                            "قیمت واحد قلم با قیمت سفارش نمی‌خواند.",
                            ri["evidence"],
                            item_id=matched_id,
                            expected=to_num(order_price_dec),
                            actual=to_num(unit_price),
                            difference=to_num(unit_price - order_price_dec),
                        )

            check = {
                "line_no": line_no,
                "description": desc_raw,
                "matched_item_id": matched_id,
                "match_method": match_info.get("method"),
                "match_score": match_info.get("score"),
                "qty": to_num(qty),
                "unit_price": to_num(unit_price),
                "order_unit_price": order_price,
                "price_match": price_match,
                "remaining_before": to_num(remaining_before_item),
                "qty_within_remaining": qty_within,
            }
            line_checks.append(check)
            parsed_items_internal.append(
                {
                    "line_no": line_no,
                    "qty": qty,
                    "unit_price": unit_price,
                    "matched_item_id": matched_id,
                    "desc": desc_raw,
                    "evidence": ri["evidence"],
                }
            )

        # aggregate quantity per matched item (multiple lines for one item in one invoice)
        aggregate_checks: List[Dict[str, Any]] = []
        if referenced_order is not None:
            sums: Dict[str, Decimal] = defaultdict(Decimal)
            any_missing = False
            for pi in parsed_items_internal:
                if pi["matched_item_id"] and pi["qty"] is not None:
                    sums[pi["matched_item_id"]] += pi["qty"]
                elif pi["matched_item_id"] and pi["qty"] is None:
                    any_missing = True
            for item_id, total_qty in sums.items():
                rem = balance_before.get(item_id)
                if rem is None:
                    continue
                within = total_qty <= rem
                aggregate_checks.append(
                    {
                        "item_id": item_id,
                        "total_qty_in_invoice": to_num(total_qty),
                        "remaining_before": to_num(rem),
                        "within_remaining": within,
                    }
                )
                if not within:
                    individually_flagged = any(
                        c.get("matched_item_id") == item_id and c.get("qty_within_remaining") is False for c in line_checks
                    )
                    if not individually_flagged:
                        add_error(
                            "aggregate_quantity_exceeds_remaining",
                            "items",
                            "مجموع تعداد چند سطر از یک قلم از مانده پیش از فاکتور بیشتر است.",
                            None,
                            item_id=item_id,
                            total_qty_in_invoice=to_num(total_qty),
                            remaining_before=to_num(rem),
                            excess=to_num(total_qty - rem),
                        )

        # ---------- totals ----------
        computed_total: Optional[Decimal] = None
        all_lines_have_numbers = all(pi["qty"] is not None and pi["unit_price"] is not None for pi in parsed_items_internal)
        if raw_items and all_lines_have_numbers and discount_val is not None and tax_val is not None:
            computed_total = sum((pi["qty"] * pi["unit_price"] for pi in parsed_items_internal), Decimal(0)) - discount_val + tax_val
        total_difference: Optional[Decimal] = None
        if computed_total is not None and stated_total is not None:
            total_difference = stated_total - computed_total
            if abs(total_difference) > Decimal("0.005"):
                add_error(
                    "total_mismatch",
                    "total",
                    "جمع کل اعلام‌شده با محاسبه تعداد×قیمت واحد منهای تخفیف به‌علاوه مالیات برابر نیست.",
                    field_evidence("total"),
                    stated_total=to_num(stated_total),
                    computed_total=to_num(computed_total),
                    difference_stated_minus_computed=to_num(total_difference),
                )

        # ---------- decision & balance update ----------
        if is_duplicate:
            decision = "duplicate"
        elif errors:
            decision = "review"
        else:
            decision = "clean"

        balance_after: Dict[str, Decimal] = dict(balance_before)
        balance_effect: Any = "none"
        if decision == "clean" and referenced_order is not None:
            # decrement by each clean line
            consumed: Dict[str, Decimal] = defaultdict(Decimal)
            for pi in parsed_items_internal:
                consumed[pi["matched_item_id"]] += pi["qty"]
            for item_id, qty_used in consumed.items():
                balance_after[item_id] = balance_after.get(item_id, Decimal(0)) - qty_used
            remaining[oid] = dict(balance_after)
            balance_effect = [
                {
                    "item_id": item_id,
                    "qty_consumed": to_num(qty_used),
                    "remaining_before": to_num(balance_before.get(item_id)),
                    "remaining_after": to_num(balance_after.get(item_id)),
                }
                for item_id, qty_used in consumed.items()
            ]
        elif is_duplicate:
            balance_effect = "none_duplicate"
        else:
            balance_effect = "none_review"

        reason_codes: List[str] = []
        for e in errors:
            if e["code"] not in reason_codes:
                reason_codes.append(e["code"])

        detail = {
            "file_id": file_id,
            "input_index": idx,
            "decision": decision,
            "reasons": reason_codes,
            "errors": errors,
            "duplicate_of": duplicate_of,
            "duplicate_key": ({"vendor": dup_key[0], "invoice_no": dup_key[1]} if dup_key else None),
            "extracted": {
                "vendor": {
                    "value": vendor_val,
                    "readable": vendor_val is not None,
                    "evidence": field_evidence("vendor"),
                    "canonical_key_vendor": canonical_vendor,
                },
                "invoice_no": {"value": invoice_no, "readable": invoice_no is not None, "raw": invoice_raw, "evidence": field_evidence("invoice_no")},
                "order_no": {"value": order_no, "readable": order_no is not None, "raw": order_raw, "evidence": field_evidence("order_no")},
                "currency": {
                    "value": currency_val,
                    "readable": currency_val is not None,
                    "raw": currency_raw,
                    "evidence": field_evidence("currency"),
                    "order_currency": canon_currency(referenced_order.get("currency")) if referenced_order else None,
                },
                "items": _build_item_details(raw_items, referenced_order, matcher, oid),
                "discount": {
                    "value": to_num(discount_val) if discount_val is not None else None,
                    "present": discount_present,
                    "default_zero": (not discount_present),
                    "raw": discount_raw,
                    "evidence": field_evidence("discount"),
                },
                "tax": {
                    "value": to_num(tax_val) if tax_val is not None else None,
                    "present": tax_present,
                    "default_zero": (not tax_present),
                    "raw": tax_raw,
                    "evidence": field_evidence("tax"),
                },
                "stated_total": {
                    "value": to_num(stated_total) if stated_total is not None else None,
                    "raw": total_raw,
                    "evidence": field_evidence("total"),
                },
            },
            "line_checks": line_checks,
            "aggregate_checks": aggregate_checks,
            "computed_total": to_num(computed_total),
            "stated_total": to_num(stated_total),
            "total_difference_definition": "stated_total - computed_total",
            "total_difference": to_num(total_difference),
            "balance_before": {k: to_num(v) for k, v in balance_before.items()},
            "balance_after": {k: to_num(v) for k, v in balance_after.items()},
            "balance_effect": balance_effect,
            "referenced_order_id": oid,
            "semantic_fallback_flag": any(e["code"] in ("item_not_found", "ambiguous_item_match", "attribute_conflict") for e in errors),
        }

        details_invoices[file_id] = detail
        decisions[file_id] = decision
        decision_counts[decision] += 1

    # orders final summary
    order_summaries: Dict[str, Any] = {}
    for order in orders:
        oid = str(order.get("order_id"))
        initial = {str(it.get("item_id")): to_num(parse_decimal(it.get("quantity"))) for it in (order.get("items") or [])}
        final = {k: to_num(v) for k, v in remaining.get(oid, {}).items()}
        order_summaries[oid] = {
            "vendor": order.get("vendor"),
            "currency": canon_currency(order.get("currency")),
            "initial_remaining": initial,
            "final_remaining": final,
        }

    # reconstructability: sum of invoiced quantities in clean invoices per order/item
    clean_consumed: Dict[str, Dict[str, Decimal]] = defaultdict(lambda: defaultdict(Decimal))
    for fid, det in details_invoices.items():
        if det["decision"] == "clean" and det["referenced_order_id"]:
            for c in det["line_checks"]:
                if c["matched_item_id"] and c["qty"] is not None:
                    clean_consumed[det["referenced_order_id"]][c["matched_item_id"]] += Decimal(str(c["qty"]))

    reconstructable: Dict[str, Any] = {}
    for order in orders:
        oid = str(order.get("order_id"))
        rows = []
        ok = True
        for it in order.get("items") or []:
            iid = str(it.get("item_id"))
            initial_q = parse_decimal(it.get("quantity")) or Decimal(0)
            consumed = clean_consumed[oid].get(iid, Decimal(0))
            remaining_q = remaining[oid].get(iid, Decimal(0))
            row_ok = (initial_q - consumed == remaining_q)
            ok = ok and row_ok
            rows.append(
                {
                    "item_id": iid,
                    "ordered_quantity": to_num(initial_q),
                    "clean_invoiced_quantity": to_num(consumed),
                    "final_remaining": to_num(remaining_q),
                    "check_ordered_minus_clean_equals_remaining": row_ok,
                }
            )
        reconstructable[oid] = {"ok": ok, "items": rows}

    details = {
        "schema_version": "ai03-output-v1",
        "units": {
            "amounts": "in the order's currency unit (tax and discount are absolute amounts, not percentages)",
            "quantities": "item units (dimensionless numbers)",
            "total_difference": "stated_total - computed_total, in order currency units",
            "timestamps": "not applicable",
        },
        "semantic_matcher": {
            "method": "hybrid semantic matcher: TF-IDF vector representation of character 3-grams + word unigrams/bigrams (embedding) + Multinomial Naive Bayes item classifier; deterministic color/material/numeric conflict guard",
            "embedding_type": "TF-IDF char 3-grams + word unigrams/bigrams, cosine similarity",
            "ml_classifier": {
                "type": "MultinomialNaiveBayes",
                "alpha": 1.0,
                "features": "char 3-grams + word unigrams/bigrams",
                "trained_on": "per-order item descriptions and aliases (labels = item_id)",
                "training_mode": "fit at runtime on the input catalog; no fixed/precomputed predictions",
            },
            "embedding_weight": matcher.embedding_weight,
            "naive_bayes_weight": matcher.nb_weight,
            "match_threshold": matcher.threshold,
            "ambiguity_margin": matcher.margin,
            "fallback": "SKU exact match when SKU is present; no price/quantity guess from order",
        },
        "summary": {
            "invoice_count": len(invoices),
            "decision_counts": decision_counts,
            "orders_final_balances": {oid: {k: to_num(v) for k, v in bal.items()} for oid, bal in remaining.items()},
            "reconstructable_from_clean_items": reconstructable,
        },
        "invoices": details_invoices,
    }
    return {"decisions": decisions, "details": details}


def _build_item_details(raw_items: List[Dict[str, Any]], referenced_order: Optional[Dict[str, Any]], matcher: ItemMatcher, oid: Optional[str]) -> List[Dict[str, Any]]:
    """Rebuild rich item details including semantic match info (kept separate for clarity)."""
    out: List[Dict[str, Any]] = []
    for ri in raw_items:
        desc_raw = ri["description_raw"]
        desc_readable = not is_unreadable(desc_raw)
        qty = parse_decimal(ri["qty_raw"]) if ri["qty_raw"] is not None else None
        unit_price = parse_decimal(ri["unit_price_raw"]) if ri["unit_price_raw"] is not None else None
        match_info = {"matched_item_id": None, "score": 0.0, "margin": 0.0, "method": None, "ambiguous": False, "conflict": None, "candidates": [], "raw_top": []}
        if referenced_order is not None and desc_readable and oid:
            match_info = matcher.match(oid, desc_raw, ri["sku_raw"])
        out.append(
            {
                "line_no": ri["line_no"],
                "description": desc_raw if desc_readable else None,
                "description_raw": desc_raw,
                "qty": to_num(qty),
                "unit_price": to_num(unit_price),
                "qty_raw": ri["qty_raw"],
                "unit_price_raw": ri["unit_price_raw"],
                "sku_raw": ri["sku_raw"],
                "evidence": ri["evidence"],
                "readable": {"description": desc_readable, "qty": qty is not None, "unit_price": unit_price is not None},
                "matched_item_id": match_info.get("matched_item_id"),
                "match": {
                    "method": match_info.get("method"),
                    "score": match_info.get("score"),
                    "margin": match_info.get("margin"),
                    "ambiguous": match_info.get("ambiguous"),
                    "embedding_score": match_info.get("embedding_score"),
                    "naive_bayes_posterior": match_info.get("naive_bayes_posterior"),
                    "classifier_top": match_info.get("classifier_top"),
                    "conflict": match_info.get("conflict"),
                    "top_candidates": match_info.get("candidates"),
                    "raw_top": match_info.get("raw_top"),
                },
            }
        )
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AI-03 multi-item invoice reconciliation")
    parser.add_argument("--input", "-i", required=True, help="path to input.json")
    parser.add_argument("--output", "-o", required=True, help="path to output.json")
    args = parser.parse_args(argv)

    inp = Path(args.input)
    out = Path(args.output)
    with inp.open("r", encoding="utf-8") as f:
        data = json.load(f)
    result = process(data)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    counts: Dict[str, int] = {}
    for v in result["decisions"].values():
        counts[v] = counts.get(v, 0) + 1
    print(f"Wrote {out} ({len(result['decisions'])} invoices: {counts})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
