#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluation of the AI-03 semantic matcher against a keyword baseline.

Run:  python semantic_eval.py
It prints a table and writes semantic_eval_results.json.

Methods compared on the same 8 labelled examples:
  * TF-IDF vector embedding (raw cosine)
  * TF-IDF embedding + deterministic attribute/numeric conflict guard
  * TF-IDF embedding + Multinomial Naive Bayes item classifier + guard
  * Keyword Jaccard baseline

No evaluation labels are used to fit the vectoriser or the Naive Bayes
classifier: the classifier is trained only on the unlabelled order catalog
(item descriptions + aliases from input.json, labelled by item_id).
"""
from __future__ import annotations

import json
from pathlib import Path

from semantic import NaiveBayesClassifier, TfidfEmbedder, attribute_conflict, keyword_jaccard

ROOT = Path(__file__).resolve().parent

# Catalog phrases (unlabelled) used to fit IDF weights.
CATALOG = [
    "مته الماسه ۶ میلی‌متر", "متهٔ الماسی ۶ میلی‌متر", "Diamond drill bit 6 mm",
    "پیچ خودکار ۴×۴۰", "پیچ خودکار سایز ۴ در ۴۰", "Self-tapping screw 4x40",
    "چکش ۵۰۰ گرمی", "چکش ۵۰۰ گرم", "مطرقة ۵۰۰ غرام", "Hammer 500 g",
    "دستکش ایمنی", "دستکش ایمنی کار", "قفازات واقية", "Safety gloves",
    "دفتر یادداشت A5", "دفتر ملاحظات A5", "A5 notebook",
    "خودکار آبی", "قلم حبر أزرق", "Blue pen",
    "پوشه مقوایی", "پوشه مقوایی A4", "ملف مقوى", "Cardboard folder",
    "منگنه رومیزی", "منگنه رومیزی فلزی", "دباسة مكتبية", "Desk stapler",
]

# ≥6 labelled examples: 4 base, 2 fresh paraphrases, 2 hard negatives
EXAMPLES = [
    {"id": "E1", "kind": "base", "query": "مته الماسه سایز ۶ میلی‌متر", "target": "مته الماسه ۶ میلی‌متر", "label": "match"},
    {"id": "E2", "kind": "base", "query": "پیچ خودکار سایز ۴ در ۴۰", "target": "پیچ خودکار ۴×۴۰", "label": "match"},
    {"id": "E3", "kind": "base", "query": "چکش ۵۰۰ گرمی", "target": "دستکش ایمنی", "label": "mismatch"},
    {"id": "E4", "kind": "base", "query": "خودکار آبی", "target": "دفتر یادداشت A5", "label": "mismatch"},
    {"id": "E5", "kind": "fresh_paraphrase", "query": "متهٔ الماسی ۶ میلی‌متری", "target": "مته الماسه ۶ میلی‌متر", "label": "match"},
    {"id": "E6", "kind": "fresh_paraphrase", "query": "چکش دسته‌دار ۵۰۰ گرم", "target": "چکش ۵۰۰ گرمی", "label": "match"},
    {"id": "E7", "kind": "hard", "query": "مته آهنی ۶ میلی‌متر", "target": "مته الماسه ۶ میلی‌متر", "label": "mismatch"},
    {"id": "E8", "kind": "hard", "query": "خودکار قرمز", "target": "خودکار آبی", "label": "mismatch"},
]

EMBED_THRESHOLD = 0.50
KEYWORD_THRESHOLD = 0.50
EMBEDDING_WEIGHT = 0.60
NB_WEIGHT = 0.40


def load_order_models():
    """Train per-order Multinomial Naive Bayes item classifiers on input.json."""
    data = json.loads((ROOT / "input.json").read_text(encoding="utf-8"))
    classifiers = {}
    target_index = {}
    for order in data.get("orders", []):
        oid = str(order.get("order_id"))
        docs = []
        for item in order.get("items", []):
            iid = str(item.get("item_id"))
            variants = [str(item.get("description", ""))]
            variants.extend(str(a) for a in (item.get("aliases") or []))
            variants = [v for v in variants if v.strip()]
            for variant in variants:
                docs.append((iid, variant))
            target_index.setdefault(str(item.get("description", "")), (oid, iid))
        if docs:
            classifiers[oid] = NaiveBayesClassifier(alpha=1.0).fit(docs)
    return classifiers, target_index


def evaluate() -> dict:
    embedder = TfidfEmbedder(CATALOG)
    classifiers, target_index = load_order_models()
    rows = []
    emb_correct = emb_guard_correct = kw_correct = 0
    hybrid_raw_correct = hybrid_guard_correct = nb_correct = 0
    for ex in EXAMPLES:
        emb_sim = round(embedder.similarity(ex["query"], ex["target"]), 4)
        kw_sim = round(keyword_jaccard(ex["query"], ex["target"]), 4)
        conflict = attribute_conflict(ex["query"], ex["target"])
        order_id, target_id = target_index[ex["target"]]
        posteriors = classifiers[order_id].predict_proba(ex["query"])
        nb_post = round(float(posteriors.get(target_id, 0.0)), 4)
        hybrid_score = round(EMBEDDING_WEIGHT * emb_sim + NB_WEIGHT * nb_post, 4)

        emb_pred_raw = "match" if emb_sim >= EMBED_THRESHOLD else "mismatch"
        emb_pred = "mismatch" if conflict is not None else emb_pred_raw
        # Standalone classifier decision: its posterior for the target class is
        # at least 0.5 (i.e. it ranks the target as the MAP class above chance).
        nb_pred = "match" if nb_post >= 0.5 else "mismatch"
        hybrid_raw_raw = "match" if hybrid_score >= EMBED_THRESHOLD else "mismatch"
        hybrid_pred = "mismatch" if conflict is not None else hybrid_raw_raw
        kw_pred = "match" if kw_sim >= KEYWORD_THRESHOLD else "mismatch"

        emb_ok = emb_pred_raw == ex["label"]
        emb_guard_ok = emb_pred == ex["label"]
        nb_ok = nb_pred == ex["label"]
        hybrid_raw_ok = hybrid_raw_raw == ex["label"]
        hybrid_guard_ok = hybrid_pred == ex["label"]
        kw_ok = kw_pred == ex["label"]
        emb_correct += int(emb_ok)
        emb_guard_correct += int(emb_guard_ok)
        nb_correct += int(nb_ok)
        hybrid_raw_correct += int(hybrid_raw_ok)
        hybrid_guard_correct += int(hybrid_guard_ok)
        kw_correct += int(kw_ok)
        rows.append(
            {
                **ex,
                "order_id": order_id,
                "target_item_id": target_id,
                "embedding_similarity": emb_sim,
                "naive_bayes_posterior": nb_post,
                "hybrid_score": hybrid_score,
                "attribute_conflict": (list(conflict) if conflict else None),
                "naive_bayes_prediction": nb_pred,
                "naive_bayes_correct": nb_ok,
                "embedding_prediction_raw": emb_pred_raw,
                "embedding_prediction": emb_pred,
                "embedding_correct_raw": emb_ok,
                "embedding_correct": emb_guard_ok,
                "hybrid_prediction_raw": hybrid_raw_raw,
                "hybrid_prediction": hybrid_pred,
                "hybrid_correct_raw": hybrid_raw_ok,
                "hybrid_correct": hybrid_guard_ok,
                "keyword_similarity": kw_sim,
                "keyword_prediction": kw_pred,
                "keyword_correct": kw_ok,
            }
        )
    n = len(EXAMPLES)
    result = {
        "example_count": n,
        "thresholds": {
            "embedding_cosine": EMBED_THRESHOLD,
            "keyword_jaccard": KEYWORD_THRESHOLD,
            "embedding_weight": EMBEDDING_WEIGHT,
            "naive_bayes_weight": NB_WEIGHT,
        },
        "classifier": {
            "type": "MultinomialNaiveBayes",
            "alpha": 1.0,
            "trained_on": "per-order item descriptions and aliases from input.json (labels = item_id)",
        },
        "methods": {
            "embedding_tfidf_char3_word_ngrams_raw": {
                "correct": emb_correct,
                "total": n,
                "accuracy": round(emb_correct / n, 4),
                "errors": [r["id"] for r in rows if not r["embedding_correct_raw"]],
            },
            "embedding_plus_attribute_guard": {
                "correct": emb_guard_correct,
                "total": n,
                "accuracy": round(emb_guard_correct / n, 4),
                "errors": [r["id"] for r in rows if not r["embedding_correct"]],
            },
            "naive_bayes_classifier_raw": {
                "correct": nb_correct,
                "total": n,
                "accuracy": round(nb_correct / n, 4),
                "errors": [r["id"] for r in rows if not r["naive_bayes_correct"]],
            },
            "hybrid_embedding_naive_bayes_raw": {
                "correct": hybrid_raw_correct,
                "total": n,
                "accuracy": round(hybrid_raw_correct / n, 4),
                "errors": [r["id"] for r in rows if not r["hybrid_correct_raw"]],
            },
            "hybrid_embedding_naive_bayes_plus_guard": {
                "correct": hybrid_guard_correct,
                "total": n,
                "accuracy": round(hybrid_guard_correct / n, 4),
                "errors": [r["id"] for r in rows if not r["hybrid_correct"]],
            },
            "keyword_jaccard_baseline": {
                "correct": kw_correct,
                "total": n,
                "accuracy": round(kw_correct / n, 4),
                "errors": [r["id"] for r in rows if not r["keyword_correct"]],
            },
        },
        "examples": rows,
    }
    return result


def main() -> None:
    result = evaluate()
    with (ROOT / "semantic_eval_results.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(
        f"{'id':<4} {'kind':<18} {'label':<9} {'emb':>6} {'guard':<9} "
        f"{'nb_p':>5} {'hybrid':>6} {'hyb_g':<9} {'kw':>6} {'kw_p':<9}"
    )
    for r in result["examples"]:
        print(
            f"{r['id']:<4} {r['kind']:<18} {r['label']:<9} {r['embedding_similarity']:>6.3f} "
            f"{r['embedding_prediction']:<9} {r['naive_bayes_posterior']:>5.2f} {r['hybrid_score']:>6.3f} "
            f"{r['hybrid_prediction']:<9} {r['keyword_similarity']:>6.3f} {r['keyword_prediction']:<9}"
        )
    for name, m in result["methods"].items():
        print(f"{name}: {m['correct']}/{m['total']} accuracy={m['accuracy']} errors={m['errors']}")


if __name__ == "__main__":
    main()
