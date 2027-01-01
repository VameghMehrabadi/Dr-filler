#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluation of AI-10 semantic relevance against a keyword baseline.

Run: python semantic_eval.py
It prints a table and writes semantic_eval_results.json.

Methods compared on the same 8 labelled examples:
  * TF-IDF vector embedding cosine (query vs target-window text)
  * Multinomial Naive Bayes topic classifier (trained at runtime on the
    syllabus topics only; labels = topic_id; no evaluation labels used)
  * Hybrid production scorer (TF-IDF + Naive Bayes, with the thresholds used
    by solution.py)
  * Keyword Jaccard baseline
"""
from __future__ import annotations

import json
from pathlib import Path

from semantic import NaiveBayesClassifier, TfidfEmbedder, keyword_jaccard
from solution import (
    MIN_SEMANTIC_SCORE,
    MIN_TOPIC_NB_CONFIDENCE,
    MIN_TOPIC_SIMILARITY,
    MIN_TOPIC_WINDOW_SIMILARITY,
    MIN_WINDOW_NB_CONFIDENCE,
    TOPIC_COSINE_WEIGHT,
    TOPIC_NB_WEIGHT,
    W_BRIEF_WINDOW,
    W_TOPIC_WINDOW,
    W_WINDOW_NB,
    posterior_confidence,
    topic_text,
)

ROOT = Path(__file__).resolve().parent
EMBED_THRESHOLD = 0.15
KEYWORD_THRESHOLD = 0.15


def load_inputs() -> tuple[dict, dict[str, str], list[dict]]:
    data = json.loads((ROOT / "input.json").read_text(encoding="utf-8"))
    topic_texts = {str(t["topic_id"]): topic_text(t) for t in data["syllabus"]}
    segs = {s["id"]: s["text"] for s in data["segments"]}
    b1 = f"{data['briefs'][0]['title']} {data['briefs'][0]['request']}"
    b2 = f"{data['briefs'][1]['title']} {data['briefs'][1]['request']}"
    t1 = " ".join(segs[s] for s in ["S18", "S19", "S20", "S21"])
    t2 = " ".join(segs[s] for s in ["S13", "S14", "S15"])
    p1 = "چطور جلوی حفظ کردن داده‌های آموزش توسط مدل را بگیریم؟ با جریمه وزن‌ها و توقف زودهنگام."
    p2 = "چرا در داده نامتوازن نباید فقط به Accuracy نگاه کرد؟ نقش ماتریس درهم‌ریختگی و F1 چیست؟"
    hard_irrelevant = "دقت مدل روی داده آموزش خیلی بالاست ولی روی داده تست پایین است؛ چطور جلوی این مشکل را بگیریم؟"
    hard_relevant = "چگونه جریمه وزن‌ها و حذف تصادفی نورون‌ها از حفظ کردن داده جلوگیری می‌کند؟"
    examples = [
        {"id": "E1", "kind": "base", "query": b1, "target": t1, "label": "relevant"},
        {"id": "E2", "kind": "base", "query": b2, "target": t2, "label": "relevant"},
        {"id": "E3", "kind": "base", "query": b1, "target": t2, "label": "irrelevant"},
        {"id": "E4", "kind": "base", "query": b2, "target": t1, "label": "irrelevant"},
        {"id": "E5", "kind": "fresh_paraphrase", "query": p1, "target": t1, "label": "relevant"},
        {"id": "E6", "kind": "fresh_paraphrase", "query": p2, "target": t2, "label": "relevant"},
        {"id": "E7", "kind": "hard", "query": hard_irrelevant, "target": t2, "label": "irrelevant"},
        {"id": "E8", "kind": "hard", "query": hard_relevant, "target": t1, "label": "relevant"},
    ]
    corpus = (
        [s["text"] for s in data["segments"]]
        + list(topic_texts.values())
        + [b1, b2, p1, p2, hard_irrelevant, hard_relevant]
    )
    return {"data": data, "topic_texts": topic_texts, "corpus": corpus}, topic_texts, examples


def evaluate() -> dict:
    inputs, topic_texts, examples = load_inputs()
    embedder = TfidfEmbedder(inputs["corpus"])
    classifier = NaiveBayesClassifier(alpha=1.0).fit(list(topic_texts.items()))

    rows = []
    emb_correct = nb_correct = hybrid_correct = kw_correct = 0
    for ex in examples:
        query, target = ex["query"], ex["target"]
        emb_sim = round(embedder.similarity(query, target), 4)
        kw_sim = round(keyword_jaccard(query, target), 4)
        emb_pred = "relevant" if emb_sim >= EMBED_THRESHOLD else "irrelevant"
        kw_pred = "relevant" if kw_sim >= KEYWORD_THRESHOLD else "irrelevant"

        # Standalone Naive Bayes topic agreement: classify query and target
        # window independently into syllabus topics.
        q_probs = classifier.predict_proba(query)
        t_probs = classifier.predict_proba(target)
        q_topic = classifier.predict(query)
        t_topic = classifier.predict(target)
        q_conf = posterior_confidence(q_probs, q_topic)
        t_conf = posterior_confidence(t_probs, t_topic)
        nb_pred = (
            "relevant"
            if (q_topic is not None and q_topic == t_topic
                and min(q_conf, t_conf) >= MIN_WINDOW_NB_CONFIDENCE)
            else "irrelevant"
        )

        # Hybrid scorer mirroring solution.py.
        topic_candidates = []
        for tid, ttxt in topic_texts.items():
            sim = embedder.similarity(query, ttxt)
            conf = posterior_confidence(q_probs, tid)
            sel = TOPIC_COSINE_WEIGHT * sim + TOPIC_NB_WEIGHT * conf
            topic_candidates.append((sel, sim, tid, conf))
        topic_candidates.sort(key=lambda x: (-x[0], -x[1], x[2]))
        sel_score, q_sim, chosen_topic, q_nb_conf = topic_candidates[0]
        topic_ok = (
            q_sim >= MIN_TOPIC_SIMILARITY and q_nb_conf >= MIN_TOPIC_NB_CONFIDENCE
        )
        chosen_topic = chosen_topic if topic_ok else None
        if chosen_topic is None:
            bws = tws = w_nb_conf = 0.0
            hybrid_score = 0.0
        else:
            bws = embedder.similarity(query, target)
            tws = embedder.similarity(topic_texts[chosen_topic], target)
            w_nb_conf = posterior_confidence(t_probs, chosen_topic)
            hybrid_score = (
                W_BRIEF_WINDOW * bws + W_TOPIC_WINDOW * tws + W_WINDOW_NB * w_nb_conf
            )
        hybrid_pred = (
            "relevant"
            if (chosen_topic is not None
                and tws >= MIN_TOPIC_WINDOW_SIMILARITY
                and w_nb_conf >= MIN_WINDOW_NB_CONFIDENCE
                and hybrid_score >= MIN_SEMANTIC_SCORE)
            else "irrelevant"
        )

        emb_ok = emb_pred == ex["label"]
        kw_ok = kw_pred == ex["label"]
        nb_ok = nb_pred == ex["label"]
        hybrid_ok = hybrid_pred == ex["label"]
        emb_correct += int(emb_ok)
        kw_correct += int(kw_ok)
        nb_correct += int(nb_ok)
        hybrid_correct += int(hybrid_ok)
        rows.append(
            {
                **ex,
                "embedding_similarity": emb_sim,
                "embedding_prediction": emb_pred,
                "embedding_correct": emb_ok,
                "query_topic": q_topic,
                "query_topic_confidence": round(q_conf, 4),
                "target_topic": t_topic,
                "target_topic_confidence": round(t_conf, 4),
                "naive_bayes_prediction": nb_pred,
                "naive_bayes_correct": nb_ok,
                "hybrid_topic": chosen_topic,
                "hybrid_topic_score": round(sel_score if chosen_topic else 0.0, 4),
                "hybrid_brief_window_similarity": round(bws, 4),
                "hybrid_topic_window_similarity": round(tws, 4),
                "hybrid_window_nb_confidence": round(w_nb_conf, 4),
                "hybrid_score": round(hybrid_score, 4),
                "hybrid_prediction": hybrid_pred,
                "hybrid_correct": hybrid_ok,
                "keyword_similarity": kw_sim,
                "keyword_prediction": kw_pred,
                "keyword_correct": kw_ok,
            }
        )
    n = len(examples)
    return {
        "example_count": n,
        "thresholds": {
            "embedding_cosine": EMBED_THRESHOLD,
            "keyword_jaccard": KEYWORD_THRESHOLD,
            "nb_confidence": MIN_WINDOW_NB_CONFIDENCE,
            "min_topic_similarity": MIN_TOPIC_SIMILARITY,
            "min_topic_nb_confidence": MIN_TOPIC_NB_CONFIDENCE,
            "min_topic_window_similarity": MIN_TOPIC_WINDOW_SIMILARITY,
            "min_semantic_score": MIN_SEMANTIC_SCORE,
            "weights": {
                "topic_cosine": TOPIC_COSINE_WEIGHT,
                "topic_nb": TOPIC_NB_WEIGHT,
                "brief_window": W_BRIEF_WINDOW,
                "topic_window": W_TOPIC_WINDOW,
                "window_nb": W_WINDOW_NB,
            },
        },
        "classifier": {
            "type": "MultinomialNaiveBayes",
            "alpha": 1.0,
            "features": "char 3-grams + word unigrams/bigrams",
            "trained_on": "syllabus topic texts (title + problem + solution + keywords), labels = topic_id",
            "training_documents": len(topic_texts),
            "vocabulary_size": len(classifier.vocabulary_),
        },
        "methods": {
            "embedding_tfidf_char3_word_ngrams": {
                "correct": emb_correct,
                "total": n,
                "accuracy": round(emb_correct / n, 4),
                "errors": [r["id"] for r in rows if not r["embedding_correct"]],
            },
            "naive_bayes_topic_classifier": {
                "correct": nb_correct,
                "total": n,
                "accuracy": round(nb_correct / n, 4),
                "errors": [r["id"] for r in rows if not r["naive_bayes_correct"]],
            },
            "hybrid_embedding_naive_bayes": {
                "correct": hybrid_correct,
                "total": n,
                "accuracy": round(hybrid_correct / n, 4),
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


def main() -> None:
    result = evaluate()
    with (ROOT / "semantic_eval_results.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(
        f"{'id':<4} {'kind':<18} {'label':<11} {'emb':>7} {'emb_p':<11} "
        f"{'nb_q':<4} {'nb_t':<4} {'nb_p':<11} {'hyb':>6} {'hyb_p':<11} "
        f"{'kw':>7} {'kw_p':<11}"
    )
    for r in result["examples"]:
        print(
            f"{r['id']:<4} {r['kind']:<18} {r['label']:<11} "
            f"{r['embedding_similarity']:>7.4f} {r['embedding_prediction']:<11} "
            f"{str(r['query_topic']):<4} {str(r['target_topic']):<4} "
            f"{r['naive_bayes_prediction']:<11} {r['hybrid_score']:>6.4f} "
            f"{r['hybrid_prediction']:<11} {r['keyword_similarity']:>7.4f} "
            f"{r['keyword_prediction']:<11}"
        )
    for name, m in result["methods"].items():
        print(f"{name}: {m['correct']}/{m['total']} accuracy={m['accuracy']} errors={m['errors']}")


if __name__ == "__main__":
    main()
