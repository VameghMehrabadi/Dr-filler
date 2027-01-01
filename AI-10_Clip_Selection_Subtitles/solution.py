#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AI-10: Clip selection and deliverable subtitles (pure Python 3).

Usage:
    python solution.py --input input.json --output output.json [--subtitle-dir DIR]

Rules implemented with deterministic code:
  * windows of 20..30 s inclusive built from complete consecutive segments,
    half-open [start, end), boundaries at segment starts/ends
  * any overlap with a forbidden interval or student-voice interval invalidates
    the window; touching a boundary is allowed
  * semantic relevance via TF-IDF character/word vectors + cosine similarity
    to the brief and its matched syllabus topic (problem + solution)
  * optimization: maximize number of serviceable briefs first, then semantic
    quality; selected windows do not overlap and use distinct syllabus topics
  * one SRT file per ready brief, named <brief_id>.srt, local time from 0,
    one timed cue per segment with original text; validated by code
  * no substitute time/file is generated for unavailable briefs

Only the Python standard library is used.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from semantic import NaiveBayesClassifier, TfidfEmbedder, normalize_text

# ---------------------------------------------------------------------------
# Configuration / thresholds
# ---------------------------------------------------------------------------

MIN_DURATION = 20.0
MAX_DURATION = 30.0
EPS = 1e-9
MS_TOL = 0.002  # tolerance for millisecond rounding in SRT checks

# Brief -> syllabus topic matching: hybrid of TF-IDF cosine and Naive Bayes.
MIN_TOPIC_SIMILARITY = 0.10          # cosine(brief, topic) minimum
MIN_TOPIC_NB_CONFIDENCE = 0.20       # Naive Bayes posterior confidence above uniform prior
TOPIC_COSINE_WEIGHT = 0.50
TOPIC_NB_WEIGHT = 0.50

# Window eligibility / ranking.
MIN_TOPIC_WINDOW_SIMILARITY = 0.08   # window must be aligned with the matched topic
MIN_WINDOW_NB_CONFIDENCE = 0.20      # window must be classified to the matched topic
MIN_SEMANTIC_SCORE = 0.28            # combined semantic score threshold

W_BRIEF_WINDOW = 0.45                # cosine(brief, window)
W_TOPIC_WINDOW = 0.30                # cosine(topic, window)
W_WINDOW_NB = 0.25                   # Naive Bayes window->topic confidence

CAPTION_MAX_WORDS = 35
CAPTION_EXCERPT_WORDS = 14


def posterior_confidence(probabilities: Dict[str, float], label: Optional[str]) -> float:
    """Lift of a class posterior over the uniform-prior baseline, in [0, 1].

    With one class the posterior itself is returned (1.0 for any non-empty
    model), because there is no competing class to normalise against.
    """
    if not probabilities or label is None:
        return 0.0
    n = len(probabilities)
    p = float(probabilities.get(label, 0.0))
    if n <= 1:
        return max(0.0, min(1.0, p))
    baseline = 1.0 / n
    return max(0.0, min(1.0, (p - baseline) / (1.0 - baseline)))


# ---------------------------------------------------------------------------
# Window construction & validity
# ---------------------------------------------------------------------------

def intervals_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> bool:
    """Half-open [start, end): touching boundaries do NOT overlap."""
    return max(a_start, b_start) < min(a_end, b_end) - EPS


def validate_timeline(data: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], float]:
    segments: List[Dict[str, Any]] = []
    for i, raw in enumerate(data.get("segments") or []):
        seg = {
            "id": str(raw.get("id", f"S{i + 1:02d}")),
            "start": float(raw.get("start", 0.0)),
            "end": float(raw.get("end", 0.0)),
            "text": str(raw.get("text", "") or ""),
        }
        if seg["end"] <= seg["start"]:
            raise ValueError(f"segment {seg['id']} has non-positive duration")
        segments.append(seg)
    segments.sort(key=lambda s: (s["start"], s["end"], s["id"]))
    media = data.get("media") or {}
    duration = float(media.get("duration", segments[-1]["end"] if segments else 0.0))
    return segments, duration


def build_windows(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    windows: List[Dict[str, Any]] = []
    n = len(segments)
    for i in range(n):
        for j in range(i, n):
            start = segments[i]["start"]
            end = segments[j]["end"]
            dur = end - start
            if dur < MIN_DURATION - EPS:
                continue
            if dur > MAX_DURATION + EPS:
                break
            win = {
                "window_id": f"W{i + 1:02d}-{j + 1:02d}",
                "segment_ids": [s["id"] for s in segments[i : j + 1]],
                "start": round(start, 3),
                "end": round(end, 3),
                "duration": round(dur, 3),
                "text": " ".join(s["text"] for s in segments[i : j + 1]).strip(),
                "_i": i,
                "_j": j,
            }
            windows.append(win)
    return windows


def annotate_validity(windows: List[Dict[str, Any]], data: Dict[str, Any], media_duration: float) -> None:
    forbidden = data.get("forbidden_intervals") or []
    voice = data.get("student_voice_intervals") or []
    for w in windows:
        reasons: List[Dict[str, Any]] = []
        if w["start"] < -EPS or w["end"] > media_duration + EPS:
            reasons.append({"kind": "out_of_media", "interval_id": None, "overlap_start": w["start"], "overlap_end": w["end"]})
        for kind, items in (("forbidden", forbidden), ("student_voice", voice)):
            for iv in items:
                s = float(iv.get("start", 0.0))
                e = float(iv.get("end", 0.0))
                if e <= s:
                    continue
                if intervals_overlap(w["start"], w["end"], s, e):
                    reasons.append(
                        {
                            "kind": kind,
                            "interval_id": str(iv.get("id", "")),
                            "interval_start": s,
                            "interval_end": e,
                            "overlap_start": round(max(w["start"], s), 3),
                            "overlap_end": round(min(w["end"], e), 3),
                            "reason": iv.get("reason"),
                        }
                    )
        w["valid"] = not reasons
        w["invalid_reasons"] = reasons


# ---------------------------------------------------------------------------
# Semantic scoring
# ---------------------------------------------------------------------------

def topic_text(topic: Dict[str, Any]) -> str:
    kws = topic.get("keywords") or []
    if not isinstance(kws, list):
        kws = []
    return " ".join(
        [
            str(topic.get("title", "")),
            str(topic.get("problem", "")),
            str(topic.get("solution", "")),
            " ".join(str(k) for k in kws),
        ]
    ).strip()


def brief_text(brief: Dict[str, Any]) -> str:
    return f"{brief.get('title', '')} {brief.get('request', '')}".strip()


def score_everything(data: Dict[str, Any], windows: List[Dict[str, Any]], briefs: List[Dict[str, Any]], topics: List[Dict[str, Any]]) -> Dict[str, Any]:
    topic_texts = {str(t.get("topic_id")): topic_text(t) for t in topics}
    corpus: List[str] = [w["text"] for w in windows] + list(topic_texts.values()) + [brief_text(b) for b in briefs]
    embedder = TfidfEmbedder(corpus if corpus else [""])

    # Supervised ML component: one Multinomial Naive Bayes classifier over the
    # syllabus topics, trained at runtime on the slide/topic texts provided in
    # the input (labels = topic_id). No fixed/precomputed topic predictions.
    classifier: Optional[NaiveBayesClassifier] = None
    if topic_texts:
        classifier = NaiveBayesClassifier(alpha=1.0).fit(list(topic_texts.items()))

    topic_vecs = {tid: embedder.embed(txt) for tid, txt in topic_texts.items()}
    window_vecs = {w["window_id"]: embedder.embed(w["text"]) for w in windows}

    brief_info: Dict[str, Any] = {}
    for brief in briefs:
        bid = str(brief.get("id"))
        btxt = brief_text(brief)
        bvec = embedder.embed(btxt)
        nb_topic_probs = classifier.predict_proba(btxt) if (classifier is not None and btxt.strip()) else {}
        topic_scores: List[Dict[str, Any]] = []
        for t in topics:
            tid = str(t.get("topic_id"))
            s = embedder.cosine(bvec, topic_vecs[tid]) if btxt.strip() else 0.0
            nb_p = float(nb_topic_probs.get(tid, 0.0))
            nb_conf = posterior_confidence(nb_topic_probs, tid)
            selection_score = TOPIC_COSINE_WEIGHT * s + TOPIC_NB_WEIGHT * nb_conf
            topic_scores.append(
                {
                    "topic_id": tid,
                    "title": t.get("title"),
                    "similarity": round(s, 6),
                    "nb_posterior": round(nb_p, 6),
                    "nb_confidence": round(nb_conf, 6),
                    "selection_score": round(selection_score, 6),
                }
            )
        topic_scores.sort(key=lambda x: (-x["selection_score"], -x["similarity"], x["topic_id"]))
        best_topic = topic_scores[0] if topic_scores else None
        confident = bool(
            best_topic
            and best_topic["similarity"] >= MIN_TOPIC_SIMILARITY - EPS
            and best_topic["nb_confidence"] >= MIN_TOPIC_NB_CONFIDENCE - EPS
        )
        matched_topic_id = best_topic["topic_id"] if confident else None

        window_scores: Dict[str, Dict[str, float]] = {}
        for w in windows:
            wvec = window_vecs[w["window_id"]]
            bws = embedder.cosine(bvec, wvec) if btxt.strip() else 0.0
            tws = embedder.cosine(topic_vecs[matched_topic_id], wvec) if matched_topic_id else 0.0
            w_nb_probs = (
                classifier.predict_proba(w["text"])
                if (classifier is not None and matched_topic_id and w["text"].strip())
                else {}
            )
            w_nb_p = float(w_nb_probs.get(matched_topic_id, 0.0)) if matched_topic_id else 0.0
            w_nb_conf = posterior_confidence(w_nb_probs, matched_topic_id) if matched_topic_id else 0.0
            combined = W_BRIEF_WINDOW * bws + W_TOPIC_WINDOW * tws + W_WINDOW_NB * w_nb_conf
            window_scores[w["window_id"]] = {
                "brief_window_similarity": round(bws, 6),
                "topic_window_similarity": round(tws, 6),
                "window_nb_posterior": round(w_nb_p, 6),
                "window_nb_confidence": round(w_nb_conf, 6),
                "semantic_score": round(combined, 6),
            }

        brief_info[bid] = {
            "brief": brief,
            "brief_id": bid,
            "brief_text": btxt,
            "topic_ranking": topic_scores,
            "matched_topic": best_topic if confident else None,
            "topic_confidence": best_topic["selection_score"] if best_topic else 0.0,
            "topic_cosine_similarity": best_topic["similarity"] if best_topic else 0.0,
            "topic_nb_confidence": best_topic["nb_confidence"] if best_topic else 0.0,
            "window_scores": window_scores,
        }
    return {
        "embedder": embedder,
        "classifier": classifier,
        "topic_texts": topic_texts,
        "topic_vecs": topic_vecs,
        "window_vecs": window_vecs,
        "briefs": brief_info,
        "corpus_size": len(corpus),
        "nb_vocabulary_size": len(classifier.vocabulary_) if classifier is not None else 0,
    }


# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------

def optimize_assignments(
    briefs: List[Dict[str, Any]],
    windows: List[Dict[str, Any]],
    scoring: Dict[str, Any],
) -> Tuple[Dict[str, Optional[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Choose at most one non-overlapping, topic-distinct window per brief.

    Objective (lexicographic): maximize served brief count, then sum of
    semantic scores. Deterministic tie-break by earlier window start/id.
    """
    by_id = {w["window_id"]: w for w in windows}
    eligible: Dict[str, List[Dict[str, Any]]] = {}
    brief_ids: List[str] = []
    for brief in briefs:
        bid = str(brief.get("id"))
        brief_ids.append(bid)
        bi = scoring["briefs"][bid]
        cands: List[Dict[str, Any]] = []
        if bi["matched_topic"] is not None and bi["brief_text"].strip():
            tid = bi["matched_topic"]["topic_id"]
            for w in windows:
                if not w["valid"]:
                    continue
                ws = bi["window_scores"][w["window_id"]]
                if ws["topic_window_similarity"] < MIN_TOPIC_WINDOW_SIMILARITY - EPS:
                    continue
                if ws["window_nb_confidence"] < MIN_WINDOW_NB_CONFIDENCE - EPS:
                    continue
                if ws["semantic_score"] < MIN_SEMANTIC_SCORE - EPS:
                    continue
                cands.append({"window": w, "score": ws["semantic_score"], "topic_id": tid})
        cands.sort(key=lambda c: (-c["score"], c["window"]["start"], c["window"]["window_id"]))
        eligible[bid] = cands

    best: Dict[str, Any] = {"key": (-1, -1.0), "served": 0, "score": 0.0, "assign": {}, "order": []}
    chosen_windows: List[Dict[str, Any]] = []
    used_topics: set = set()
    current: Dict[str, Optional[Dict[str, Any]]] = {}

    def backtrack(idx: int, score_sum: float) -> None:
        if idx == len(brief_ids):
            served = sum(1 for b in brief_ids if current.get(b) is not None)
            key = (served, round(score_sum, 9))
            if key > best["key"]:
                best["key"] = key
                best["served"] = served
                best["score"] = round(score_sum, 6)
                best["assign"] = dict(current)
                best["order"] = [current[b]["window"]["window_id"] if current.get(b) else None for b in brief_ids]
            return
        # pruning: even if all remaining are served, cannot beat best count? (score can still matter)
        remaining = len(brief_ids) - idx
        current_served = sum(1 for b in brief_ids[:idx] if current.get(b) is not None)
        max_score_remaining = 0.0
        for bid in brief_ids[idx:]:
            if eligible[bid]:
                max_score_remaining += eligible[bid][0]["score"]
        if current_served + remaining < best["served"]:
            return
        bid = brief_ids[idx]
        bi = scoring["briefs"][bid]
        if bi["matched_topic"] is not None:
            tid = bi["matched_topic"]["topic_id"]
            if tid not in used_topics:
                for cand in eligible[bid]:
                    w = cand["window"]
                    if tid in used_topics:
                        break
                    if any(intervals_overlap(w["start"], w["end"], cw["start"], cw["end"]) for cw in chosen_windows):
                        continue
                    current[bid] = cand
                    chosen_windows.append(w)
                    used_topics.add(tid)
                    backtrack(idx + 1, score_sum + cand["score"])
                    used_topics.discard(tid)
                    chosen_windows.pop()
        # option: leave this brief unavailable
        current[bid] = None
        backtrack(idx + 1, score_sum)

    if brief_ids:
        backtrack(0, 0.0)
    else:
        best["assign"] = {}
    assignment: Dict[str, Optional[Dict[str, Any]]] = {}
    for bid in brief_ids:
        assignment[bid] = best["assign"].get(bid)
    meta = {
        "objective_order": ["max_serviceable_brief_count", "max_sum_semantic_score"],
        "served_count": best["served"],
        "total_score": best["score"],
        "eligible_counts": {bid: len(eligible[bid]) for bid in brief_ids},
    }
    return assignment, eligible, meta


# ---------------------------------------------------------------------------
# Subtitle generation, parsing and validation
# ---------------------------------------------------------------------------

def format_srt_time(seconds: float) -> str:
    total_ms = int(round(max(0.0, seconds) * 1000.0))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


_SRT_TIME_RE = re.compile(r"^(\d{2}):(\d{2}):(\d{2}),(\d{3}) --> (\d{2}):(\d{2}):(\d{2}),(\d{3})$")


def parse_srt(content: str) -> List[Dict[str, Any]]:
    cues: List[Dict[str, Any]] = []
    blocks = [b for b in re.split(r"\n\s*\n", content.replace("\r\n", "\n").strip()) if b.strip()]
    for block in blocks:
        lines = block.split("\n")
        if len(lines) < 3:
            raise ValueError(f"bad SRT block: {block!r}")
        idx = int(lines[0].strip())
        m = _SRT_TIME_RE.match(lines[1].strip())
        if not m:
            raise ValueError(f"bad SRT time line: {lines[1]!r}")
        vals = [int(x) for x in m.groups()]
        start = vals[0] * 3600 + vals[1] * 60 + vals[2] + vals[3] / 1000.0
        end = vals[4] * 3600 + vals[5] * 60 + vals[6] + vals[7] / 1000.0
        text = "\n".join(lines[2:]).strip()
        cues.append({"index": idx, "start": start, "end": end, "text": text})
    return cues


def build_srt(segments: List[Dict[str, Any]], window: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
    cues_meta: List[Dict[str, Any]] = []
    blocks: List[str] = []
    for n, seg in enumerate(segments, start=1):
        local_start = seg["start"] - window["start"]
        local_end = seg["end"] - window["start"]
        blocks.append(
            "\n".join(
                [
                    str(n),
                    f"{format_srt_time(local_start)} --> {format_srt_time(local_end)}",
                    seg["text"].strip(),
                ]
            )
        )
        cues_meta.append({"index": n, "segment_id": seg["id"], "local_start": round(local_start, 3), "local_end": round(local_end, 3)})
    return "\n\n".join(blocks) + "\n", cues_meta


def validate_subtitle(
    content: str,
    window: Dict[str, Any],
    segments: List[Dict[str, Any]],
    caption: str,
    all_valid_windows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    errors: List[str] = []
    cues = parse_srt(content)
    expected_n = len(segments)
    if len(cues) != expected_n:
        errors.append(f"cue_count {len(cues)} != segment_count {expected_n}")
    if cues:
        if abs(cues[0]["start"] - 0.0) > MS_TOL:
            errors.append(f"first cue starts at {cues[0]['start']}, expected 0")
        if abs(cues[-1]["end"] - window["duration"]) > MS_TOL:
            errors.append(f"last cue ends at {cues[-1]['end']}, expected {window['duration']}")
        total_dur = 0.0
        for k, cue in enumerate(cues):
            if cue["index"] != k + 1:
                errors.append(f"cue {k + 1} has bad index {cue['index']}")
            if cue["end"] <= cue["start"]:
                errors.append(f"cue {k + 1} has non-positive duration")
            total_dur += cue["end"] - cue["start"]
            if k > 0:
                prev = cues[k - 1]
                if cue["start"] < prev["end"] - MS_TOL:
                    errors.append(f"cue {k + 1} overlaps previous cue")
                if abs(cue["start"] - prev["end"]) > MS_TOL:
                    errors.append(f"cue {k + 1} is not continuous with previous cue ({prev['end']} -> {cue['start']})")
            if k < expected_n:
                seg = segments[k]
                exp_s = seg["start"] - window["start"]
                exp_e = seg["end"] - window["start"]
                if abs(cue["start"] - exp_s) > MS_TOL or abs(cue["end"] - exp_e) > MS_TOL:
                    errors.append(f"cue {k + 1} timing does not match segment {seg['id']}")
                if cue["text"].strip() != seg["text"].strip():
                    errors.append(f"cue {k + 1} text does not match segment {seg['id']}")
        if abs(total_dur - window["duration"]) > MS_TOL:
            errors.append(f"sum of cue durations {total_dur} != window duration {window['duration']}")
    else:
        errors.append("no cues parsed")
    caption_words = len(caption.split())
    if caption_words > CAPTION_MAX_WORDS:
        errors.append(f"caption has {caption_words} words > {CAPTION_MAX_WORDS}")
    result = {
        "ok": not errors,
        "errors": errors,
        "checks": {
            "cue_count_equals_segment_count": len(cues) == expected_n,
            "local_time_starts_at_zero": bool(cues and abs(cues[0]["start"]) <= MS_TOL),
            "final_length_equals_window_duration": bool(cues and abs(cues[-1]["end"] - window["duration"]) <= MS_TOL),
            "no_overlap": bool(cues) and all(cues[k]["start"] >= cues[k - 1]["end"] - MS_TOL for k in range(1, len(cues))),
            "continuous_timeline": bool(cues) and all(abs(cues[k]["start"] - cues[k - 1]["end"]) <= MS_TOL for k in range(1, len(cues))),
            "text_alignment": bool(cues) and len(cues) == expected_n and all(cues[k]["text"].strip() == segments[k]["text"].strip() for k in range(min(len(cues), expected_n))),
            "caption_within_35_words": caption_words <= CAPTION_MAX_WORDS,
        },
    }
    return result


def build_caption(brief: Dict[str, Any], topic: Dict[str, Any], segments: List[Dict[str, Any]], scoring: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """Build a deterministic evidence caption (<=35 words) from the clip."""
    embedder: TfidfEmbedder = scoring["embedder"]
    bvec = embedder.embed(brief_text(brief))
    best_seg = None
    best_sim = -1.0
    for seg in segments:
        s = embedder.cosine(bvec, embedder.embed(seg["text"]))
        if s > best_sim:
            best_sim = s
            best_seg = seg
    excerpt = ""
    source_id = None
    if best_seg is not None:
        source_id = best_seg["id"]
        words = best_seg["text"].split()
        excerpt = " ".join(words[:CAPTION_EXCERPT_WORDS])
        if len(words) > CAPTION_EXCERPT_WORDS:
            excerpt += "…"
    first_id, last_id = segments[0]["id"], segments[-1]["id"]
    caption = f"شاهد از {first_id} تا {last_id}: «{excerpt}»؛ موضوع: {topic.get('title')} برای سفارش «{brief.get('title')}»."
    tokens = caption.split()
    if len(tokens) > CAPTION_MAX_WORDS:
        caption = " ".join(tokens[:CAPTION_MAX_WORDS])
    return caption.strip(), source_id


# ---------------------------------------------------------------------------
# Rival selection & reasons
# ---------------------------------------------------------------------------

def topic_by_id(topics: List[Dict[str, Any]], tid: Optional[str]) -> Optional[Dict[str, Any]]:
    for t in topics:
        if str(t.get("topic_id")) == str(tid):
            return t
    return None


def pick_rival(
    brief_id: str,
    selected: Optional[Dict[str, Any]],
    windows: List[Dict[str, Any]],
    scoring: Dict[str, Any],
    assignment: Dict[str, Optional[Dict[str, Any]]],
    briefs: List[Dict[str, Any]],
    topics: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    bi = scoring["briefs"][brief_id]
    selected_wid = selected["window"]["window_id"] if selected else None
    others_selected = [a["window"] for bid, a in assignment.items() if bid != brief_id and a is not None]
    used_by_others = {a["topic_id"] for bid, a in assignment.items() if bid != brief_id and a is not None}

    def describe(w: Dict[str, Any]) -> Dict[str, Any]:
        ws = bi["window_scores"][w["window_id"]]
        out = {
            "window_id": w["window_id"],
            "segment_ids": w["segment_ids"],
            "start": w["start"],
            "end": w["end"],
            "duration": w["duration"],
            "valid": w["valid"],
            "invalid_reasons": w["invalid_reasons"],
            "brief_window_similarity": ws["brief_window_similarity"],
            "topic_window_similarity": ws["topic_window_similarity"],
            "semantic_score": ws["semantic_score"],
        }
        return out

    candidates = [w for w in windows if w["window_id"] != selected_wid]
    if not candidates:
        return None

    # Prefer a real alternative with high semantic score: sort by semantic_score,
    # then prefer valid windows, then earlier start/id (deterministic).
    candidates_sorted = sorted(
        candidates,
        key=lambda w: (-bi["window_scores"][w["window_id"]]["semantic_score"], 0 if w["valid"] else 1, w["start"], w["window_id"]),
    )
    chosen = None
    reason_code = None
    reason_fa = None
    for w in candidates_sorted:
        ws = bi["window_scores"][w["window_id"]]
        # When the brief is unavailable, the rival is still reported when useful.
        if not w["valid"]:
            chosen = w
            reason_code = "invalid_forbidden_or_voice_contact"
            parts = []
            for r in w["invalid_reasons"]:
                if r.get("kind") == "forbidden":
                    parts.append(f"برخورد با زمان ممنوع {r.get('interval_id')} [{r.get('interval_start')}, {r.get('interval_end')})")
                elif r.get("kind") == "student_voice":
                    parts.append(f"برخورد با صدای هنرجو {r.get('interval_id')} [{r.get('interval_start')}, {r.get('interval_end')})")
                else:
                    parts.append(str(r.get("kind")))
            reason_fa = "پنجره نامعتبر است: " + "؛ ".join(parts)
            break
        overlaps = [x for x in others_selected if intervals_overlap(w["start"], w["end"], x["start"], x["end"])]
        if overlaps:
            chosen = w
            reason_code = "overlaps_other_selection"
            reason_fa = f"با پنجره انتخاب‌شده {overlaps[0]['window_id']} هم‌پوشانی زمانی دارد."
            break
        if selected is not None and bi["matched_topic"]["topic_id"] in used_by_others:
            pass
        if selected is not None:
            sel_score = selected["score"]
            if ws["semantic_score"] < sel_score - 1e-12:
                chosen = w
                reason_code = "lower_semantic_score"
                reason_fa = f"امتیاز معنایی {ws['semantic_score']:.3f} کمتر از گزینه انتخاب‌شده {sel_score:.3f} است."
                break
            # equal/higher valid candidate not chosen: optimization/tie-break
            chosen = w
            reason_code = "tie_break_or_optimization"
            reason_fa = "در بهینه‌سازی (هم‌پوشانی/اولویت امتیاز و ترتیب) به گزینه انتخاب‌شده ترجیح داده نشد."
            break
        else:
            chosen = w
            reason_code = "above_or_below_threshold_alternative"
            reason_fa = f"گزینه جایگزین با امتیاز معنایی {ws['semantic_score']:.3f} به عنوان رقیب بررسی شد ولی انتخاب نهایی به این سفارش نرسید."
            break
    if chosen is None:
        return None
    out = describe(chosen)
    out["reason_code"] = reason_code
    out["reason_fa"] = reason_fa
    return out


# ---------------------------------------------------------------------------
# Main processing
# ---------------------------------------------------------------------------

def process(data: Dict[str, Any], output_dir: Optional[Path] = None, subtitle_dir: Optional[Path] = None) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("input root must be a JSON object")
    try:
        segments, media_duration = validate_timeline(data)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc

    windows = build_windows(segments)
    annotate_validity(windows, data, media_duration)

    briefs_raw = data.get("briefs") or []
    briefs: List[Dict[str, Any]] = []
    seen_ids: set = set()
    for i, b in enumerate(briefs_raw):
        bid = str(b.get("id", f"B{i + 1}"))
        if bid in seen_ids:
            bid = f"{bid}_{i + 1}"
        seen_ids.add(bid)
        b2 = dict(b)
        b2["id"] = bid
        briefs.append(b2)

    topics_raw = data.get("syllabus") or []
    topics: List[Dict[str, Any]] = []
    for t in topics_raw:
        t2 = dict(t)
        t2["topic_id"] = str(t2.get("topic_id", ""))
        topics.append(t2)

    scoring = score_everything(data, windows, briefs, topics)
    assignment, eligible, opt_meta = optimize_assignments(briefs, windows, scoring)

    if subtitle_dir is None:
        subtitle_dir = output_dir if output_dir is not None else Path.cwd()
    subtitle_dir.mkdir(parents=True, exist_ok=True)

    decisions: Dict[str, str] = {}
    details_briefs: Dict[str, Any] = {}

    seg_by_id = {s["id"]: s for s in segments}
    for brief in briefs:
        bid = brief["id"]
        bi = scoring["briefs"][bid]
        sel = assignment.get(bid)
        decision = "ready" if sel is not None else "unavailable"
        reasons: List[str] = []
        reason_fa: Optional[str] = None

        detail: Dict[str, Any] = {
            "brief_id": bid,
            "title": brief.get("title"),
            "request": brief.get("request"),
            "decision": decision,
            "reasons": reasons,
            "reason_fa": reason_fa,
            "matched_topic": bi["matched_topic"],
            "topic_confidence": round(bi["topic_confidence"], 6),
            "topic_cosine_similarity": round(bi["topic_cosine_similarity"], 6),
            "topic_nb_confidence": round(bi["topic_nb_confidence"], 6),
            "topic_ranking": bi["topic_ranking"][:3],
            "selection": None,
        }

        if sel is None:
            # Diagnose why this brief is unavailable (semantic failure / no valid window / blocked)
            if not bi["brief_text"].strip():
                reasons.append("empty_brief")
                reason_fa = "متن سفارش خالی است و ارتباط معنایی قابل ارزیابی نیست."
            elif bi["matched_topic"] is None:
                reasons.append("no_matching_syllabus_topic")
                best_topic_row = bi["topic_ranking"][0] if bi["topic_ranking"] else None
                best_txt = best_topic_row["selection_score"] if best_topic_row else 0.0
                best_cos = best_topic_row["similarity"] if best_topic_row else 0.0
                best_nb = best_topic_row["nb_confidence"] if best_topic_row else 0.0
                reason_fa = (
                    f"هیچ موضوع اسلایدی شواهد کافی برای تطبیق با سفارش نداشت "
                    f"(بهترین امتیاز ترکیبی موضوع {best_txt:.3f}؛ شباهت برداری {best_cos:.3f} < آستانه {MIN_TOPIC_SIMILARITY} "
                    f"یا اطمینان طبقه‌بند Naive Bayes {best_nb:.3f} < آستانه {MIN_TOPIC_NB_CONFIDENCE})."
                )
            elif not any(w["valid"] for w in windows):
                reasons.append("no_valid_window")
                reason_fa = "هیچ پنجره ۲۰ تا ۳۰ ثانیه‌ای بدون برخورد با زمان ممنوع یا صدای هنرجو وجود ندارد."
            elif not eligible[bid]:
                reasons.append("no_relevant_valid_window")
                best_valid = max(
                    (w for w in windows if w["valid"]),
                    key=lambda w: bi["window_scores"][w["window_id"]]["semantic_score"],
                    default=None,
                )
                best_score = bi["window_scores"][best_valid["window_id"]]["semantic_score"] if best_valid else 0.0
                reason_fa = (
                    f"هیچ پنجره معتبری به آستانه‌های معنایی نرسید "
                    f"(بهترین امتیاز {best_score:.3f} < آستانه {MIN_SEMANTIC_SCORE} یا هم‌ترازی موضوع کم بود)."
                )
            else:
                reasons.append("eligible_windows_blocked_by_overlap_or_topic")
                reason_fa = "پنجره‌های مرتبط وجود داشتند اما به دلیل هم‌پوشانی با انتخاب دیگر یا محدودیت موضوع مستقل قابل انتخاب نبودند."
            rival = pick_rival(bid, None, windows, scoring, assignment, briefs, topics)
            if rival is not None:
                detail["rejected_rival"] = rival
            # remove stale subtitle file for unavailable brief (no substitute)
            stale = subtitle_dir / f"{bid}.srt"
            if stale.exists():
                try:
                    stale.unlink()
                except OSError:
                    pass
            detail["subtitle"] = None
            decisions[bid] = "unavailable"
            detail["reasons"] = reasons
            detail["reason_fa"] = reason_fa
            details_briefs[bid] = detail
            continue

        w = sel["window"]
        windows_idx = [seg_by_id[sid] for sid in w["segment_ids"]]
        topic = topic_by_id(topics, sel["topic_id"]) or {"topic_id": sel["topic_id"], "title": ""}
        caption, caption_source = build_caption(brief, topic, windows_idx, scoring)
        srt_content, cues_meta = build_srt(windows_idx, w)
        srt_path = subtitle_dir / f"{bid}.srt"
        srt_path.write_text(srt_content, encoding="utf-8", newline="\n")

        # re-check validity of window against intervals (defensive)
        sub_val = validate_subtitle(srt_content, w, windows_idx, caption)
        abs_ok = 0.0 <= w["start"] < w["end"] <= media_duration + EPS
        # re-read file to validate persisted content (exactly what is delivered)
        persisted = srt_path.read_text(encoding="utf-8")
        sub_val_file = validate_subtitle(persisted, w, windows_idx, caption)
        if not sub_val_file["ok"]:
            sub_val_file["errors"].append("persisted subtitle file failed validation")

        if not (sub_val["ok"] and sub_val_file["ok"] and abs_ok):
            # fail-safe: no invalid clip/subtitle should be delivered
            reasons.append("subtitle_validation_failed")
            reason_fa = "اعتبارسنجی زیرنویس/کلیپ ناموفق بود؛ خروجی معتبر تحویل داده نشد."
            try:
                srt_path.unlink()
            except OSError:
                pass
            decisions[bid] = "unavailable"
            detail["decision"] = "unavailable"
            detail["reasons"] = reasons
            detail["reason_fa"] = reason_fa
            detail["selection"] = None
            detail["subtitle"] = None
            rival = pick_rival(bid, None, windows, scoring, assignment, briefs, topics)
            if rival is not None:
                detail["rejected_rival"] = rival
            details_briefs[bid] = detail
            continue

        rival = pick_rival(bid, sel, windows, scoring, assignment, briefs, topics)
        ws = bi["window_scores"][w["window_id"]]
        selection_reason = (
            f"پنجره {w['window_id']} ({w['duration']} ثانیه) معتبر است (بدون برخورد با زمان ممنوع یا صدای هنرجو، "
            f"تماس مرزی مجاز)، با موضوع «{topic.get('title')}» هم‌راستاست "
            f"(امتیاز ترکیبی موضوع {bi['topic_confidence']:.3f} = شباهت برداری {bi['topic_cosine_similarity']:.3f} + "
            f"اطمینان طبقه‌بند Naive Bayes {bi['topic_nb_confidence']:.3f}) و بالاترین امتیاز معنایی "
            f"{ws['semantic_score']:.3f} را (شامل اطمینان Naive Bayes پنجره {ws['window_nb_confidence']:.3f}) "
            f"در میان گزینه‌های بدون هم‌پوشانی و با موضوع مستقل دارد."
        )

        detail["decision"] = "ready"
        detail["reasons"] = []
        detail["reason_fa"] = None
        detail["selection"] = {
            "window_id": w["window_id"],
            "segment_ids": w["segment_ids"],
            "start": w["start"],
            "end": w["end"],
            "duration": w["duration"],
            "topic": {"topic_id": topic.get("topic_id"), "title": topic.get("title")},
            "brief_window_similarity": ws["brief_window_similarity"],
            "topic_window_similarity": ws["topic_window_similarity"],
            "window_nb_posterior": ws["window_nb_posterior"],
            "window_nb_confidence": ws["window_nb_confidence"],
            "semantic_score": ws["semantic_score"],
            "thresholds": {
                "min_topic_similarity": MIN_TOPIC_SIMILARITY,
                "min_topic_nb_confidence": MIN_TOPIC_NB_CONFIDENCE,
                "min_topic_window_similarity": MIN_TOPIC_WINDOW_SIMILARITY,
                "min_window_nb_confidence": MIN_WINDOW_NB_CONFIDENCE,
                "min_semantic_score": MIN_SEMANTIC_SCORE,
                "weights": {
                    "topic_cosine": TOPIC_COSINE_WEIGHT,
                    "topic_nb": TOPIC_NB_WEIGHT,
                    "brief_window": W_BRIEF_WINDOW,
                    "topic_window": W_TOPIC_WINDOW,
                    "window_nb": W_WINDOW_NB,
                },
            },
            "reason_fa": selection_reason,
            "rejected_rival": rival,
            "caption": caption,
            "caption_word_count": len(caption.split()),
            "caption_max_words": CAPTION_MAX_WORDS,
            "caption_source_segment_id": caption_source,
            "subtitle_file": f"{bid}.srt",
            "subtitle_cue_count": len(cues_meta),
            "subtitle_cues": cues_meta,
            "subtitle_validation": sub_val_file,
        }
        decisions[bid] = "ready"
        details_briefs[bid] = detail

    # cross-selection checks for the report
    ready_details = [d for d in details_briefs.values() if d["decision"] == "ready"]
    selected_windows = [d["selection"] for d in ready_details]
    overlap_free = True
    for i in range(len(selected_windows)):
        for j in range(i + 1, len(selected_windows)):
            a, b = selected_windows[i], selected_windows[j]
            if intervals_overlap(a["start"], a["end"], b["start"], b["end"]):
                overlap_free = False
    topic_ids = [w["topic"]["topic_id"] for w in selected_windows]
    distinct_topics = len(topic_ids) == len(set(topic_ids))

    window_report = []
    for w in windows:
        window_report.append(
            {
                "window_id": w["window_id"],
                "segment_ids": w["segment_ids"],
                "start": w["start"],
                "end": w["end"],
                "duration": w["duration"],
                "valid": w["valid"],
                "invalid_reasons": w["invalid_reasons"],
            }
        )

    details = {
        "schema_version": "ai10-output-v1",
        "units": {
            "time": "seconds (float); all intervals are half-open [start, end)",
            "window_duration": "seconds; valid range is 20.0 <= duration <= 30.0",
            "subtitle_time": "local to clip start (0.000), HH:MM:SS,mmm",
            "caption": "word count by whitespace tokens; maximum 35 words",
        },
        "semantic_method": {
            "method": "hybrid semantic relevance: TF-IDF vector representation (char 3-grams + word unigrams/bigrams, cosine) + Multinomial Naive Bayes topic classifier; deterministic thresholds, interval rules and overlap checks",
            "embedding_type": "TF-IDF char 3-grams + word unigrams/bigrams, cosine similarity",
            "ml_classifier": {
                "type": "MultinomialNaiveBayes",
                "alpha": 1.0,
                "features": "char 3-grams + word unigrams/bigrams",
                "trained_on": "syllabus topic texts (title + problem + solution + keywords); labels = topic_id",
                "training_mode": "fit at runtime on the input syllabus; no fixed/precomputed topic predictions",
                "vocabulary_size": scoring.get("nb_vocabulary_size", 0),
            },
            "brief_topic_formula": "0.5 * cosine(brief, topic) + 0.5 * nb_confidence(topic | brief)",
            "window_formula": "0.45 * cosine(brief, window) + 0.30 * cosine(topic, window) + 0.25 * nb_confidence(topic | window)",
            "weights": {
                "topic_cosine": TOPIC_COSINE_WEIGHT,
                "topic_nb": TOPIC_NB_WEIGHT,
                "brief_window": W_BRIEF_WINDOW,
                "topic_window": W_TOPIC_WINDOW,
                "window_nb": W_WINDOW_NB,
            },
            "thresholds": {
                "min_topic_similarity": MIN_TOPIC_SIMILARITY,
                "min_topic_nb_confidence": MIN_TOPIC_NB_CONFIDENCE,
                "min_topic_window_similarity": MIN_TOPIC_WINDOW_SIMILARITY,
                "min_window_nb_confidence": MIN_WINDOW_NB_CONFIDENCE,
                "min_semantic_score": MIN_SEMANTIC_SCORE,
            },
            "window_limits": {"min_duration": MIN_DURATION, "max_duration": MAX_DURATION, "boundary_contact_allowed": True},
            "idf_corpus_size": scoring["corpus_size"],
        },
        "media": {
            "id": (data.get("media") or {}).get("id"),
            "duration": media_duration,
            "segment_count": len(segments),
        },
        "window_search": {
            "total_built": len(windows),
            "valid_count": sum(1 for w in windows if w["valid"]),
            "invalid_count": sum(1 for w in windows if not w["valid"]),
            "windows": window_report,
        },
        "syllabus_topics": [
            {"topic_id": t.get("topic_id"), "title": t.get("title")} for t in topics
        ],
        "summary": {
            "brief_count": len(briefs),
            "ready_count": sum(1 for v in decisions.values() if v == "ready"),
            "unavailable_count": sum(1 for v in decisions.values() if v == "unavailable"),
            "served_count": opt_meta["served_count"],
            "total_semantic_score": opt_meta["total_score"],
            "eligible_window_counts": opt_meta["eligible_counts"],
            "overlap_free": overlap_free,
            "distinct_topics": distinct_topics,
            "objective_order": opt_meta["objective_order"],
        },
        "optimization": opt_meta,
        "briefs": details_briefs,
    }
    return {"decisions": decisions, "details": details}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AI-10 clip selection and subtitles")
    parser.add_argument("--input", "-i", required=True, help="path to input.json")
    parser.add_argument("--output", "-o", required=True, help="path to output.json")
    parser.add_argument("--subtitle-dir", default=None, help="directory for <brief_id>.srt files (default: output file directory)")
    args = parser.parse_args(argv)

    inp = Path(args.input)
    out = Path(args.output)
    with inp.open("r", encoding="utf-8") as f:
        data = json.load(f)
    out.parent.mkdir(parents=True, exist_ok=True)
    subtitle_dir = Path(args.subtitle_dir) if args.subtitle_dir else out.parent
    result = process(data, output_dir=out.parent, subtitle_dir=subtitle_dir)
    with out.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    counts: Dict[str, int] = {}
    for v in result["decisions"].values():
        counts[v] = counts.get(v, 0) + 1
    print(f"Wrote {out} ({len(result['decisions'])} briefs: {counts}); subtitles in {subtitle_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
