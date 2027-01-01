#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local checker for AI-10 output (Python 3 standard library only).

Usage:
    python check.py output.json public.json

Checks:
  * output.json has non-empty `decisions` and `details`
  * decision values are from {ready, unavailable} and match public.json
  * ready briefs: valid 20..30 s window, non-overlap across briefs, distinct topics,
    caption <= 35 words, <brief_id>.srt exists next to output.json, SRT starts at
    local zero, is continuous/non-overlapping and its final length equals clip length
  * unavailable briefs: no selection, reason present, no substitute <brief_id>.srt
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ALLOWED = {"ready", "unavailable"}
TIME_RE = re.compile(r"^(\d{2}):(\d{2}):(\d{2}),(\d{3}) --> (\d{2}):(\d{2}):(\d{2}),(\d{3})$")


def parse_srt(content: str):
    cues = []
    blocks = [b for b in re.split(r"\n\s*\n", content.replace("\r\n", "\n").strip()) if b.strip()]
    for block in blocks:
        lines = block.split("\n")
        if len(lines) < 3:
            raise ValueError("bad SRT block (too few lines)")
        idx = int(lines[0].strip())
        m = TIME_RE.match(lines[1].strip())
        if not m:
            raise ValueError(f"bad SRT time line: {lines[1]!r}")
        v = [int(x) for x in m.groups()]
        s = v[0] * 3600 + v[1] * 60 + v[2] + v[3] / 1000.0
        e = v[4] * 3600 + v[5] * 60 + v[6] + v[7] / 1000.0
        cues.append({"index": idx, "start": s, "end": e, "text": "\n".join(lines[2:]).strip()})
    return cues


def check(output_path: Path, public_path: Path) -> bool:
    problems: list[str] = []

    def err(msg: str) -> None:
        problems.append(msg)
        print(f"FAIL: {msg}")

    try:
        out = json.loads(output_path.read_text(encoding="utf-8"))
        pub = json.loads(public_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        err(f"cannot read JSON: {exc}")
        return False

    if not isinstance(out, dict):
        err("output root must be an object")
        return False
    decisions = out.get("decisions")
    details = out.get("details")
    if not isinstance(decisions, dict) or not decisions:
        err("`decisions` must be a non-empty object")
        return False
    if not isinstance(details, dict) or not details:
        err("`details` must be a non-empty object")
        return False
    brief_details = details.get("briefs")
    if not isinstance(brief_details, dict):
        err("`details.briefs` must be an object keyed by brief id")
        return False

    out_dir = output_path.parent
    ready_selections: list[tuple[str, dict]] = []

    for key, decision in decisions.items():
        if not isinstance(key, str) or not key:
            err(f"invalid decision key: {key!r}")
            continue
        if decision not in ALLOWED:
            err(f"{key}: invalid decision {decision!r}")
            continue
        det = brief_details.get(key)
        if not isinstance(det, dict):
            err(f"{key}: missing details.briefs[{key}] evidence")
            continue
        if det.get("decision") != decision:
            err(f"{key}: details decision {det.get('decision')!r} != {decision!r}")
        srt_path = out_dir / f"{key}.srt"
        if decision == "ready":
            sel = det.get("selection")
            if not isinstance(sel, dict):
                err(f"{key}: ready brief has no selection object")
                continue
            seg_ids = sel.get("segment_ids")
            start, end, dur = sel.get("start"), sel.get("end"), sel.get("duration")
            if not isinstance(seg_ids, list) or not seg_ids:
                err(f"{key}: selection segment_ids must be a non-empty list")
            if not all(isinstance(x, (int, float)) for x in (start, end, dur)):
                err(f"{key}: selection start/end/duration must be numbers")
                continue
            if abs((end - start) - dur) > 1e-6:
                err(f"{key}: duration {dur} != end-start {end - start}")
            if not (20.0 - 1e-6 <= dur <= 30.0 + 1e-6):
                err(f"{key}: window duration {dur} is outside 20..30 s")
            caption = sel.get("caption")
            if not isinstance(caption, str) or not caption.strip():
                err(f"{key}: missing caption")
            else:
                wc = len(caption.split())
                if wc > 35:
                    err(f"{key}: caption has {wc} words (> 35)")
                if sel.get("caption_word_count") != wc:
                    err(f"{key}: caption_word_count {sel.get('caption_word_count')} != {wc}")
            val = sel.get("subtitle_validation") or {}
            if not val.get("ok") or not all((val.get("checks") or {}).values()):
                err(f"{key}: subtitle_validation is not ok: {val}")
            if sel.get("rejected_rival") is None:
                err(f"{key}: ready selection must include a rejected_rival with reason")
            elif not sel["rejected_rival"].get("reason_fa"):
                err(f"{key}: rejected_rival must have a reason")
            if not srt_path.exists():
                err(f"{key}: subtitle file {srt_path.name} not found next to output.json")
            else:
                try:
                    cues = parse_srt(srt_path.read_text(encoding="utf-8"))
                    if len(cues) != len(seg_ids):
                        err(f"{key}: SRT cue count {len(cues)} != segment count {len(seg_ids)}")
                    if not cues:
                        err(f"{key}: SRT has no cues")
                    else:
                        if abs(cues[0]["start"]) > 0.002:
                            err(f"{key}: SRT first cue does not start at zero")
                        if abs(cues[-1]["end"] - dur) > 0.002:
                            err(f"{key}: SRT final length {cues[-1]['end']} != clip duration {dur}")
                        total = 0.0
                        for i, c in enumerate(cues):
                            if c["index"] != i + 1:
                                err(f"{key}: SRT cue {i + 1} has bad index {c['index']}")
                            if c["end"] <= c["start"]:
                                err(f"{key}: SRT cue {i + 1} has non-positive duration")
                            total += c["end"] - c["start"]
                            if i > 0:
                                if c["start"] < cues[i - 1]["end"] - 0.002:
                                    err(f"{key}: SRT cue {i + 1} overlaps previous cue")
                                if abs(c["start"] - cues[i - 1]["end"]) > 0.002:
                                    err(f"{key}: SRT cue {i + 1} is not continuous with previous cue")
                            if not c["text"].strip():
                                err(f"{key}: SRT cue {i + 1} has empty text")
                        if abs(total - dur) > 0.002:
                            err(f"{key}: SRT total duration {total} != clip duration {dur}")
                except Exception as exc:  # noqa: BLE001
                    err(f"{key}: cannot parse SRT: {exc}")
            ready_selections.append((key, sel))
        else:
            if det.get("selection") is not None:
                err(f"{key}: unavailable brief must not have a selection")
            if not det.get("reasons"):
                err(f"{key}: unavailable brief must have reason codes")
            if not det.get("reason_fa"):
                err(f"{key}: unavailable brief must have a Persian reason")
            if srt_path.exists():
                err(f"{key}: unavailable brief must not have a substitute {srt_path.name}")

    # public label comparison
    pub_decisions = pub.get("decisions") if isinstance(pub, dict) else None
    if not isinstance(pub_decisions, dict) or not pub_decisions:
        err("public.json must contain a non-empty `decisions` object")
    else:
        if set(pub_decisions) != set(decisions):
            err(f"decision keys mismatch public: missing={sorted(set(pub_decisions) - set(decisions))} extra={sorted(set(decisions) - set(pub_decisions))}")
        passed = 0
        for key, expected in pub_decisions.items():
            actual = decisions.get(key)
            if actual == expected:
                passed += 1
                print(f"OK   {key}: {actual}")
            else:
                err(f"{key}: expected {expected!r}, got {actual!r}")
        print(f"public decisions: {passed}/{len(pub_decisions)} matched")

    # cross-brief constraints
    for i in range(len(ready_selections)):
        for j in range(i + 1, len(ready_selections)):
            ki, a = ready_selections[i]
            kj, b = ready_selections[j]
            if max(a["start"], b["start"]) < min(a["end"], b["end"]) - 1e-9:
                err(f"selections {ki} and {kj} overlap in time")
            ta = ((a.get("topic") or {}).get("topic_id"))
            tb = ((b.get("topic") or {}).get("topic_id"))
            if ta is not None and ta == tb:
                err(f"selections {ki} and {kj} use the same syllabus topic {ta}")

    summary = details.get("summary") or {}
    if summary.get("overlap_free") is not True:
        err("summary.overlap_free must be true")
    if summary.get("distinct_topics") is not True:
        err("summary.distinct_topics must be true")
    if summary.get("served_count") != sum(1 for v in decisions.values() if v == "ready"):
        err("summary.served_count does not equal number of ready briefs")

    ws = details.get("window_search") or {}
    wins = ws.get("windows")
    if not isinstance(wins, list) or not wins:
        err("window_search.windows must be a non-empty list")
    else:
        if ws.get("total_built") != len(wins):
            err("window_search.total_built != len(windows)")
        if ws.get("valid_count") != sum(1 for w in wins if w.get("valid")):
            err("window_search.valid_count mismatch")
        if ws.get("invalid_count") != sum(1 for w in wins if not w.get("valid")):
            err("window_search.invalid_count mismatch")
        for w in wins:
            d = w.get("duration", 0)
            if not (20.0 - 1e-6 <= d <= 30.0 + 1e-6):
                err(f"window {w.get('window_id')} duration {d} outside 20..30 s")
            if w.get("valid") is False and not w.get("invalid_reasons"):
                err(f"invalid window {w.get('window_id')} has no invalid_reasons")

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
