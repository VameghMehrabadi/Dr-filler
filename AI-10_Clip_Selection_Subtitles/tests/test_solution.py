#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Automated tests for AI-10 (stdlib unittest).

  1. normal path: public sample via documented CLI + checker + SRT files
  2. boundary: exact 20 s touching forbidden/student-voice at end is allowed;
     exact 30 s window is allowed; >30 s not built
  3. fresh input with new identifiers, English content and new brief id
  4. semantic failure / unavailable: no substitute clip or SRT file
  5. important rule: non-overlap + independent (distinct) syllabus topics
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


def make_segments(durations, texts, prefix="S"):
    segs = []
    t = 0.0
    for i, (dur, text) in enumerate(zip(durations, texts), start=1):
        segs.append({"id": f"{prefix}{i:02d}", "start": round(t, 3), "end": round(t + dur, 3), "text": text})
        t = round(t + dur, 3)
    return segs


def make_data(segments, topics, briefs, forbidden=None, voice=None, duration=None):
    if duration is None:
        duration = segments[-1]["end"] if segments else 0.0
    return {
        "media": {"id": "TEST-MEDIA", "duration": duration},
        "segments": segments,
        "forbidden_intervals": forbidden or [],
        "student_voice_intervals": voice or [],
        "syllabus": topics,
        "briefs": briefs,
    }


TOPIC_GRAD = {
    "topic_id": "T-GRAD",
    "title": "نزول گرادیان و نرخ یادگیری",
    "problem": "نرخ یادگیری نامناسب باعث همگرایی کند یا واگرایی نزول گرادیان می‌شود.",
    "solution": "تنظیم نرخ یادگیری و استفاده از momentum برای همگرایی سریع‌تر.",
    "keywords": ["گرادیان", "نرخ یادگیری", "momentum", "همگرایی"],
}

GRAD_TEXT = "تنظیم نرخ یادگیری و momentum در نزول گرادیان برای همگرایی سریع و پایدار مهم است."


class TestClipSelectionSubtitles(unittest.TestCase):
    def test_1_normal_path_public_sample_cli_and_checker(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            out_path = td_path / "out.json"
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
            self.assertTrue((td_path / "B1.srt").exists())
            self.assertTrue((td_path / "B2.srt").exists())
            d = out["details"]
            self.assertEqual(d["semantic_method"]["ml_classifier"]["type"], "MultinomialNaiveBayes")
            self.assertEqual(d["summary"]["ready_count"], 2)
            self.assertEqual(d["summary"]["overlap_free"], True)
            self.assertEqual(d["summary"]["distinct_topics"], True)
            b2_full = d["briefs"]["B2"]
            self.assertEqual(b2_full["matched_topic"]["topic_id"], "T2")
            self.assertGreater(b2_full["topic_nb_confidence"], 0.99)
            b2 = b2_full["selection"]
            self.assertEqual((b2["start"], b2["end"], b2["duration"]), (75.0, 95.0, 20.0))
            self.assertEqual(b2["segment_ids"], ["S13", "S14", "S15"])
            self.assertGreater(b2["window_nb_confidence"], 0.99)
            self.assertGreater(b2["semantic_score"], 0.40)
            # window ends exactly at 95.0 where student voice N2 starts -> touching is allowed
            self.assertEqual(b2["subtitle_validation"]["ok"], True)
            # rejected rival for B2 is invalid due overlap with student voice
            rival = b2["rejected_rival"]
            self.assertIsNotNone(rival)
            self.assertEqual(rival["valid"], False)
            self.assertEqual(rival["reason_code"], "invalid_forbidden_or_voice_contact")
            for bid in ("B1", "B2"):
                sel = d["briefs"][bid]["selection"]
                self.assertLessEqual(sel["caption_word_count"], 35)
                self.assertEqual(sel["caption_word_count"], len(sel["caption"].split()))
                self.assertGreaterEqual(sel["duration"], 20.0)
                self.assertLessEqual(sel["duration"], 30.0)
                self.assertTrue(sel["reason_fa"])

    def test_2_boundary_touching_intervals_exact_20_and_exact_30(self):
        # --- case A: exact 20 s window [0,20) touches forbidden & voice at 20.0 ---
        segs = make_segments([5, 5, 5, 5, 5, 5, 0.5], [GRAD_TEXT] * 7)
        data = make_data(
            segs,
            [TOPIC_GRAD],
            [{"id": "B1", "title": "نرخ یادگیری", "request": "قطعه‌ای درباره تنظیم نرخ یادگیری و momentum در نزول گرادیان برای همگرایی."}],
            forbidden=[{"id": "X1", "start": 20.0, "end": 25.0, "reason": "عدم رضایت"}],
            voice=[{"id": "N1", "start": 20.0, "end": 22.0, "reason": "صدای هنرجو"}],
        )
        with tempfile.TemporaryDirectory() as td:
            res = solution.process(data, subtitle_dir=Path(td))
            self.assertEqual(res["decisions"], {"B1": "ready"})
            sel = res["details"]["briefs"]["B1"]["selection"]
            self.assertEqual((sel["start"], sel["end"], sel["duration"]), (0.0, 20.0, 20.0))
            self.assertEqual(sel["segment_ids"], ["S01", "S02", "S03", "S04"])
            ws = res["details"]["window_search"]
            self.assertEqual(ws["valid_count"], 1)
            # the 30.5 s window [0, 30.5) was not built at all (> 30 s)
            self.assertTrue(all(w["duration"] <= 30.0 + 1e-9 for w in ws["windows"]))
            self.assertFalse(any(w["start"] == 0.0 and w["end"] == 30.5 for w in ws["windows"]))
            # [0,25) built but invalid due overlap with forbidden/voice
            w25 = [w for w in ws["windows"] if w["start"] == 0.0 and w["end"] == 25.0][0]
            self.assertFalse(w25["valid"])
            self.assertTrue(any(r["interval_id"] == "X1" for r in w25["invalid_reasons"]))
            self.assertTrue((Path(td) / "B1.srt").exists())

        # --- case B: exact 30 s window is valid and available ---
        segs_b = make_segments([10, 10, 10], [GRAD_TEXT] * 3)
        data_b = make_data(
            segs_b,
            [TOPIC_GRAD],
            [{"id": "B1", "title": "نرخ یادگیری", "request": "قطعه‌ای درباره تنظیم نرخ یادگیری و momentum در نزول گرادیان برای همگرایی."}],
        )
        with tempfile.TemporaryDirectory() as td_b:
            res_b = solution.process(data_b, subtitle_dir=Path(td_b))
            self.assertEqual(res_b["decisions"], {"B1": "ready"})
            w30 = [w for w in res_b["details"]["window_search"]["windows"] if w["start"] == 0.0 and w["end"] == 30.0]
            self.assertEqual(len(w30), 1)
            self.assertTrue(w30[0]["valid"])
            self.assertEqual(w30[0]["duration"], 30.0)
            self.assertTrue(20.0 <= res_b["details"]["briefs"]["B1"]["selection"]["duration"] <= 30.0)

    def test_3_fresh_input_new_ids_english_content(self):
        topic = {
            "topic_id": "TOP-DB",
            "title": "Database Indexing",
            "problem": "Full table scans are slow on large database tables.",
            "solution": "Use a B-tree index and query planner so lookups avoid scanning every row.",
            "keywords": ["database", "index", "B-tree", "query", "scan"],
        }
        texts = [
            "Today we discuss database indexing and why a full table scan is slow on a large table.",
            "A B-tree index stores sorted keys so the query planner can find rows without scanning every row.",
            "With a B-tree index the database query planner turns a slow full table scan into a fast lookup.",
            "In summary, database indexing with a B-tree index makes query lookups fast and avoids full table scans.",
        ]
        segs = make_segments([7, 7, 7, 7], texts, prefix="Q")
        data = make_data(
            segs,
            [topic],
            [{"id": "EDIT-7", "title": "Indexing", "request": "A clip explaining why full table scans are slow and how B-tree indexes speed up database queries."}],
        )
        with tempfile.TemporaryDirectory() as td:
            res = solution.process(data, output_dir=Path(td), subtitle_dir=Path(td))
            self.assertEqual(res["decisions"], {"EDIT-7": "ready"})
            sel = res["details"]["briefs"]["EDIT-7"]["selection"]
            self.assertTrue(20.0 <= sel["duration"] <= 30.0)
            self.assertTrue(sel["subtitle_validation"]["ok"])
            self.assertTrue((Path(td) / "EDIT-7.srt").exists())
            self.assertEqual(res["details"]["summary"]["ready_count"], 1)
            # verify the produced SRT starts at zero and matches duration
            cues = checker.parse_srt((Path(td) / "EDIT-7.srt").read_text(encoding="utf-8"))
            self.assertEqual(len(cues), len(sel["segment_ids"]))
            self.assertAlmostEqual(cues[0]["start"], 0.0, places=3)
            self.assertAlmostEqual(cues[-1]["end"], sel["duration"], places=3)

    def test_4_semantic_failure_unavailable_and_no_substitute(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            # pre-existing stale subtitle files must be removed for unavailable briefs
            (td_path / "U1.srt").write_text("stale", encoding="utf-8")
            (td_path / "U2.srt").write_text("stale", encoding="utf-8")
            segs = make_segments([10, 10, 10], [GRAD_TEXT] * 3)
            data = make_data(
                segs,
                [TOPIC_GRAD],
                [
                    {"id": "U1", "title": "فروش", "request": "کوچینگ تیم فروش و مذاکره با مشتری برای افزایش درآمد."},
                    {"id": "U2", "title": "نرخ یادگیری", "request": "قطعه‌ای درباره تنظیم نرخ یادگیری و momentum در نزول گرادیان."},
                ],
                forbidden=[{"id": "X-ALL", "start": 0.0, "end": 30.0, "reason": "عدم رضایت"}],
            )
            res = solution.process(data, subtitle_dir=td_path)
            self.assertEqual(res["decisions"], {"U1": "unavailable", "U2": "unavailable"})
            u1 = res["details"]["briefs"]["U1"]
            u2 = res["details"]["briefs"]["U2"]
            self.assertIn("no_matching_syllabus_topic", u1["reasons"])
            self.assertIsNone(u1["selection"])
            # U2 matches the topic but no valid window exists
            self.assertIn("no_valid_window", u2["reasons"])
            self.assertIsNone(u2["selection"])
            self.assertFalse((td_path / "U1.srt").exists())
            self.assertFalse((td_path / "U2.srt").exists())
            self.assertEqual(res["details"]["window_search"]["valid_count"], 0)
            self.assertEqual(res["details"]["summary"]["ready_count"], 0)

    def test_5_important_rule_distinct_topics_and_no_overlap(self):
        segs = make_segments([10, 10, 10, 10, 10], [GRAD_TEXT] * 5)
        data = make_data(
            segs,
            [TOPIC_GRAD],
            [
                {"id": "C1", "title": "نرخ یادگیری", "request": "قطعه‌ای درباره تنظیم نرخ یادگیری و momentum در نزول گرادیان برای همگرایی."},
                {"id": "C2", "title": "نرخ یادگیری", "request": "قطعه دیگری درباره تنظیم نرخ یادگیری و momentum در نزول گرادیان برای همگرایی."},
            ],
        )
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            res = solution.process(data, subtitle_dir=td_path)
            decisions = res["decisions"]
            # both briefs map to the same single syllabus topic; independent selections
            # cannot both use the same topic -> at most one is serviceable
            self.assertEqual(list(decisions.values()).count("ready"), 1)
            self.assertEqual(list(decisions.values()).count("unavailable"), 1)
            self.assertEqual(res["details"]["summary"]["served_count"], 1)
            self.assertEqual(res["details"]["summary"]["distinct_topics"], True)
            self.assertEqual(res["details"]["summary"]["overlap_free"], True)
            ready_id = [k for k, v in decisions.items() if v == "ready"][0]
            unavailable_id = [k for k, v in decisions.items() if v == "unavailable"][0]
            self.assertTrue((td_path / f"{ready_id}.srt").exists())
            self.assertFalse((td_path / f"{unavailable_id}.srt").exists())
            self.assertIn("eligible_windows_blocked_by_overlap_or_topic", res["details"]["briefs"][unavailable_id]["reasons"])
            self.assertEqual(res["details"]["briefs"][unavailable_id]["selection"], None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
