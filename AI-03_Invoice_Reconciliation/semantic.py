"""Pure-Python semantic helpers (no third-party dependencies).

The module implements a lightweight vector representation:
  * multilingual text normalisation (Persian / Arabic / English)
  * character n-gram + word TF-IDF vectors, L2 normalised
  * cosine similarity
  * a simple token-overlap baseline used only for the comparison report
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

_PERSIAN_DIGITS = {ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")}
_ARABIC_DIGITS = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
_TRANSLATE = {}
_TRANSLATE.update(_PERSIAN_DIGITS)
_TRANSLATE.update(_ARABIC_DIGITS)
_TRANSLATE.update(
    {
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
        ord("ء"): "",
    }
)

_TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_NON_WORD_RE = re.compile(r"[^\w\u0600-\u06FF]+", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069]")


def normalize_text(text: object) -> str:
    """Normalise Persian/Arabic digits, letters, diacritics and whitespace."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = s.translate(_TRANSLATE)
    s = _TASHKEEL_RE.sub("", s)
    s = _ZERO_WIDTH_RE.sub("", s)
    s = s.lower()
    s = _NON_WORD_RE.sub(" ", s)
    s = _SPACE_RE.sub(" ", s).strip()
    return s


def tokenize(text: object) -> List[str]:
    s = normalize_text(text)
    return s.split() if s else []


def _char_ngrams(text: object, n: int = 3) -> List[str]:
    toks = tokenize(text)
    grams: List[str] = []
    for tok in toks:
        padded = f"<{tok}>"
        if len(padded) <= n:
            grams.append(padded)
        else:
            for i in range(len(padded) - n + 1):
                grams.append(padded[i : i + n])
    return grams


def _word_ngrams(tokens: List[str]) -> List[str]:
    feats = [f"w:{t}" for t in tokens]
    for i in range(len(tokens) - 1):
        feats.append(f"b:{tokens[i]}_{tokens[i + 1]}")
    return feats


def text_features(text: object) -> Counter:
    """Feature multiset: char 3-grams, words and word bigrams."""
    toks = tokenize(text)
    feats: List[str] = []
    feats.extend(f"c:{g}" for g in _char_ngrams(" ".join(toks), 3))
    feats.extend(_word_ngrams(toks))
    return Counter(feats)


class TfidfEmbedder:
    """TF-IDF vectoriser + cosine similarity in pure Python."""

    def __init__(self, corpus: Iterable[object] | None = None) -> None:
        self.idf: Dict[str, float] = {}
        self.default_idf: float = 1.0
        if corpus is not None:
            self.fit(corpus)

    def fit(self, corpus: Iterable[object]) -> "TfidfEmbedder":
        docs = [text_features(d) for d in corpus]
        n = len(docs)
        df: Counter = Counter()
        for feats in docs:
            df.update(feats.keys())
        self.idf = {
            f: math.log((1.0 + n) / (1.0 + c)) + 1.0 for f, c in df.items()
        }
        self.default_idf = math.log(1.0 + n) + 1.0
        return self

    def embed(self, text: object) -> Dict[str, float]:
        feats = text_features(text)
        vec: Dict[str, float] = {}
        for f, tf in feats.items():
            w = (1.0 + math.log(tf)) * self.idf.get(f, self.default_idf)
            vec[f] = w
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0:
            for f in list(vec.keys()):
                vec[f] /= norm
        return vec

    @staticmethod
    def cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(f, 0.0) for f, v in a.items())

    def similarity(self, a: object, b: object) -> float:
        return self.cosine(self.embed(a), self.embed(b))


# ---------------------------------------------------------------------------
# Machine-learning classifier: Multinomial Naive Bayes (pure Python)
# ---------------------------------------------------------------------------

class NaiveBayesClassifier:
    """Multinomial Naive Bayes over char 3-gram + word features.

    Documents are (label, text) pairs. The model is trained at runtime on the
    labelled catalog/order items or syllabus topics available in the input.
    """

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)
        self.classes_: List[str] = []
        self.class_doc_counts_: Counter = Counter()
        self.feature_counts_: Dict[str, Counter] = {}
        self.class_totals_: Dict[str, int] = {}
        self.vocabulary_: set = set()
        self.log_prior_: Dict[str, float] = {}

    def fit(self, documents: Iterable[Tuple[str, object]]) -> "NaiveBayesClassifier":
        docs = [(str(label), text) for label, text in documents if str(label)]
        if not docs:
            raise ValueError("NaiveBayesClassifier.fit requires at least one document")
        self.classes_ = sorted({label for label, _ in docs})
        self.class_doc_counts_ = Counter(label for label, _ in docs)
        self.feature_counts_ = {c: Counter() for c in self.classes_}
        for label, text in docs:
            self.feature_counts_[label].update(text_features(text))
        self.class_totals_ = {c: sum(self.feature_counts_[c].values()) for c in self.classes_}
        self.vocabulary_ = {f for fc in self.feature_counts_.values() for f in fc}
        n_docs = float(len(docs))
        self.log_prior_ = {c: math.log(self.class_doc_counts_[c] / n_docs) for c in self.classes_}
        return self

    def log_scores(self, text: object) -> Dict[str, float]:
        if not self.classes_:
            return {}
        feats = text_features(text)
        vocab_size = max(1, len(self.vocabulary_))
        scores: Dict[str, float] = {}
        for c in self.classes_:
            denom = self.class_totals_[c] + self.alpha * vocab_size
            log_denom = math.log(denom) if denom > 0 else 0.0
            score = self.log_prior_[c]
            fc = self.feature_counts_[c]
            for f, tf in feats.items():
                score += tf * (math.log(fc.get(f, 0) + self.alpha) - log_denom)
            scores[c] = score
        return scores

    def predict_proba(self, text: object) -> Dict[str, float]:
        scores = self.log_scores(text)
        if not scores:
            return {}
        max_score = max(scores.values())
        weights = {c: math.exp(s - max_score) for c, s in scores.items()}
        total = sum(weights.values())
        if total <= 0:
            return {c: 1.0 / len(scores) for c in scores}
        return {c: w / total for c, w in weights.items()}

    def predict(self, text: object) -> Optional[str]:
        probs = self.predict_proba(text)
        if not probs:
            return None
        return sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


# ---------------------------------------------------------------------------
# Baseline for the evaluation report only (not used for production decisions)
# ---------------------------------------------------------------------------

def keyword_jaccard(a: object, b: object) -> float:
    """Simple keyword-matching baseline: Jaccard similarity of tokens."""
    sa, sb = set(tokenize(a)), set(tokenize(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# ---------------------------------------------------------------------------
# Deterministic attribute-conflict guard (used after similarity scoring)
# ---------------------------------------------------------------------------

# Each row lists mutually exclusive attribute words (already in normalised form
# where applicable).  The guard prevents a high character-ngram score caused by
# a shared head noun ("مته ... ۶ میلی‌متر") from matching a different material or
# colour ("مته آهنی" vs "مته الماسه", "خودکار قرمز" vs "خودکار آبی").
ATTRIBUTE_GROUPS: List[Dict[str, set]] = [
    {
        "blue": {"ابی", "ازرق", "blue"},
        "red": {"قرمز", "احمر", "red"},
        "green": {"سبز", "اخضر", "green"},
        "black": {"مشکی", "اسود", "black"},
        "white": {"سفید", "ابیض", "white"},
        "yellow": {"زرد", "اصفر", "yellow"},
    },
    {
        "diamond": {"الماسه", "الماسی", "الماسى", "diamond"},
        "iron": {"اهنی", "آهنی", "اهن", "iron"},
        "steel": {"فولادی", "فولاد", "steel"},
        "copper": {"مسی", "مس", "copper"},
        "brass": {"برنجی", "برنج", "brass"},
        "plastic": {"پلاستیکی", "پلاستیک", "plastic"},
    },
]


def attribute_conflict(query: object, candidate: object) -> Tuple[str, str] | None:
    """Return (query_attribute, candidate_attribute) on a hard conflict."""
    qt = set(tokenize(query))
    ct = set(tokenize(candidate))
    for concepts in ATTRIBUTE_GROUPS:
        qhits = set()
        chits = set()
        for concept, words in concepts.items():
            qh = qt & words
            ch = ct & words
            if qh:
                qhits.add(concept)
            if ch:
                chits.add(concept)
        if qhits and chits and not (qhits & chits):
            qw = sorted(next(iter(qt & concepts[c])) for c in qhits)
            cw = sorted(next(iter(ct & concepts[c])) for c in chits)
            return qw[0], cw[0]
    # Numeric/size/model conflict: when both descriptions contain numbers and
    # share none of them (e.g. 6 mm vs 8 mm, A4 vs A5), treat them as different
    # products instead of trusting lexical overlap of the head noun.
    qnums = set(re.findall(r"\d+", normalize_text(query)))
    cnums = set(re.findall(r"\d+", normalize_text(candidate)))
    if qnums and cnums and not (qnums & cnums):
        return sorted(qnums)[0], sorted(cnums)[0]
    return None
