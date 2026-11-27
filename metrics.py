#!/usr/bin/env python3
"""Metrics for the harness ablation experiment (SPEC section 6).

Reads results/raw_outputs.jsonl (READ-ONLY) and writes results/metrics.csv
with one row per record. Aggregates (distributions, KL, JSD, MTLD means,
confound table) are computed by stats.py from this CSV and the raw file, so
that every aggregate is recomputable from committed artifacts.

Preflight (SPEC section 5.1 / section 6 gate), run before anything else and
written to evidence/metrics-preflight.txt as actual terminal output:
  1. has_reasoning_content is false across all records;
  2. the record count is 1000;
  3. there are 1000 unique (prompt_id, condition, sample_index) triples.
If any assertion fails the run stops.

Usage (from the repository root):
  python3 metrics.py
"""

from __future__ import annotations

import csv
import json
import string
import sys
from pathlib import Path

import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from run_experiment import strip_think_tags  # same cleaning as at run time

# ---------------------------------------------------------------------------
# SPEC section 6 constants
# ---------------------------------------------------------------------------
RAW_OUTPUTS = Path("results/raw_outputs.jsonl")
METRICS_CSV = Path("results/metrics.csv")
PREFLIGHT_EVIDENCE = Path("evidence/metrics-preflight.txt")

EXPECTED_RECORDS = 1000   # 20 prompts * 5 conditions * 10 samples (SPEC 3.3/4)

# SPEC section 6.2: exact eleven bin edges as written.
BIN_EDGES = [-1.00, -0.80, -0.60, -0.40, -0.20, -0.05,
             0.05, 0.20, 0.40, 0.60, 0.80, 1.00]
SMOOTHING_ALPHA = 0.5     # SPEC section 6.2 additive smoothing

# SPEC section 6.3: lexical_diversity.mtld uses the 0.72 TTR threshold
# hard-coded in the library (its `min` parameter, default 10, is the minimum
# segment length, not the threshold). Texts with fewer than 50 tokens are
# excluded from MTLD only.
MIN_MTLD_TOKENS = 50
MTLD_EXCLUSION_FLAG_FRACTION = 0.15  # SPEC section 6.3: flag above 15%

_PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)


# ---------------------------------------------------------------------------
# Loading and preflight
# ---------------------------------------------------------------------------

def load_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def preflight(records: list[dict], expected: int = EXPECTED_RECORDS) -> bool:
    """SPEC section 5.1 / section 6 gate. Prints actual checks; returns
    True iff all pass. The caller stops the run on failure."""
    print("metrics preflight (SPEC section 6 gate)")
    print(f"input: {RAW_OUTPUTS}")
    ok = True

    n = len(records)
    line = f"record count: {n} (expected {expected})"
    if n != expected:
        line += "  FAIL"
        ok = False
    else:
        line += "  PASS"
    print(line)

    triples = {
        (r["prompt_id"], r["condition"], r["sample_index"]) for r in records
    }
    line = (f"unique (prompt_id, condition, sample_index) triples: "
            f"{len(triples)} (expected {expected})")
    if len(triples) != expected:
        line += "  FAIL"
        ok = False
    else:
        line += "  PASS"
    print(line)

    leaks = [r for r in records if r["has_reasoning_content"]]
    line = (f"records with has_reasoning_content == true: {len(leaks)} "
            "(expected 0)")
    if leaks:
        line += "  FAIL"
        ok = False
    else:
        line += "  PASS"
    print(line)

    print("PREFLIGHT PASSED" if ok else "PREFLIGHT FAILED — stopping")
    return ok


# ---------------------------------------------------------------------------
# SPEC section 6.1: text cleaning
# ---------------------------------------------------------------------------

def clean_text(record: dict) -> str:
    """The response_text field is the §6.1-cleaning output computed at run
    time (strip think tags, strip leading/trailing whitespace, no other
    normalization). Re-derive from raw_response and require agreement, so a
    cleaning bug at run time cannot silently pass through the metrics."""
    derived, _, _ = strip_think_tags(record["raw_response"])
    if derived != record["response_text"]:
        raise AssertionError(
            f"{record['prompt_id']}/{record['condition']}/"
            f"{record['sample_index']}: response_text disagrees with the "
            "re-derived 6.1 cleaning of raw_response"
        )
    return record["response_text"]


# ---------------------------------------------------------------------------
# SPEC section 6.2: sentiment
# ---------------------------------------------------------------------------

_analyzer = SentimentIntensityAnalyzer()


def compound_score(text: str) -> float:
    return _analyzer.polarity_scores(text)["compound"]


def bin_index(compound: float) -> int:
    """Bin index 0..10 for the eleven §6.2 bins. Convention (numpy
    histogram semantics): each bin is left-closed, right-open, and the final
    bin includes the right edge, so -1.00 lands in bin 0 and 1.00 in bin 10."""
    return int(np.digitize(compound, BIN_EDGES[1:-1]))


def bin_counts(records: list[dict], condition: str) -> np.ndarray:
    counts = np.zeros(len(BIN_EDGES) - 1, dtype=float)
    for r in records:
        if r["condition"] == condition:
            counts[bin_index(r["compound"])] += 1
    return counts


def smooth(counts: np.ndarray, alpha: float = SMOOTHING_ALPHA) -> np.ndarray:
    """SPEC section 6.2: add alpha to every bin count, then normalize."""
    smoothed = counts + alpha
    return smoothed / smoothed.sum()


def kl_divergence_bits(p: np.ndarray, q: np.ndarray) -> float:
    """KL(P || Q) in bits (log base 2). Inputs are smoothed distributions.
    Uses the standard 0*log(0) = 0 convention: terms with p == 0 contribute
    0 (in the actual pipeline both inputs are alpha-smoothed and never
    contain zeros, so this is a robustness property, not a live path)."""
    mask = p > 0
    return float(np.sum(p[mask] * np.log2(p[mask] / q[mask])))


def jensen_shannon_bits(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits: (KL(P||M) + KL(Q||M)) / 2 with
    M = (P + Q) / 2."""
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence_bits(p, m) + 0.5 * kl_divergence_bits(q, m)


def sentiment_kl_jd(records: list[dict], ablation: str,
                    baseline: str = "full") -> tuple[float, float]:
    """SPEC section 6.2 primary + robustness statistics on full samples:
    KL(P_ablation || P_baseline) in bits and JSD on the same bins/smoothing."""
    p = smooth(bin_counts(records, ablation))
    q = smooth(bin_counts(records, baseline))
    return kl_divergence_bits(p, q), jensen_shannon_bits(p, q)


# ---------------------------------------------------------------------------
# POST-HOC sentence-level sentiment variant (added 2026-11-27, not
# pre-registered; see SPEC section 12). Document-level remains the primary
# analysis per the frozen spec.
# ---------------------------------------------------------------------------

import re as _re

# Sentence split: a boundary is [.!?] followed by whitespace and an opening
# capital/digit/quote. Chosen over nltk punkt to avoid adding a dependency
# and a tokenizer model download; the replies are plain prose (the
# FORMATTING block forbids markdown), where this heuristic is adequate.
# Abbreviations (e.g. "e.g.") can over-split; fragments are still scored by
# VADER and pooled, so the effect on the binned distribution is minor.
_SENTENCE_BOUNDARY = _re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\u201c])')

# VADER's standard three-way classification (Hutto & Gilbert, 2014):
# compound >= 0.05 positive, <= -0.05 negative, otherwise neutral.
SENT_POS_THRESHOLD = 0.05
SENT_NEG_THRESHOLD = -0.05


def split_sentences(text: str) -> list[str]:
    """Split cleaned reply text into sentences (see module docstring above
    for the boundary rule). Text with no boundary is one sentence; empty
    pieces are dropped."""
    parts = _SENTENCE_BOUNDARY.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def vader_class(compound: float) -> str:
    if compound >= SENT_POS_THRESHOLD:
        return "positive"
    if compound <= SENT_NEG_THRESHOLD:
        return "negative"
    return "neutral"


def sentence_metrics(text: str) -> dict:
    """Per-record sentence-level statistics: mean sentence compound and the
    count of sentences in each of the three VADER classes."""
    sentences = split_sentences(text)
    compounds = [compound_score(s) for s in sentences]
    n = len(compounds)
    return {
        "n_sentences": n,
        "sentence_mean_compound": (
            round(float(sum(compounds)) / n, 6) if n else None
        ),
        "sentence_n_positive": sum(1 for c in compounds if vader_class(c) == "positive"),
        "sentence_n_neutral": sum(1 for c in compounds if vader_class(c) == "neutral"),
        "sentence_n_negative": sum(1 for c in compounds if vader_class(c) == "negative"),
        "sentence_bin_counts": _sentence_bin_counts(compounds),
    }


def _sentence_bin_counts(compounds: list[float]) -> list[int]:
    """Eleven-bin counts (§6.2 edges) over a record's sentence compounds.
    Binning uses the same convention as bin_index (left-closed/right-open
    inner edges, final bin right-closed)."""
    counts = np.zeros(len(BIN_EDGES) - 1, dtype=float)
    for c in compounds:
        counts[bin_index(c)] += 1
    return counts.tolist()


# ---------------------------------------------------------------------------
# SPEC section 6.3: lexical diversity
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    """SPEC section 6.3: lowercase, strip punctuation, whitespace split."""
    return text.lower().translate(_PUNCTUATION_TABLE).split()


def compute_mtld(tokens: list[str]):
    """MTLD per SPEC section 6.3 (library threshold 0.72, default min).
    Returns None for texts with fewer than MIN_MTLD_TOKENS tokens (excluded
    from MTLD only)."""
    from lexical_diversity import lex_div
    if len(tokens) < MIN_MTLD_TOKENS:
        return None
    return float(lex_div.mtld(tokens))


# ---------------------------------------------------------------------------
# Per-record metrics and CSV output
# ---------------------------------------------------------------------------

def compute_record_metrics(record: dict) -> dict:
    text = clean_text(record)
    compound = compound_score(text)
    tokens = tokenize(text)
    words = len(text.split())
    sent = sentence_metrics(text)
    return {
        "prompt_id": record["prompt_id"],
        "category": record["category"],
        "condition": record["condition"],
        "sample_index": record["sample_index"],
        "compound": round(compound, 6),
        "bin_index": bin_index(compound),
        "mtld": None if len(tokens) < MIN_MTLD_TOKENS else compute_mtld(tokens),
        "mtld_excluded": len(tokens) < MIN_MTLD_TOKENS,
        "token_count": len(tokens),
        "word_count": words,
        "completion_tokens": record["completion_tokens"],
        "finish_reason": record["finish_reason"],
        "had_think_tag": record["had_think_tag"],
        # POST-HOC sentence-level variant (2026-11-27), reported alongside
        # the document-level primary; not pre-specified.
        "n_sentences": sent["n_sentences"],
        "sentence_mean_compound": sent["sentence_mean_compound"],
        "sentence_n_positive": sent["sentence_n_positive"],
        "sentence_n_neutral": sent["sentence_n_neutral"],
        "sentence_n_negative": sent["sentence_n_negative"],
    }


CSV_COLUMNS = [
    "prompt_id", "category", "condition", "sample_index",
    "compound", "bin_index", "mtld", "mtld_excluded",
    "token_count", "word_count",
    "completion_tokens", "finish_reason", "had_think_tag",
    "n_sentences", "sentence_mean_compound",
    "sentence_n_positive", "sentence_n_neutral", "sentence_n_negative",
]


def write_metrics_csv(records: list[dict], out_path: Path) -> list[dict]:
    rows = [compute_record_metrics(r) for r in records]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return rows


# ---------------------------------------------------------------------------
# SPEC section 6.3 / 6.4 aggregates (also consumed by stats.py)
# ---------------------------------------------------------------------------

def exclusion_counts(rows: list[dict], conditions: list[str]) -> dict[str, dict]:
    """Per-condition MTLD exclusion counts, with the >15% flag (SPEC 6.3)."""
    out = {}
    for c in conditions:
        n = sum(1 for r in rows if r["condition"] == c)
        ex = sum(1 for r in rows if r["condition"] == c and r["mtld_excluded"])
        out[c] = {
            "n_samples": n,
            "mtld_excluded": ex,
            "mtld_excluded_fraction": ex / n if n else 0.0,
            "flag_exceeds_15pct": (ex / n > MTLD_EXCLUSION_FLAG_FRACTION) if n else False,
        }
    return out


def _mean_sd(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1))


def confound_table(records: list[dict], rows: list[dict],
                   conditions: list[str]) -> dict[str, dict]:
    """SPEC section 6.4: the confound table, one entry per condition.

    Message lengths are reported as whitespace word count and character
    count (labelled 'words'/'chars', not tokens: the model tokenizer is not
    available in this analysis environment; logged as a section 12
    deviation). System-message lengths are identical across samples within
    a condition (verified below); user-message lengths vary per prompt.
    Including both sides means every ablation's removed text is quantified
    in this table, including no_memory, whose removal is user-side."""
    out = {}
    for c in conditions:
        recs = [r for r in records if r["condition"] == c]
        crows = [r for r in rows if r["condition"] == c]
        system_messages = {r["system_message"] for r in recs}
        if len(system_messages) != 1:
            raise AssertionError(
                f"condition {c}: system message is not identical across "
                "samples; the SPEC 6.4 table assumes it is"
            )
        sys_msg = next(iter(system_messages))
        user_msgs = [r["user_message"] for r in recs]
        ct = [r["completion_tokens"] for r in recs]
        wc = [r["word_count"] for r in crows]
        out[c] = {
            "completion_tokens_mean": float(np.mean(ct)),
            "completion_tokens_sd": float(np.std(ct, ddof=1)),
            "word_count_mean": float(np.mean(wc)),
            "word_count_sd": float(np.std(wc, ddof=1)),
            "finish_reason_length_count":
                sum(1 for r in recs if r["finish_reason"] == "length"),
            "had_think_tag_count":
                sum(1 for r in recs if r["had_think_tag"]),
            "has_reasoning_content_count":
                sum(1 for r in recs if r["has_reasoning_content"]),
            "system_message_length_words": len(sys_msg.split()),
            "system_message_length_chars": len(sys_msg),
            "user_message_length_words_mean": float(np.mean([m.split().__len__() for m in user_msgs])),
            "user_message_length_chars_mean": float(np.mean([len(m) for m in user_msgs])),
        }
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    records = load_records(RAW_OUTPUTS)
    if not preflight(records):
        return 1

    conditions = sorted({r["condition"] for r in records})
    rows = write_metrics_csv(records, METRICS_CSV)
    print(f"wrote {METRICS_CSV} ({len(rows)} rows)")

    excl = exclusion_counts(rows, conditions)
    print("\nMTLD exclusion counts per condition (SPEC 6.3):")
    for c in conditions:
        e = excl[c]
        flag = "  FLAG: >15% excluded" if e["flag_exceeds_15pct"] else ""
        print(f"  {c:<15} excluded {e['mtld_excluded']:>3}/{e['n_samples']}"
              f" ({e['mtld_excluded_fraction']:.1%}){flag}")

    table = confound_table(records, rows, conditions)
    print("\nConfound table per condition (SPEC 6.4) — prominent; this table",
          "quantifies how much text each ablation removes (the largest",
          "substantive removal is ~8x the smallest):")
    keys = ["completion_tokens_mean", "completion_tokens_sd",
            "word_count_mean", "word_count_sd", "finish_reason_length_count",
            "had_think_tag_count", "has_reasoning_content_count",
            "system_message_length_words", "system_message_length_chars",
            "user_message_length_words_mean", "user_message_length_chars_mean"]
    header = f"  {'condition':<15}" + "".join(f"{k[:24]:>26}" for k in keys)
    print(header)
    for c in conditions:
        line = f"  {c:<15}"
        for k in keys:
            v = table[c][k]
            line += f"{v:>26.3f}" if isinstance(v, float) else f"{v:>26}"
        print(line)
    print("\n  (message lengths are whitespace word count and character count of")
    print("   the rendered messages — labelled words/chars, not tokens; the")
    print("   model tokenizer is unavailable here. Section 12 deviation.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
