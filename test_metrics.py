#!/usr/bin/env python3
"""Unit tests for the SPEC section 6 metric code paths.

SPEC 2.2 established that this endpoint never inlines reasoning
tags, so the
tag-stripping path in the metrics pipeline is exercised here, by
construction, rather than by the data.

Run:  python3 test_metrics.py     (no external test framework required)
"""

from __future__ import annotations

import math
import sys

import numpy as np

import metrics
from run_experiment import strip_think_tags

OPEN = "<" + "think>"
CLOSE = "</" + "think>"

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not condition else ""))
    if not condition:
        FAILURES.append(name)


# ---------------------------------------------------------------------------
# SPEC 6.1 tag stripping (the endpoint does not produce these; test by hand)
# ---------------------------------------------------------------------------

t, h, u = strip_think_tags(CLOSE + "inside" + OPEN + "x" + CLOSE + "tail")
check("strip: close tag before any open tag is literal text",
      (t, h, u) == (CLOSE + "inside" + "tail", True, False),
      f"got {t!r}")

t, h, u = strip_think_tags("prefix " + OPEN + "never closed")
check("strip: unclosed flagged, text before tag kept",
      (t, h, u) == ("prefix", True, True), f"got {t!r}")

t, h, u = strip_think_tags(OPEN + "a" + CLOSE + "mid" + OPEN + "b" + CLOSE + "end")
check("strip: multiple pairs", (t, h, u) == ("midend", True, False), f"got {t!r}")


t, h, u = strip_think_tags(OPEN)
check("strip: bare open tag unclosed", (t, h, u) == ("", True, True))

# ---------------------------------------------------------------------------
# SPEC 6.2 binning
# ---------------------------------------------------------------------------

E = metrics.BIN_EDGES
check("bins: eleven bins from twelve edges", len(E) == 12)
check("bin: -1.00 -> 0", metrics.bin_index(-1.0) == 0)
check("bin: 1.00 -> 10 (last bin right-closed)", metrics.bin_index(1.0) == 10)
check("bin: 0.0 -> neutral bin 5", metrics.bin_index(0.0) == 5)
check("bin: -0.05 -> 5 (left-closed)", metrics.bin_index(-0.05) == 5)
check("bin: 0.05 -> 6 (right-open at inner edges)", metrics.bin_index(0.05) == 6)
check("bin: -0.80 -> 1 (left-closed)", metrics.bin_index(-0.8) == 1)
check("bin: -0.20 -> 4 (left-closed)", metrics.bin_index(-0.2) == 4)
check("bin: 0.80 -> 10 (left edge of the final bin)", metrics.bin_index(0.8) == 10)
check("bin: 0.79 -> 9", metrics.bin_index(0.79) == 9)
check("bin: -0.21 -> 3", metrics.bin_index(-0.21) == 3)

# ---------------------------------------------------------------------------
# SPEC 6.2 smoothing, KL, JSD
# ---------------------------------------------------------------------------

s = metrics.smooth(np.array([0.0, 0.0]))
check("smooth: alpha=0.5 added then normalized",
      np.allclose(s, [0.5, 0.5]) and math.isclose(s.sum(), 1.0))

p = np.array([1.0, 0.0])
q = np.array([0.5, 0.5])
check("kl: degenerate p || uniform q = 1 bit",
      math.isclose(metrics.kl_divergence_bits(p, q), 1.0))
check("kl: self-divergence is 0",
      math.isclose(metrics.kl_divergence_bits(q, q), 0.0, abs_tol=1e-12))

a = np.array([0.9, 0.1])
b = np.array([0.2, 0.8])
check("jsd: symmetric", math.isclose(metrics.jensen_shannon_bits(a, b),
                                     metrics.jensen_shannon_bits(b, a)))
check("jsd: equal distributions -> 0",
      math.isclose(metrics.jensen_shannon_bits(a, a), 0.0, abs_tol=1e-12))
check("jsd: two point masses <= 1 bit",
      metrics.jensen_shannon_bits(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
      <= 1.0 + 1e-12)

# end-to-end on a synthetic record set: KL(full || full) = 0
synth = [
    {"condition": "full", "compound": c,
     "prompt_id": f"p{i % 2}", "category": "x", "sample_index": i,
     "raw_response": "t", "response_text": "t", "had_think_tag": False,
     "has_reasoning_content": False, "finish_reason": "stop",
     "completion_tokens": 10, "system_message": "s",
     "user_message": "u", "word_count": 1}
    for i, c in enumerate([-0.9, -0.3, 0.0, 0.4, 0.9] * 4)
]
kl, jsd = metrics.sentiment_kl_jd(synth, "full", "full")
check("sentiment_kl_jd: self -> (0, 0)",
      math.isclose(kl, 0.0, abs_tol=1e-12) and math.isclose(jsd, 0.0, abs_tol=1e-12))

# ---------------------------------------------------------------------------
# SPEC 6.3 tokenization and MTLD eligibility
# ---------------------------------------------------------------------------

check("tokenize: lowercase + punctuation strip + whitespace split",
      metrics.tokenize("Hello, world! It's WORK") == ["hello", "world", "its", "work"])
check("tokenize: empty -> []", metrics.tokenize("   ") == [])
check("mtld: <50 tokens -> None (excluded)", metrics.compute_mtld(["a"] * 49) is None)
m = metrics.compute_mtld(["a", "b"] * 50)
check("mtld: >=50 tokens -> finite float", m is not None and math.isfinite(m))
check("mtld: perfectly alternating 100 tokens > 1",
      m is not None and m > 1.0, f"got {m}")

# ---------------------------------------------------------------------------
# clean_text: response_text must equal the re-derived cleaning
# ---------------------------------------------------------------------------

ok_rec = {"raw_response": OPEN + "r" + CLOSE + " hi ", "response_text": "hi",
          "prompt_id": "p", "condition": "full", "sample_index": 0}
check("clean_text: consistent record passes",
      metrics.clean_text(ok_rec) == "hi")
bad_rec = dict(ok_rec, response_text="WRONG")
try:
    metrics.clean_text(bad_rec)
    check("clean_text: inconsistent record raises", False)
except AssertionError:
    check("clean_text: inconsistent record raises", True)

# ---------------------------------------------------------------------------
# confound table: system message must be identical within a condition
# ---------------------------------------------------------------------------

rows = [{"condition": "full", "word_count": 5, "compound": 0.0, "bin_index": 5,
         "mtld_excluded": False, "mtld": 10.0, "token_count": 10,
         "prompt_id": "p", "category": "x", "sample_index": 0,
         "completion_tokens": 10, "finish_reason": "stop", "had_think_tag": False}]
recs = [{"condition": "full", "system_message": "same", "user_message": "u1",
         "completion_tokens": 10, "finish_reason": "stop", "had_think_tag": False,
         "has_reasoning_content": False, "prompt_id": "p", "category": "x",
         "sample_index": 0, "raw_response": "x", "response_text": "x"}]
table = metrics.confound_table(recs, rows, ["full"])
check("confound: has_reasoning_content_count row present",
      "has_reasoning_content_count" in table["full"]
      and table["full"]["has_reasoning_content_count"] == 0)

try:
    metrics.confound_table(
        [dict(recs[0]), dict(recs[0], system_message="different",
                            user_message="u2")], rows, ["full"])
    check("confound: non-uniform system message raises", False)
except AssertionError:
    check("confound: non-uniform system message raises", True)

# ---------------------------------------------------------------------------
# POST-HOC sentence-level variant (2026-11-27)
# ---------------------------------------------------------------------------

check("sentences: two sentences",
      metrics.split_sentences("First one. Second one.") == ["First one.", "Second one."])
check("sentences: terminal punctuation variants",
      metrics.split_sentences("Wow! Really? Yes.") == ["Wow!", "Really?", "Yes."])
check("sentences: no boundary -> single sentence",
      metrics.split_sentences("No boundary here") == ["No boundary here"])
check("sentences: lowercase continuation stays in one sentence",
      metrics.split_sentences("Wait and he said no, and left.") == ["Wait and he said no, and left."])
check("vader_class: thresholds at +/-0.05 and neutral band",
      (metrics.vader_class(0.05), metrics.vader_class(-0.05), metrics.vader_class(0.0))
      == ("positive", "negative", "neutral"))
sm = metrics.sentence_metrics("I love this, it is great. Terrible idea. Meh.")
check("sentence_metrics: counts sum to n_sentences",
      sm["n_sentences"] == sm["sentence_n_positive"]
      + sm["sentence_n_neutral"] + sm["sentence_n_negative"]
      and sm["n_sentences"] == 3)
check("sentence_metrics: mean compound is a float in [-1, 1]",
      sm["sentence_mean_compound"] is not None
      and -1.0 <= sm["sentence_mean_compound"] <= 1.0)
check("sentence_metrics: empty text -> 0 sentences, None mean",
      metrics.sentence_metrics("")["n_sentences"] == 0
      and metrics.sentence_metrics("")["sentence_mean_compound"] is None)

print()
if FAILURES:
    print(f"{len(FAILURES)} TEST(S) FAILED: {FAILURES}")
    sys.exit(1)
print("ALL TESTS PASSED")
