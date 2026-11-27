#!/usr/bin/env python3
"""Statistics for the harness ablation experiment (SPEC section 7).

Reads results/raw_outputs.jsonl (READ-ONLY) and writes
results/stats_summary.json. No other artifact is written.

Design decisions settled with the human author on 2026-11-27 (these are
methods decisions and are recorded in the output):

  * Floor B (split-half baseline) uses a FIXED direction,
    KL(half_A || half_B), not the symmetrized mean. The observed statistic
    is directed (KL(ablation || baseline)); the floor must be the same
    functional form or criterion 3 is not like-for-like. Symmetrizing would
    lower the floor's variance and make it anti-conservative. The two halves
    are exchangeable, so no direction is "wrong".
  * n-matched draws are stratified (5 records per prompt from each
    condition) and WITHOUT replacement, matching Floor B's partition scheme.
  * The bootstrap CI on "largest minus second-largest KL" spans all four
    ablation conditions, including the control, plus separate CIs on the
    gap between no_persona and each of the other three conditions
    (criteria 1 and 2 are separate claims).
  * The MTLD cluster bootstrap is PAIRED: both means are computed from the
    same resampled prompts within each resample.
  * The per-category breakdown carries NO noise floor: it is a 50-vs-50
    cell, and an n-matched floor would be 25-vs-25, i.e. ~2.3 samples per
    bin under alpha = 0.5 smoothing, dominated by the smoothing term.
    Instead each cell gets its own within-prompt permutation p-value
    (correctly calibrated at its actual n), Holm-corrected within the
    category family, and the whole breakdown is labelled exploratory. A
    25-vs-25 floor is included per category as a clearly labelled
    diagnostic that must not be used in any adjudication.
  * The sentence-level analysis is a POST-HOC robustness variant added
    2026-11-27 after the 30-output spot-check diagnosed document-level
    VADER saturation. It is NOT pre-registered and is labelled as such in
    every output. Document-level is the primary analysis per the frozen
    spec.

Randomization: every Monte Carlo step uses an explicit seed from SEEDS,
recorded in the output so a rerun reproduces the results exactly.

Usage (from the repository root):
  python3 stats.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import metrics
from metrics import BIN_EDGES, SMOOTHING_ALPHA

STATS_JSON = Path("results/stats_summary.json")

B_PERMUTATION = 10000        # SPEC 7.1
N_FLOOR_B_SPLITS = 1000      # SPEC 7.3
N_NMATCHED_DRAWS = 1000      # SPEC 7.3
N_BOOTSTRAP = 10000          # SPEC 7.4 / 7.5
ALPHA_TEST = 0.05            # SPEC 7.2
N_SAMPLES_PER_PROMPT = 10    # SPEC 4 (k)
HALF = 5                     # 5 of 10 per prompt in splits/draws (SPEC 7.3)

BASELINE = "full"
ABLATIONS = ["no_persona", "no_memory", "no_planning", "no_formatting"]
SUBSTANTIVE_ABLATIONS = ["no_persona", "no_memory", "no_planning"]

SEEDS = {
    "document_permutation": 1001,
    "document_floor_b": 1002,
    "document_n_matched_100v100": 1003,
    "document_bootstrap_cluster": 1004,
    "sentence_permutation": 1005,
    "sentence_floor_b": 1006,
    "sentence_n_matched_100v100": 1007,
    "sentence_bootstrap_cluster": 1008,
    "mtld_bootstrap_cluster": 1009,
    "per_category_permutation": 1010,
    "per_category_floor_b_diagnostic": 1011,
}

N_BINS = len(BIN_EDGES) - 1


# ---------------------------------------------------------------------------
# Vectorized Monte Carlo engine.
#
# Every observation (a record at document level, a pooled set of sentences
# at sentence level) is represented as an 11-bin count vector. Document
# vectors are one-hot (sum 1); sentence vectors are per-record counts over
# that record's sentence compounds (sum = n_sentences). All procedures
# below are then identical across levels: they sum count vectors over
# randomly chosen records, smooth, and compute directed KL in bits.
# ---------------------------------------------------------------------------

def _smoothed_kl_rows(p_counts: np.ndarray, q_counts: np.ndarray) -> np.ndarray:
    """Row-wise KL(P || Q) in bits after additive smoothing. Inputs are
    (B, 11) count arrays; returns (B,)."""
    p = p_counts + SMOOTHING_ALPHA
    p = p / p.sum(axis=1, keepdims=True)
    q = q_counts + SMOOTHING_ALPHA
    q = q / q.sum(axis=1, keepdims=True)
    return (p * np.log2(p / q)).sum(axis=1)


def _observed_kl(p_counts: np.ndarray, q_counts: np.ndarray) -> float:
    p = p_counts + SMOOTHING_ALPHA
    p = p / p.sum()
    q = q_counts + SMOOTHING_ALPHA
    q = q / q.sum()
    mask = p > 0
    return float(np.sum(p[mask] * np.log2(p[mask] / q[mask])))


def permutation_kl_distribution(pool_pairs: list[np.ndarray], b: int,
                                seed: int) -> np.ndarray:
    """SPEC 7.1. pool_pairs: one (20, 11) array per prompt, rows 0-9 the
    baseline records, rows 10-19 the ablation records. The 20 condition
    labels are shuffled INDEPENDENTLY WITHIN EACH PROMPT for every
    permutation (argsort of i.i.d. uniforms gives one independent
    permutation per (resample, prompt))."""
    n_prompts = len(pool_pairs)
    rng = np.random.default_rng(seed)
    perms = np.argsort(rng.random((b, n_prompts, 20)), axis=2)
    p_counts = np.zeros((b, N_BINS))
    q_counts = np.zeros((b, N_BINS))
    for i, pool in enumerate(pool_pairs):
        p_counts += pool[perms[:, i, :10]].sum(axis=1)
        q_counts += pool[perms[:, i, 10:]].sum(axis=1)
    return _smoothed_kl_rows(p_counts, q_counts)


def split_half_kl_distribution(baseline_per_prompt: list[np.ndarray],
                               n_splits: int, seed: int) -> np.ndarray:
    """Floor B (SPEC 7.3), directed: per split, per prompt, 5 of the 10
    baseline records (arbitrary half, call it A) go to P and the remaining
    5 to Q — i.e. 100 vs 100 records overall (10 per prompt x 20 prompts,
    5 per prompt into each half). The 5/5 split is drawn INDEPENDENTLY per
    prompt. KL(A || B) per split; the halves are exchangeable."""
    n_prompts = len(baseline_per_prompt)
    rng = np.random.default_rng(seed)
    perms = np.argsort(
        rng.random((n_splits, n_prompts, N_SAMPLES_PER_PROMPT)), axis=2)
    a_counts = np.zeros((n_splits, N_BINS))
    b_counts = np.zeros((n_splits, N_BINS))
    for i, vecs in enumerate(baseline_per_prompt):
        a_counts += vecs[perms[:, i, :HALF]].sum(axis=1)
        b_counts += vecs[perms[:, i, HALF:]].sum(axis=1)
    return _smoothed_kl_rows(a_counts, b_counts)


def n_matched_kl_distribution(baseline_per_prompt: list[np.ndarray],
                              ablation_per_prompt: list[np.ndarray],
                              n_draws: int, seed: int) -> np.ndarray:
    """SPEC 7.3 n-matched estimate: per draw, per prompt, 5 of the 10
    baseline records (without replacement) go to Q and 5 of the 10 ablation
    records to P — stratified on prompt, matching Floor B's partition
    scheme, with the 5-of-10 draws independent per prompt. At document
    level this is 100 records vs 100 records."""
    n_prompts = len(baseline_per_prompt)
    rng = np.random.default_rng(seed)
    p_base = np.argsort(
        rng.random((n_draws, n_prompts, N_SAMPLES_PER_PROMPT)), axis=2)
    p_abl = np.argsort(
        rng.random((n_draws, n_prompts, N_SAMPLES_PER_PROMPT)), axis=2)
    p_counts = np.zeros((n_draws, N_BINS))
    q_counts = np.zeros((n_draws, N_BINS))
    for i, vecs in enumerate(baseline_per_prompt):
        q_counts += vecs[p_base[:, i, :HALF]].sum(axis=1)
    for i, vecs in enumerate(ablation_per_prompt):
        p_counts += vecs[p_abl[:, i, :HALF]].sum(axis=1)
    return _smoothed_kl_rows(p_counts, q_counts)


def bootstrap_cluster_kl_matrix(sums: dict, n_resamples: int,
                                seed: int) -> dict:
    """Prompt-level cluster bootstrap, ONE-STAGE (SPEC 7.4): resample the 20
    prompts with replacement; for EACH resample, all ablation KLs are computed
    on the SAME draw, so every pairwise gap and the largest-minus-second gap
    are paired differences. Note by design: the SPEC 7.5 MTLD bootstrap is
    TWO-STAGE (it additionally resamples records within each drawn prompt);
    the two procedures differ by design, not by oversight."""
    rng = np.random.default_rng(seed)
    n_prompts = sums[BASELINE].shape[0]
    idx = rng.integers(0, n_prompts, size=(n_resamples, n_prompts))
    q = sums[BASELINE][idx].sum(axis=1)
    out = {}
    for c in ABLATIONS:
        p = sums[c][idx].sum(axis=1)
        out[c] = _smoothed_kl_rows(p, q)
    return out


def bootstrap_mtld_diff(baseline_per_prompt: np.ndarray,
                        ablation_per_prompt: np.ndarray,
                        n_resamples: int, seed: int) -> np.ndarray:
    """SPEC 7.5, PAIRED: per resample, resample the 20 prompts with
    replacement, then resample records within each drawn prompt (with
    replacement); the condition mean and the baseline mean are computed
    from the same resampled prompts and records. Returns (resample,)
    differences (ablation - baseline)."""
    rng = np.random.default_rng(seed)
    n_prompts = baseline_per_prompt.shape[0]
    n_recs = baseline_per_prompt.shape[1]
    p_idx = rng.integers(0, n_prompts, size=(n_resamples, n_prompts))
    r_idx = rng.integers(0, n_recs, size=(n_resamples, n_prompts, n_recs))
    abl = ablation_per_prompt[p_idx[:, :, None], r_idx].mean(axis=(1, 2))
    base = baseline_per_prompt[p_idx[:, :, None], r_idx].mean(axis=(1, 2))
    return abl - base


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def prepare(records: list[dict], rows: list[dict]):
    """Build per-(prompt, condition) count-vector arrays for both levels.

    Returns a dict with:
      prompt_ids, categories
      doc[sent][cond][i]: (10, 11) count vectors for prompt i
      doc_sums[sent][cond]: (n_prompts, 11) per-prompt sums of the 10
      mtld[cond][i]: (10,) per-record MTLD (None if excluded)
    """
    prompt_ids = list(dict.fromkeys(r["prompt_id"] for r in records))
    categories = {pid: next(r["category"] for r in records if r["prompt_id"] == pid)
                  for pid in prompt_ids}
    conditions = [BASELINE] + ABLATIONS
    n_prompts = len(prompt_ids)

    # per-record lookups from the metrics rows (same order as records)
    row_by = {(r["prompt_id"], r["condition"], r["sample_index"]): r for r in rows}
    rec_by = {(r["prompt_id"], r["condition"], r["sample_index"]): r for r in records}

    doc = {c: [None] * n_prompts for c in conditions}
    sent = {c: [None] * n_prompts for c in conditions}
    mtld = {c: [None] * n_prompts for c in conditions}

    for i, pid in enumerate(prompt_ids):
        for c in conditions:
            d_cols = np.zeros((N_SAMPLES_PER_PROMPT, N_BINS))
            s_cols = np.zeros((N_SAMPLES_PER_PROMPT, N_BINS))
            m_cols = np.full(N_SAMPLES_PER_PROMPT, np.nan)
            for j in range(N_SAMPLES_PER_PROMPT):
                r = rec_by[(pid, c, j)]
                row = row_by[(pid, c, j)]
                text = metrics.clean_text(r)
                d_cols[j, metrics.bin_index(metrics.compound_score(text))] = 1.0
                s_cols[j] = metrics._sentence_bin_counts(
                    [metrics.compound_score(s) for s in metrics.split_sentences(text)])
                m_cols[j] = row["mtld"] if row["mtld"] is not None else np.nan
            doc[c][i] = d_cols
            sent[c][i] = s_cols
            mtld[c][i] = m_cols

    def sums(level_arr: dict, c: str) -> np.ndarray:
        return np.array([level_arr[c][i].sum(axis=0) for i in range(n_prompts)])

    return {
        "prompt_ids": prompt_ids,
        "categories": categories,
        "conditions": conditions,
        "n_prompts": n_prompts,
        "doc": doc,
        "sent": sent,
        "doc_sums": {c: sums(doc, c) for c in conditions},
        "sent_sums": {c: sums(sent, c) for c in conditions},
        "mtld": mtld,
    }


def _p_value(kl_obs: float, kl_dist: np.ndarray) -> float:
    return (1.0 + float(np.sum(kl_dist >= kl_obs))) / (1.0 + len(kl_dist))


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm- Bonferroni adjusted p-values, returned aligned with the input
    order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted


# ---------------------------------------------------------------------------
# One full section 7 pipeline for one level (document or sentence)
# ---------------------------------------------------------------------------

def run_level_pipeline(level: str, data: dict, seed_map: dict) -> dict:
    doc = data["doc"] if level == "doc" else data["sent"]
    sums = data["doc_sums"] if level == "doc" else data["sent_sums"]
    conditions = data["conditions"]

    def s(kind: str, cond: str) -> int:  # seeded from the reported base seed
        return _derive_seed(seed_map[kind], kind, cond)

    out: dict = {}

    # --- observed KL / JSD at full n (200 vs 200 records) ---
    # Pooled 11-bin functional, exactly as SPEC 6.2 defines it and exactly
    # the functional the permutation null, floors, n-matched draws and
    # bootstrap below are computed under (do NOT compute over the 20x11
    # per-prompt matrix: that is a different functional and its p-value
    # would be invalid).
    observed = {}
    kl_unrounded = {}
    for c in ABLATIONS:
        p_vec = sums[c].sum(axis=0)
        q_vec = sums[BASELINE].sum(axis=0)
        p = p_vec + SMOOTHING_ALPHA; p = p / p.sum()
        q = q_vec + SMOOTHING_ALPHA; q = q / q.sum()
        m = 0.5 * (p + q)
        kl = float(np.sum(p * np.log2(p / q)))
        jsd = 0.5 * float(np.sum(p * np.log2(p / m))) + 0.5 * float(np.sum(q * np.log2(q / m)))
        observed[c] = {"kl_bits": round(kl, 6), "jsd_bits": round(jsd, 6)}
        kl_unrounded[c] = kl
    out[f"observed_kl_and_jsd_full_n_200v200_records"] = observed

    # --- permutation tests (SPEC 7.1), one per ablation ---
    perm = {}
    for c in ABLATIONS:
        pool_pairs = [
            np.concatenate([doc[BASELINE][i], doc[c][i]], axis=0)
            for i in range(data["n_prompts"])
        ]
        dist = permutation_kl_distribution(
            pool_pairs, B_PERMUTATION, s("permutation", c))
        p = _p_value(kl_unrounded[c], dist)
        perm[c] = {"kl_observed_bits": observed[c]["kl_bits"],
                   "p_value": round(p, 6),
                   "null_p95_bits": round(float(np.percentile(dist, 95)), 6)}
    out["permutation_test_spec_7_1"] = {"B": B_PERMUTATION, "p_formula":
        "p = (1 + #{KL_perm >= KL_obs}) / (1 + B)", **perm}

    # --- Holm-Bonferroni over the three substantive ablations (SPEC 7.2) ---
    raw = [perm[c]["p_value"] for c in SUBSTANTIVE_ABLATIONS]
    adj = holm_bonferroni(raw)
    out["holm_bonferroni_spec_7_2"] = {
        "family": SUBSTANTIVE_ABLATIONS,
        "alpha": ALPHA_TEST,
        "raw_p": {c: raw[i] for i, c in enumerate(SUBSTANTIVE_ABLATIONS)},
        "holm_adjusted_p": {c: round(adj[i], 6)
                            for i, c in enumerate(SUBSTANTIVE_ABLATIONS)},
    }

    # --- noise floors (SPEC 7.3) ---
    base_pool = [doc[BASELINE][i] for i in range(data["n_prompts"])]
    floor_b = split_half_kl_distribution(
        base_pool, N_FLOOR_B_SPLITS, s("floor_b", "all_prompts"))
    out["noise_floors_spec_7_3"] = {
        "floor_a_control": {
            "condition": "no_formatting",
            "observed_kl_bits": perm["no_formatting"]["kl_observed_bits"],
            "permutation_p_value": perm["no_formatting"]["p_value"],
        },
        "floor_b_split_half_baseline_100v100": {
            "n_splits": N_FLOOR_B_SPLITS,
            "kl_direction": ("KL(half_A || half_B), fixed direction; A is "
                             "the first 5 of 10 records sampled per prompt, "
                             "i.e. 100 records per half overall (100v100, "
                             "SPEC 7.3: 200 baseline samples, 5 per prompt "
                             "into each of two halves of 100). The halves are "
                             "exchangeable, so the direction is arbitrary "
                             "but fixed, matching the directed observed "
                             "statistic"),
            "floor_95_bits": round(float(np.percentile(floor_b, 95)), 6),
            "mean_bits": round(float(np.mean(floor_b)), 6),
            "median_bits": round(float(np.median(floor_b)), 6),
        },
    }

    # --- n-matched 100v100, stratified, without replacement (SPEC 7.3) ---
    nm = {}
    for c in ABLATIONS:
        dist = n_matched_kl_distribution(
            base_pool, [doc[c][i] for i in range(data["n_prompts"])],
            N_NMATCHED_DRAWS, s("n_matched", c))
        nm[c] = {"mean_bits": round(float(np.mean(dist)), 6),
                 "p025_bits": round(float(np.percentile(dist, 2.5)), 6),
                 "p975_bits": round(float(np.percentile(dist, 97.5)), 6)}
    out["n_matched_100v100_stratified_without_replacement"] = {
        "n_draws": N_NMATCHED_DRAWS,
        "note": ("not comparable to floor_b except via these n-matched "
                 "estimates; do not mix with full-n observed values"),
        **nm,
    }

    # --- adjudication (SPEC 7.4): criteria and values only ---
    kp = observed["no_persona"]["kl_bits"]
    km = observed["no_memory"]["kl_bits"]
    kpl = observed["no_planning"]["kl_bits"]
    kf = observed["no_formatting"]["kl_bits"]
    c1 = kp > km and kp > kpl
    c2 = kp > kf
    c3 = nm["no_persona"]["p025_bits"] > \
        out["noise_floors_spec_7_3"]["floor_b_split_half_baseline_100v100"]["floor_95_bits"]
    c4 = out["holm_bonferroni_spec_7_2"]["holm_adjusted_p"]["no_persona"] < ALPHA_TEST
    out["adjudication_spec_7_4"] = {
        "criterion_1_kl_no_persona_greater_than_both_substantive_ablations":
            {"values": {"no_persona": kp, "no_memory": km, "no_planning": kpl},
             "pass": bool(c1)},
        "criterion_2_kl_no_persona_greater_than_control":
            {"values": {"no_persona": kp, "no_formatting": kf}, "pass": bool(c2)},
        "criterion_3_n_matched_lower_ci_above_floor_95":
            {"values": {"no_persona_p025_bits": nm["no_persona"]["p025_bits"],
                        "floor_95_bits": out["noise_floors_spec_7_3"]
                                         ["floor_b_split_half_baseline_100v100"]
                                         ["floor_95_bits"]},
             "pass": bool(c3)},
        "criterion_4_holm_adjusted_p_no_persona_below_alpha":
            {"values": {"holm_adjusted_p":
                        out["holm_bonferroni_spec_7_2"]["holm_adjusted_p"]["no_persona"],
                        "alpha": ALPHA_TEST},
             "pass": bool(c4)},
    }

    # --- prompt-level cluster bootstrap CIs (SPEC 7.4) ---
    # --- prompt-level cluster bootstrap CIs (SPEC 7.4) ---
    # One shared resample stream: every gap below is a PAIRED difference.
    kl_boot = bootstrap_cluster_kl_matrix(sums, N_BOOTSTRAP,
                                          s("bootstrap", "all_conditions_shared_draws"))
    stack = np.stack([kl_boot[c] for c in ABLATIONS], axis=1)
    ordered = np.sort(stack, axis=1)
    gap_largest = ordered[:, -1] - ordered[:, -2]
    cis = {
        "largest_minus_second_largest_across_all_four_conditions": _ci(gap_largest),
    }
    for i, a in enumerate(ABLATIONS):
        for b in ABLATIONS[i + 1:]:
            suffix = "_control" if b == "no_formatting" else ""
            cis[f"gap_{a}_minus_{b}{suffix}"] = _ci(kl_boot[a] - kl_boot[b])
    out["bootstrap_cis_spec_7_4"] = {
        "n_resamples": N_BOOTSTRAP,
        "scheme": ("prompt-level cluster bootstrap, one-stage: resample the 20 "
                   "prompts with replacement; each drawn prompt contributes all "
                   "10 of its records per condition; ALL condition KLs are "
                   "computed on the same draw, so every gap is a paired "
                   "difference. The SPEC 7.5 MTLD bootstrap is two-stage "
                   "(records additionally resampled within each drawn prompt); "
                   "the two procedures differ by design, not by oversight"),
        **cis,
    }
    return out


def _derive_seed(base: int, kind: str, condition: str) -> int:
    """Deterministic per-(kind, condition) seed derived from the base seed
    recorded in SEEDS; the base seed is what is reported in the output."""
    import hashlib
    return int(hashlib.sha256(f"{base}:{kind}:{condition}".encode()).hexdigest()[:8], 16)


def _ci(dist: np.ndarray) -> dict:
    return {
        "mean_bits": round(float(np.mean(dist)), 6),
        "ci95_low_bits": round(float(np.percentile(dist, 2.5)), 6),
        "ci95_high_bits": round(float(np.percentile(dist, 97.5)), 6),
    }


# ---------------------------------------------------------------------------
# Per-category exploratory breakdown (document level)
# ---------------------------------------------------------------------------

def per_category(data: dict) -> dict:
    out: dict = {
        "note": ("EXPLORATORY, not pre-registered: 5 prompts per category, "
                 "50 records per cell. No noise floor is used for "
                 "adjudication at this cell size (an n-matched floor would "
                 "be 25v25, ~2.3 samples per bin under alpha=0.5 smoothing, "
                 "dominated by the smoothing term); within-prompt "
                 "permutation p-values are correctly calibrated at the "
                 "actual n and are used instead."),
        "n_records_per_cell": 50,
        "B": B_PERMUTATION,
    }
    doc = data["doc"]
    cats = sorted(set(data["categories"].values()))
    for ci, cat in enumerate(cats):
        idxs = [i for i, pid in enumerate(data["prompt_ids"])
                if data["categories"][pid] == cat]
        perm_res = {}
        kl_obs = {}
        raw_p = []
        for c in ABLATIONS:
            pool_pairs = [
                np.concatenate([doc[BASELINE][i], doc[c][i]], axis=0)
                for i in idxs
            ]
            dist = permutation_kl_distribution(
                pool_pairs, B_PERMUTATION,
                _derive_seed(SEEDS["per_category_permutation"],
                             "per_category_permutation", f"{ci}:{c}"))
            p_vec = np.array([doc[c][i].sum(axis=0) for i in idxs])
            q_vec = np.array([doc[BASELINE][i].sum(axis=0) for i in idxs])
            kl = _observed_kl(p_vec, q_vec)
            kl_obs[c] = round(kl, 6)
            p = _p_value(kl, dist)
            raw_p.append(p)
            perm_res[c] = {"kl_observed_50v50_bits": kl_obs[c],
                           "p_value": round(p, 6),
                           "null_p95_bits": round(float(np.percentile(dist, 95)), 6)}
        sub_raw = [perm_res[c]["p_value"] for c in SUBSTANTIVE_ABLATIONS]
        adj = holm_bonferroni(sub_raw)
        # 25v25 split-half diagnostic (NOT for adjudication)
        f25 = split_half_kl_distribution(
            [doc[BASELINE][i] for i in idxs], N_FLOOR_B_SPLITS,
            _derive_seed(SEEDS["per_category_floor_b_diagnostic"],
                         "per_category_floor_b_diagnostic", f"{ci}"))
        out[cat] = {
            "prompts": [data["prompt_ids"][i] for i in idxs],
            "observed_kl_50v50_and_permutation_p": perm_res,
            "holm_adjusted_p_within_category": {
                "family": SUBSTANTIVE_ABLATIONS,
                "note": ("family is the three substantive ablations, matching "
                         "SPEC 7.2; the control is a reference, not a "
                         "hypothesis under test, and is reported alongside "
                         "but outside the family (decision 2026-11-27)"),
                "holm_adjusted_p": {c: round(adj[i], 6)
                                    for i, c in enumerate(SUBSTANTIVE_ABLATIONS)},
                "control_no_formatting_raw_p_outside_family":
                    perm_res["no_formatting"]["p_value"]},
            "floor_b_diagnostic_25v25_DO_NOT_USE_IN_ADJUDICATION": {
                "n_splits": N_FLOOR_B_SPLITS,
                "warning": ("~2.3 samples per bin under alpha=0.5 smoothing; "
                            "dominated by the smoothing term; diagnostic "
                            "only"),
                "floor_95_bits": round(float(np.percentile(f25, 95)), 6),
                "mean_bits": round(float(np.mean(f25)), 6),
            },
        }
    return out


# ---------------------------------------------------------------------------
# MTLD (SPEC 7.5)
# ---------------------------------------------------------------------------

def mtld_block(data: dict) -> dict:
    n_prompts = data["n_prompts"]
    base = np.array([data["mtld"][BASELINE][i] for i in range(n_prompts)])
    out: dict = {"n_resamples": N_BOOTSTRAP,
                 "scheme": ("prompt-level cluster bootstrap, TWO-STAGE, PAIRED: "
                            "resample the 20 prompts with replacement, then "
                            "resample records within each drawn prompt; the "
                            "condition mean and the baseline mean are computed "
                            "from the same resampled prompts and records. "
                            "This differs by design from the one-stage "
                            "SPEC 7.4 KL bootstrap. Records with fewer than "
                            "50 tokens are excluded from MTLD (none in this "
                            "run)")}
    for c in ABLATIONS:
        abl = np.array([data["mtld"][c][i] for i in range(n_prompts)])
        diffs = bootstrap_mtld_diff(base, abl, N_BOOTSTRAP,
                                    _derive_seed(SEEDS["mtld_bootstrap_cluster"],
                                                 "mtld_bootstrap_cluster", c))
        out[c] = {
            "mean_mtld": round(float(np.nanmean(abl)), 6),
            "mean_mtld_baseline_full": round(float(np.nanmean(base)), 6),
            "diff_from_baseline_mean": round(float(np.nanmean(abl) - np.nanmean(base)), 6),
            "paired_cluster_bootstrap_ci95": [
                round(float(np.percentile(diffs, 2.5)), 6),
                round(float(np.percentile(diffs, 97.5)), 6)],
        }
    return out


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def compute_all(records: list[dict], rows: list[dict]) -> dict:
    data = prepare(records, rows)
    conditions = data["conditions"]

    # bin occupancy, document level (the shape determines how the KL is read)
    pooled = np.zeros(N_BINS)
    per_cond_occ = {}
    for r in records:
        pooled[metrics.bin_index(metrics.compound_score(metrics.clean_text(r)))] += 1
    for c in conditions:
        v = np.zeros(N_BINS)
        for r in records:
            if r["condition"] == c:
                v[metrics.bin_index(metrics.compound_score(metrics.clean_text(r)))] += 1
        per_cond_occ[c] = [int(x) for x in v]

    # sentence-level bin occupancy (POST-HOC), pooled per condition over all
    # of that condition's records' sentences
    sent_occ = {}
    sent_n = {}
    for c in conditions:
        occ = np.zeros(N_BINS)
        for i in range(data["n_prompts"]):
            occ += data["sent"][c][i].sum(axis=0)
        sent_occ[c] = [int(x) for x in occ]
        sent_n[c] = int(occ.sum())
    sent_pooled = [sum(sent_occ[c][i] for c in conditions)
                   for i in range(N_BINS)]

    # sentence structure per condition (POST-HOC 2026-11-27): per-record
    # means over the 200 records of that condition; neutral_band_share is the
    # share of that condition's sentences in bin 5 (|compound| < 0.05)
    sent_struct = {}
    by_cond: dict[str, list[tuple[float, float]]] = {c: [] for c in conditions}
    for rec, r in zip(records, rows):
        by_cond[rec["condition"]].append(
            (float(r["n_sentences"]), float(r["token_count"])))
    for c in conditions:
        pairs = by_cond[c]
        n_sent = [ps for ps, _ in pairs]
        toks = [tk for _, tk in pairs]
        tps = [t / ns if ns > 0 else float("nan") for t, ns in zip(toks, n_sent)]
        sent_struct[c] = {
            "n_sentences_total": sent_n[c],
            "mean_sentences_per_reply": round(float(np.mean(n_sent)), 4),
            "mean_tokens_per_sentence": round(float(np.mean(tps)), 4),
            "neutral_band_share_bin5": round(sent_occ[c][5] / sent_n[c], 6),
        }
    all_pairs = [p for v in by_cond.values() for p in v]
    sent_struct["pooled_all_conditions"] = {
        "n_sentences_total": sum(sent_n[c] for c in conditions),
        "mean_sentences_per_reply": round(
            float(np.mean([ps for ps, _ in all_pairs])), 4),
        "neutral_band_share_bin5": round(
            sum(sent_occ[c][5] for c in conditions) / sum(sent_n[c] for c in conditions), 6),
    }

    doc_res = run_level_pipeline("doc", data, {
        "permutation": SEEDS["document_permutation"],
        "floor_b": SEEDS["document_floor_b"],
        "n_matched": SEEDS["document_n_matched_100v100"],
        "bootstrap": SEEDS["document_bootstrap_cluster"],
    })
    sent_res = run_level_pipeline("sent", data, {
        "permutation": SEEDS["sentence_permutation"],
        "floor_b": SEEDS["sentence_floor_b"],
        "n_matched": SEEDS["sentence_n_matched_100v100"],
        "bootstrap": SEEDS["sentence_bootstrap_cluster"],
    })

    excl = metrics.exclusion_counts(rows, conditions)
    table = metrics.confound_table(records, rows, conditions)

    summary = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "primary_analysis": ("document-level VADER compound on the full reply "
                             "text (frozen SPEC section 6.2)"),
        "post_hoc_note": ("sentence_level_post_hoc_2026_11_27 is a POST-HOC "
                          "robustness analysis added 2026-11-27 after the "
                          "30-output spot-check diagnosed document-level "
                          "saturation; it is not pre-registered and must not "
                          "be described as pre-specified anywhere"),
        "inputs": {
            "raw_outputs": "results/raw_outputs.jsonl",
            "run_id": records[0]["run_id"],
            "n_records": len(records),
            "n_prompts": data["n_prompts"],
            "conditions": conditions,
        },
        "seeds": SEEDS,
        "confound_table_spec_6_4": table,
        "mtld_exclusion_spec_6_3": excl,
        "document_level_bin_occupancy": {
            "bin_edges": BIN_EDGES,
            "pooled_all_1000_records": [int(x) for x in pooled],
            "per_condition": per_cond_occ,
        },
        "sentence_level_bin_occupancy_post_hoc": {
            "bin_edges": BIN_EDGES,
            "note": ("pooled per condition over all of that condition's "
                     "records' sentences (POST-HOC 2026-11-27)"),
            "pooled_all_sentences": sent_pooled,
            "n_sentences_per_condition": sent_n,
            "per_condition": sent_occ,
        },
        "sentence_structure_post_hoc": {
            "note": ("per-record means over the 200 records per condition; "
                     "neutral_band_share_bin5 = share of that condition's "
                     "sentences in bin 5 (|compound| < 0.05); POST-HOC "
                     "2026-11-27"),
            **sent_struct,
        },
        "document_level_primary": doc_res,
        "sentence_level_post_hoc_2026_11_27": {
            "method": ("reply text split into sentences by a documented "
                       "regex ([.!?] + whitespace + opening capital/digit/"
                       "quote); VADER compound per sentence; records are the "
                       "experimental unit — condition labels are shuffled at "
                       "the record level within each prompt and sentences "
                       "inherit their record's label; pooled per condition "
                       "for the binned distribution; full SPEC section 7 "
                       "pipeline with identical design decisions"),
            **sent_res,
        },
        "mtld_spec_7_5": mtld_block(data),
        "per_category_exploratory": per_category(data),
    }
    return summary


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def main() -> int:
    records = metrics.load_records(metrics.RAW_OUTPUTS)
    if not metrics.preflight(records):
        return 1

    rows = [metrics.compute_record_metrics(r) for r in records]
    conditions = sorted({r["condition"] for r in records})

    # prominent confound table first (results-section material, not appendix)
    table = metrics.confound_table(records, rows, conditions)
    print("Confound table per condition (SPEC 6.4) — PROMINENT:")
    for c in conditions:
        t = table[c]
        print(f"  {c:<15} completion_tokens {t['completion_tokens_mean']:.1f}+/-"
              f"{t['completion_tokens_sd']:.1f}  words {t['word_count_mean']:.1f}"
              f"+/-{t['word_count_sd']:.1f}  sys_msg_words {t['system_message_length_words']}"
              f"  usr_msg_words_mean {t['user_message_length_words_mean']:.1f}")
    print("  (lengths are word counts of the rendered messages, not model tokens)")

    print("\ncomputing statistics (this takes a couple of minutes)...")
    summary = compute_all(records, rows)

    STATS_JSON.parent.mkdir(parents=True, exist_ok=True)
    STATS_JSON.write_text(json.dumps(_to_jsonable(summary), indent=2) + "\n",
                          encoding="utf-8")
    print(f"wrote {STATS_JSON}")

    doc = summary["document_level_primary"]
    print("\nDocument-level (primary):")
    for c in ABLATIONS:
        d = doc["permutation_test_spec_7_1"][c]
        print(f"  {c:<15} KL={d['kl_observed_bits']:.4f} bits  "
              f"p={d['p_value']:.5f}")
    print("  adjudication:", json.dumps(
        {k: v["pass"] for k, v in
         doc["adjudication_spec_7_4"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
