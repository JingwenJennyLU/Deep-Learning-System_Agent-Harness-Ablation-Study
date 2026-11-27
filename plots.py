#!/usr/bin/env python3
"""Figures for the harness ablation experiment (SPEC section 8).

Every figure is regenerable from results/raw_outputs.jsonl by ONE command
with no manual steps:

    python3 plots.py

This script re-runs the preflight, recomputes the per-record metrics and
the full statistics in memory (reading results/raw_outputs.jsonl, which is
never modified), and writes all five figures to figures/. It does not
write metrics.csv or stats_summary.json.

Figures:
  figures/fig1_sentiment_dist.png  faceted histograms of document-level
                                   VADER compound, one panel per condition,
                                   shared SPEC 6.2 bins (occupancy visible)
  figures/fig2_kl_bars.png         document-level (primary) KL per ablation;
                                   each bar against ITS OWN permutation null
                                   (marker at the null's 95th percentile);
                                   the control and the split-half floor_95
                                   as two distinct horizontal lines
  figures/fig3_mtld.png            mean MTLD per condition with paired
                                   prompt-level cluster bootstrap 95% CIs
  figures/fig4_length_check.png    mean completion tokens per condition with
                                   SD (the confound check)
  figures/fig5_category_kl.png     per-category KL breakdown (EXPLORATORY),
                                   four facets, one per prompt category
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import metrics  # noqa: E402
import stats  # noqa: E402

FIGURES_DIR = Path("figures")

ABLATIONS = stats.ABLATIONS
BASELINE = stats.BASELINE

COND_COLORS = {
    "full": "#1f77b4",
    "no_persona": "#d62728",
    "no_memory": "#ff7f0e",
    "no_planning": "#9467bd",
    "no_formatting": "#8c564b",
}


def fig1(rows: list[dict]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    axes = axes.flatten()
    conditions = [BASELINE] + ABLATIONS
    for ax, c in zip(axes, conditions):
        vals = [r["compound"] for r in rows if r["condition"] == c]
        occ = [sum(1 for v in vals if i == b) for i, b in enumerate(metrics.BIN_EDGES[1:-1])]
        occ.append(sum(1 for v in vals if metrics.bin_index(v) == 10))
        ax.hist(vals, bins=metrics.BIN_EDGES, color=COND_COLORS[c], alpha=0.85)
        ax.set_title(f"{c}  (n={len(vals)})")
        ax.set_xlabel("VADER compound (document level)")
        for i, n in enumerate(occ):
            if n > 0:
                ax.text(metrics.BIN_EDGES[i] + (metrics.BIN_EDGES[i + 1] - metrics.BIN_EDGES[i]) / 2,
                        ax.get_ylim()[1] * 0.92, str(n), ha="center", fontsize=7, color="black")
    axes[5].axis("off")
    fig.suptitle("Figure 1 — Document-level VADER compound by condition "
                 "(shared SPEC 6.2 bins; bar labels are bin occupancies)", y=0.99)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_sentiment_dist.png", dpi=150)
    plt.close(fig)


def fig2(doc: dict) -> None:
    perm = doc["permutation_test_spec_7_1"]
    floors = doc["noise_floors_spec_7_3"]
    floor_95 = floors["floor_b_split_half_baseline_100v100"]["floor_95_bits"]
    control_kl = floors["floor_a_control"]["observed_kl_bits"]
    x = list(range(3))
    labels = ABLATIONS[:3]
    kl = [perm[c]["kl_observed_bits"] for c in labels]
    p95 = [perm[c]["null_p95_bits"] for c in labels]
    y_max = max(max(kl), control_kl, floor_95, max(p95)) * 1.15

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(x, kl, color=[COND_COLORS[c] for c in labels], alpha=0.85,
           label="Observed KL (ablation ‖ full), document level (primary)")
    for xi, p in zip(x, p95):
        ax.plot([xi - 0.28, xi + 0.28], [p, p], color="black", linewidth=2.5)
        ax.plot([xi, xi], [p - 0.03, p + 0.03], color="black", linewidth=2.5)
    ax.axhline(control_kl, color="green", linestyle="-", linewidth=1.8,
               label=("Control no_formatting: observed KL "
                      f"({control_kl:.3f} bits) — Floor A"))
    ax.axhline(floor_95, color="red", linestyle="--", linewidth=1.8,
               label=("Split-half baseline noise floor, 95th percentile "
                      f"({floor_95:.3f} bits) — Floor B, n-matched 100v100"))
    # draw the per-bar null markers into the legend via a proxy
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        plt.Rectangle((0, 0), 1, 1, fc="#1f77b4", alpha=0.85),
        Line2D([0], [0], color="black", linewidth=2.5,
               label=("Per-bar marker: 95th percentile of THAT condition's "
                      "own permutation null (B=10,000)")),
        Line2D([0], [0], color="green", linestyle="-", linewidth=1.8,
               label=("Control no_formatting: observed KL "
                      f"({control_kl:.3f} bits) — Floor A")),
        Line2D([0], [0], color="red", linestyle="--", linewidth=1.8,
               label=("Split-half baseline noise floor, 95th percentile "
                      f"({floor_95:.3f} bits) — Floor B, n-matched 100v100"))],
        loc="upper left", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("KL divergence (bits)")
    ax.set_ylim(0, y_max)
    ax.set_title("Figure 2 — Document-level (primary) KL per ablation vs full, "
                 "each bar against its own permutation null")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_kl_bars.png", dpi=150)
    plt.close(fig)


def fig3(mtld: dict) -> None:
    conds = [BASELINE] + ABLATIONS
    base_mean = mtld[ABLATIONS[0]]["mean_mtld_baseline_full"]
    means = [base_mean] + [mtld[c]["mean_mtld"] for c in ABLATIONS]
    cis = [[0.0, 0.0]] + \
        [mtld[c]["paired_cluster_bootstrap_ci95"] for c in ABLATIONS]
    # CI is on (mean_c - mean_full); the consistent interval for mean_c
    # is [mean_full + lo, mean_full + hi]; express that as yerr around mean_c.
    lower = [m - (base_mean + lo) for m, (lo, hi) in zip(means, cis)]
    upper = [(base_mean + hi) - m for m, (lo, hi) in zip(means, cis)]
    yerr = np.array([lower, upper])
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.errorbar(range(len(conds)), means, yerr=yerr, fmt="none",
                ecolor="black", capsize=6, linewidth=1.5)
    ax.scatter(range(len(conds)), means,
               color=[COND_COLORS[c] for c in conds], s=70, zorder=3)
    ax.axhline(mtld[ABLATIONS[0]]["mean_mtld_baseline_full"], color="grey",
               linestyle=":", linewidth=1)
    ax.set_xticks(range(len(conds)), conds)
    ax.set_ylabel("MTLD (mean per condition)")
    ax.set_title("Figure 3 — Mean MTLD per condition; error bars are paired "
                 "prompt-level cluster bootstrap 95% CIs on the difference from "
                 "full (n=10,000; full's own bar has no CI by definition)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_mtld.png", dpi=150)
    plt.close(fig)


def fig4(table: dict) -> None:
    conds = [BASELINE] + ABLATIONS
    means = [table[c]["completion_tokens_mean"] for c in conds]
    sds = [table[c]["completion_tokens_sd"] for c in conds]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.errorbar(range(len(conds)), means, yerr=sds, fmt="none",
                ecolor="black", capsize=6, linewidth=1.5)
    ax.scatter(range(len(conds)), means,
               color=[COND_COLORS[c] for c in conds], s=70, marker="s", zorder=3)
    ax.set_xticks(range(len(conds)), conds)
    ax.set_ylabel("completion tokens (mean ± SD)")
    ax.set_title("Figure 4 — Confound check: mean completion tokens per condition")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_length_check.png", dpi=150)
    plt.close(fig)


def fig5(cat_block: dict) -> None:
    cats = sorted(k for k, v in cat_block.items() if isinstance(v, dict))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, cat in zip(axes.flatten(), cats):
        cell = cat_block[cat]
        kl = [cell["observed_kl_50v50_and_permutation_p"][c]["kl_observed_50v50_bits"]
              for c in ABLATIONS]
        p95 = [cell["observed_kl_50v50_and_permutation_p"][c]["null_p95_bits"]
               for c in ABLATIONS]
        ax.bar(range(4), kl, color=[COND_COLORS[c] for c in ABLATIONS], alpha=0.85)
        for xi, p in zip(range(4), p95):
            ax.plot([xi - 0.28, xi + 0.28], [p, p], color="black", linewidth=2.2)
        ax.set_title(f"{cat} — EXPLORATORY (n=50 per cell)")
        ax.set_xticks(range(4), ABLATIONS, fontsize=8)
        ax.set_ylabel("KL (bits), 50v50")
        ax.text(0.02, 0.97, "black bar = 95th pctile of that cell's own "
                            "permutation null (B=10,000)",
                transform=ax.transAxes, fontsize=6.5, va="top")
    fig.suptitle("Figure 5 — Per-category KL breakdown (document level, "
                 "EXPLORATORY: not pre-registered, 5 prompts per category)", y=1.0)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_category_kl.png", dpi=150)
    plt.close(fig)


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    records = metrics.load_records(metrics.RAW_OUTPUTS)
    print("recomputing from", metrics.RAW_OUTPUTS)
    if not metrics.preflight(records):
        return 1
    rows = [metrics.compute_record_metrics(r) for r in records]
    print("computing statistics...")
    summary = stats.compute_all(records, rows)

    fig1(rows)
    print("wrote figures/fig1_sentiment_dist.png")
    fig2(summary["document_level_primary"])
    print("wrote figures/fig2_kl_bars.png")
    fig3(summary["mtld_spec_7_5"])
    print("wrote figures/fig3_mtld.png")
    fig4(summary["confound_table_spec_6_4"])
    print("wrote figures/fig4_length_check.png")
    fig5(summary["per_category_exploratory"])
    print("wrote figures/fig5_category_kl.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
