# Does the Persona Matter? Ablating Agent Harness Components

Jingwen Lu · CMSC 35200 Deep Learning Systems

A causal ablation study of agent harness components. Five conditions (a full harness and four single-component ablations) are run against the same prompt battery on the same model, and the resulting output distributions are compared to ask which component actually drives the model's social behaviour.

`SPEC.md` is the methodological contract and was frozen before data collection.

`predictions.md` records directional predictions, committed before anyexperimental call. Read those two first; this file is about running the code.


## What is in the box

1,000 generations from `qwen3.8-27b`: 20 prompts × 5 conditions × 10 samples, with every record carrying its fully rendered system and user message. That file is committed, so **the entire analysis can be reproduced without any model access**. Only the data collection step needs the endpoint.

## Requirements

Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies are pinned in `requirements.txt`. The resolved environment used for the reported numbers is recorded in `evidence/environment.txt`.

## Reproducing the analysis — no model access needed

This is the path to take if you want to check the reported results. It reads the committed `results/raw_outputs.jsonl` and recomputes everything downstream.

```bash
python3 metrics.py      # -> results/metrics.csv, evidence/metrics-preflight.txt
python3 stats.py        # -> results/stats_summary.json
python3 plots.py        # -> figures/fig1 ... fig5
```

`plots.py` re-runs the preflight checks, metrics and statistics in memory before drawing, so it alone is sufficient to regenerate all five figures from the raw file in one command. It takes a few seconds.

Every Monte Carlo step (the permutation test, both noise floors, the n-matched draws, the cluster bootstraps) uses a seed recorded in `results/stats_summary.json`, so this path is deterministic and should reproduce the reported values exactly.

`metrics.py` refuses to compute anything unless three preflight assertions pass: 1,000 records, 1,000 unique `(prompt_id, condition, sample_index)` triples, and no record carrying a `reasoning_content` field.

## Re-running data collection — needs endpoint access

The endpoint is a course-internal service and is not reachable from outside the course. Its URL is deliberately absent from this repository.

```bash
cp .env.example .env     # then fill in both values
python3 run_experiment.py --prompts prompts.jsonl --persona persona.txt
```

Useful flags: `--debug` switches to `qwen3-1.7b` and writes under `results/debug/`; `--k`, `--conditions`, `--prompt-ids` and `--out` restrict or redirect a run. The runner is resumable — it skips triples already present in the output file, tolerates a truncated final line from an interrupted append, and never silently drops a failed record.

To inspect how the five conditions are assembled without calling the model:

```bash
python3 harness.py --dump-conditions --prompt-id ctrl_01 \
  --prompts prompts.jsonl --persona persona.txt --out /tmp/dump.txt
```

## Verification

Two independent checks, both committed.

```bash
python3 -m pytest test_metrics.py      # unit tests for the metrics implementation
python3 independent_check.py recompute # independent reimplementation of SPEC 6.2
```

`independent_check.py` was written without reference to `metrics.py`, implementing the sentiment measure directly from the text of `SPEC.md` §6.2, so that it cannot inherit the same bugs. It draws a fixed stratified sample of 30 records and compares compound scores and bin indices against `results/metrics.csv`.

The same script generated the blind manual annotation sheet used to check whether VADER is the right instrument for this corpus at all (`sheet` and `agreement` modes). That check failed — see below.

## Repository layout

```
SPEC.md                  methodological contract, frozen before collection
predictions.md           directional predictions, frozen before collection
prompts.jsonl            20-prompt battery, four categories
persona.txt              the persona under ablation

harness.py               block assembly and condition rendering
run_experiment.py        the runner
metrics.py               per-record metrics
stats.py                 inference
plots.py                 figures
test_metrics.py          unit tests
independent_check.py     independent verification, written separately

results/raw_outputs.jsonl   1,000 records, the one irreproducible artifact
results/metrics.csv         one row per record
results/stats_summary.json  all aggregates, with every seed recorded
figures/                    five figures
evidence/                   terminal output and verification records
scrub_evidence.sh           redaction, run before every commit
```

Everything under `evidence/` is actual terminal output or a written record of a check, not a narrative summary. `scrub_evidence.sh` replaces the endpoint host and any credential-shaped string in those files before they are committed.

## Reproducibility caveats

**Two commits' worth of results are wrong.** The statistical pipeline needed two corrections during analysis: a permutation scheme that reused one label shuffle across all prompts instead of shuffling within each prompt, and an observed statistic computed over a different functional than its own null distribution. Both are described in the report's methods section. Anyone checking out a commit before `9d893f2` will get superseded numbers. The authoritative `stats_summary.json` is the one at or after `a46ab21`.

**A full re-run will not reproduce this data.** Generation uses temperature 0.8. Per-call seeds are derived deterministically and were verified to be honoured by this backend, but a different serving stack or model build will not produce the same text. A re-run reproduces the methodology, not the records.

**The primary measure has a documented validity problem.** A blind manual annotation of 30 outputs agreed with VADER's three-class reading at 0.267, which is exactly the chance rate — Cohen's kappa 0.000. VADER assigned zero neutral labels across all 30, because `compound` is a normalised sum over the whole text and saturates on replies of 104 to 160 words. The full diagnosis is in `evidence/measurement-diagnosis.md`, and a sentence-level variant was added post-hoc in response. The distributional comparisons remain valid; the word "sentiment" does not describe what they measure.

**One model, one persona.** All results come from `qwen3.8-27b` with a single persona, so the study cannot separate how much the persona matters from how well this model follows this persona.

## Provenance

| Artifact | Frozen at | Note |
|---|---|---|
| `harness.py` | `45b98b3` | never modified after; records carry `harness_commit` |
| `predictions.md`, `prompts.jsonl`, `persona.txt` | `eb8e46f` | committed before any experimental call |
| `results/raw_outputs.jsonl` | `d70cb9a` | run id `2026-11-27T04:26:19Z-main`, 0 failures |

The run that produced the records recorded `harness_commit: 78c7fae`, the repository HEAD at the time. `harness.py` was last modified at `45b98b3`, which precedes it, and no later commit touches that file — so the harness that generated the data is byte-identical to the one in the tree.

## Division of labour

Experimental design, the prompt battery, the persona, the predictions, the independent verification, the manual annotation, interpretation and writing are the author's. Implementation of the harness, runner, metrics, statistics and figures was delegated to a coding agent working against `SPEC.md`, with the author reviewing and verifying its output. `SPEC.md` §11 lists what was not delegated and why.