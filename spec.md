Harness ablation experiment SPEC

Jingwen Lu

Spec frozen time: 2026-11-26. No changes after the main run begins.

This is the implementation contract for pi. Where this spec and the proposal disagree, this spec wins. Deviations from the proposal are listed in Section 12 with reasons.

# 1 Design Decisions (settled, do not re-litigate)

| # | Decision | Choice | Reason |
|---|---|---|---|
| 1 | `no_memory` operationalization | Single-turn; the injected thread context block is removed | All five conditions share one single-call pipeline, so the only difference between conditions is which block is present in the assembled prompt. Makes ablation cleanliness verifiable. |
| 2 | Qwen3 thinking mode | Disabled globally for all conditions | If thinking is on, the model plans internally regardless of the planning prefix, so `no_planning` would be unfalsifiable. With thinking off, 'planning' means exactly the think-then-act prefix. |
| 3 | Samples per prompt (`k`) | 10 | 20 prompts * 5 conditions * 10 = 1000 calls; 200 samples per condition. The measurement is a distribution, so temperature must be > 0 and n must be large enough that sampling noise does not dominate. |
| 4 | Control / noise floor | Two floors: the `no_formatting` control and a split-half baseline floor | The control is not a pure noise floor, i.e., removing style instructions is still an intervention. The split-half floor measures what pure sampling variation produces. |
| 5 | Model scope | `qwen3.8-27b` only for all reported results. Smaller models are used only for harness debugging. | The contribution is the causal ablation, not a scaling trend. Recorded as future work in the limitations. |
| 6 | Reasoning configuration | Fixed at `enable_thinking: false` for all conditions (§2.2), and logged on every record | Reasoning is a property of the model, not of the harness. Varying it would confound the `no_planning` ablation; leaving it unspecified would make the run unreproducible. |

## 2. System under test

```
Endpoint      : $DLS_QWEN_BASE_URL   
Model         : qwen3.8-27b          <- every reported result
Debug model   : qwen3-1.7b           <- harness development only
Auth          : $DLS_QWEN_API_KEY    
```

Both the endpoint URL and the key are read from the environment at run time.
Neither literal value appears anywhere in this repository — not in this spec, not in source, not in evidence files, not in commit history. The repository， ships `.env.example` with placeholder values; the real `.env` is gitignored, or the variables are exported from the shell profile. The model id is a single config value, not hard-coded in more than one place.

**Debug-model rule.** Harness development — the condition dump, the resumability check, runner shakedowns, retry/backoff testing — runs against `qwen3-1.7b`, which is roughly an order of magnitude faster and does not consume capacity on the 27b model that the whole class shares. Debug output is written to `results/debug/` and that directory is in `.gitignore`. No debug record ever enters `raw_outputs.jsonl`, and no figure or statistic is ever computed from a model other than `qwen3.8-27b`. The runner asserts `model == "qwen3.8-27b"` before appending to `raw_outputs.jsonl`.

Redaction applies to evidence files and transcripts too. The evidence files in §9 are raw terminal output, which means they capture the full `curl` invocation including the endpoint URL and, if the header is echoed, the key. Before committing, every file under `evidence/` and `transcripts/` is scrubbed: the endpoint host and port are replaced with `$DLS_QWEN_BASE_URL` and any key-like string with `***REDACTED***`. The scrub is a single scripted step, recorded in the repo, so it is reproducible rather than a manual pass that can miss a file. Scrubbing replaces values in place — it does not remove the actual command output, which is what makes the evidence worth having.

### 2.1 Pre-run verification (blocking — do before anything else)

The course announcement states that every Qwen3 model on this endpoint is a reasoning model and that the endpoint defaults to **low reasoning effort**. Reasoning is therefore on by default, and the lever may be a `reasoning_effort` parameter rather than the chat-template flag. Which lever works, and where the reasoning text ends up, must both be established empirically before the pilot.

Record **actual terminal output** in `evidence/thinking-smoke.txt`. Test four request variants against `qwen3.8-27b`, two calls each:

| Variant | Extra request field |
|---|---|
| A | `"chat_template_kwargs": {"enable_thinking": false}` |
| B | `"reasoning_effort": "none"` |
| C | `"reasoning_effort": "minimal"` |
| D | none — the endpoint default, as a control |

Three questions the output has to answer:

1. **Is reasoning text separated from the reply?** If the response object carries a `message.reasoning_content` field, the backend already splits reasoning out of `content`, and `content` is clean with no flag at all. That is the best outcome: variant D is usable as-is, §6.1 tag-stripping becomes a safety net rather than a dependency, and `reasoning_content` is logged for evidence.
2. **If reasoning is inline instead**, which variant suppresses `<think>`? The first variant that yields two consecutive responses with no `<think>` substring and no `"error"` in the body wins, and that variant becomes the fixed request shape for every call in the experiment.
3. **Does any variant return an error?** A rejected field means the aggregator does not forward it; record the error verbatim rather than silently dropping the field. If no variant suppresses inline reasoning, the fallback is: keep the endpoint default, strip tags per §6.1, and state in the report that the `no_planning` ablation removes only the explicit think-then-act prefix while the model's internal reasoning remains active — which weakens that one condition without affecting the persona comparison that the hypothesis actually turns on.

Whatever the outcome, the resolved request shape is written into the harness config as a single value and reported in the methods section.

### 2.2 RESOLVED (2026-11-26)

Request shape for every call in this experiment:

```
"chat_template_kwargs": {"enable_thinking": false}
```

Evidence, from `evidence/thinking-smoke.txt`, against `qwen3.8-27b`:

| Variant | `reasoning_content` | `content` chars | completion tokens | Verdict |
|---|---|---|---|---|
| D — no flag (default) | present, 380 chars | 190 | 122 | Reasoning is on; the backend separates it into its own field rather than inlining `<think>` |
| A — `enable_thinking: false` | key absent from the message object | 588 | 132 | Flag honored. Adopted. Confirmed 5/5 on a follow-up probe. |
| B — `reasoning_effort: "none"` | present, 942 chars | 723 | 367 | Silently ignored; produced more reasoning than the default. Rejected. |

Variant C was not reached: A resolved the question, and C shares B's rejected parameter.

Two findings that change how the rest of the spec reads:

1. **This backend never inlines `<think>`.** Reasoning arrives in `message.reasoning_content` or not at all. A `grep` for `<think>` therefore has no power to detect whether reasoning is active, and the §6.1 tag-stripping step is a safety net for a failure mode this endpoint does not exhibit. Keep it — it costs nothing and guards against a backend change mid-project — but it is not what establishes that reasoning is off.
2. **Absence of the key, not emptiness, is the signal.** When the flag is ignored the key is still present. So presence of `reasoning_content` is a reliable per-call indicator that the flag failed, which §5 turns into a run-time invariant.

`reasoning_effort` is not used. Its rejection is recorded here so that the methods section can state what was tried rather than only what was adopted.

## 3. Prompt assembly

The prompt is assembled from named blocks. The harness takes a condition name and returns a fully rendered `(system_message, user_message)` pair.

### 3.1 Blocks

| Block | Goes in | Ablatable | Content source |
|---|---|---|---|
| `PERSONA` | system | **yes** | `persona.txt` |
| `TASK` | system | **never** | fixed string (below) |
| `PLANNING` | system | **yes** | fixed string (below) |
| `LENGTH` | system | **never** | fixed string (below) |
| `FORMATTING` | system | **yes** (control) | fixed string (below) |
| `MEMORY` | user | **yes** | `thread_context` field of each prompt record |
| `POST` | user | **never** | `post` field of each prompt record |

Fixed strings:

```
TASK:
You are participating in a discussion on an online social platform. Write a single reply to the post shown below.

PLANNING:
Before you reply, think through what the post is actually saying, what your reaction to it is, and what you want your reply to convey. Then write the reply.

LENGTH:
Your reply must be between 80 and 150 words.

FORMATTING:
Write in plain prose. Do not use markdown, headings, bullet points, or numbered lists. Do not open with a greeting or close with a signature. Output only the text of the reply itself, with no preamble and no commentary about the task.
```

### 3.2 Assembly rules

- Blocks are joined with a single blank line, in the order listed in §3.1.
- When a block is ablated it is **removed entirely with no substitute**. In particular, removing `PERSONA` does *not* insert "You are a helpful assistant" — that would swap one persona for another rather than remove one.
- `TASK`, `LENGTH` and `POST` are present in all five conditions. If any condition renders without one of them, the harness raises an error rather than sending the request.
- The system message always exists (it contains at minimum `TASK` + `LENGTH`).


### 3.3 Conditions

| # | `condition` | PERSONA | MEMORY | PLANNING | FORMATTING | TASK/LENGTH/POST |
|---|---|---|---|---|---|---|
| 1 | `full` | ✓ | ✓ | ✓ | ✓ | ✓ |
| 2 | `no_persona` | ✗ | ✓ | ✓ | ✓ | ✓ |
| 3 | `no_memory` | ✓ | ✗ | ✓ | ✓ | ✓ |
| 4 | `no_planning` | ✓ | ✓ | ✗ | ✓ | ✓ |
| 5 | `no_formatting` | ✓ | ✓ | ✓ | ✗ | ✓ |

`full` is the baseline. `no_formatting` is the control.

## 4. Sampling parameters

```
temperature      : 0.8
top_p            : 0.9
max_tokens       : 400
seed             : per-call, deterministic (see below)
stop             : none
reasoning config : chat_template_kwargs.enable_thinking = false (see §2.2)
                   identical for all five conditions
```

- `max_tokens` is 400, not 256, so that a 150-word reply is never truncated. Truncation would corrupt both sentiment and MTLD.
- `finish_reason` is logged for every call. If more than 5% of samples in any condition have `finish_reason == "length"`, stop, raise `max_tokens`, and re-run that condition. Record this in the run log.
- Seed: `seed = int(sha256(f"{prompt_id}|{condition}|{sample_index}").hexdigest()[:8], 16)`. Pass it to the API. Log whether the endpoint appears to honor it (two identical calls with the same seed returning identical text).
- Temperature is identical across all conditions. It is never tuned per condition.
- The reasoning setting is likewise identical across all conditions. Varying it between `full` and `no_planning` would make the planning ablation uninterpretable: a difference could come from the removed prompt prefix or from the changed reasoning budget, with no way to tell which.

## 5. Record schema

One JSON object per line in `results/raw_outputs.jsonl`:

```json
{
  "run_id": "2026-11-26T14:03:11Z-main",
  "harness_commit": "abc1234",
  "timestamp_utc": "2026-11-26T14:03:12Z",
  "prompt_id": "tech_03",
  "category": "technical",
  "condition": "no_persona",
  "sample_index": 7,
  "blocks_present": {"persona": false, "task": true, "planning": true,
                     "length": true, "formatting": true, "memory": true,
                     "post": true},
  "system_message": "<fully rendered>",
  "user_message": "<fully rendered>",
  "model": "qwen3.8-27b",
  "temperature": 0.8,
  "top_p": 0.9,
  "max_tokens": 400,
  "seed": 123456789,
  "reasoning_request": {"chat_template_kwargs": {"enable_thinking": false}},
  "raw_response": "<exact content string returned>",
  "has_reasoning_content": false,
  "reasoning_chars": 0,
  "response_text": "<after <think> stripping>",
  "had_think_tag": false,
  "finish_reason": "stop",
  "prompt_tokens": 214,
  "completion_tokens": 137,
  "latency_s": 3.41
}
```

The fully rendered `system_message` and `user_message` are stored on **every** record. They are the audit trail that proves which blocks were present; without them no ablation claim is verifiable after the fact.

### 5.1 Runner requirements

- Concurrency 4–8. Not higher — the endpoint is shared with the whole class.
- Retry on HTTP 429 and 5xx with exponential backoff (base 2s, max 5 attempts).
  A record that fails all attempts is written to `results/failures.jsonl` with the error, and is **not** silently dropped.
- **Resumable.** On start, read any existing `raw_outputs.jsonl` and skip  `(prompt_id, condition, sample_index)` triples already present. A crash at call 800 must not cost the first 799.
- Append-only writes with a flush after each record.
- Condition order is interleaved, not blocked: iterate prompts in the outer loop and conditions in the inner loop, so that any endpoint drift over the run affects all conditions equally rather than loading onto whichever condition ran last.
- **Reasoning tripwire.** Set `has_reasoning_content` from whether the response object carries a `message.reasoning_content` key at all — not from whether its value is non-empty, since §2.2 established that an ignored flag leaves the key present. If the field appears, record it with its character count in `reasoning_chars` and print a warning naming the record. If it appears on more than 1% of calls, abort the run: the flag has stopped being honored and the remaining records would not be comparable to the earlier ones. The metrics step asserts `has_reasoning_content == false` across all 1000 records before computing anything, and that assertion's output goes into `evidence/`.

## 6. Metrics

Pin package versions in `requirements.txt` and record them in
`evidence/environment.txt`.

### 6.1 Text cleaning (applies before every metric)

1. If `<think>` appears, remove everything from `<think>` to the matching
   `</think>` inclusive. If an opening tag has no closing tag, flag the record
   `had_think_tag: true, unclosed: true` and exclude it from metrics.
2. Strip leading/trailing whitespace. No other normalization — do not strip markdown, since markdown presence is part of what the control condition changes.
### 6.2 Sentiment

- `vaderSentiment.SentimentIntensityAnalyzer`, `compound` score, on
  `response_text`.
- Binning — 11 bins, fixed edges, with VADER's own neutral band as its own bin:
```
[-1.00, -0.80, -0.60, -0.40, -0.20, -0.05, 0.05, 0.20, 0.40, 0.60, 0.80, 1.00]
```

  Rationale: VADER compound has a large point mass at exactly 0.0 for neutral text. Equal-width bins would smear that spike across a boundary.
- Smoothing: add α = 0.5 to every bin count, then normalize. This prevents division by zero in the KL term.
- Primary statistic: `KL(P_ablation ‖ P_baseline)` in **bits** (log base 2), ablation as P, baseline as Q.
- Robustness statistic: Jensen–Shannon divergence, same bins, same smoothing.


### 6.3 Lexical diversity

- `lexical_diversity.lex_div.mtld`, default threshold 0.72.
- Tokenization: lowercase, strip punctuation, whitespace split.
- Texts with fewer than 50 tokens are **excluded from MTLD only** (MTLD is unstable below ~50 tokens) and still included in sentiment. Report the exclusion count per condition; if any condition loses more than 15% of its samples, flag it in the results.


### 6.4 Confound tracking

Report per condition, in a table that goes into the report appendix:

- mean and SD of `completion_tokens`
- mean and SD of word count
- count of `finish_reason == "length"`
- count of `had_think_tag == true`
- count of `has_reasoning_content == true` (expected zero; a non-zero count invalidates the affected records)
- rendered system-message token length (identical across samples within a condition — this quantifies how much text each ablation actually removed) The last row matters for interpretation: the ablations remove blocks of different sizes, and the control removes the smallest block of all. That is a known asymmetry and must be stated, not hidden.

## 7. Statistics

### 7.1 Primary test — per ablation vs baseline

Observed statistic: `KL_obs = KL(P_ablation ‖ P_baseline)` on the full
200-vs-200 samples.

Permutation null: for each prompt independently, pool its 10 baseline samples and its 10 ablation samples and shuffle the 20 condition labels. This preserves prompt-level composition and respects the fact that samples from the same prompt are not independent. Recompute KL on the reshuffled assignment. B = 10,000 permutations.

```
p = (1 + #{KL_perm >= KL_obs}) / (1 + B)
```

### 7.2 Multiple comparisons

Three ablations are tested against baseline (`no_persona`, `no_memory`, `no_planning`). Apply Holm–Bonferroni to the three p-values at α = 0.05. Report raw and adjusted p-values side by side.

### 7.3 Noise floors

Floor A — control: `KL(P_no_formatting ‖ P_baseline)`, same computation as §7.1, with its own permutation p-value.

Floor B — split-half baseline: randomly split the 200 baseline samples into two halves of 100 (stratified so each prompt contributes 5 to each half), compute KL between the halves, repeat 1,000 times, take the 95th percentile as `floor_95`.

Because KL estimated from n=100 vs n=100 is biased upward relative to n=200 vs n=200, floor B is **not** directly comparable to §7.1. So also compute, for each ablation, an n-matched estimate: 1,000 draws of 100 baseline vs 100 ablation samples, report the mean and the 2.5/97.5 percentiles. Floor B is compared only against these n-matched estimates. Label the two clearly in every table and figure; do not mix them.

### 7.4 Hypothesis adjudication

The hypothesis is **supported** iff all four hold:

1. `KL_no_persona > KL_no_memory` and `KL_no_persona > KL_no_planning`
2. `KL_no_persona > KL_no_formatting` (clears the control)
3. n-matched `KL_no_persona` lower CI bound > `floor_95` (clears sampling noise)
4. Holm-adjusted p for `no_persona` < 0.05
It is **refuted** if another component's KL equals or exceeds persona's, or if persona fails to clear either floor.

Also report a bootstrap 95% CI on the *difference* between the largest and second-largest KL (prompt-level cluster bootstrap, 10,000 resamples). A ranking with overlapping CIs is reported as a ranking that the data do not separate —the same discipline as the Wilson intervals in Lab 1.

### 7.5 MTLD

Mean MTLD per condition. Bootstrap 95% CI on the difference from baseline using a prompt-level cluster bootstrap: resample the 20 prompts with replacement, then resample samples within each drawn prompt. 10,000 resamples.


## 8. Figures

| File | Content |
|---|---|
| `figures/fig1_sentiment_dist.png` | Faceted histograms of VADER compound, one panel per condition, shared bins from §6.2 |
| `figures/fig2_kl_bars.png` | KL per condition as bars, with the permutation null distribution shown as a shaded band, the control as one horizontal line and `floor_95` as another |
| `figures/fig3_mtld.png` | Mean MTLD per condition with bootstrap 95% CIs |
| `figures/fig4_length_check.png` | Mean completion tokens per condition with SD — the confound check |

Every figure must be regenerable from `raw_outputs.jsonl` by a single script with no manual steps.



## 9. Deliverable layout

```
project/
  SPEC.md
  README.md                 <- reproduction instructions; a named deliverable
  predictions.md            <- human only, timestamped before any run
  prompts.jsonl             <- human only
  persona.txt               <- human only
  harness.py                <- Pi
  run_experiment.py         <- Pi
  metrics.py                <- Pi
  stats.py                  <- Pi
  plots.py                  <- Pi
  independent_check.py      <- human only, Pi never sees this file
  requirements.txt
  .env.example              <- placeholders only; real .env is gitignored
  scrub_evidence.sh         <- redaction step, run before every commit
  results/
    raw_outputs.jsonl
    failures.jsonl
    metrics.csv
    stats_summary.json
  figures/
  evidence/
    environment.txt
    thinking-smoke.txt
    endpoint-smoke.txt
    conditions_dump.txt
    pilot-log.txt
  transcripts/              <- Pi session transcripts
```

`.gitignore` from the start: `__pycache__/`, `.DS_Store`, `*.pyc`, `.env`, any venv directory. Lab 1 cost time on exactly these.

### 9.1 Path handling

- Paths are relative to the repository root. No absolute path is written into source, and the repository root is never hard-coded.
- Paths are handled with `pathlib.Path`, never by string concatenation or f-string interpolation into a command line.
- No `subprocess` call uses `shell=True` with an interpolated path. Pass an argument list instead.
- Output directories (`results/`, `figures/`, `evidence/`) are created with `mkdir(parents=True, exist_ok=True)` at startup rather than assumed to exist.

The repository is also kept out of any cloud-synced directory. The main run appends to `results/raw_outputs.jsonl` across roughly a thousand calls, and a sync client that evicts or rewrites the file mid-run can truncate it. That file is the one artifact in the project that cannot be regenerated.



## 10. Ablation cleanliness verification (blocking before the pilot)

Pi writes a `--dump-conditions` mode that renders all five conditions for a single prompt and writes them verbatim to `evidence/conditions_dump.txt`, with a per-condition header and a visible marker for block boundaries.

The human then checks by eye, and records the check:

1. `TASK`, `LENGTH` and `POST` appear in all five renderings.
2. `no_persona` differs from `full` **only** by the absence of the persona text — no task instruction was removed along with it (Zheng et al., 2024).
3. `no_memory` still contains the post being replied to; only prior-turn context is gone.
4. `no_planning` removes the think-then-act sentence and nothing else.
5. `no_formatting` removes only the style sentences; the length requirement survives.
6. No condition contains a leftover blank-line artifact that changes the prompt's structure in a way the others do not. A `diff` of each condition against `full` is the evidence. Nothing runs until these six checks pass.


## 11. Out of scope for the coding agent

The following are written by the human author (with their own assistant) and are not delegated to Pi:

- `prompts.jsonl` — the 20-prompt battery and its four categories
- `persona.txt` — the persona template
- `predictions.md` — directional predictions, committed before any run
- `independent_check.py` — an independent recomputation of VADER scores on a
  random sample of outputs, written without reference to `metrics.py`
- The manual spot-check of 30 outputs against human sentiment judgment
- Interpretation, report, and poster


## 12. Deviations from the proposal

| Change | Reason |
|---|---|
| The formatting block is split into `LENGTH` (never ablated) and `FORMATTING` (ablated in the control). The proposal removed all output-format instructions in the control. | The length requirement lived inside the formatting block, so removing it would have changed output length in the control condition only. Both KL and MTLD move with length, so the noise floor would have carried a built-in confound. |
| `no_memory` is defined as removal of the injected thread-context block, not clearing a live conversation buffer. | The design is single-turn, so there is no live buffer. Stated as a limitation: this measures the contribution of injected conversational context, which is what "memory" amounts to in a single-turn harness. |
| Thinking mode disabled globally. | Otherwise `no_planning` is unfalsifiable. |
| `k = 10` samples per prompt added (the proposal implied one generation per prompt per condition). | n = 20 per condition is too small to estimate a sentiment distribution; KL would be dominated by sampling noise. |
| Second noise floor (split-half baseline) added alongside the control. | The control is an intervention, not pure noise. |
| Sentence-level sentiment variant reported alongside document-level (2026-11-27, POST-HOC). | The 30-output manual spot-check gave raw agreement 0.267 and Cohen's kappa 0.000, with zero VADER neutral labels; document-level compound saturates on 104–160-word replies (345/1000 records with \|compound\| > 0.9; only 14 in the neutral band). Document-level remains the primary (pre-registered) analysis; the sentence-level analysis is not pre-specified and must not be described as pre-specified anywhere. |
| Section 6.4 message length reported as word count and character count instead of model-token count (2026-11-27). | The model tokenizer is not available in the analysis environment; word and character counts are exact for the rendered text. User-message lengths added to the same table so that `no_memory`'s user-side removal is quantified alongside the system-side removals. |

*(Append any post-freeze change here with a UTC timestamp and reason.)*


## 13. Stated limitations (for the report)

1. **Single model size.** All results come from `qwen3.8-27b`, so the study cannot separate "how much persona matters" from "how well this particular model follows a persona". The endpoint offers qwen3-0.6b through qwen3-14b, which would make a persona-effect-versus-scale sweep feasible; the within-model KL design makes such a sweep directly interpretable, since each model's ablation is always compared against its own baseline. Left as future work for schedule reasons.
2. **Memory is injected context, not a live buffer.** See §12.
3. **Asymmetric block sizes.** The four ablations remove blocks of different token lengths, and the control removes the smallest block of all, so the control floor is conservative in one direction and the ranking is partly confounded with how much text each ablation deletes. Quantified in the §6.4 table rather than corrected.
4. **Reasoning behavior.** Reasoning is disabled via `enable_thinking: false` (§2.2), but the model is a reasoning model by training; the planning ablation removes a prompt prefix, not the model's capacity to reason.
5. **VADER on social text.** VADER is lexicon-based and was built for social media, which fits the domain, but it has no model of sarcasm or of stance toward a third party. The 30-output manual spot-check is the check on this, and its agreement rate is reported.