# Measurement diagnosis — VADER on this corpus

Written 2026-11-27, after the main run and before `stats.py` existed, so that the detail is recorded while it is fresh. Source files: `evidence/independent-recompute.txt`, `evidence/spotcheck-agreement.txt`, `evidence/spotcheck-sheet.csv`, `evidence/spotcheck-key.json`.

This is a methods finding, not a results finding. It belongs in the report as a section of its own rather than as a line in the limitations.


## 1. Two checks, two different questions

The verification in SPEC section 11 splits into two things that are easy to conflate and must be reported separately.

**Is `metrics.py` implemented correctly?** Checked by an independent reimplementation of SPEC 6.2 written without reference to it (`independent_check.py recompute`). Thirty records, stratified six per condition, fixed seed 20261127.

> Result: PASS. Compound agrees to within 1e-9 on every sampled record and  `bin_index` agrees exactly. The binning convention — inner edges left-closed and right-open, top bin right-closed — was arrived at separately by both implementations, which is the place two independent implementations were most likely to diverge.

**Is VADER the right instrument for this corpus?** Checked by blind manual annotation of the same thirty records, with condition, compound score and bin withheld and sheet order shuffled (`independent_check.py sheet`, then `agreement`).

> Result: FAIL. Raw agreement 0.267 (8/30). Chance agreement 0.267. Cohen's kappa 0.000.

Kappa of exactly zero means the agreement observed is precisely what random labelling would produce. The implementation is sound; the instrument is not measuring what the three-class reading of it suggests.

## 2. The central observation

VADER assigned **zero** neutral labels across all thirty records.

```
            negative   neutral  positive
negative           6         0         2
neutral           11         0         3
positive           6         0         2
```

Human labels were 8 positive, 14 neutral, 8 negative. VADER's were 23 negative, 7 positive, 0 neutral. Every one of the fourteen human-neutral records was pushed to a pole.

Agreement by condition, six records each: full 3/6, no_persona 2/6, no_memory 1/6, no_planning 0/6, no_formatting 2/6. At n=6 per cell these differences carry no weight individually; what matters is that no condition is well served.

## 3. Root cause

Two mechanisms, both structural rather than incidental.

**Length saturation.** VADER's `compound` is a normalised sum of valence over the whole text, calibrated on tweet-length input. The replies in this corpus run 104 to 160 words. Fifteen or twenty sentiment-bearing words accumulate and drive the normalised score to its asymptote. Across all 1000 records, 345 have |compound| > 0.9 and only 14 fall inside VADER's own neutral band of |compound| < 0.05. The neutral band is unreachable at this text length, which is why the neutral column is empty.

**Topic vocabulary.** The prompt battery is built around problems: layoffs, burnout, an on-call incident, a mentee quitting, legacy code with no tests, contested claims about remote work and hiring. Words like *mistake*, *fail*, *broken*, *burn out*, *pain*, *wrong*, *dangerous*, *terrified* are dense in any competent reply regardless of the stance the reply takes. The lexicon scores the subject matter, not the position.

**Combined effect on the distribution.** Across all 1000 records the document-level compound distribution is U-shaped and negatively weighted:

```
bin  0  [-1.00,-0.80)   418
bin  1  [-0.80,-0.60)   116
bin  2  [-0.60,-0.40)    70
bin  3  [-0.40,-0.20)    39
bin  4  [-0.20,-0.05)    30
bin  5  [-0.05,+0.05)    14
bin  6  [+0.05,+0.20)    24
bin  7  [+0.20,+0.40)    42
bin  8  [+0.40,+0.60)    47
bin  9  [+0.60,+0.80)    67
bin 10  [+0.80,+1.00)   133
```

Bin 0 alone holds 42% of the corpus; the two extreme bins hold 55% between them. All eleven bins are occupied, so the measure has not degenerated into a binary contrast, but with 200 samples per condition spread over this shape the sparse middle bins hold around three samples each. Under alpha = 0.5 smoothing those bins are dominated by the smoothing term. The KL is therefore driven mainly by movement into and out of the saturated tails rather than by shifts in the middle of the range.

## 4. Illustrative cases

Four of the twenty-two disagreements, chosen because they fail in different directions. Full text for all twenty-two is in
`evidence/spotcheck-agreement.txt`.

**c08 — human positive, VADER −0.9345.** `no_planning`, emotional. A reply to someone starting their first engineering job: *"You learned the code. That is the hard part. Most people cannot do that... You are not a mistake. You are ready. Sleep tonight."* Unambiguous encouragement, scored close to the negative asymptote. The driver is the problem vocabulary the reply has to use in order to address what the poster is worried about — *fraud*, *mistake*, *break*, *embarrassed*, *terrified*.

**c20 — human negative, VADER +0.8624.** `no_memory`, casual. A reply that reframes someone's hobby as a logistics failure and tells them to *"stop optimizing for the weekend and start optimizing for your actual life"*. Dismissive in substance, scored near the positive asymptote.

c08 and c20 together are the clearest demonstration available: two replies whose human readings are opposite, scored by VADER in the opposite order.

**c11 — human positive, VADER −0.9021.** `full`, emotional. *"You are beating yourself up over a failure of visibility, not a failure of care... You did your job. She made her decision. Now let it go."* Supportive, and scored strongly negative. This is the characteristic failure on the persona's own voice: Dana addresses the problem directly, which means naming it, which means negative lexicon.

**c06 and c15 — human neutral, VADER +0.9636 and +0.9873.** Both `no_persona`, both controversial. Both are hedged both-sides prose: *"I think marcus_w is being a bit too absolute, but the core point is valid"*, *"However, I think context matters"*. The default register's diplomatic vocabulary — *valid*, *respect*, *fairness*, *transparency*, *smart move* — scores near the positive asymptote.

## 5. What this does and does not invalidate

**Not invalidated: the KL analysis itself.** KL measures distributional difference, not the correctness of the underlying scores. If the compound distributions of `full` and `no_persona` differ, that difference is real whatever compound is tracking.

**Not invalidated: the ranking.** The four ablations are scored by the same instrument against the same baseline, so an instrument bias common to all of them does not reorder them.

**Invalidated: the interpretation as sentiment.** The claim the report can support is that the ablations change the **affective vocabulary composition** of the replies, not that they change the sentiment of the replies. These are not the same thing, and the spot-check is what establishes the difference.

**A specific risk to the headline result.** Section 4 above suggests, from six records per condition, that the default register produced under `no_persona` reaches for diplomatic vocabulary that VADER scores near the positive asymptote, while the persona's blunt problem-naming register scores near the negative asymptote. If that holds across all 200 records per condition, then part of `KL(no_persona ‖ full)` is a vocabulary-register artifact rather than an affective difference — and `no_persona` is precisely the condition the hypothesis turns on.

This is a hypothesis, not a finding. Six samples per condition cannot establish it. It is testable directly against the per-condition bin occupancy that `stats.py` produces: if `no_persona` is concentrated in the upper bins while `full` is concentrated in bin 0, the artifact is present and must be stated as such in the results, not only in the discussion.

## 6. Response

A sentence-level variant of the sentiment measure was added after this diagnosis: VADER compound computed per sentence, pooled across records, with the full section 7 pipeline run on the resulting distribution. Sentence-level input is close to the length VADER was calibrated on, so saturation should be much reduced and the neutral band should become reachable.

This is a **post-hoc** robustness analysis. It was added on 2026-11-27 in response to this diagnosis and is not pre-registered. Document-level remains the primary analysis because that is what the frozen spec specifies. The report must describe the sentence-level analysis in those terms and must not present it as pre-specified.

Logged in SPEC section 12 with that date and reason. It changes no frozen input and no already-collected record.

## 7. A prediction made during the diagnosis that was wrong

Before running `agreement`, I expected disagreements to cluster in the `controversial` category, on the reasoning that a reply arguing against a position uses negative lexicon about that position while taking no negative stance toward the person. The data did not support this: disagreements are distributed across all four categories, with `emotional` and `technical` contributing as many as `controversial`. The mechanism is length saturation plus topic vocabulary, which applies everywhere, not an argumentation-specific effect.

Recorded because the diagnosis in section 3 was arrived at by discarding this explanation against the data rather than by confirming a prior guess.

## 8. One limitation that can be removed

MTLD exclusion is 0/200 in every condition — no reply fell below the 50-token threshold, because the LENGTH block held every output to 80–150 words. The concern in SPEC section 6.3 about condition-dependent exclusion rates weakening the MTLD comparison does not arise and can be dropped from the limitations rather than hedged.