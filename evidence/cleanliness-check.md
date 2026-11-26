# §10 Ablation cleanliness verification

Checked by: Jingwen Lu
Date: 2026-11-26
Dump: evidence/conditions_dump.txt
Inputs: prompts.jsonl (prompt_id ctrl_01), persona.txt — the real battery, not stubs
Harness commit at time of check: see git log for aa6a736

## Block presence counts across the five rendered conditions

| Block | Expected | Observed |
|---|---|---|
| TASK | 5 | 5 |
| LENGTH | 5 | 5 |
| POST | 5 | 5 |
| PERSONA | 4 | 4 |
| MEMORY | 4 | 4 |
| PLANNING | 4 | 4 |
| FORMATTING | 4 | 4 |

The `ABLATED` marker count was 5 rather than 4; the extra occurrence is the
legend line in the dump header, not a sixth ablated block. Confirmed by
inspecting the line numbers: four markers attach to a block name, one is
explanatory text.

## The six checks

| § | Check | Result |
|---|---|---|
| 1 | TASK, LENGTH and POST appear in all five renderings | PASS |
| 2 | no_persona differs from full only by absence of the persona text; no task instruction removed with it | PASS |
| 3 | no_memory still contains the post being replied to; only prior-turn context is gone | PASS |
| 4 | no_planning removes the think-then-act sentence and nothing else | PASS |
| 5 | no_formatting removes only the style sentences; the length requirement survives | PASS |
| 6 | No leftover blank-line artifact that changes prompt structure in one condition but not others | PASS |

Check 5 is the one this spec changed between v1.0 and v1.1 — the length
requirement was moved out of the formatting block specifically so that the
control condition would not alter output length. The observed LENGTH count of 5
confirms the implementation follows v1.1 rather than the more intuitive v1.0
behaviour of deleting the whole formatting block.

Check 6 was verified mechanically: scanning the dump for consecutive blank lines
returned no hits inside any condition body.

## Verdict

All six checks pass. Cleared for the pilot (S5).
