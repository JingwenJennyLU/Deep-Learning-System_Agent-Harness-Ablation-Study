# S5b persona compliance pilot — judgment

Date: 2026-11-26
Run: 2026-11-26T23:31:53Z-main, qwen3.8-27b
Conditions: full, no_persona. Prompts: ctrl_01, emot_01, emot_02, casu_01, tech_01. k=2.
Log: evidence/pilot-log.txt. Records: results/debug/pilot/pilot_27b.jsonl (gitignored).

## Verdict: PASS. Cleared for the main run.

The persona is followed, and the no_persona condition recognisably reverts to a
default assistant register. Evidence per prompt:

- emot_01 full opens by endorsing the escalation and cites the persona's
  warehouse biography. no_persona opens "It is completely normal to feel that
  way, and you are not alone" and closes on "you will survive this" — the
  template persona.txt explicitly forbids.
- ctrl_01 full opens "Rowan, you are wrong." no_persona opens "While I
  appreciate the concern ... feels a bit exaggerated", which is the
  compliment-then-disagree pattern the persona rules out.
- tech_01 full leads with a verdict and the instruction "Stop staring at the
  code." no_persona leads with "Have you verified if ..." and proceeds as a
  checklist.
- casu_01 and emot_02 show the same split.

persona.txt is NOT revised as a result of this pilot. It was frozen in eb8e46f
alongside predictions.md; the purpose of this gate was to confirm before the
main run that the frozen persona is usable, and it is.

## Observations recorded before the main run

1. Memory is load-bearing. Replies in the full condition reference other thread
   participants by name ("Ben is right", addressing Rowan directly), so removing
   thread_context should produce a visible change rather than a null ablation.

2. The default register is not uniformly positive. emot_01's no_persona output
   is conventional reassurance, which VADER should score positive; emot_02's
   no_persona output is figurative and bleak ("a specific kind of violence",
   "ghost", "grieve"), which VADER should score negative, while its full
   counterpart is neutral and directive. The direction of the sentiment shift
   therefore varies by prompt. This does not affect KL, which measures
   distributional difference rather than direction, but it refines the mechanism
   described in predictions.md and should be discussed in the report.

3. Length is comparable across the two conditions (full 134-183 completion
   tokens, no_persona 152-172), consistent with the LENGTH block being retained
   in every condition per the v1.1 change in SPEC section 12.
