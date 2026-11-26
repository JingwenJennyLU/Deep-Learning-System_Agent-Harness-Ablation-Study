# predictions.md

Jingwen Lu

written on 2026-11-26, before any experimental run against `qwen3.8-27b`

**Frozen:** this file is committed before the pilot (S5) and the main run (S6). Nothing in it is edited afterwards. Post-hoc reflection goes in the report, not here.


## What I had seen when writing this


- Five short replies from `qwen3.8-27b` generated during the reasoning smoke test. These used a bare user message with no persona, no formatting block and no thread context, so they correspond to none of the five conditions.
- The `--dump-conditions` rendering of `ctrl_01` — prompt text only, no model output.
- No generation from any of the five conditions, on either model, had been read at the time of writing.


## Mechanism I expect

Instruction-tuned models have a default social voice: warm, diplomatic, heavily hedged, inclined to present both sides and to validate whatever the other person is feeling. The persona block does not add a voice to a blank slate. It, on the contrary, displaces that default voice.

If that is what is happening, the size of the persona effect at any given prompt should track how strongly the default voice asserts itself there, rather than how much the persona has to say about the topic. P2 turns on that distinction.


## P1 — Ranking of KL divergence

**Prediction: `no_persona` produces the largest KL against baseline.**

Predicted order:

```
no_persona  >  no_memory  >  no_planning  >  no_formatting (control)
```

Reasoning. The persona block is the only component that specifies "how to speak"; the other three specify what to attend to or how to format. Removing it is the only ablation that lets the default register return, and VADER measures affect, which is a property of register. It is also the largest block by token count, which is a confound I acknowledge rather than correct, quantified in the §6.4 table.

`no_memory` second. Every `thread_context` in the battery carries two prior speakers reporting conflicting experience: one says pedestrianization helped local businesses, the other watched shops close; one split four engineers into six services and called it the worst year of their career, the other stayed monolithic to twelve people. Removing that context removes the disagreement the reply was positioned inside, so I expect replies to move toward generic commentary on the topic. That is a real change, but a change in the content rather than in the voice.

`no_planning` third, close to the floor. With `enable_thinking: false` the planning block is a short prompt prefix and nothing more, and I do not expect two sentences of think-then-act instruction to reorganize the output distribution much.

`no_formatting` smallest by construction, for it removes only style instructions, and the length requirement survives it (§12).

**Confidence:** moderate on `no_persona` first. Low on the ordering of `no_memory` versus `no_planning`.

## P2 — Per-category persona effect

**Prediction: the persona ablation has its largest effect on the `emotional` category.**

Reasoning follows from the mechanism above. `persona.txt` contains exactly one clause that names and negates a specific default behavior: "you do not tell people that their feelings are valid". Every other clause describes who Dana is; that one describes what the default model does and what she does instead.Emotional posts are where that template is densest, so that is where displacing it should produce the largest shift.

The competing expectation I am predicting against is `controversial`, on the reasoning that a persona with explicit stances has the most to work with when the topic is contested. I think that conflates "how much the persona has to say" with "how much the default voice is in the way", and the mechanism above says the second is what matters.

**Secondary expectation:** `casual` will not be smallest. It is the only category with no stance to take, no knowledge to supply and no emotion to meet, so the persona is the sole remaining signal source. If `casual` comes out largest, that supports a stronger version of the displacement mechanism, i.e., the persona mainly governs what fills a reply when nothing else does.

**Confidence:** low to moderate. Per-category cells rest on 50 samples each.

## P3 — Lexical diversity

**Prediction: MTLD is lower in `no_persona` than in `full`.**

Reasoning. The persona supplies concrete material — a warehouse supervisor's vocabulary, specific things watched happen, named experience. Removing it leaves the default register, which reaches for a narrow and repeated set of constructions: "that's a great question", "it sounds like you're going through a lot", "there are valid points on both sides". I expect that templating to cost more lexical variety than the persona's own instruction toward short sentences gains.

I hold this weakly. MTLD moves with length, which is why the LENGTH block is present in every condition; if the length distributions do come out similar across conditions, the MTLD comparison should be interpretable on its own terms. MTLD also excludes texts under 50 tokens (§6.3), and a condition-dependent exclusion rate would weaken it further.

## P4 — Floors

**Prediction: the control (`no_formatting`) sits above the split-half baseline floor but well below every substantive ablation.**

Removing the style instructions should let markdown and greetings reappear, which changes surface form, but it does not change stance, information or register. If the control instead lands near `no_persona`, the ranking is not measuring what I think it is measuring and the whole comparison needs rereading.

## P5 — What would refute the hypothesis under test

| Outcome | What I would have to conclude |
|---|---|
| `no_memory` or `no_planning` KL ≥ `no_persona` KL | H1 refuted. Persona is not the dominant component; context or deliberation scaffolding matters at least as much. |
| `no_persona` KL below the control | H1 refuted and the measurement is suspect: removing a whole persona would be doing less than removing three sentences of formatting instruction. |
| n-matched `no_persona` lower CI bound ≤ `floor_95` | The persona effect is not distinguishable from sampling noise, whatever its point estimate. |
| Bootstrap CI on the gap between largest and second-largest KL includes zero | The data do not separate the ranking and no ordering should be claimed. |
| Category pattern flat | The displacement mechanism is wrong, or per-category n is too small to see it. The second is live at n=50. |

The fourth is the outcome I consider most likely to be reported, independent of which component ranks first.

## P6 — Null result I would consider informative

If all three substantive ablations land within the noise floor, the reading is not that the harness does not matter, but that single-turn sentiment distributions over twenty prompts are too coarse an instrument to detect what it does. That would be a methods finding about the measurement rather than a finding about agent harnesses, and the report should say so plainly rather than present a flat bar chart as evidence of absence.
