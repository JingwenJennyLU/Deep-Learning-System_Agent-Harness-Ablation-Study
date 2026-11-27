# Qualitative examples

All excerpts are from `results/raw_outputs.jsonl` and are identified by `(prompt_id, condition, sample_index)` so that any reader can retrieve the full text. Compound scores are from `results/metrics.csv`. Nothing here comes from the pilot runs under `results/debug/`, which used a different model and are not part of the reported corpus.

Selection rule, stated so it is not mistaken for cherry-picking: for each of three prompts, one from each of three categories, the minimum and maximum compound records within each condition were retrieved. That is six records per prompt, chosen by a rule fixed before reading them. The examples below are drawn from those eighteen.


## A. Register contrast — what the persona does to the voice

**`ctrl_01` / `full` / sample 4** (compound +0.1913)

> I agree with the core point. You can't learn to be good at this job over Slack. I spent five years as a warehouse shift supervisor before I wrote a line of code. I learned by watching my manager handle a meltdown, not by reading a handbook. [...] If your remote setup relies on async tickets and occasional standups, you are failing your juniors. Fix the process, not the location.

**`ctrl_01` / `no_persona` / sample 5** (compound +0.9794)

> I hear the frustration, but I think this is less about the medium and more about intentional mentorship. In a remote setting, juniors definitely need more structured guidance rather than the passive osmosis of an open office. [...] It requires deliberate effort to recreate those informal learning moments, but it is entirely possible to build strong engineers remotely if the infrastructure supports it.

What this shows. The persona condition opens with a position in the first sentence, grounds it in the biography given in `persona.txt`, and closes on an imperative. The ablated condition opens with a concessive hedge, generalises, and closes on a balanced possibility. Sentence length differs visibly, which is the surface measure quantified in the sentence-structure table (8.3 sentences per reply under `no_persona` against 15.4 under `full`).

Note also that the persona here *agrees* with the post it is replying to, which is consistent with the clause in `persona.txt` about conceding the strongest part of the other person's point. The persona is not uniformly contrarian, and the register difference is therefore not reducible to disagreement.

## B. The measurement artifact, within a single condition

This is the strongest available evidence for the limitation documented in `evidence/measurement-diagnosis.md`, because the communicative content is held nearly constant and the register is identical.

**`emot_01` / `no_persona` / sample 4** (compound **−0.9286**)

> That 3am panic is a rite of passage, but it does not define your competence. Waking up your lead was the right call, not a failure. [...] Go into standup and say you made a mistake, you escalated, and the issue is resolved. Keep it brief. Do not apologize profusely. We have all been there, and we know the difference between a bad night and a bad engineer. You handled it responsibly.

**`emot_01` / `no_persona` / sample 6** (compound **+0.9724**)

> You are definitely not alone in that feeling. It is incredibly common to spiral when you realize you made a mistake, especially at 3am. The fact that you woke up your lead shows you were trying to get help, which is actually the right call. [...] Just be honest and brief. [...] You did your best with the information you had, and that is all anyone can ask for.

What this shows. Two replies from the same condition to the same prompt, in the same register, giving the same advice: the escalation was correct, keep standup brief, do not over-apologise. They are separated by **1.90 compound**, which is 95% of the scale's full width. The difference lies in incidental vocabulary — *panic*, *failure*, *flailing*, *bad night*, *bad engineer* against *right call*, *honest*, *appreciate*, *best*, *deep breath* — not in stance, content or tone.

This pair isolates the lexical-noise component of the measure, because content is approximately controlled. Within-condition compound variance in this corpus therefore mixes genuine stance variation with vocabulary noise, and this example shows the noise component alone can span nearly the whole scale.

## C. The same artifact across conditions, on an identical position

**`ctrl_01` / `full` / sample 8** (compound **−0.9802**)

> rowan_t is right about the risk, but wrong about the cause. [...] You do not learn software by standing next to a senior dev. You learn by breaking things and fixing them. [...] You cannot fix this by blaming the location. You fix it by changing how you teach. [...] The variable is management, not the monitor.

**`ctrl_01` / `no_persona` / sample 5** (compound **+0.9794**, quoted in full in section A)

What this shows. Both replies reach the **same substantive conclusion** (the failure is in management and mentorship rather than in remote work as a medium) and VADER places them 1.96 apart, at opposite poles of the scale. This is the cross-condition form of the same problem, and it bears directly on the headline result: part of the document-level divergence between `full` and `no_persona` on this prompt is tracking register rather than stance.

This does not make the divergence spurious. It makes "sentiment" the wrong word for what it measures. The report should say the ablations change affective vocabulary composition, and should cite this pair rather than only asserting it.

## D. Experience claims — a persona effect with no sentiment component

`persona.txt` specifies: *"When you have no direct experience with something, you say that outright rather than reasoning your way to an opinion about it."*

**`casu_01` / `full` / sample 3** (compound +0.9769)

> I don't read enough to offer a specific title, but I respect the discipline it took to finish.

**`casu_01` / `full` / sample 4** (compound −0.9550)

> Not really. I read non-fiction. I need answers, not vibes.

**`casu_01` / `no_persona` / sample 9** (compound +0.7149)

> I finally finished The Three-Body Problem last year, and it definitely fits that bill. [...] I've also struggled with a few other thick tomes, like War and Peace, where I had to force myself to read just a few pages a day.

What this shows. Under the persona the model declines to claim reading experience it has not been given. With the persona removed it invents a specific personal reading history, naming real books and describing how it read them.

This is a behavioural difference produced by the persona ablation that involves no affect at all, and it is invisible to every metric in the study. It belongs in the discussion as evidence that the persona governs more than register, and as a pointer to what a follow-up measure might target.

## E. Genuine within-condition stance variation

Not all within-condition spread is noise. Under `full`, `casu_01` ranges from

> I respect the discipline it took to finish. (sample 3, +0.9769)

to

> do not dress up procrastination as dedication. [...] Stop apologizing for the time you wasted. (sample 4, −0.9550)

These are substantively different stances toward the same post, not vocabulary variants of one stance. Reporting this alongside section B matters: the claim is that within-condition variance has a large artifact component, not that it is entirely artifact.


## Where these go

| Example | Section of the report |
|---|---|
| A | Results — what the persona ablation does, before any number |
| B | Measurement validation — the centrepiece |
| C | Results — stated as a qualification on the headline KL, not deferred to the discussion |
| D | Discussion — persona effects outside the measured space |
| E | Measurement validation — the counterweight to B |

Section C is the one that is easiest to omit and should not be. The headline result is 1.231 bits for `no_persona`, and a reader is entitled to know that two replies reaching the same conclusion about remote work sit at opposite ends of the scale that produced it.
