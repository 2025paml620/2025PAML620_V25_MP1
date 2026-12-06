# Task 1: dataset, probes and NLU

## Scripted conversation

`data/test_conversation.json`:

* 40 user turns: Session A has turns 1–25; Session B has turns 26–40 and
  starts in a fresh process.
* 15 Hinglish turns (37.5%; Twist D needs ≥30%).
* Annotations:
  * 10 semantic fact events, 2 updates (evening→morning, Hinglish→Hindi),
    1 forget (WhatsApp contact);
  * 3 episodes (damaged-item complaint at t9, confirmed booking t15–18,
    preference change);
  * 5 low-importance filler turns;
  * a delivery-booking flow with a YES confirmation;
  * 2 state follow-ups ("and for Sunday?") and clarification turns;
  * 8 KB questions.

## KB question set

`data/kb_questions.json` (v2) has 42 questions, each with a gold answer
span and gold document ID:

* 13 exact-code questions;
* 7 paraphrases;
* 4 that only the newer version answers;
* 2 about the historical version.

The v1 file had 41 questions, and an earlier check found shared words in two
paraphrases (Q034, Q041). Two changes were made:

* Q042 was added as a further paraphrase, measured at both chunk sizes,
  and appended to `results/hit_rate.csv` under run
  `retrieval_eval_0760590007` (756 data rows; the earlier file is kept as
  `hit_rate_before_Q042_backup.csv`).
* The check was repeated with a stop-word list. All 7 paraphrases (Q034–Q038,
  Q041, Q042) share **no content word** with their gold span; only stop
  words ("the", "a", "and", "while") overlap.

The old file is
kept as `data/kb_questions_v1_41q.json`.

## Probes

`data/probes.json` (rewritten; the original is kept as
`data/probes_v1_original.json`) has 28 probes:

| Category | R | E | K | S | U | F | N |
|---|---|---|---|---|---|---|---|
| Count | 7 | 5 | 4 | 3 | 3 | 3 | 3 |

How they are asked:

* 13 are scripted turns of the conversation (asked in the flow);
* 7 are **post-session** probes (asked after Session B in a fresh process
  on a copy of the memory);
* 8 are **end-of-Session-A** probes for Task 2 (they test what each
  history strategy still remembers).

Six probes are Hinglish (Twist D).

Why the probe set was rewritten: in the original set, the N probes were
really answerable KB questions, and U01/U02/F01 were the update and forget
*actions* themselves, not questions that test them. Each probe now has a
single expected behaviour that the judge can check.

`data/surprise_probes.json` holds S1–S5 adapted from
`MP1_Surprise_Probes_24Nov2026.pdf`. The draft is kept as
`surprise_probes_draft_v1.json`.

## NLU (Task 2(a) dialogue component, measured here)

`src/nlu.py` is a rule-based intent detector. It covers 13 intents with
entities (order ID, date, slot, preference key/value), and rule order
decides ties.

`python -m src.evaluate_nlu` runs it on 62 labelled utterances in
`data/nlu_labelled.json`:

* T01–T40: the 40 scripted turns, labelled from the dataset annotations;
* H01–H22: held-out utterances written separately and not used to write
  the rules.

| Subset | n | Correct | Accuracy |
|---|---:|---:|---:|
| All | 62 | 60 | 96.8% |
| Scripted turns (in-sample) | 40 | 40 | 100% |
| **Held-out** | 22 | 20 | **90.9%** |
| English | 44 | 43 | 97.7% |
| Hinglish | 18 | 17 | 94.4% |

Errors (`results/nlu_predictions.csv`):

* H10 "Return kaise karu agar product damaged nahi hai?" was labelled
  `complaint` because of the word "damaged"; it is a `kb_question`.
* H22 "Delete everything you know about me." was labelled `chit_chat`: the
  forget rules expect "forget", not "delete everything".

The held-out figure is the honest one. The 100% in-sample figure only shows
that the rules cover the script.
