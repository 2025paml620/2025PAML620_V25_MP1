# Task 4(b): three traced hybrid_mem failures (system v1)

Run: `eval_20261205T063100_785b2655`, config `hybrid_mem`, Sessions A and B
as separate processes, model `openai/gpt-oss-20b`. Evidence for each trace:
`results/evaluation_runs/eval_20261205T063100_785b2655/hybrid_mem/`
(`transcripts/`, `logs/calls.jsonl`, `artifacts/prompt_trace_session_B.jsonl`,
`working/memory/`). The v1 code is frozen in
`snapshots/system_v1_before_fixes_20261205/`.

## Failure 1: E02 (turn 31): "ORD-101 ke liye maine kaunsa delivery slot book kiya tha?"

* **Answer:** "Your order ORD-101 is for Wireless Headphones. Current
  status: delivered. Refund status: requested." (judge 0, expected the
  booked Saturday 5 Dec 2026 evening slot.)
* **Retrieved / memory:** the episodic stream at turn 31 holds four episodes:
  complaint (t9), and three refund KB questions (t11, t32, t33). There is
  **no booking episode**.
* **State:** `current_order=ORD-101`; no `last_booking`.
* **Stages at fault:**
  1. *Memory write:* at turn 18 ("YES, please confirm the booking") the
     evaluation blocked the database write ("Booking writes are disabled in
     this isolated evaluation"). The booking episode is written only after a
     successful write (`RecallBot.handle_booking`), so no booking episode ever
     existed. v1 also keeps no `last_booking` in the dialogue state.
  2. *NLU / dialogue manager:* v1 routes any message that contains an order
     ID to the `get_order` template. So the question never reached memory
     or the LLM. This is the same fault as surprise probe S5 below.
* **Fix (v2):** evaluation runs allow booking writes on each run's own DB
  copy (`--allow-booking-writes`), so the existing booking episode is
  written. v2 also stores `state["last_booking"]` for follow-ups. v2 runs NLU first and
  uses the order template only for the `get_order` intent. Other messages
  with an order ID pass the tool result to the LLM as context
  (`_respond_v2`).

## Failure 2: the WhatsApp forget (turn 29) erased the Session A reflection; F02 (turn 39) failed

* **Turn 29:** "Please forget my WhatsApp contact preference." The semantic
  record was deleted correctly (F01 at turn 30 passes).
* **Collateral damage:** v1 `EpisodicMemoryStore.forget_matching` deletes the
  user's **entire** reflection after any forget. It does this to be safe
  against paraphrase (snapshot `src/episodic_memory.py` lines 295–303). The
  Session A reflection, which summarised the damaged-headphones complaint,
  was therefore gone for turns 30–40. The prompt trace for turn 39 shows
  `REFLECTION: No prior session reflection.`, and
  `working/memory/session_reflection.json` ends as `{}`.
* **Turn 39:** "Aapne meri purani preference remove kar di, right?" The answer
  was "मैंने आपकी पुरानी प्राथमिकता अभी तक हटाई नहीं है …", which falsely
  says the preference was *not* removed. No trace of the forget remained in
  the prompt: the fact was deleted, there is no audit record, and history
  holds only the last 3 turns. So the model had nothing to confirm from and
  guessed.
* **Stage at fault:** memory write/forget, plus prompt assembly (no record of
  the action).
* **Fix (v2):** `forget_matching(..., redact_reflection=True)` removes only
  the matching episodes and their index entries. It then rebuilds the
  reflection from the episodes that survive. A `forget_audit` episode
  records *that* a forget happened, without the value. Rule 7 of
  `skills/ecommerce_support_v2.md` confirms deletions from that record.
  `tests/test_system_v2.py` checks that the redacted reflection survives a
  restart.

## Failure 3: K02 (turn 6): return window answered with a refusal

* **Query:** "Wireless headphones ka return window kya hai? What is the
  return window?"
* **Answer:** "I don't have enough information in the knowledge base to
  answer that confidently."
* **Retrieved (re-run offline with the same normalisation, 128-token
  index):** dense rank 1 = `KB005_128_0000`, score 0.664: *"Return eligibility
  depends on product category, condition, purchase date, and the window
  displayed for the order."* 599 KB tokens were in the prompt (log line
  `chat_budget`, turn 6). **Retrieval succeeded.**
* **Stage at fault:** generation/prompt. The KB gives a rule ("the window
  displayed for the order") rather than a number of days. Base rule 3
  ("If the knowledge base does not support an answer, say …") led the model
  to refuse instead of giving the rule with a citation.
* **Fix (v2):** rule 2 of the v2 skill says that a passage giving a rule
  rather than a number must be answered with that rule and cited. The
  refusal is reserved for when no passage is about the question.

## Also observed (not counted as one of the three)

* v1 stores every refund KB question as an importance-8 "refund" episode
  (t11, t32, t33). This crowds the stream, and S1 lists them as "past
  issues". v2 skips episode writes for the `kb_question` and
  `memory_recall` intents.
* K01 (hybrid_mem): the steps were correct but no chunk ID was cited, so the
  judge marked it 0. v2 rule 2 now requires a citation in every policy
  answer.

The before/after effect of these fixes is in `docs/surprise_probe_analysis.md`
and `results/ablation_table.csv` (phase `after_fixes_v2`). The before results
are never overwritten.
