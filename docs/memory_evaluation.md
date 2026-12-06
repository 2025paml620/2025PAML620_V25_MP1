# Task 3(c–d): semantic and episodic memory

## Semantic memory (3c)

**Store.** `src/semantic_memory.py` keeps keyed JSON records:

* fields: `record_id`, `user`, `key`, `value`, `status`
  (active/superseded), `source_turn`, `date`, `superseded_at`;
* writes are atomic;
* an update supersedes the old record instead of deleting it, so its
  history is kept but it is never shown as current;
* a forget deletes the record.

In v2 each active record is also embedded (Gemini, 768-d) into
`memory/semantic_index.npz` (`src/memory_index.py`). Records are ranked by
cosine similarity to the turn's query embedding. A superseded or deleted
record is removed from the index in the same call
(`tests/test_system_v2.py::test_semantic_update_and_forget_remove_vectors_from_the_index`).

**Extraction, event-level** (`python -m src.evaluate_extraction`; rule
extractor `src/fact_extractor.py`, run over all 40 scripted turns):

| Extracted | Correct | False | Planted facts | Found | Precision | Recall | Records from 5 filler turns | Forget detected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 10 | 0 | 10 | 10 | 1.00 | 1.00 | 0 | 1/1 |

Per-turn detail: `results/semantic_extraction_per_turn.csv`. **Caveat:** the
rules were written while looking at this script, so this is an in-sample
score. The held-out NLU set (Task 1, 20/22) is a fairer estimate of
generalisation.

**Persistence and update across sessions.** Run
`factmem_20261205T170000_a91c2e74` (`hybrid_sem`, A and B as separate
processes) ended with exactly the 7 annotated active facts (final-state
precision and recall 7/7, `results/semantic_memory_metrics.csv`):

* `evening` and `hinglish` were superseded by `morning` and `hindi`;
* the WhatsApp contact fact was gone after the restart;
* U01 ("current delivery preference") answered "morning" in every memory
  config.

## Episodic memory (3d)

**Store.** `src/episodic_memory.py` uses a JSONL stream. Each episode has a
timestamp, session, turn, event type, text, an importance score (1–10, rule
based, logged as call_type `importance`) and tags. Retrieval score:

```
score = (w_rec * exp(-age_days / 30) + w_imp * importance/10 + w_rel * relevance) / (w_rec + w_imp + w_rel)
relevance = cosine(query, episode): bag-of-words in v1; Gemini embedding (episodic_index.npz) in v2
```

**Reflection.** At the end of Session A, `create_reflection` writes a
deterministic summary of the most important and most recent episodes. In v2
it is also appended to the stream as a `reflection` episode (importance 7,
with `source:<episode_id>` tags), so it is retrieved like any other memory.

**Weighting comparison** (`python -m src.episodic_weighting`). This replays
the exact retrieval code against the stored stream, using only the episodes
that existed when each probe was asked. Output:
`results/episodic_weighting_comparison.csv`. Results on the v1 hybrid_mem
stream:

| Probe | default (.25/.25/.50) | recency-heavy (.50/.25/.25) | equal (⅓ each) | relevance only |
|---|---|---|---|---|
| E01 damaged item (turn 28) | rank 1 | 1 | 1 | 1 |
| E02 booked slot (turn 31) | no booking episode in stream | – | – | – |
| E03 damaged item (turn 38) | 1 | 1 | 1 | 1 |
| E03 with Session A aged 7 days (what-if) | **1** | **3** | **2** | 1 |

In the real run Sessions A and B were minutes apart, so recency is about 1.0
for every episode and the weightings tie. With Session A aged by 7 days, the
recency-heavy weighting pushes the complaint (importance 9) below two newer
Session B refund questions (importance 8). Relevance-heavy weighting keeps it
first. The default therefore weights relevance at 0.5. The same comparison
runs on the v2 stream (dense relevance) once `evalv2_hybrid_mem_20261205`
completes.

**Write faults found:**

1. v1 stored refund KB questions as importance-8 "refund" episodes, three of
   the four episodes in the stream. v2 stops writing episodes for the
   `kb_question` and `memory_recall` intents.
2. The booking episode is written only after a successful DB write, and the
   ablation blocked writes, so E02 cannot pass in v1. The v2 run allows
   writes on its own DB copy.

**Forget and redaction after restart.**

* v1 `forget_matching` deleted the matching episodes but also wiped the whole
  reflection. As a result, Session B ran without its reflection from turn 29
  onward (`docs/error_analysis.md`, failure 2).
* v2 deletes the matching episodes and their index vectors, rebuilds the
  reflection from the episodes that survive, and adds a `forget_audit`
  episode that does not contain the value.
* `tests/test_system_v2.py::test_reflection_goes_into_the_stream_and_is_redacted_after_forget`
  checks that a new process reads neither the forgotten value nor its
  vector, and that the reflection keeps the unrelated complaint.
* Post-session probe F03 checks the same thing end to end on the v2 run.
