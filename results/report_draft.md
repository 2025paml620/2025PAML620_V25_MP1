# Mini Project 1 report draft — RecallBot V25

**Student:** Shubhra Shrivastava  
**Variant:** V25 — e-commerce orders and returns, Twist D (Hinglish)  
**Status:** evidence-backed draft; incomplete evaluation sections are marked.

## 1. Dataset and probes

`data/test_conversation.json` has 40 user turns split into Session A (1–25)
and Session B (26–40), with Session B specifying a fresh-process restart.
Fifteen turns are explicitly tagged Hinglish (37.5%). The annotations include
10 fact records, two updates, a forget request, three episodes (importance
7–9), five low-importance turns, two state follow-ups, clarifications, one
confirmed-booking step, and eight KB-question turns across both sessions.
The test conversation includes the confirmation utterance but no new booking
was executed during this audit.

`data/kb_questions.json` has 41 questions, each with a gold answer span and
document ID; 13 are marked exact-code, six paraphrase, and four current/new
version questions. Four of the six paraphrases have no substantive token overlap
with their gold answer spans; Q034 and Q041 share ?query? and ?retrieval?
with their gold span. The assignment threshold of five is currently missed. `data/probes.json` has 14 regular R/U/F/E/K/N/S probes,
including Twist D examples. `data/surprise_probes.json` contains adapted S1–S5
cases. Surprise probes have not been executed; no result is claimed.

## 2(a). Architecture, NLU, state, and procedural memory

`RecallBot.respond` routes memory actions (`handle_memory`), episodes
(`record_episode`), booking (`handle_booking`), order lookup
(`handle_order_lookup`), then generation (`generate_answer`). Generation
normalizes Hinglish via `normalize_query`, calls `HybridRetriever.search`,
retrieves semantic and episodic memory, builds the prompt with `_build_prompt`,
budgets it with `TokenBudget`, and calls Groq. State fields are `last_order_id`
and `pending_booking` (`order_id`, `delivery_date`, `time_slot`). A new
versioned procedural file, `skills/ecommerce_support_v1.md`, is loaded at
startup and inserted in the prompt.

The persona is a helpful e-commerce orders and returns assistant for English
and Hinglish users. Current NLU is deterministic: phrase replacements and
regex/string checks in `normalize_query`, `handle_memory`, `handle_booking`,
and `handle_order_lookup`. An offline check of `extract_facts` plus
`extract_forget_action` against all 40 dataset user turns gives 75.0% binary
fact/forget-action accuracy (30/40), 100% precision (1/1 predicted positive),
and 9.1% recall (1/11 annotated positive turns). The annotations define ten
fact-source turns and one forget turn. This is a narrow fact/forget detector
measure, not overall intent-classification accuracy; the low recall shows
that current patterns miss most annotated formulations. Exact event matching
for the seven annotated facts in extractor-supported categories gives 1/1
precision and 1/7 (14.3%) recall. Delivery instruction, currency, and
comparison-priority facts are outside the extractor's declared categories and
are excluded from that event-level score. The prompt specifies scope, evidence/citation behavior, uncertainty,
memory use, and booking safeguards. Output is concise natural language with
source citations; there is no fixed JSON output schema. For unsupported KB
questions, the prompt's fallback is: "I don't have enough information in the
knowledge base to answer that confidently." Generation settings are
temperature 0.3, `reasoning_effort="low"`, hidden reasoning format, and 700
max completion tokens. A controlled comparison of full history, trim k=3, and
rolling summary + last 2 turns has not been run.

## 2(b). Short-term memory

The active implementation retains the last three exchanges in
`RecallBot.history`, then uses token-budget trimming if needed. No measured
token-per-turn comparison or first-loss turn is claimed. Existing conversation
transcripts are incomplete Session A attempts, not a controlled comparison.

## 3(a–b). Chunking and retrieval

The loader uses `cl100k_base` and 15% overlap. Gemini `gemini-embedding-001`
produces 768-dimensional embeddings. Existing indexes contain 90 chunks at
128 tokens and 30 at 512 tokens; metadata files accompany each index. The
custom BM25 and RRF implementations are in `src/bm25.py` and `src/rrf.py`.
The genuine `results/hit_rate.csv` contains 738 rows: Q001–Q040 were measured
under `retrieval_eval_f618b24916`, and Q041 was measured at both chunk sizes
under `retrieval_eval_c0e8e8028c`. Together they cover all 41 questions, all
three retrieval methods, both chunk sizes, and @1/@3/@5.

| Chunk | Method | All @1 | All @3 | All @5 | Exact-code @1 | Paraphrase @1 |
|---:|---|---:|---:|---:|---:|---:|
| 128 | Dense | 0.854 | 0.951 | 0.951 | 1.000 | 0.500 |
| 128 | BM25 | 0.732 | 0.902 | 0.902 | 0.923 | 0.167 |
| 128 | Hybrid | 0.854 | 0.951 | 0.951 | 1.000 | 0.500 |
| 512 | Dense | 0.780 | 0.878 | 0.927 | 0.923 | 0.333 |
| 512 | BM25 | 0.756 | 0.878 | 0.927 | 1.000 | 0.000 |
| 512 | Hybrid | 0.780 | 0.902 | 0.927 | 1.000 | 0.167 |

The paraphrase subset is only six questions; rates are descriptive, not
stable estimates. Ranked-result snapshots were not saved in the CSV, so a
specific fixed/unresolved ranking failure cannot be reconstructed from this
artifact alone. CS4 worked-example evidence was not found in the project.

Full exact-code and paraphrase @1/@3/@5 values are in
`results/retrieval_summary.csv`:

| Chunk | Method | Exact-code @1/@3/@5 | Paraphrase @1/@3/@5 |
|---:|---|---|---|
| 128 | Dense | 1.000 / 1.000 / 1.000 | 0.500 / 0.667 / 0.667 |
| 128 | BM25 | 0.923 / 1.000 / 1.000 | 0.167 / 0.333 / 0.333 |
| 128 | Hybrid | 1.000 / 1.000 / 1.000 | 0.500 / 0.667 / 0.667 |
| 512 | Dense | 0.923 / 1.000 / 1.000 | 0.333 / 0.333 / 0.500 |
| 512 | BM25 | 1.000 / 1.000 / 1.000 | 0.000 / 0.333 / 0.500 |
| 512 | Hybrid | 1.000 / 1.000 / 1.000 | 0.167 / 0.500 / 0.500 |

## 3(c–d). Long-term memory

Semantic records are stored in `memory/semantic_memory.json` with key/value,
source, and status fields; episodic records and reflection are stored in
`memory/episodic_memory.jsonl` and `memory/session_reflection.json`. Semantic
retrieval is key/value matching; episodic relevance uses token overlap with
recency and importance. Tests cover updates, forget persistence, reflection, and separate-process
memory reload. The completed isolated run
`factmem_20261205T170000_a91c2e74` ran Session A and Session B as separate
processes. Its final isolated semantic snapshot has seven active records; all
seven match the annotated active facts after mapping
`preferred_payment_method` to the stored `payment_preference` key. Final
snapshot precision and recall are both 7/7 (1.000); the superseded values
`hinglish` and `evening` are inactive, and the forgotten WhatsApp fact is
absent after restart. These final-state metrics are in
`results/semantic_memory_metrics.csv`; they are not event-level extraction
precision/recall. The run is `hybrid_sem`, so it does not prove episodic
reflection use or the episodic recall probe. No paired episodic-weight
comparison or episodic/reflection forget-redaction verification is available.

## 3(e–f). Context and Twist D

The context budget is 4096 total, reserves 700 output tokens and 64 overhead,
and therefore allows 3332 estimated input tokens. `o200k_harmony` counts the
rendered prompt, which includes instructions, runtime skill, user ID, memories,
reflection, retrieved chunks, history, and current message. Trimming order is
reflection, oldest history, lower-ranked semantic/episodic memories,
lower-ranked KB chunks, then any remaining optional history/memory/evidence;
the current user message and core prompt remain required. Oversized core
prompts return a short fallback without a Groq request. These behaviors have
focused unit coverage, including JSONL preflight logging.

The 128-token hybrid path was exercised with the dataset's Hinglish refund
question. `normalize_query` rewrote it to an English retrieval query; actual
dense, custom BM25, and RRF rankings are recorded in
`results/twist_d_retrieval.md` under log ID `gemini_query_b076be1b`. KB004 was
ranked first by hybrid RRF; older KB003 appeared below it.

Using `o200k_harmony`, the 15 code-mixed user turns average 15.00 tokens;
hand-written English glosses average 10.13 tokens (48.0% lower for the glosses
in this sample). The CSV contains all pairs and token counts. Gloss wording
was manually chosen, so this is descriptive and not a general language-cost
estimate. No measured per-component context assembly for a real Session B
turn is available; the full Twist D probe set has not been evaluated.

## 4. Evaluation

`src/isolated_evaluation.py` now runs `no_rag`, `hybrid`, `hybrid_sem`, and
`hybrid_mem` with the same model and generation settings. It copies the source
database and memory per configuration, preserves immutable source snapshots,
uses separate Session A/B processes, blocks `book_slot`, and writes append-only
JSONL calls/transcripts under a unique evaluation run ID. It stops on provider
errors and can resume the same run without replaying successful turns.

Conditions are: `no_rag` (no KB or long-term memory retrieval), `hybrid` (KB
retrieval), `hybrid_sem` (KB plus semantic memory), and `hybrid_mem` (KB plus
semantic and episodic memory/reflection). All keep the same order lookup,
three-exchange short-term history, 4096-token budget, 700-token completion
allowance, temperature, and model. The comparison therefore measures evidence
added to the response path, with booking writes disabled in every condition.

The partial run ID is `eval_20261205T063100_785b2655`, using
`openai/gpt-oss-20b`. `no_rag` Session A completed turns 1?18; a Groq HTTP 429
quota error stopped at turn 19. Turn 18's confirmed booking request was
intercepted by the booking guard. The source and working database copies both
contain four pre-existing booking rows; the count remained four. No booking
row was added. Run-specific calls, transcripts, `probe_results.csv`, and the
summary are in `results/evaluation_runs/eval_20261205T063100_785b2655/`. The
summary marks unrun conditions and probes as incomplete; it does not assign
accuracy.

The separate completed run `factmem_20261205T170000_a91c2e74` covers only
`hybrid_sem`: Sessions A and B completed 40/40 turns, with 31 successful Groq
calls and 46,745 actual tokens (43,765 input; 2,980 output). Booking writes
were disabled. Its manifest status is `sessions_complete`; its historical
`last_exit_code: 1` records an earlier pause and is intentionally unchanged.
This run is evidence for that configuration only and is not a four-condition
comparison.

Probe audit: this run snapshot contains 56 rows (14 probes × four
configurations). Only `no_rag` has completed outputs: U has one executed probe
(U02), K has two (K01/K02), and R, F, E, N, and S have none. Those three rows
have execution status `ok`, but `manual_pass_rating` is blank; `ok` means an
output was recorded and is not an accuracy judgment. Every probe row for the
other three configurations is `not_run`. No category pass rate is reported.

For the 18 completed no_rag turns, 12 provider chat calls reported actual
usage: 8,894 input tokens, 910 output tokens, 9,804 total; mean actual input
was 741.17 tokens, mean estimated input was 670.17, and median latency was
469.83 ms. These are partial Session A measurements only. Historical logs
also contain Gemini 429/503 and a model-not-found error. No four-condition
comparison, 15-reply CS1 ratings, judge agreement, or executed S1–S5 results
are available yet. The three recorded probe outputs are unscored and the
other 53 probe rows remain unrun.

Offline NLU and retrieval audit (2026-12-05): fact/forget extraction was
applied locally to the 40 labelled user turns; it made no provider calls or
data writes. The measured binary accuracy is 30/40 (75.0%), with 1 true
positive, 0 false positives, 10 false negatives, and 29 true negatives.
Retrieval aggregates were independently recomputed from the 738 rows in
`results/hit_rate.csv`; all 54 rows in `results/retrieval_summary.csv` match
their hit counts, denominators, and six-decimal rates. The derived
`results/retrieval_comparison.csv` is independently aggregated from the raw
rows and adds a new-version-only subset. The two retrieval source run IDs are
documented in `docs/retrieval_analysis.md`.

## 5. Cost and scale

The provided CS3 model-price table was not present in the available project
files. The repository contains only `MiniProject-1.pdf` and
`MP1_Surprise_Probes_24Nov2026.pdf`; it has no CS3 handout, spreadsheet, or
pricing rows. Model input/output and cached-input prices, cache eligibility
threshold, and therefore trim/hybrid_mem monthly costs and cache savings are
missing. No external price has been substituted. The partial no_rag usage
above is insufficient for a monthly projection; the isolated runner will
populate monthly token inputs only after both 40-turn sessions complete. For 5,000 daily users,
one 40-turn conversation per day, and 30 days, the workload is 6,000,000
turns/month. If mean uncached input/output tokens are `I`/`O` and CS3 prices
per million are `p_in`/`p_out`, monthly cost is
`6 * (I*p_in + O*p_out)`; caching requires the measured cacheable-prefix
tokens and CS3 cached-input price. No fixed-prefix cache threshold is evidenced.

The actual 128-token KB index has 90 vectors and 512-token index has 30.
The application does not currently embed semantic/episodic memories in a
vector index. As a planning-only assumption, 7 active semantic facts per each
of 5,000 users plus 3 episodes per daily conversation over 365 days gives
5,510,090 vectors including the 90-chunk KB. At 768 float32 dimensions, the
flat vector payload is about 16.93 GB (15.76 GiB). For HNSW M=16, 2M
level-zero neighbor IDs at 4 bytes each add about 0.71 GB, before upper-layer,
allocator, and metadata overhead. This is a sizing estimate, not a measured
index. The HNSW benchmark could not run on this machine. Building `hnswlib`
failed because Microsoft Visual C++ 14.0 or newer is unavailable; the
prebuilt `usearch` wheel installed, but Windows Application Control blocked
its compiled DLL at import. No HNSW latency/recall measurement or M/ef_search
recommendation is claimed. The blocked attempt is recorded at
`results/vector_benchmarks/vector_bench_20261205T063743_f7ceca96/status.json`.
`src/benchmark_vector_index.py` is prepared to compare flat and HNSW on 100,000
vectors and select M/ef_search from measured recall/latency once the HNSW
runtime is available; it does not change the bot's core retriever.

## 6. Deliverables and verification

The repository contains the architecture diagram in README, versioned skill,
dataset/probes, retrieval measurements, isolated-run framework, and this report draft.
README setup and commands are documented. Assignment evidence still missing:
the controlled full-history/trim-k=3/summary comparison and first-loss turn
(2b); CS4 worked-example verification plus ranked fixed/unresolved retrieval
failures (3b); clean-run memory precision/recall, forget/index/reflection
redaction after restart, episodic-weight comparison, and Session A reflection
use in Session B (3c–d); measured Session B context assembly and full Twist D
probe results (3e–f); completed/resumed four-configuration evaluation,
category accuracy, 15 Session B rubric ratings per configuration, judge
agreement if applicable, three traced hybrid_mem failures, and S1–S5 results
(4); CS3 pricing/cache evidence and monthly costs, and measured flat/HNSW
latency/recall with a recommendation (5). The offline NLU check and retrieval
consistency audit are reported above. After the isolated runner and config-mode tests were added,
`python -m pytest -q` most recently completed with **88 passed, 1 skipped**
before this documentation-only update. The test runner redirects call logging
to temporary storage. The project database and persistent memory files were
not changed while preparing these derived documentation and CSV files.
