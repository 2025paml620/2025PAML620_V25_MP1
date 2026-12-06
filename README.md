# RecallBot V25 — Mini Project 1

Student: Shubhra Shrivastava  
Domain: e-commerce orders and returns  
Twist D: Hinglish/code-mixed input  
Short-term context: last 3 exchanges  
Context window: 4096 tokens (700 response, 64 overhead, 3332 input)

## Setup

Use Python 3.12. Install the dependencies with:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For a fresh clone, create a local `.env` file with `GROQ_API_KEY`,
`GEMINI_API_KEY`, and `GROQ_MODEL=openai/gpt-oss-20b`. Keep credentials
private. The existing project already has a local `.env`; preserve it and do
not replace or share it. The checked-in assignment materials do not include
CS3 pricing data.

## Run the application and initialize a fresh database

Start the interactive chatbot with:

```powershell
python -m src.chatbot --user-id customer_001 --session A
```

For a clean disposable checkout only, initialize and seed a fresh SQLite
database with:

```powershell
python -m src.database
```

That command writes sample rows. Do not run it against the preserved project
database. The existing project already has `data/`, prebuilt indexes under
`index/`, and a SQLite database under `db/`. Rebuilding embeddings can make
Gemini requests; use the retrieval evaluation instructions below and check
provider approval before doing so.

## Main components

```mermaid
flowchart TD
    U[User message] --> R[RecallBot.respond]
    R --> NLU[nlu.detect_intent: 13 intents + entities]
    NLU --> DM[dialogue manager: _respond_v2 / v1 routing]
    DM --> MEM[handle_memory: extract_facts / forget]
    DM --> BK[handle_booking: slot filling, YES/NO confirmation]
    BK --> T2[(tool book_slot: SQLite write)]
    DM --> T1[(tool get_order: SQLite read)]
    DM --> G[generate_answer]
    G --> N[normalize_query]
    N --> H[HybridRetriever.search]
    H --> D[DenseRetriever: Gemini 768-d]
    H --> BM[own BM25]
    H --> F[own reciprocal_rank_fusion k=60]
    G --> SM[SemanticMemoryStore.rank_facts]
    G --> EM[EpisodicMemoryStore.retrieve + reflection]
    SM --> VI[(MemoryVectorIndex .npz)]
    EM --> VI
    G --> P[_build_prompt: skill, state, tool result, KB, memory, history]
    P --> TB[TokenBudget: 4096 - 700 - 64 = 3332]
    TB --> C[Groq openai/gpt-oss-20b]
    C --> L[(logs/calls.jsonl)]
```

* **Chat model:** Groq `openai/gpt-oss-20b`, used for every configuration.
* **Embeddings:** Gemini `gemini-embedding-001`, 768 dimensions.
* **KB chunks:** `cl100k_base` tokens, 128- and 512-token indexes with 15%
  overlap.
* **Prompt budget:** counted with `o200k_harmony`.
* **System versions** (env `RECALLBOT_SYSTEM_VERSION` or `--system-version`):
  * `v1` is the system as first evaluated, frozen in
    `snapshots/system_v1_before_fixes_20261205/` (with `SHA256SUMS.txt`).
  * `v2` adds the Task 4(b)/(c) fixes:
    * NLU-first routing;
    * dialogue state in the prompt;
    * `forget_audit` episodes and reflection redaction instead of deletion;
    * reflection stored in the episodic stream;
    * an external vector index for semantic and episodic memory;
    * the `skills/ecommerce_support_v2.md` workflow.

  A test checks that the v1 prompt stays byte-identical to the snapshot.

## Reproduction commands

All commands run from the project root with the project virtualenv.
Provider keys come from `.env` (`GROQ_API_KEY`, `GEMINI_API_KEY`).

**Tests.** Logs go to a temporary folder, so `logs/calls.jsonl` is not
touched:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\tests\run_tests_isolated.ps1
```

**Offline evaluations** (no chat calls):

```powershell
python -m src.evaluate_nlu              # Task 1: intent accuracy on 62 labelled utterances
python -m src.evaluate_extraction       # Task 3(c): semantic extraction precision/recall
python -m src.retrieval_diagnostics     # Task 3(b), Twist D: ranked lists (Gemini embeddings)
python -m src.evaluate_retrieval        # hit@1/3/5, appends only missing pairs
python -m src.benchmark_vector_index    # Task 5(b): flat vs own HNSW, 100k x 768
```

**Conversation evaluation.** Each config and session runs in its own
process on copies of the DB and memory under
`results/evaluation_runs/<run>/`. Runs are resumable: finished turns are
skipped.

```powershell
# Task 4(a) ablation, system v1 (booking writes blocked)
python -m src.isolated_evaluation --configs no_rag,hybrid,hybrid_sem,hybrid_mem
# Task 4(c) after the fixes: system v2, writes go to the run's own DB copy
python -m src.isolated_evaluation --run-id evalv2_hybrid_mem_20261205 --configs hybrid_mem --system-version v2 --allow-booking-writes
# Task 2 history strategies (Session A only)
python -m src.isolated_evaluation --run-id task2_strategies_20261205 --configs full,trim,summary --system-version v2 --allow-booking-writes
python -m src.isolated_evaluation --resume-run-id <run_id>
```

**Probes.** These run on a copy of a finished run:
* `surprise`: Session C, S1–S5, one process per probe;
* `post_session`: the R/U/F/E/N probes asked after Session B;
* `session_a_end`: the Task 2 probes asked at the end of Session A.

```powershell
python -m src.probe_runner --run-id <run> --config hybrid_mem --suite surprise --label before
```

**Unattended queue.** `src.llm_queue` runs these jobs in order. It waits
out the Groq free-tier daily token quota (HTTP 429) and resumes. Status is
written to `results/llm_queue_status_<plan>.json`.

```powershell
python -m src.llm_queue --plan before_fixes
python -m src.llm_queue --plan after_fixes --wait-for before_fixes
```

**Results tables.** One command does four things:
* it copies the run logs into `logs/calls.jsonl` (append-only, never edits
  a line);
* it judges probes and Session B replies with Gemini
  `gemini-3.5-flash-lite`, a different model family from the chat model,
  with cached verdicts;
* it writes `results/probe_results.csv`, `ablation_table.csv`,
  `surprise_probe_results.csv`, `session_b_ratings.csv`, the Task 2 token
  table and plot, and the context-assembly table;
* it writes `results/judge_verification_sheet.csv` for the human check.
  Fill in the `human_score` column and run the command again to get
  `judge_agreement.csv`.

```powershell
python -m src.build_results
```

**Interactive chat:**

```powershell
python -m src.chatbot --config hybrid_mem --system-version v2 --session A
```

Do not run interactive sessions against the submitted DB and memory. Use the
isolated runner instead.

## Demo for the video (Task 6a)

`src/demo.py` runs the live demo in a disposable copy of the database and
memory (`demo_run/`). It never touches `db/`, `memory/` or the evaluation
runs, and every call is still logged with a `demo_` run_id. Script and
narration: `docs/demo_script.md`; lines to paste: `docs/demo_inputs.txt`.

```
python -m src.demo reset                # fresh copy, empty memory for customer_001
python -m src.demo chat --session A     # booking with YES confirmation; :quit writes the reflection
python -m src.demo show                 # facts, episodes, reflection, index and bookings on disk
python -m src.demo chat --session B     # new process: recall, forget; run again to check after restart
python -m src.demo failure              # recorded failure F02, v1 vs v2 at turn 39
python -m src.demo score "Do you remember what happened with my headphones order?"
python -m src.demo play                 # all of the above, hands-free, for a screen recording
```

## Evidence index

| Task | Evidence |
|---|---|
| 1 data, NLU | `data/`, `docs/data_validation.md`, `results/nlu_accuracy.csv`, `results/nlu_predictions.csv` |
| 2 history strategies | `results/task2_strategy_tokens.csv`, `results/plots/task2b_input_tokens_per_turn.png`, Session A-end probes in `results/probe_results.csv` |
| 3(a–b) retrieval | `results/hit_rate.csv`, `results/retrieval_summary.csv`, `results/retrieval_ranked_lists.json`, `docs/retrieval_analysis.md`, `tests/test_cs4_worked_examples.py` |
| 3(c–d) memory | `results/semantic_extraction_eval.csv`, `results/semantic_memory_metrics.csv`, `results/episodic_weighting_comparison.csv`, `docs/memory_evaluation.md` |
| 3(e) context | `results/context_assembly_table.csv`, `results/context_assembly_trace.json`, `docs/context_window_analysis.md` |
| 3(f) Twist D | `results/twist_d_retrieval_comparison.csv`, `results/hinglish_analysis.csv`, `docs/twist_d_analysis.md` |
| 4 evaluation | `results/ablation_table.csv`, `results/probe_results.csv`, `results/session_b_ratings.csv`, `docs/error_analysis.md`, `docs/surprise_probe_analysis.md` |
| 5 cost, scale | `results/cs3_cost_calculator.csv`, `results/vector_index_benchmark.csv`, `docs/vector_index_benchmark.md` |

| Report | `report.pdf`, built from `docs/final_report.md` by `python -m src.make_report_pdf` (needs Edge or Chrome, and internet for the diagram library) |

**`memory/`** holds the store as it stands after Session B of hybrid_mem on
the final system (v2): a byte-for-byte copy of
`results/evaluation_runs/evalv2_hybrid_mem_20261205/hybrid_mem/working/memory/`.
The earlier contents are kept in `snapshots/memory_before_final_copy_20261205/`.
All evaluation runs work on isolated copies, so this folder is not their input.

Requirement-by-requirement status: `docs/REMAINING_TASKS_AUDIT.md`.
