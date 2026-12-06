# RecallBot V25 (Shubhra Shrivastava): task-wise status

Updated 2026-12-05. Sources: `MiniProject-1.pdf` (V25 row: e-commerce orders
and returns, Twist D Hinglish, k=3, 4,096 tokens, 5,000 daily users) and
`MP1_Surprise_Probes_24Nov2026.pdf`.

Status values:

* **DONE**: evidence exists.
* **USER**: needs something only the student can supply.

## Task 1: data

| Item | Status | Evidence |
|---|---|---|
| 40-turn script, A/B split at 25, ≥30% Hinglish (37.5%) | DONE | `data/test_conversation.json`, `docs/data_validation.md` |
| KB questions: 42; 13 code, 7 paraphrase with no shared content word, 4 newer-version | DONE | `data/kb_questions.json` |
| Probes R/U/F/E/K/N/S (28) and S1–S5 | DONE | `data/probes.json`, `data/surprise_probes.json` |

## Task 2: dialogue system and short-term memory

| Item | Status | Evidence |
|---|---|---|
| (a) NLU: 13 intents, 62 labelled utterances, held-out 20/22 | DONE | `src/nlu.py`, `results/nlu_accuracy.csv` |
| (a) state tracker, dialogue manager, tools get_order/book_slot, write only after YES | DONE | `src/chatbot.py`, tests |
| (a) versioned procedural skill v1/v2 | DONE | `skills/` |
| (b) full / trim k=3 / summary+last-2 implemented | DONE | `RecallBot.history_window`, `_update_summary`, tests |
| (b) tokens per turn incl. summary overhead, plot | DONE: full 34,627, trim 25,679, summary 36,543 tokens incl. 23 summary calls | `results/task2_strategy_tokens.csv`, `results/plots/task2b_input_tokens_per_turn.png` |
| (c) first turn trim loses a fact; end-of-A probes per strategy | DONE: full 6/8, trim 2/8, summary 6/8; trim cannot recall turn 22 or earlier | `results/probe_results.csv`, report 2(c) |

## Task 3: retrieval and long-term memory

| Item | Status | Evidence |
|---|---|---|
| (a) chunks 128/512 at 15% overlap, Gemini 768-d, own BM25 + RRF | DONE | `src/`, `tests/test_cs4_worked_examples.py` (RRF example passes) |
| (a) BM25 worked example | DONE: CS4 slide example reproduces 4.160; own hand-worked example also passes | `tests/test_cs4_worked_examples.py` |
| (b) hit@1/3/5 per method and chunk size; fixed and unresolved failure with ranked lists | DONE | `results/hit_rate.csv`, `retrieval_ranked_lists.json`, `docs/retrieval_analysis.md` |
| (c) semantic memory: extraction P/R 1.0/1.0, update, forget, persistence, vector index (v2) | DONE | `docs/memory_evaluation.md` |
| (d) episodic: scoring, reflection, two weightings, redaction after restart | DONE (v1 and v2) | `results/episodic_weighting_comparison.csv`, `..._v2_age0.csv`, `..._v2_age7.csv`, tests |
| (e) measured context-assembly table, estimate vs provider | DONE (v2 turn 32, 1,904 tokens) | `results/context_assembly_table.csv`, `docs/context_window_analysis.md` |
| (f) Twist D: retrieval raw / rewrite / gloss; token cost | DONE | `docs/twist_d_analysis.md` |

## Task 4: evaluation

| Item | Status | Evidence |
|---|---|---|
| (a) four configs, same model, A/B separate processes | DONE (all 40/40) | `results/evaluation_runs/` |
| (a) probe accuracy per category | DONE: 5/20, 9/20, 14/20, 15/20; v2 hybrid_mem 18/20 | `results/ablation_table.csv` |
| (a) 15 Session B rubric ratings per config (LLM judge, Gemini flash-lite) | DONE | `results/session_b_ratings.csv` |
| (a) judge check | DONE: human check probe 18/20, rubric 3/10 exact, 8/10 ±1; AI second review kept separately | `results/judge_verification_sheet.csv`, `results/judge_agreement.csv`, `results/judge_ai_review.csv` |
| (b) three traced failures | DONE | `docs/error_analysis.md` |
| (c) S1–S5 before fixes | DONE (strict 4/5, S5 fails) | `docs/surprise_probe_analysis.md` |
| (c) fixes (system v2) and after results | DONE: after 5/5 strict (S3, S5 noted); new F01 failure reported | `results/surprise_probe_results.csv` |

## Task 5: cost and scale

| Item | Status | Evidence |
|---|---|---|
| (a) measured tokens hybrid_mem; fixed prefix 617 (v1) / ~856 (v2) | DONE | `results/cs3_cost_calculator.xlsx` |
| (a) trim tokens | DONE: $537/month (hybrid_mem $706); caching $0 below 1,024 | `results/cost_projection.csv` |
| (a) prices and cost | DONE with Groq public prices (CS3 row not available; 1,024 minimum assumed): $706/month, caching $0 below threshold | `data/cs3_prices.json`, `results/cost_projection.csv` |
| (b) one-year sizing (9.16M vectors, 28.1 GB flat) and flat vs own HNSW at 100k (M=16, ef=64: 2.8 ms vs 8.9 ms, r@1 1.0) | DONE | `docs/vector_index_benchmark.md`, `results/vector_index_benchmark.csv` |

## Task 6: submission

| Item | Status |
|---|---|
| README, reproducibility | DONE |
| Report ≤8 pages, Appendix A AI use, B prompts | DONE: `report.pdf` (main body 8 pages + 2 appendix pages), built by `python -m src.make_report_pdf` |
| AI-use declaration (own example) | DONE (student's text, in Appendix A) |
| 5-minute video | DONE: 4:52 video, link in `video_link.txt` |
| Zip named with BITS ID | DONE: `2025PAML620_V25_MP1.zip` (`python -m src.make_submission_zip`) |

## Rules followed

* `logs/calls.jsonl` is append-only.
* Surprise probes ran before any fix, and the v1 code is snapshotted.
* One chat model is used throughout.
* No result is written without a logged call behind it.
* FAISS is blocked by Windows Application Control, so it was not used and
  the policy was not bypassed. An own NumPy HNSW is used instead.
