# Context-window analysis

## Budget and implementation

The V25 assignment row specifies a 4,096-token context. The implementation
uses `o200k_harmony`, reserves 700 completion tokens, and applies a
configurable 64-token framing margin. The resulting estimated input ceiling
is `4096 - 700 - 64 = 3332` tokens. `src/context_budget.py` counts the full
rendered prompt, and `src/chatbot.py` trims optional prompt parts immediately
before sending the request. The 3-exchange short-term history behavior is
configured separately from this hard token ceiling.

## Genuine run measurements

`results/context_budget_analysis.csv` and
`results/context_token_comparison.csv` were derived from the isolated
`hybrid_sem` call log in `factmem_20261205T170000_a91c2e74`.

| Measurement | Result |
|---|---:|
| Preflight records | 35 |
| Provider calls with actual usage | 31 |
| Preflight records marked trimmed | 0 |
| Preflight budget failures | 0 |
| Mean estimated input on calls | 1,340.77 tokens |
| Mean provider-reported input | 1,411.77 tokens |
| Mean provider-reported output | 96.13 tokens |
| Mean total actual tokens | 1,507.90 tokens |
| Mean estimate minus actual input | -71.00 tokens |
| Maximum provider-reported input | 1,800 tokens |

The largest observed call used 1,800 input tokens; adding the 700-token
completion allowance and 64-token margin gives 2,564, below 4,096. All
31 measured calls fit the configured budget. Estimates averaged 71 tokens
below provider input usage, so estimates should not be reported as actual
usage. The 35 preflights exceed 31 successful calls because the run includes
provider attempts that did not produce a successful usage record; the
per-preflight CSV keeps those rows and does not assign them fabricated usage.

## Measured Session B context assembly (Task 3(e))

Prompt tracing (`RECALLBOT_PROMPT_TRACE`, written by
`RecallBot._write_prompt_trace`) records the token count of every prompt
section, the KB chunks with their scores, the memory records and episodes,
the dialogue state and the full prompt. The table below is hybrid_mem v1,
Session B, turn 39: "Thanks. Aapne meri purani preference remove kar di,
right?". Sources: `results/context_assembly_table.csv` and
`results/context_assembly_trace.json`. When the v2 run finishes,
`build_results` switches the table to v2 turn 32.

| Part | Tokens | Memory type | Where it lives |
|---|---:|---|---|
| System prompt, rules, output format | 339 | procedural | model-native (prompt template) |
| Procedural skill `skills/ecommerce_support_v1.md` | 333 | procedural | external file, loaded at start |
| Dialogue state + tool result | 0 in v1 | working | state tracker (v2 adds a DIALOGUE STATE section) |
| Semantic facts (7 records) | 51 | semantic | external JSON (+ vector index in v2) |
| Episodes (top 3) | 50 | episodic | external JSONL (+ vector index in v2) |
| Reflection | 5 | episodic | "No prior session reflection." (erased by the turn-29 forget, see error analysis) |
| Conversation history (last 3 exchanges) | 532 | short-term | model-native |
| KB chunks (4) | 416 | domain knowledge | external dense index + BM25 |
| Current user message | 15 | working | model-native |
| **Total (o200k_harmony, local)** | **1,741** | | budget 3,332 |
| Provider-reported input | 1,812 | | +71 tokens (4.1%) chat framing |
| Reply reserve / margin / window | 700 / 64 / 4,096 | | |

Observations:

* Only 42% of the 4,096-token window is used, so the budget never trimmed
  in any v1 run.
* The 416 KB tokens on this turn are irrelevant: a memory question still
  triggers KB retrieval, and the four chunks are all `_0005` boilerplate
  with dense scores around 0.60.
* The fixed prefix (rules + skill) is 617 tokens. This is the cacheable part
  discussed in Task 5(a).
* On all 126 logged chat calls, the provider count was exactly **71
  tokens** above the local `o200k_harmony` count of the prompt text (for
  example 1,996 vs 1,925 and 596 vs 525). This is the constant chat framing
  the provider adds. The configured 64-token margin is therefore 7 tokens
  short. It caused no failure only because the largest prompt (1,996) is far
  below the 3,332 input budget. Recommendation: set the margin to at least
  71, for example 96 (`context_budget`, configurable). The evaluated runs
  keep 64 so that they stay comparable.

## Trimming and missing comparison

Code priority removes reflection first, then oldest history, lower-priority
semantic/episodic memories, and lower-ranked KB passages, preserving core
instructions and the current message. The 35 recorded preflights show no
actual trim event, so the run demonstrates normal fit, not the behavior of
each trim step under a real long prompt. Focused context-budget tests cover
the priority behavior.

The full-history, trim (k=3) and rolling-summary-plus-last-2 strategies are
implemented (`RecallBot.history_window`, `_update_summary`) and run on
Session A as `task2_strategies_20261205`. Token use per turn, including the
summary calls, is written to `results/task2_strategy_tokens.csv` and
`results/plots/task2b_input_tokens_per_turn.png` by `python -m src.build_results`.
