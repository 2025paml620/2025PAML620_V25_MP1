# Configuration evaluation status

All conditions use Groq `openai/gpt-oss-20b`, the same 40-user-turn dataset (Session A: turns 1–25; Session B: turns 26–40), isolated database/memory copies, and blocked booking writes. Counting both user and assistant messages gives 80 dialogue messages per complete configuration. Session A and Session B were run as separate processes. `hybrid_sem` is reused from its preserved run; it was not rerun.

## Actual run results

| Configuration | Run ID | A | B | Successful user turns | Failed attempts / pending | Successful provider calls with usage | Input | Output | Total | Median latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no_rag | `eval_20261205T063100_785b2655` | 25/25 | 15/15 | 40 | 1 recovered 429 / 0 pending | 32 | 26,530 | 2,011 | 28,541 | 499.87 ms |
| hybrid | `eval_20261205T063100_785b2655` | 25/25 | 15/15 | 40 | 0 / 0 | 32 | 48,160 | 3,009 | 51,169 | 538.81 ms |
| hybrid_sem | `factmem_20261205T170000_a91c2e74` | 25/25 | 15/15 | 40 | 1 recovered error attempt / 0 pending | 31 | 43,765 | 2,980 | 46,745 | 536.04 ms |
| hybrid_mem | `eval_20261205T063100_785b2655` | 25/25 | 13/15 | 38 | 1 HTTP 429 / 1 pending | 29 | 45,881 | 3,258 | 49,139 | 596.66 ms |

The detailed machine-readable table is `results/configuration_comparison.csv`. Token totals are actual provider usage records only; the failed call has no provider usage record. The no_rag transcript retains its original turn-19 429 record, then the resumed successful turn. The successful turn was not repeated beyond the runner's documented resume behavior.

## Quota pause

At hybrid_mem Session B turn 39, Groq returned HTTP 429 with code `rate_limit_exceeded` for TPD. The sanitized provider diagnostic reported limit 200,000, used 198,928, requested 2,141, and retry-after 7m41.808s. The bounded runner stopped because this exceeded its 120-second maximum wait. Turn 39 did not complete and turn 40 was not attempted. The run remains resumable under the same run ID; no resume was attempted after the exhausted daily quota was confirmed.

The user supplied the planning limits (30 RPM, 1,000 RPD, 8,000 TPM, 200,000 TPD); these were not independently checked against a dashboard. The provider's HTTP 429 response is direct evidence that its TPD limit was reached. Calls were paced at a configurable minimum interval of 34 seconds. No credentials are recorded in the reports.

## Accuracy and human review

The model transcripts are available, but the probe rows have blank human pass/fail scores. `results/category_accuracy.csv` therefore reports recorded responses and keeps accuracy blank with `responses_unscored`; it does not treat a successful API request as a correct answer. `results/session_b_rating_sheet.csv` contains the genuine Session B replies for human review. All rubric fields remain blank; hybrid_mem turns 39 and 40 are marked failed/pending, not rated.

No LLM judge was used. Human ratings and judge agreement remain pending. Three failed hybrid_mem probes have not been identified because Session B stopped at turn 39 and no systematic failure scoring was done. The 429 at turn 39 is a quota failure, not a content-accuracy judgement.

## Evidence and safeguards

- Run summaries: `results/evaluation_runs/eval_20261205T063100_785b2655/evaluation_summary_v4.csv` and `results/evaluation_runs/factmem_20261205T170000_a91c2e74/evaluation_summary.csv`.
- Per-session transcripts and actual-usage logs remain in each run's configuration directory.
- Both evaluation manifests specify `booking_writes_enabled: false`.
- Source database and persistent memory hashes match the isolated snapshots; original `logs/calls.jsonl`, database, memory files, and historical retrieval CSV hashes were unchanged after execution.
- The old `last_exit_code` value in the completed parent manifest is stale from an earlier pause; the new hybrid_mem quota pause is represented by the manifest status and its transcript. Historical manifest fields were not edited.

## Still required

1. Resume hybrid_mem from turn 39 after the provider's quota has reset; confirm Session A and turns 26–38 are skipped, and finish turns 39–40.
2. Complete and score all S1–S5 in Session C using a tested runner that supports isolated state, resumption, blocked writes, and per-probe call logs. No such Session C runner is present, so these probes were not run.
3. Complete the CS1 human rating sheet (15 Session B replies per configuration) and calculate category accuracy from scored probes.
4. Obtain the CS3 price/cache table before calculating official costs.

Resume command, when the quota is confirmed available:

```powershell
.\.venv\Scripts\python.exe -m src.isolated_evaluation --resume-run-id eval_20261205T063100_785b2655 --config hybrid_mem --session both
```
