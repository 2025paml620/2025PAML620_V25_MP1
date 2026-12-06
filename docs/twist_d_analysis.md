# Twist D: Hinglish / code-mixed input

## Dataset proportion and token cost

The scripted conversation has 40 user turns; 15 carry the `Hinglish` language
tag, or 37.5%. `results/hinglish_analysis.csv` contains the source utterance
and its token count using the chat tokenizer `o200k_harmony`. It also provides
a hand-written English gloss and its count for each turn. The glosses are
explicitly marked as hand-written comparisons, not dataset-provided exact
translations. Across the 15 pairs, mean counts are 15.00 Hinglish tokens and
10.13 English-gloss tokens (48.0% higher for Hinglish in this sample). Token
counts should not be treated as a general estimate of language efficiency;
the chosen gloss wording affects the result.

## Retrieval: raw code-mixed vs rule rewrite vs English gloss

`src/retrieval_diagnostics.py` re-ran dense, BM25 and hybrid retrieval
(128-token index) for the five Hinglish KB turns in three forms: the raw
code-mixed text, the text after `normalize_query` (the rule rewrite the bot
uses), and a hand-written English gloss. Output:
`results/twist_d_retrieval_comparison.csv`; ranked lists in
`results/retrieval_ranked_lists.json`.

| Turn | Gold | Raw: dense / BM25 / hybrid | Rule rewrite | English gloss |
|---|---|---|---|---|
| 6 return window | KB005 | 1 / 1 / 1 | unchanged | 1 / 1 / 1 |
| 22 payment methods | KB002 | 1 / 1 / 1 | unchanged | 1 / 1 / 1 |
| 24 seller cancels | KB006 | 1 / miss / 1 | unchanged | 1 / 4 / **miss** (top-1 KB015) |
| 32 refund days | KB004 | 1 / 1 / 1 | changed: 1 / 1 / 1 | 1 / 1 / 1 |
| 36 exchange | KB012 | 1 / 1 / 1 | unchanged | 1 / 1 / 1 |

Findings:

* The multilingual Gemini embedding handles the raw code-mixed text: dense
  rank 1 for all five turns, and hybrid rank 1 for all five.
* BM25 misses turn 24 on the raw text because its only English content
  words ("seller", "order", "cancel") are spread across many documents. RRF
  recovers it from the dense list.
* The rule rewrite changed only turn 32, and that turn was already at
  rank 1, so the rewrite brings **no measurable retrieval gain** here.
  Translating to English is not automatically better either: the gloss of
  turn 24 loses the gold document from hybrid's top 5.
* Conclusion: for this KB, keep the raw code-mixed query for dense
  retrieval and use RRF to absorb BM25 misses. The rewrite step is kept
  only for Hindi refund vocabulary. With five turns this sample is small.

## Twist D probes

The Twist D probes (`twist_d=1` in `results/probe_results.csv`; 6 of the
28 probes) are scored with the rest of the probe set. Per-config accuracy on
these probes is reported in the final report after the v1/v2 runs finish.
