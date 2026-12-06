# Retrieval evaluation

## Evidence and method

The measured source is the append-only `results/hit_rate.csv` (738 rows),
from retrieval runs `retrieval_eval_f618b24916` and
`retrieval_eval_c0e8e8028c`. It covers 41 questions × 3 methods × 2 chunk
sizes × 3 cutoffs. The report's original `results/retrieval_summary.csv` was
preserved. `results/retrieval_comparison.csv` is a separate aggregate derived
directly from the raw rows and adds a `new_version` subset. Its 54 existing
all/exact-code/paraphrase combinations match the preserved summary on hit
count, denominator, and rate; there are no mismatches. The output contains 72
aggregate rows including the added new-version subset.

The index uses 128- and 512-token chunks with 15% overlap. Dense embeddings
use Gemini `gemini-embedding-001`, 768 dimensions. Sparse retrieval is the
project's custom BM25; hybrid retrieval uses the project's custom reciprocal
rank fusion (RRF). No prohibited retrieval framework is used in the core
path.

## Overall hit rate

| Chunk tokens | Method | Hit@1 | Hit@3 | Hit@5 | Hits / questions |
|---:|---|---:|---:|---:|---:|
| 128 | Dense | 0.853659 | 0.951220 | 0.951220 | 41 |
| 128 | BM25 | 0.731707 | 0.902439 | 0.902439 | 41 |
| 128 | Hybrid | 0.853659 | 0.951220 | 0.951220 | 41 |
| 512 | Dense | 0.780488 | 0.878049 | 0.926829 | 41 |
| 512 | BM25 | 0.756098 | 0.878049 | 0.926829 | 41 |
| 512 | Hybrid | 0.780488 | 0.902439 | 0.926829 | 41 |

For this measured set, 128-token dense and hybrid tie for best overall at all
three cutoffs. At 512 tokens, hybrid matches dense at @1 and @5 and is higher
at @3. This supports only a descriptive comparison on these 41 questions; it
does not establish general superiority.

## Versioned paraphrase follow-up

`data/kb_questions_v2.json` is a separate 42-question version. It preserves
the original 41 entries and adds Q042, a paraphrase for KB015 with its gold
answer span. The original `data/kb_questions.json` and historical
`results/hit_rate.csv` were not changed. The new dataset has not been measured:
the dense evaluator needs a Gemini query embedding for each question/chunk
size, and no remaining Gemini quota was confirmed. Do not treat the existing
three-row `results/hinglish_retrieval_comparison.csv` sample as Q042 results;
its before-rewrite retrieval status is `not_measured`.

The evaluator now accepts a separate dataset/output pair, preserving its
original defaults. Once Gemini quota is confirmed, run:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate_retrieval --questions data/kb_questions_v2.json --output results/hit_rate_v2.csv
```

This run will measure dense, custom BM25, and custom RRF hit@1/@3/@5 at both
chunk sizes. Until it completes, those v2 metrics remain pending.

## Exact-code and paraphrase subsets

| Chunk | Method | Exact-code @1/@3/@5 | Paraphrase @1/@3/@5 |
|---:|---|---|---|
| 128 | Dense | 1.000 / 1.000 / 1.000 | 0.500 / 0.667 / 0.667 |
| 128 | BM25 | 0.923 / 1.000 / 1.000 | 0.167 / 0.333 / 0.333 |
| 128 | Hybrid | 1.000 / 1.000 / 1.000 | 0.500 / 0.667 / 0.667 |
| 512 | Dense | 0.923 / 1.000 / 1.000 | 0.333 / 0.333 / 0.500 |
| 512 | BM25 | 1.000 / 1.000 / 1.000 | 0.000 / 0.333 / 0.500 |
| 512 | Hybrid | 1.000 / 1.000 / 1.000 | 0.167 / 0.500 / 0.500 |

The exact-code subset has 13 questions and the paraphrase subset has 6, so
these rates are small-sample descriptions. The new-version-only category is
also available in `results/retrieval_comparison.csv` (4 questions).

## Ranked-list failure analysis

`python -m src.retrieval_diagnostics` re-ran four questions and saved the
full top-5 lists for dense, BM25 and hybrid (with component scores) to
`results/retrieval_ranked_lists.json`.

| Question | Chunk | Dense rank | BM25 rank | Hybrid rank | Verdict |
|---|---:|---:|---:|---:|---|
| Q005 "What does REF-603 identify?" (KB004) | 512 | 2 (KB003 2025 first) | 1 | **1** | hybrid fixed: BM25 matches the exact code; dense prefers the older policy, which has a similar code list |
| Q015 "What does RET-304 mean?" (KB005) | 128 | 1 | 2 | **1** | hybrid fixed: dense rescues the BM25 miss |
| Q028 secrets never kept in memory/logs (KB011) | 128 | 3 | 1 | 2 | not fixed: dense ranks two near-identical chunks from KB013 and KB014 first, and RRF splits the difference |
| Q037 paraphrase, "reference collection cannot substantiate" (KB010) | 128 | – | – | – | not fixed: the gold sentence "If the knowledge base does not contain the requested fact…" is boilerplate that appears in **all 15** KB documents. Dense returns the same chunk from other documents with identical scores (0.7374), so the gold-document label is ambiguous. This is a dataset issue, not a retriever issue. |

Lessons:

* RRF helps when exactly one method is right (exact codes).
* RRF cannot help when both lists are dominated by duplicated text.
* Deduplicating the boilerplate section before indexing, or labelling
  any-document gold for shared text, would fix Q037 and part of Q028.

## CS4 worked examples

`tests/test_cs4_worked_examples.py`:

* The RRF example (k=60, order A, B, C, D, then E and F tied, with the exact
  scores 2/61, …, 1/65) passes.
* BM25, my own hand-worked example (`test_bm25_own_worked_example_by_hand`):
  * 3 documents, query "refund policy", k1=1.5, b=0.75;
  * idf(refund) = ln 1.6 = 0.4700; idf(policy) = ln 2.667 = 0.9808;
  * d1 = 0.6065 + 0.8529 = **1.4594**; d3 = **0.5529**; d2 = 0.

  The test checks these hand-computed values against both
  `bm25_term_score` and the index scorer.
* BM25, the CS4 slide example (`test_bm25_reproduces_cs4_worked_example`)
  passes:
  * inputs: N=1,000, avgdl=50, query "machine learning", document length
    12, tf(machine)=2, tf(learning)=3, df 300 and 400, k1=1.5, b=0.75;
  * idf(machine) = ln(1 + 700.5/300.5) = 1.2033;
    idf(learning) = ln(1 + 600.5/400.5) = 0.9161;
  * length norm = 0.25 + 0.75 × 12/50 = 0.43;
  * machine 1.2033 × 1.8904 = 2.2747; learning 0.9161 × 2.0576 = 1.8850;
    total **4.160**, matching the slide (4.159 there, rounded step by step).

  The slide's example sentence has 11 words; the slide's stated length of 12
  is used so that the result matches the slide.

