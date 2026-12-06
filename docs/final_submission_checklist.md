# Final submission checklist

## Evidence and implementation

- [x] V25 row checked: k=3, 4,096 tokens, 5,000 daily users, Twist D.
- [x] Dataset/probe definitions exist and meet recorded count checks.
- [x] Custom BM25/RRF and dense/hybrid retrieval evidence exists for both chunk sizes.
- [x] Completed isolated `hybrid_sem` run preserved and reused.
- [ ] Full/trim/summary comparison with probe accuracy and token plot.
- [ ] Episodic two-weight comparison, reflection handoff evidence, and forget redaction after restart.
- [ ] Complete four-condition evaluation and scored probe/category accuracy.
- [ ] Human ratings for 15 Session B replies per condition; judge agreement if a judge is used.
- [ ] Three evidence-backed `hybrid_mem` failure analyses.
- [ ] S1–S5 run on hybrid_mem Session C with raw responses.
- [ ] CS3 price row supplied; cost and cache calculations completed.
- [ ] 100,000-vector flat/HNSW measurements including memory and recall.
- [ ] Measured Session B prompt-component table.

## Documentation and release checks

- [x] Remaining-task audit and measured analysis notes created.
- [ ] Cross-check every requirement against the assignment PDF and any separate CS1/CS3/CS4 handouts.
- [ ] Update the eight-page report only with supported results.
- [ ] Complete five-minute demo after safe booking and episodic evidence are available.
- [ ] Complete the AI-use declaration with the student's own truthful example.
- [ ] Run `python -m pytest -q`; retain the actual output.
- [ ] Verify new CSVs match genuine raw logs and are not confused with pending templates.
- [ ] Prepare the final zip structure and video link personally; never invent a link.

The project is not submission-ready while any mandatory evidence above remains
unchecked.
