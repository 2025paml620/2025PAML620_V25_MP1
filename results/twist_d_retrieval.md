# Twist D retrieval spot check

This is one real retrieval through `normalize_query` and
`HybridRetriever.search` using the 128-token index. It made a Gemini query
embedding request and did not call Groq or access the database.

- Run ID in `logs/calls.jsonl`: `gemini_query_b076be1b`
- Embedding model: `gemini-embedding-001`
- Input: `Refund ab kitne business days mein complete ho sakta hai?`
- Rewritten query: `how many business days can the refund take to complete now?`
- Dense top 5: KB004/KB004_128_0001, KB004/KB004_128_0000,
  KB003/KB003_128_0000, KB010/KB010_128_0001, KB005/KB005_128_0000
- BM25 top 5: KB004/KB004_128_0000, KB003/KB003_128_0000,
  KB004/KB004_128_0001, KB003/KB003_128_0001, KB010/KB010_128_0005
- Hybrid RRF top 5: KB004/KB004_128_0000, KB004/KB004_128_0001,
  KB003/KB003_128_0000, KB003/KB003_128_0001, KB015/KB015_128_0005

The top hybrid evidence is the current refund policy KB004. Archived KB003 is
also present lower in the ranking, so answers must use the version/date
metadata and cite the current document for a current-policy question.
