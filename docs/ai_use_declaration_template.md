# AI-use declaration template

Complete this page truthfully in your own words before submission. Replace
the bracketed prompts with your verified information; do not copy an example
that did not happen to you.

**Tools used:** I used ChatGPT and AI-assisted coding tools, including Codex and Claude Code (Anthropic), as supporting tools during the development and evaluation of my Conversational GenAI Mini Project. 
**What I used them for:** Areas where AI assistance was used

Project planning and architecture: Used AI assistance to understand the project requirements, plan the dialogue architecture, and organise the implementation tasks.

Code development and debugging: Used Codex and Claude Code to assist with Python implementation, code review, debugging, error handling and test development for dialogue management, retrieval, semantic memory, episodic memory and context-budget management.

BM25 and retrieval: Used ChatGPT to understand BM25 concepts, including term frequency, inverse document frequency, document length normalisation, and retrieval evaluation metrics.

Testing and evaluation: Used AI assistance to prepare test cases, interpret test results, analyse retrieval metrics, verify memory persistence and forgetting, and investigate evaluation failures.

Documentation: Used AI assistance to prepare and improve the README, architecture documentation, evaluation reports, experiment analysis and demonstration script.

**What I checked myself:** I reviewed the generated suggestions, worked with the project code, executed tests and evaluation workflows, and examined the resulting outputs. I also completed and verified my own hand-worked BM25 example.

The completed semantic-memory evaluation was checked using the actual run manifest, transcripts and isolated memory snapshot. Experimental results reported in the project are based on recorded outputs rather than assumed or fabricated values.

I understand that AI-generated code, explanations and assessments can contain errors. I remain responsible for reviewing the submitted implementation, verifying the results and ensuring that the final submission accurately represents my work.

**One incorrect or unsuitable AI suggestion:** In the Task 5(b) flat vs HNSW benchmark, the AI-written benchmark script reported 170 ms per query for exact (flat) search on the synthetic query set, against 8.9 ms on the real KB queries. A twenty-fold difference for the same search over the same 100,000 vectors was not plausible, so I did not accept the number. The cause was that the synthetic queries were float64 (under NumPy 2, a float64 scalar times a float32 array gives float64), so every query upcast the whole 100,000 x 768 corpus. The queries were cast back to float32 and flat search was re-timed: 8.7 ms. The incorrect 170 ms row is kept in `results/vector_index_benchmark.csv` but not used, and the correction is documented in `docs/vector_index_benchmark.md`. AI-written documentation also contained claims that did not match the logs (for example the token-estimate error, which is a constant +71 tokens and larger than the 64-token safety margin, and the per-configuration probe accuracies); these were checked against the recorded results and corrected.

Other AI-assisted corrections: During development of RecallBot V25, I used AI assistance to identify and correct a fact extraction and semantic memory issue. The chatbot was not consistently extracting certain user preferences expressed in English and Hinglish or mapping them to canonical memory keys. With AI assistance, I reviewed the fact extraction and semantic memory logic, added deterministic extraction patterns and canonical aliases, and corrected the update and forget operations. I also added regression tests to verify that updated facts superseded older values and forgotten facts were no longer retained.

A further example involved tool-call safety. I improved the chatbot's handling of unexpected tool calls so that order lookups required a valid order ID and unconfirmed actions were not executed. I verified these corrections through automated tests. The final test suite reported 105 passed and 1 skipped.

I reviewed the suggested changes, ran the tests, and used the results to validate the corrections.

**Data and credentials:** API credentials: API keys for Groq and Gemini were stored in a local .env file rather than hardcoded in Python source files. The application accessed them through environment variables.

Version control: The .env file was excluded from version control using .gitignore to reduce the risk of accidentally sharing credentials.

Data protection: Project datasets, knowledge-base documents, conversation records, and evaluation outputs were maintained within the project workspace. I avoided including personal or sensitive information in test conversations.

Logging: API and evaluation logs were used for debugging and performance analysis. Credentials, authorization headers, and other secret values were not intentionally included in diagnostic error logs.

Credential handling: API keys were not included in the README, screenshots, or project documentation. They were kept locally and were not shared as part of the submission.

**Declaration:**I confirm that AI tools were used as supporting aids and that their use is disclosed above. The final submission will be reviewed by me for correctness, understanding and compliance with the academic project requirements.

Student name: Shubhra Shrivastava

Project: RecallBot V25 – Conversational GenAI Mini Project

Date: 06-Dec-2026
