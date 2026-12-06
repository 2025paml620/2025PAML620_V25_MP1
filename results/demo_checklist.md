# Five-minute demo checklist

Use an isolated disposable project copy. Do not write to the submitted database
or memory. Use fictional account data and do not show API keys.

1. Show the project architecture and the configured Groq/Gemini roles.
2. Ask one KB policy question and show its cited KB document/chunk.
3. Show dense + custom BM25 + RRF retrieval and the existing hit-rate table.
4. Add/update a preference, restart, and show it persists.
5. Demonstrate forget and verify the forgotten value is unavailable after restart.
6. Show episodic recall and Hinglish query normalization.
7. Show the 4096-token estimate/trim priority and the confirmation-before-write
   safeguard; do not execute a booking during the demo.
