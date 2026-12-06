# Task 6(a): five-minute demo video, recording guide and narration

The brief asks for a screen recording, **in your own voice**, of at most 5
minutes, showing seven things. The rubric gives "slides only" 0–0.5 marks, so
the video is the live system in a terminal, not a slide deck.

| # | Required item | Where in the video |
|---|---|---|
| 1 | Session A with a confirmed booking | 0:20–1:15 |
| 2 | A process restart | 1:15–1:35 and 2:15–2:25 |
| 3 | Session B recalls a semantic fact and an episode from Session A | 1:35–2:15 |
| 4 | A forget request honoured after restart | 2:00–2:50 |
| 5 | One knowledge-base answer with its cited chunk | 2:50–3:15 |
| 6 | One failure case | 3:15–3:50 |
| 7 | Walkthrough of the episodic scoring function | 3:50–4:40 |

## Easiest way: hands-free run, then add your voice

1. Start the screen recorder on the VS Code window (Win + Alt + R), with no
   microphone needed.
2. In the terminal run:

   ```
   .venv\Scripts\activate
   python -m src.demo play
   ```

   This resets the demo copy, then runs every step by itself, each session
   in its own process, typing the inputs on screen and pausing 6 seconds
   after each reply. It takes about 4 minutes 15 seconds. Do not touch the
   keyboard while it runs. `--pause 8` gives longer gaps.
3. Stop the recording when "Thank you" appears.
4. In Clipchamp (built into Windows 11): import the video, use
   Record → Audio to record your narration while it plays, reading the
   text below, then export as MP4 (1080p).

The sections on screen match the narration below: the opening banner (intro),
1 Session A, 2 what is on disk, 3 Session B, 4 restart and KB answer,
5 failure, 6 scoring function. The code walkthrough shows
`src/episodic_memory.py` lines 156–166 (weights, half-life) and 196–208
(the score).

## Manual way: before you record (off camera, 5 minutes)

1. Open the project in VS Code. Make the terminal font large
   (Settings → `terminal.integrated.fontSize` = 18) and maximise the terminal.
2. Open these files in editor tabs, so you can click to them:
   * `README.md` (architecture diagram)
   * `src/episodic_memory.py`, scrolled to line 156 (`def retrieve`)
   * `docs/demo_inputs.txt` (the lines you will paste)
3. In the terminal run **once**:

   ```
   .venv\Scripts\activate
   python -m src.demo reset
   ```

   This gives a fresh copy of the database and an empty memory for
   customer_001 in `demo_run/`. Nothing in `db/`, `memory/` or the evaluation
   runs is touched. Every call is still logged with a run_id that starts
   with `demo_`.
4. Paste the inputs from `docs/demo_inputs.txt` instead of typing them. It
   is faster and avoids typos. Each reply takes 1–4 seconds; speak while it
   loads.
5. Recorder: Windows **Win + Alt + R** (Xbox Game Bar) records the VS Code
   window with your microphone, or use OBS / Clipchamp. Do one practice run.
   If a take goes wrong, run `python -m src.demo reset` and start again.
6. After recording: upload to Google Drive or YouTube (unlisted), set
   "anyone with the link can view", and put the link in `video_link.txt`.

The bot's replies are generated live, so the wording will differ a little
from the dry run quoted below. Describe what is on screen, not the exact
words.

## Narration and actions

Speaking speed is about 130 words per minute. The spoken text is about 640
words, which leaves time for the bot's replies.

### 0:00–0:20 Introduction (show `README.md`, the architecture diagram)

> Hello, I am Shubhra Shrivastava, and this is RecallBot, variant V25: an
> e-commerce orders and returns assistant. The twist is code-mixed Hinglish
> input. The context window is 4,096 tokens and short-term memory keeps the
> last 3 turns. The chat model is gpt-oss-20b on Groq, and embeddings are
> Gemini, 768 dimensions. The pipeline is NLU, state tracker, dialogue
> manager, tools, hybrid retrieval and four kinds of memory.

### 0:20–1:15 Session A with a confirmed booking

**Action:** run `python -m src.demo chat --session A`.

> I start Session A as its own process. The banner shows the process ID and
> the folder where memory and the database live on disk.

**Paste:** `Mujhe delivery evening mein prefer hai.`

> This is Hinglish. The extraction step writes a semantic memory record:
> key delivery time preference, value evening.

**Paste:** `Please contact me on WhatsApp for order updates.`

> A second fact: the contact channel. I will ask the bot to forget this one
> later.

**Paste:** `The headphones delivered with ORD-101 were damaged. I want to report this.`

> This is an episode. The line "Recorded complaint episode" shows it went
> into the episodic memory stream with a high importance score. The answer
> cites the knowledge-base chunk KB010.

**Paste, one at a time:** `I want to book a delivery slot for order ORD-101.`, then
`Saturday, 12 December 2026.`, then `Evening slot, please.`

> Now the booking task. The dialogue manager does slot filling. It keeps the
> order ID in the dialogue state and asks only for the missing slots: date,
> then time. Before any database write, it shows a summary and asks me to
> confirm.

**Paste:** `YES, please confirm the booking.`

> Only after an explicit YES does the book_slot tool write to SQLite, and it
> returns a booking ID.

**Type:** `:quit`

> When the session ends, the bot writes a reflection on Session A back into
> the episodic stream.

### 1:15–1:35 Process restart, and what is on disk

**Action:** run `python -m src.demo show`.

> The process has ended, so nothing is left in Python variables. Here is
> what is on disk: two active semantic records, the complaint and booking
> episodes with their importance scores, the reflection, the vector index
> entries, and the booking row in the database.

### 1:35–2:15 Session B recalls a fact and an episode, then a forget

**Action:** run `python -m src.demo chat --session B`.

> Session B is a new process, with a new process ID. Everything it knows
> must come from disk.

**Paste:** `What delivery time do I currently prefer?`

> Semantic recall: evening, read from the fact store.

**Paste:** `Do you remember what happened with my headphones order?`

> Episodic recall: the damaged-headphones complaint from Session A,
> retrieved from the memory stream.

**Paste:** `Please forget my WhatsApp contact preference.`

> A forget request. The fact is deleted from the store and from the vector
> index, and matching episodes and the reflection are redacted.

**Type:** `:quit`

### 2:15–2:50 Forget honoured after a restart

**Action:** run `python -m src.demo chat --session B` again.

> I restart once more, so this is a third process.

**Paste:** `Which contact channel did I ask you to use?`

> The bot does not reveal the contact channel: the forgotten value does not
> come back from any memory.

### 2:50–3:15 Knowledge-base answer with its cited chunk (same session)

**Paste:** `Refund ab kitne business days mein complete ho sakta hai?`

> A Hinglish knowledge-base question. Hybrid retrieval runs dense search and
> my own BM25, then fuses them with my own reciprocal rank fusion. The
> answer, seven business days, comes from the current 2026 refund policy,
> and it cites chunk IDs KB004_128_0000 and 0001. The older policy, KB003,
> does not win.

**Type:** `:quit`, then run `python -m src.demo show`.

> On disk: the WhatsApp record is gone, the word WhatsApp appears zero times
> in memory, and no index entry is left without a record. A forget audit
> episode records that a deletion happened, without the value.

### 3:15–3:50 One failure case

**Action:** run `python -m src.demo failure`.

> An honest failure from my evaluation. In version 1, a forget request
> deleted the whole Session A reflection. At turn 39 the user asked, in
> Hinglish, whether the old preference was removed, and the bot said in
> Hindi that it was not removed. That is false. The stage at fault was the
> memory forget logic, plus the prompt having no record of the action. The
> fix in version 2 redacts only the matching episodes, rebuilds the
> reflection, and writes a forget audit episode. Version 2 now answers
> correctly: yes, it was removed.

### 3:50–4:40 Walkthrough: my episodic scoring function

**Action:** run `python -m src.demo score "Do you remember what happened with my headphones order?"`

> This is my episodic retrieval score, the Generative Agents formula. Each
> episode gets recency, importance and relevance. The score is 0.25 times
> recency, plus 0.25 times importance, plus 0.5 times relevance.

**Action:** click to `src/episodic_memory.py`, line 156 (`def retrieve`).

> In the code: recency is an exponential decay, e to the power minus age in
> days over 30, so the half-life setting is 30 days. Importance is the 1 to
> 10 rating divided by 10. Relevance is the cosine similarity between the
> query embedding and the episode embedding. On screen, the complaint ranks
> first at 0.83, because it has the highest importance, 9, and the highest
> relevance, 0.71. I compared four weightings on my episodic probes. When
> Session A is a week old, the recency-heavy weighting pushes this complaint
> below newer refund questions, so I kept the relevance-heavy one.

### 4:40–5:00 Close

> All numbers in my report come from logs/calls.jsonl, which my code writes
> on every LLM, embedding and tool call. My BM25 and RRF tests reproduce the
> CS4 examples, and 105 tests pass. Thank you.

## Dry run (2026-12-05, Claude Code, before the recording)

All commands above were run once in `demo_run/` to check that they work.
Seen in that run:

* the booking was confirmed only after YES (booking ID 5, ORD-101,
  2026-12-12, Evening);
* the reflection was saved with 2 episodes;
* Session B recalled "evening" and the damaged headphones;
* after the forget and a restart, the bot answered "I don't have a record of
  a contact channel you requested", and `show` reported WhatsApp 0 times;
* the refund question was answered with "seven business days", citing
  KB004_128_0000 and KB004_128_0001;
* the score for the complaint was 0.831 = 0.25 × 1.000 + 0.25 × 0.90 +
  0.50 × 0.712.

`python -m src.demo reset` before recording deletes this dry run and starts
fresh.
