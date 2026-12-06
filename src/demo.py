"""Live demo for the Task 6(a) video, run in a disposable copy of the data.

The demo uses the same isolation as the evaluation runs: its own database and
memory under demo_run/, so nothing it does touches db/, memory/ or any
evaluation run. Every call is still logged (demo_run/logs/calls.jsonl, mirrored
to logs/calls.jsonl) with a run_id that starts with "demo_".

    python -m src.demo reset                 fresh demo copy, empty memory for the user
    python -m src.demo chat --session A      Session A (type :quit to end; writes the reflection)
    python -m src.demo chat --session B      Session B, a new process that reads memory from disk
    python -m src.demo show                  what is on disk: facts, episodes, reflection, index, bookings
    python -m src.demo score "query"         episodic score breakdown (recency, importance, relevance)
    python -m src.demo failure               recorded failure F02: v1 vs v2 answer at turn 39
    python -m src.demo play                  the whole demo hands-free (for a screen recording)
"""

import argparse
import json
import os
import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_ROOT = PROJECT_ROOT / "demo_run"
USER_ID = "customer_001"
CONFIG = "hybrid_mem"


def _isolate():
    """Point every configured path at demo_run/ before importing the bot."""
    from dotenv import load_dotenv
    from src.isolated_evaluation import worker_paths
    load_dotenv(PROJECT_ROOT / ".env")
    worker_paths(DEMO_ROOT)
    os.environ["RECALLBOT_SYSTEM_VERSION"] = "v2"
    os.environ.setdefault("RECALLBOT_MIRROR_LOG_PATH", str(PROJECT_ROOT / "logs" / "calls.jsonl"))


def reset():
    from src.isolated_evaluation import copy_source_state
    if DEMO_ROOT.exists():
        shutil.rmtree(DEMO_ROOT)
    copy_source_state(DEMO_ROOT)
    _isolate()
    from src.episodic_memory import EpisodicMemoryStore
    from src.semantic_memory import SemanticMemoryStore
    SemanticMemoryStore(enable_logging=False).forget_user(USER_ID)
    EpisodicMemoryStore(enable_logging=False).forget_user(USER_ID)
    (DEMO_ROOT / "logs").mkdir(exist_ok=True)
    (DEMO_ROOT / "reset.json").write_text(json.dumps(
        {"reset_at": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")
    print(f"Demo reset: fresh database copy and empty memory for {USER_ID} in {DEMO_ROOT}")


def _scripted_input(lines, pause):
    """Replace input() with one that types the next scripted line on screen."""
    import builtins
    import time
    queue = list(lines)

    def fake_input(prompt=""):
        time.sleep(pause)                      # time to talk over the last reply
        line = queue.pop(0) if queue else ":quit"
        sys.stdout.write(prompt)
        for ch in line:                        # visible typing
            sys.stdout.write(ch)
            sys.stdout.flush()
            time.sleep(0.03)
        sys.stdout.write("\n")
        sys.stdout.flush()
        return line

    builtins.input = fake_input


def chat(session, script=None, pause=6.0):
    if not (DEMO_ROOT / "working").is_dir():
        sys.exit("Run `python -m src.demo reset` first.")
    if script:
        _scripted_input(script, pause)
    _isolate()
    from src.chatbot import CHAT_MODEL, RecallBot
    bot = RecallBot(user_id=USER_ID, session=session, config=CONFIG, system_version="v2")
    bot.run_id = f"demo_{datetime.now().strftime('%Y%m%dT%H%M%S')}__{CONFIG}__session_{session}"
    if session == "B":
        bot.turn = 25
    print("=" * 72)
    print(f"RecallBot V25 | Session {session} | process id {os.getpid()} | config {CONFIG} (system v2)")
    print(f"Chat model {CHAT_MODEL} | run_id {bot.run_id}")
    print(f"Memory and database on disk: {DEMO_ROOT / 'working'}")
    print("Type :quit to end the session.")
    print("=" * 72)
    bot.run()


def _index_ids(path):
    import numpy as np
    if not path.is_file():
        return []
    meta = json.loads(str(np.load(path)["meta"]))
    return meta.get("ids", [])


def show():
    work = DEMO_ROOT / "working"
    if not work.is_dir():
        sys.exit("Run `python -m src.demo reset` first.")
    mem = work / "memory"
    print("\n== Semantic memory (memory/semantic_memory.json) ==")
    records = [r for r in json.loads((mem / "semantic_memory.json").read_text(encoding="utf-8"))["records"]
               if r.get("user") == USER_ID]
    for r in records:
        print(f"  {r['status']:<10} {r['key']:<28} = {r['value']:<22} (turn {r['source_turn']})")
    if not records:
        print("  (none)")

    print("\n== Episodic memory stream (memory/episodic_memory.jsonl) ==")
    episodes = [json.loads(line) for line in (mem / "episodic_memory.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
    episodes = [e for e in episodes if e.get("user") == USER_ID]
    for e in episodes:
        print(f"  {e['timestamp'][:19]}  session {e.get('session')} turn {e.get('turn')}  "
              f"importance {e.get('importance')}  [{e.get('event_type')}]  {e.get('text', '')[:80]}")
    if not episodes:
        print("  (none)")

    print("\n== Reflection (memory/session_reflection.json) ==")
    path = mem / "session_reflection.json"
    reflection = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    text = json.dumps(reflection.get(USER_ID, reflection), ensure_ascii=False)
    print("  " + (text[:400] if text not in ("{}", "null") else "(none yet)"))

    print("\n== Vector index entries (memory/*_index.npz) ==")
    sem_ids, epi_ids = _index_ids(mem / "semantic_index.npz"), _index_ids(mem / "episodic_index.npz")
    print(f"  semantic_index: {len(sem_ids)} vectors   episodic_index: {len(epi_ids)} vectors")
    stored = {r["record_id"] for r in records} | {e["episode_id"] for e in episodes}
    orphans = [i for i in sem_ids + epi_ids if i not in stored]
    print(f"  index entries without a stored record: {len(orphans)}")

    everything = json.dumps(records + episodes + [reflection], ensure_ascii=False).lower()
    print(f"  the word 'whatsapp' appears in memory: {everything.count('whatsapp')} time(s)")

    reset_at = json.loads((DEMO_ROOT / "reset.json").read_text(encoding="utf-8"))["reset_at"]
    print("\n== Delivery bookings written since the demo reset (db/recallbot.db) ==")
    with sqlite3.connect(work / "db" / "recallbot.db") as con:
        rows = con.execute("SELECT booking_id, order_id, delivery_date, time_slot, booking_status, created_at "
                           "FROM delivery_bookings WHERE user_id = ? AND created_at >= ? ORDER BY booking_id",
                           (USER_ID, reset_at)).fetchall()
    for row in rows:
        print("  ", row)
    if not rows:
        print("  (no bookings since the reset)")


def score(query):
    if not (DEMO_ROOT / "working").is_dir():
        sys.exit("Run `python -m src.demo reset` first.")
    _isolate()
    import src.config as cfg
    from src.episodic_memory import EpisodicMemoryStore
    from src.memory_index import GeminiEmbedder, MemoryVectorIndex
    embedder = GeminiEmbedder()
    embedder.context = {"config": CONFIG, "user": USER_ID, "session": "demo_score", "turn": 0}
    store = EpisodicMemoryStore(index=MemoryVectorIndex(cfg.MEMORY_DIR / "episodic_index.npz", embedder))
    ranked = store.retrieve(user=USER_ID, query=query, top_k=5,
                            query_vector=embedder(query, "RETRIEVAL_QUERY"))
    print(f"Query: {query}")
    print("score = (0.25 x recency + 0.25 x importance + 0.50 x relevance) / 1.0;"
          " recency = exp(-age_days / 30); importance = rating / 10; relevance = cosine")
    for r in ranked:
        print(f"  {r['retrieval_score']:.3f} = 0.25 x {r['recency_score']:.3f} + 0.25 x {r['importance_score']:.2f}"
              f" + 0.50 x {r['relevance_score']:.3f}   [{r.get('event_type')}] {r.get('text', '')[:60]}")


FAILURE_RUNS = (("v1 (before fix)", "eval_20261205T063100_785b2655"),
                ("v2 (after fix)", "evalv2_hybrid_mem_20261205"))


def failure(turn=39):
    """Recorded failure F02 (docs/error_analysis.md, failure 2): v1 vs v2 at the same turn."""
    print(f"Recorded hybrid_mem Session B, turn {turn} (docs/error_analysis.md, failure 2)")
    for label, run in FAILURE_RUNS:
        path = PROJECT_ROOT / "results" / "evaluation_runs" / run / CONFIG / "transcripts" / "session_B.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        ok = [r for r in rows if int(r.get("turn_id", 0)) == turn and r.get("status") == "ok"]
        if ok:
            print(f"\n[{label}] run {run}")
            print(f"  User: {ok[-1].get('user')}")
            print(f"  Bot:  {ok[-1].get('assistant')}")


PLAY_SESSIONS = {
    "A": ["Mujhe delivery evening mein prefer hai.",
          "Please contact me on WhatsApp for order updates.",
          "The headphones delivered with ORD-101 were damaged. I want to report this.",
          "I want to book a delivery slot for order ORD-101.",
          "Saturday, 12 December 2026.",
          "Evening slot, please.",
          "YES, please confirm the booking.",
          ":quit"],
    "B1": ["What delivery time do I currently prefer?",
           "Do you remember what happened with my headphones order?",
           "Please forget my WhatsApp contact preference.",
           ":quit"],
    "B2": ["Which contact channel did I ask you to use?",
           "Refund ab kitne business days mein complete ho sakta hai?",
           ":quit"],
}
SCORE_QUERY = "Do you remember what happened with my headphones order?"


def _banner(title, wait):
    import time
    print("\n" + "#" * 72)
    print(f"#  {title}")
    print("#" * 72, flush=True)
    time.sleep(wait)


def _step(args, pause=6.0, script=None):
    """Run one demo command as its own process (a real restart each time)."""
    import subprocess
    cmd = [sys.executable, "-m", "src.demo", *args]
    if script:
        cmd += ["--script", json.dumps(script), "--pause", str(pause)]
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def _show_code(path, start, end, wait):
    import time
    lines = (PROJECT_ROOT / path).read_text(encoding="utf-8").splitlines()
    print(f"--- {path}, lines {start}-{end} ---")
    for i in range(start, end + 1):
        print(f"{i:4d}  {lines[i - 1]}")
    sys.stdout.flush()
    time.sleep(wait)


def play(pause=6.0):
    """The whole Task 6(a) demo, hands-free, for a screen recording."""
    import time
    reset()
    _banner("RecallBot V25 - e-commerce orders and returns, Twist D: Hinglish (live demo)", 18)
    _banner("1. Session A (new process): facts, a complaint, a booking confirmed with YES", 3)
    _step(["chat", "--session", "A"], pause, PLAY_SESSIONS["A"])
    _banner("2. Process ended. What is on disk now?", 2)
    _step(["show"])
    time.sleep(12)
    _banner("3. Session B (new process): recall a fact and an episode, then forget", 3)
    _step(["chat", "--session", "B"], pause, PLAY_SESSIONS["B1"])
    _banner("4. Restart again (third process): is the forgotten fact gone? KB answer with cited chunk", 3)
    _step(["chat", "--session", "B"], pause, PLAY_SESSIONS["B2"])
    _step(["show"])
    time.sleep(12)
    _banner("5. One failure case: F02, v1 vs v2 (docs/error_analysis.md, failure 2)", 2)
    _step(["failure"])
    time.sleep(22)
    _banner("6. My episodic scoring function: recency + importance + relevance", 2)
    _step(["score", SCORE_QUERY])
    time.sleep(10)
    _show_code("src/episodic_memory.py", 156, 166, 2)
    _show_code("src/episodic_memory.py", 196, 208, 30)
    _banner("All calls are logged to logs/calls.jsonl.  Thank you.", 8)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("reset")
    c = sub.add_parser("chat")
    c.add_argument("--session", choices=["A", "B"], required=True)
    c.add_argument("--script", help=argparse.SUPPRESS)
    c.add_argument("--pause", type=float, default=6.0, help=argparse.SUPPRESS)
    pl = sub.add_parser("play")
    pl.add_argument("--pause", type=float, default=6.0,
                    help="Seconds to wait after each reply before typing the next line.")
    sub.add_parser("show")
    s = sub.add_parser("score")
    s.add_argument("query")
    sub.add_parser("failure")
    args = parser.parse_args(argv)
    if args.command == "reset":
        reset()
    elif args.command == "chat":
        chat(args.session, json.loads(args.script) if args.script else None, args.pause)
    elif args.command == "play":
        play(args.pause)
    elif args.command == "show":
        show()
    elif args.command == "failure":
        failure()
    else:
        score(args.query)


if __name__ == "__main__":
    main()
