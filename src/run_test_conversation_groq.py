"""
Run the V25 evaluation conversation with Groq and bounded retries.

Recommended first clean run:
    python -m src.run_test_conversation --session A --fresh

Then, in a separate process:
    python -m src.run_test_conversation --session B

--fresh is intended for Session A only. It archives an earlier partial
transcript and clears this evaluation user's semantic/episodic memory before
replaying Session A from turn 1. It does NOT delete logs or the SQLite database.
"""

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

from src.config import PROJECT_ROOT
from src.chatbot import RecallBot, CHAT_MODEL
from src.semantic_memory import SemanticMemoryStore
from src.episodic_memory import EpisodicMemoryStore

DATASET_PATH = PROJECT_ROOT / "data" / "test_conversation.json"
TRANSCRIPT_DIR = PROJECT_ROOT / "results" / "conversation_runs"
MAX_ATTEMPTS = 3
RETRY_DELAYS_SECONDS = [2, 5]
PROVIDER = 'groq'


def is_retryable_server_error(exc: Exception) -> bool:
    """Retry transient server errors; do not loop on auth or quota failures."""
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
    if status_code is not None:
        return int(status_code) in {500, 502, 503, 504}
    message = str(exc).upper()
    return any(
        marker in message
        for marker in (
            "500", "502", "503", "504",
            "INTERNAL SERVER ERROR", "BAD GATEWAY",
            "SERVICE UNAVAILABLE",
        )
    )


def archive_existing_transcript(path: Path) -> None:
    """Keep the partial run for audit; never overwrite or delete it."""
    if path.exists() and path.stat().st_size:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archived = path.with_name(f"{path.stem}_partial_{stamp}{path.suffix}")
        path.replace(archived)
        print(f"Previous partial transcript archived at: {archived}")


def backup_memory_folder() -> Path | None:
    """Back up all existing memory files before a clean Groq Session A run."""
    memory_dir = PROJECT_ROOT / "memory"
    if not memory_dir.exists():
        return None

    backup_root = PROJECT_ROOT / "results" / "backups"
    backup_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_root / f"memory_before_groq_{stamp}"
    shutil.copytree(memory_dir, backup_path)
    print(f"Memory backup created at: {backup_path}")
    return backup_path


def clear_evaluation_memory(user_id: str) -> None:
    """Clear only this evaluation user's semantic and episodic records."""
    semantic = SemanticMemoryStore(enable_logging=False)
    episodic = EpisodicMemoryStore(enable_logging=False)

    semantic_deleted = semantic.forget_user(user_id)
    episodic_deleted = episodic.forget_user(user_id)

    print(f"Cleared semantic records for {user_id}: {semantic_deleted}")
    print(f"Cleared episodic records for {user_id}: {episodic_deleted}")
    print("Memory backup is preserved under results/backups.")
    print("The SQLite database and logs were not deleted.")


def main():
    parser = argparse.ArgumentParser(
        description="Run RecallBot V25 Session A or Session B."
    )
    parser.add_argument("--session", choices=["A", "B"], required=True)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="For Session A: back up memory, archive prior Groq transcript, and restart cleanly.",
    )
    args = parser.parse_args()

    if args.fresh and args.session != "A":
        parser.error("--fresh is only valid for Session A.")

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    session_data = next(
        session for session in dataset["sessions"]
        if session["session_id"] == args.session
    )
    user_id = dataset.get("user_id", "customer_001")

    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    transcript_path = TRANSCRIPT_DIR / f"session_{args.session}_groq.jsonl"

    if args.fresh:
        # Preserve the earlier Gemini memory evidence before starting a
        # clean, provider-consistent Groq evaluation.
        backup_memory_folder()
        archive_existing_transcript(transcript_path)
        clear_evaluation_memory(user_id)
    elif transcript_path.exists() and transcript_path.stat().st_size:
        print(
            f"WARNING: {transcript_path} already exists. "
            "For a clean Session A replay, make a memory backup and use --fresh."
        )

    # A new RecallBot object is created for this process.
    bot = RecallBot(user_id=user_id, session=args.session)

    if args.session == "B":
        # Session B source turns continue globally from 26.
        bot.turn = 25

    print(f"\nRunning Session {args.session}")
    print(
        f"Turns: {session_data['turn_range'][0]}-"
        f"{session_data['turn_range'][1]}"
    )
    print(f"Provider: {PROVIDER}")
    print(f"Model: {CHAT_MODEL}")
    print("Each turn gets at most three attempts for transient 5xx server errors.")
    print("Authentication and quota errors are not retried repeatedly.")
    print("Failed turns are recorded honestly; the runner will continue.\n")

    successful = 0
    failed = []

    with transcript_path.open("a", encoding="utf-8") as transcript:
        for item in session_data["turns"]:
            turn_id = item["turn_id"]
            user_text = item["text"]

            print("=" * 78)
            print(f"USER TURN {turn_id}: {user_text}")

            answer = None
            status = "error"
            # respond() increments the internal counter at entry. Restore it
            # before a retry so one source turn keeps one turn number.
            turn_before_attempts = bot.turn

            for attempt in range(1, MAX_ATTEMPTS + 1):
                bot.turn = turn_before_attempts
                try:
                    answer = bot.respond(user_text)
                    status = "ok"
                    break
                except Exception as exc:
                    answer = f"ERROR: {type(exc).__name__}: {exc}"
                    retryable = is_retryable_server_error(exc)

                    print(
                        f"Attempt {attempt}/{MAX_ATTEMPTS} failed "
                        f"for turn {turn_id}: {type(exc).__name__}: {exc}"
                    )

                    if not retryable or attempt == MAX_ATTEMPTS:
                        break

                    delay = RETRY_DELAYS_SECONDS[attempt - 1]
                    print(f"Temporary server error. Retrying this turn in {delay} seconds...")
                    time.sleep(delay)

            if status == "ok":
                successful += 1
            else:
                failed.append(turn_id)

            print(f"\nRECALLBOT [{status.upper()}]: {answer}\n")

            record = {
                "dataset_id": dataset["dataset_id"],
                "session": args.session,
                "turn_id": turn_id,
                "user": user_text,
                "language": item.get("language"),
                "intent": item.get("intent"),
                "expected_system_action": item.get("expected_system_action"),
                "assistant": answer,
                "status": status,
                "attempt_limit": MAX_ATTEMPTS,
                "run_id": bot.run_id,
                "provider": PROVIDER,
                "model": CHAT_MODEL,
            }
            transcript.write(json.dumps(record, ensure_ascii=False) + "\n")
            transcript.flush()

    # Reflection is saved after the full Session A dataset has been attempted.
    if args.session == "A":
        reflection = bot.episodic.create_reflection(user_id, session="A")
        print(
            "\nSession A reflection saved. "
            f"Episodes included: {reflection.get('episode_count', 'unknown')}"
        )

    total = len(session_data["turns"])
    print("\n" + "=" * 78)
    print(f"SESSION {args.session} RUN SUMMARY")
    print(f"Turns attempted: {total}")
    print(f"Successful turns: {successful}")
    print(f"Failed turns: {len(failed)}")
    if failed:
        print(f"Failed turn IDs: {failed}")
        print("Do not treat this run as a fully successful session.")
    else:
        print("All turns completed successfully.")
    print(f"Transcript: {transcript_path}")


if __name__ == "__main__":
    main()
