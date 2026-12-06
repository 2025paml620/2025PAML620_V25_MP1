"""
RecallBot V25 - semantic + episodic memory console.

This remains a memory-integration harness. It records explicit stable facts
and significant events, persists Session A reflection, and reloads it in B.
It does not yet generate Gemini conversational responses.
"""

import argparse
import uuid
from pathlib import Path

from src.config import (
    create_project_directories, PROJECT_NAME, VARIANT, DOMAIN,
    CONTEXT_WINDOW, SHORT_TERM_K, SEMANTIC_MEMORY_PATH,
    EPISODIC_MEMORY_PATH, REFLECTION_PATH,
)
from src.logger import log_call
from src.semantic_memory import SemanticMemoryStore
from src.episodic_memory import EpisodicMemoryStore
from src.fact_extractor import extract_facts, extract_forget_action


def display_facts(store: SemanticMemoryStore, user_id: str) -> None:
    facts = store.get_facts(user_id)
    if not facts:
        print("No active semantic memories stored.")
        return
    print("\nActive semantic memories:")
    for fact in facts:
        print(
            f"  - {fact['key']} = {fact['value']} "
            f"(source turn: {fact['source_turn']}, status: {fact['status']})"
        )


def display_episodes(store: EpisodicMemoryStore, user_id: str, query: str = "") -> None:
    episodes = (
        store.retrieve(user_id, query, top_k=5)
        if query else store.get_episodes(user_id)
    )
    if not episodes:
        print("No episodic memories stored.")
        return
    print("\nEpisodic memories:")
    for episode in episodes:
        score = episode.get("retrieval_score")
        score_text = f", score={score:.3f}" if score is not None else ""
        print(
            f"  - [{episode['event_type']}; importance {episode['importance']}/10] "
            f"{episode['text']} (Session {episode['session']}, "
            f"turn {episode['turn']}{score_text})"
        )


def record_detected_event(message, episodic_store, user_id, session, turn):
    """Conservative rule-based event capture; ignores ordinary filler."""
    text = message.strip()
    lower = text.lower()
    event_rules = [
        ("booking", ("booked", "booking", "slot confirm", "delivery slot", "appointment")),
        ("return", ("return request", "returned", "return pickup", "returning the item")),
        ("refund", ("refund", "money back", "reimbursement")),
        ("complaint", ("complaint", "damaged", "broken item", "wrong item", "not received")),
        ("cancellation", ("cancelled", "canceled", "cancellation")),
        ("decision", ("i decided", "we decided", "decision is", "i will choose")),
    ]
    for event_type, phrases in event_rules:
        if any(phrase in lower for phrase in phrases):
            importance = {
                "booking": 8, "return": 7, "refund": 8,
                "complaint": 9, "cancellation": 7, "decision": 6,
            }[event_type]
            record = episodic_store.add_episode(
                user=user_id,
                event_type=event_type,
                text=text,
                importance=importance,
                session=session,
                turn=turn,
                tags=[event_type],
            )
            print(
                f"Recorded {event_type} episode "
                f"(importance {importance}/10, id {record['episode_id'][:8]})."
            )
            return
    print("No significant event detected; no episodic record created.")


def process_user_message(message, semantic_store, episodic_store, user_id, session, turn):
    forget_action = extract_forget_action(message)
    if forget_action:
        if forget_action["action"] == "forget_user":
            deleted_facts = semantic_store.forget_user(user=user_id, session=session, turn=turn)
            deleted_episodes = episodic_store.forget_user(user_id)
            print(
                f"Forget-all processed: {deleted_facts} semantic fact record(s), "
                f"{deleted_episodes} episodic record(s), and reflection removed."
            )
        elif forget_action["action"] == "forget_fact":
            key = forget_action["key"]
            previous = semantic_store.get_fact(user_id, key)
            terms = [key.replace("_", " "), key]
            if previous:
                terms.append(previous.get("value", ""))
            deleted_facts = semantic_store.forget_fact(
                user=user_id, key=key, session=session, turn=turn
            )
            deleted_episodes = episodic_store.forget_matching(user_id, terms)
            print(
                f"Forget request processed for '{key}': "
                f"{deleted_facts} semantic fact record(s), "
                f"{deleted_episodes} related episodic record(s); reflection cleared."
            )
        display_facts(semantic_store, user_id)
        display_episodes(episodic_store, user_id)
        return

    facts = extract_facts(message)
    if facts:
        for fact in facts:
            previous = semantic_store.get_fact(user_id, fact["key"])
            record = semantic_store.add_fact(
                user=user_id, key=fact["key"], value=fact["value"],
                source_turn=turn, session=session,
            )
            if previous and previous["value"].strip().lower() != fact["value"].strip().lower():
                print(
                    f"Updated {fact['key']}: '{previous['value']}' -> "
                    f"'{record['value']}' (previous value marked superseded)."
                )
            else:
                print(f"Saved {fact['key']} = {record['value']}")
        display_facts(semantic_store, user_id)
    else:
        print("No supported stable preference detected.")

    record_detected_event(message, episodic_store, user_id, session, turn)


def parse_args():
    parser = argparse.ArgumentParser(description="Run RecallBot V25 memory integration.")
    parser.add_argument("--user-id", default="customer_001")
    parser.add_argument("--session", choices=["A", "B"], default="A")
    parser.add_argument("--start-turn", type=int, default=1)
    parser.add_argument("--memory-path", type=Path, default=SEMANTIC_MEMORY_PATH)
    parser.add_argument("--episodic-path", type=Path, default=EPISODIC_MEMORY_PATH)
    parser.add_argument("--reflection-path", type=Path, default=REFLECTION_PATH)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.start_turn < 0:
        raise SystemExit("--start-turn must be zero or a positive integer.")
    create_project_directories()

    semantic_store = SemanticMemoryStore(path=args.memory_path)
    episodic_store = EpisodicMemoryStore(
        path=args.episodic_path, reflection_path=args.reflection_path
    )

    print("=" * 58)
    print(f"{PROJECT_NAME} - {VARIANT}")
    print("=" * 58)
    print(f"Domain: {DOMAIN}")
    print(f"Context window: {CONTEXT_WINDOW} tokens")
    print(f"Short-term memory: Last {SHORT_TERM_K} turns")
    print(f"User: {args.user_id} | Session: {args.session}")
    print(f"Semantic file: {args.memory_path}")
    print(f"Episodic file: {args.episodic_path}")
    print("Commands: :memory, :episodes [query], :episode type|importance|description, :reflect, :quit")
    print("This is a memory test console, not yet the Gemini reply pipeline.")

    print("\nLoaded semantic memory from disk:")
    display_facts(semantic_store, args.user_id)
    print("\nLoaded episodic memory from disk:")
    display_episodes(episodic_store, args.user_id)

    reflection = episodic_store.get_reflection(args.user_id)
    if args.session == "B":
        print("\nSession A reflection loaded from disk:")
        print(reflection["reflection"] if reflection else "No Session A reflection found.")

    run_id = f"memory_console_{uuid.uuid4().hex[:12]}"
    log_call(
        run_id=run_id, config="hybrid_mem", user=args.user_id,
        session=args.session, turn=0, call_type="tool", model="none",
        input_tokens=0, output_tokens=0, retrieved_tokens=0, latency_ms=0,
    )

    turn = args.start_turn
    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            message = ":quit"

        if not message:
            continue
        command = message.lower()

        if command in {":quit", "quit", "exit"}:
            if args.session == "A":
                reflection = episodic_store.create_reflection(args.user_id, session="A")
                print(
                    f"Session A reflection saved to {args.reflection_path} "
                    f"({reflection['episode_count']} episode(s))."
                )
            print("Session ended. Memory files remain on disk.")
            break

        if command == ":memory":
            display_facts(semantic_store, args.user_id)
            continue

        if command.startswith(":episodes"):
            query = message[len(":episodes"):].strip()
            display_episodes(episodic_store, args.user_id, query)
            continue

        if command == ":reflect":
            reflection = episodic_store.create_reflection(args.user_id, session=args.session)
            print(f"Reflection saved: {reflection['episode_count']} episode(s).")
            print(reflection["reflection"])
            continue

        if command.startswith(":episode "):
            payload = message[len(":episode "):].strip()
            try:
                event_type, importance_text, description = payload.split("|", 2)
                record = episodic_store.add_episode(
                    user=args.user_id,
                    event_type=event_type.strip(),
                    text=description.strip(),
                    importance=int(importance_text.strip()),
                    session=args.session,
                    turn=turn,
                    tags=[event_type.strip()],
                )
                print(
                    f"Episode saved: {record['event_type']} "
                    f"(importance {record['importance']}/10, "
                    f"id {record['episode_id'][:8]})."
                )
                turn += 1
            except (ValueError, TypeError):
                print("Format: :episode event_type|importance_1_to_10|description")
            continue

        process_user_message(
            message, semantic_store, episodic_store,
            args.user_id, args.session, turn,
        )
        turn += 1


if __name__ == "__main__":
    main()
