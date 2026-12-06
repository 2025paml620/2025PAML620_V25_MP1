"""Tests for episodic persistence, scoring, reflection and forget behavior."""

import json
from datetime import datetime, timezone, timedelta

from src.episodic_memory import EpisodicMemoryStore


def make_store(tmp_path):
    return EpisodicMemoryStore(
        path=tmp_path / "episodic_memory.jsonl",
        reflection_path=tmp_path / "session_reflection.json",
        enable_logging=False,
    )


def test_add_episode_persists_and_reloads(tmp_path):
    store = make_store(tmp_path)
    store.add_episode("u1", "booking", "Customer booked Saturday delivery", 8, "A", 4)
    reloaded = make_store(tmp_path)
    records = reloaded.get_episodes("u1")
    assert len(records) == 1
    assert records[0]["event_type"] == "booking"
    assert records[0]["importance"] == 8
    assert records[0]["turn"] == 4


def test_importance_validation(tmp_path):
    store = make_store(tmp_path)
    try:
        store.add_episode("u1", "complaint", "Damaged item", 11, "A", 1)
    except ValueError as exc:
        assert "importance" in str(exc)
    else:
        raise AssertionError("Expected importance validation error")


def test_retrieval_returns_ranked_scores(tmp_path):
    store = make_store(tmp_path)
    now = datetime.now(timezone.utc)
    store.add_episode(
        "u1", "booking", "Customer confirmed Saturday delivery booking",
        8, "A", 3, timestamp=(now - timedelta(days=1)).isoformat()
    )
    store.add_episode(
        "u1", "complaint", "Customer reported damaged headphones",
        9, "A", 8, timestamp=(now - timedelta(days=20)).isoformat()
    )
    results = store.retrieve("u1", "Saturday delivery booking", top_k=2, now=now)
    assert len(results) == 2
    assert results[0]["retrieval_score"] >= results[1]["retrieval_score"]
    assert all(0 <= item["relevance_score"] <= 1 for item in results)


def test_reflection_is_saved_and_available_after_reload(tmp_path):
    store = make_store(tmp_path)
    store.add_episode("u1", "refund", "Refund request raised for order ORD-101", 8, "A", 7)
    reflection = store.create_reflection("u1", "A")
    reloaded = make_store(tmp_path)
    loaded = reloaded.get_reflection("u1")
    assert loaded["episode_count"] == 1
    assert "ORD-101" in loaded["reflection"]
    assert reflection["source_episode_ids"] == loaded["source_episode_ids"]


def test_forget_matching_removes_episode_and_clears_reflection(tmp_path):
    store = make_store(tmp_path)
    store.add_episode("u1", "booking", "Customer booked Saturday delivery", 8, "A", 3)
    store.add_episode("u1", "complaint", "Customer reported damaged headphones", 9, "A", 5)
    store.create_reflection("u1", "A")
    deleted = store.forget_matching("u1", ["Saturday"])
    assert deleted == 1
    assert len(store.get_episodes("u1")) == 1
    assert store.get_reflection("u1") is None


def test_forget_user_removes_all_episodes_and_reflection(tmp_path):
    store = make_store(tmp_path)
    store.add_episode("u1", "booking", "Booked Saturday", 8, "A", 3)
    store.add_episode("u2", "refund", "Refund for order ORD-200", 8, "A", 4)
    store.create_reflection("u1", "A")
    assert store.forget_user("u1") == 1
    assert store.get_episodes("u1") == []
    assert store.get_reflection("u1") is None
    assert len(store.get_episodes("u2")) == 1


def test_session_b_loads_session_a_episodes_and_reflection_in_new_process(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    episodic_file = tmp_path / "episodic_memory.jsonl"
    reflection_file = tmp_path / "session_reflection.json"
    semantic_file = tmp_path / "semantic_memory.json"

    command_a = [
        sys.executable, "-m", "src.main",
        "--user-id", "process_customer",
        "--session", "A",
        "--start-turn", "1",
        "--memory-path", str(semantic_file),
        "--episodic-path", str(episodic_file),
        "--reflection-path", str(reflection_file),
    ]
    result_a = subprocess.run(
        command_a,
        cwd=project_root,
        input="I booked the Saturday delivery slot\n:quit\n",
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    assert "Recorded booking episode" in result_a.stdout
    assert reflection_file.exists()

    command_b = [
        sys.executable, "-m", "src.main",
        "--user-id", "process_customer",
        "--session", "B",
        "--start-turn", "26",
        "--memory-path", str(semantic_file),
        "--episodic-path", str(episodic_file),
        "--reflection-path", str(reflection_file),
    ]
    result_b = subprocess.run(
        command_b,
        cwd=project_root,
        input=":quit\n",
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    assert "Session A reflection loaded from disk" in result_b.stdout
    assert "Saturday delivery slot" in result_b.stdout
