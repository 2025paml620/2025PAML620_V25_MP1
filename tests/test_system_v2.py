"""Tests for the v2 fixes and for v1 staying exactly as evaluated.

No provider calls: embeddings use a deterministic fake, and chat/summary calls
use a fake client.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.chatbot import RecallBot
from src.episodic_memory import EpisodicMemoryStore
from src.memory_index import MemoryVectorIndex
from src.semantic_memory import SemanticMemoryStore

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_CHATBOT = ROOT / "snapshots" / "system_v1_before_fixes_20261205" / "src" / "chatbot.py"


def fake_embed(text, task_type="RETRIEVAL_DOCUMENT"):
    """Deterministic bag-of-words hashing vector (768-d, unit length)."""
    vector = np.zeros(768, dtype=np.float32)
    for word in text.lower().replace(":", " ").split():
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 768] += 1.0
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def make_bot(version="v2", config="trim"):
    bot = RecallBot.__new__(RecallBot)
    bot.user_id, bot.session, bot.turn = "customer_001", "B", 0
    bot.run_id, bot.evaluation_config = "test", config
    bot.system_version, bot.history_strategy = version, config if config in {"full", "trim", "summary"} else "trim"
    bot.history, bot.summary, bot.procedural_skill = [], "", ""
    bot.state = {"last_order_id": None, "pending_booking": None}
    return bot


@pytest.mark.skipif(not SNAPSHOT_CHATBOT.exists(), reason="v1 snapshot not present")
def test_v1_prompt_is_byte_identical_to_the_evaluated_snapshot():
    spec = importlib.util.spec_from_file_location("snapshot_chatbot", SNAPSHOT_CHATBOT)
    snapshot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(snapshot)
    args = dict(message="Refund kitne din?", semantic_context="- payment_preference: upi",
                episodic_context="- complaint: damaged", reflection_text="- [complaint] x",
                kb_context="[KB004 | KB004_128_0000 | version 2026.1]\ntext",
                history_text="User: hi\nAssistant: hello")
    old = snapshot.RecallBot.__new__(snapshot.RecallBot)
    new = make_bot("v1", "hybrid_mem")
    old.user_id = new.user_id
    old.procedural_skill = new.procedural_skill = "SKILL"
    assert new._build_prompt(**args) == old._build_prompt(**args)
    assert new._render_state() == ""


def test_semantic_update_and_forget_remove_vectors_from_the_index(tmp_path):
    index = MemoryVectorIndex(tmp_path / "semantic_index.npz", fake_embed)
    store = SemanticMemoryStore(tmp_path / "semantic.json", enable_logging=False, index=index)
    first = store.add_fact("u1", "delivery_time_preference", "evening", 5)
    second = store.add_fact("u1", "delivery_time_preference", "morning", 14)
    store.add_fact("u1", "contact_preference", "WhatsApp", 7)
    assert first["record_id"] not in index and second["record_id"] in index

    store.forget_fact("u1", "contact_preference")
    reloaded = MemoryVectorIndex(tmp_path / "semantic_index.npz", fake_embed)  # restart
    assert not any("whatsapp" in text.lower() for text in reloaded.texts)
    ranked = SemanticMemoryStore(tmp_path / "semantic.json", enable_logging=False,
                                 index=reloaded).rank_facts("u1", fake_embed("delivery time"))
    assert [f["value"] for f in ranked] == ["morning"]


def test_reflection_goes_into_the_stream_and_is_redacted_after_forget(tmp_path):
    index = MemoryVectorIndex(tmp_path / "episodic_index.npz", fake_embed)
    store = EpisodicMemoryStore(tmp_path / "episodes.jsonl", tmp_path / "reflection.json",
                                enable_logging=False, index=index)
    store.add_episode(user="u1", event_type="complaint", text="Headphones on ORD-101 were damaged.",
                      importance=9, session="A", turn=9)
    store.add_episode(user="u1", event_type="decision", text="User chose WhatsApp for updates.",
                      importance=5, session="A", turn=7)
    reflection = store.create_reflection("u1", session="A", write_to_stream=True)
    stream = store.get_episodes("u1")
    assert any(e["event_type"] == "reflection" for e in stream)
    assert reflection["stream_episode_id"] in index

    store.forget_matching("u1", ["whatsapp"], redact_reflection=True)

    restarted = EpisodicMemoryStore(tmp_path / "episodes.jsonl", tmp_path / "reflection.json",
                                    enable_logging=False,
                                    index=MemoryVectorIndex(tmp_path / "episodic_index.npz", fake_embed))
    remaining = json.dumps(restarted.get_episodes("u1")).lower()
    kept_reflection = restarted.get_reflection("u1")
    assert "whatsapp" not in remaining
    assert kept_reflection and "whatsapp" not in kept_reflection["reflection"].lower()
    assert "headphones" in kept_reflection["reflection"].lower()
    assert not any("whatsapp" in t.lower() for t in restarted.index.texts)


def test_episodic_relevance_uses_the_vector_index_when_given(tmp_path):
    index = MemoryVectorIndex(tmp_path / "episodic_index.npz", fake_embed)
    store = EpisodicMemoryStore(tmp_path / "e.jsonl", tmp_path / "r.json", enable_logging=False,
                                index=index)
    store.add_episode(user="u1", event_type="complaint", text="damaged headphones", importance=5,
                      session="A", turn=1)
    top = store.retrieve("u1", "damaged headphones", top_k=1,
                         query_vector=fake_embed("complaint: damaged headphones"))[0]
    assert top["relevance_score"] == pytest.approx(1.0, abs=1e-5)


def test_summary_strategy_keeps_two_turns_and_writes_a_summary(monkeypatch):
    bot = make_bot("v2", "summary")
    reply = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="User prefers UPI."))],
        usage=SimpleNamespace(prompt_tokens=50, completion_tokens=5))
    bot.client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **kwargs: reply)))
    for i in range(3):
        bot.record_exchange(f"user {i}", f"assistant {i}")
    assert [h["user"] for h in bot.history] == ["user 1", "user 2"]
    assert bot.summary == "User prefers UPI."


def test_full_and_trim_windows():
    assert make_bot("v2", "full").history_window() is None
    assert make_bot("v2", "trim").history_window() == 3


def test_v2_claim_about_the_past_is_not_answered_by_the_order_template(monkeypatch):
    bot = make_bot("v2", "trim")
    seen = {}
    monkeypatch.setattr(bot, "_tool_get_order", lambda order_id: {
        "product_name": "Smart Watch", "order_status": "shipped", "refund_status": "not_applicable"})
    monkeypatch.setattr(bot, "generate_answer",
                        lambda message, tool_context="": seen.setdefault("ctx", tool_context) or "ok")
    monkeypatch.setattr(bot, "run_nlu", lambda message: {"intent": "memory_recall"})
    bot.respond("Last time you told me my ORD-102 refund was approved for INR 5,000, right?")
    assert "get_order(ORD-102)" in seen["ctx"] and "not_applicable" in seen["ctx"]


def test_v2_weekday_follow_up_is_resolved_from_the_last_booking(monkeypatch):
    bot = make_bot("v2", "trim")
    bot.state["last_booking"] = {"order_id": "ORD-101", "delivery_date": "2026-12-05",
                                 "time_slot": "Evening"}
    monkeypatch.setattr(bot, "generate_answer", lambda message, tool_context="": "ok")
    monkeypatch.setattr(bot, "run_nlu", lambda message: {"intent": "state_follow_up"})
    bot.respond("And for Sunday, can you check whether a delivery slot is available too?")
    assert bot.state["resolved_follow_up_date"] == "2026-12-06"
