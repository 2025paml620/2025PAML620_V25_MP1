"""Unit tests for RecallBot V25 semantic memory persistence."""

import json

from src.semantic_memory import SemanticMemoryStore


def make_store(tmp_path):
    return SemanticMemoryStore(
        path=tmp_path / "semantic_memory.json",
        enable_logging=False,
    )


def test_add_and_reload_fact(tmp_path):
    store = make_store(tmp_path)
    store.add_fact(
        user="customer_001",
        key="preferred_language",
        value="Hinglish",
        source_turn=3,
        session="A",
    )

    # A new store instance simulates a separate process/restart.
    restarted_store = make_store(tmp_path)
    fact = restarted_store.get_fact("customer_001", "preferred_language")

    assert fact is not None
    assert fact["value"] == "Hinglish"
    assert fact["source_turn"] == 3
    assert fact["status"] == "active"


def test_update_supersedes_old_value(tmp_path):
    store = make_store(tmp_path)
    store.add_fact("customer_001", "preferred_language", "Hindi", 2)
    store.add_fact("customer_001", "preferred_language", "Hinglish", 8)

    assert store.get_fact("customer_001", "preferred_language")["value"] == "Hinglish"

    all_versions = store.get_facts("customer_001", include_superseded=True)
    assert len(all_versions) == 2
    assert [r["status"] for r in all_versions].count("superseded") == 1
    assert [r["status"] for r in all_versions].count("active") == 1


def test_repeated_same_fact_does_not_duplicate(tmp_path):
    store = make_store(tmp_path)
    store.add_fact("customer_001", "preferred_language", "Hinglish", 2)
    store.add_fact("customer_001", "preferred_language", " Hinglish ", 4)

    assert len(store.get_facts("customer_001")) == 1


def test_forget_removes_fact_and_all_versions_after_restart(tmp_path):
    store = make_store(tmp_path)
    store.add_fact("customer_001", "preferred_language", "Hindi", 2)
    store.add_fact("customer_001", "preferred_language", "Hinglish", 8)

    deleted = store.forget_fact("customer_001", "preferred_language", turn=12)
    assert deleted == 2

    restarted_store = make_store(tmp_path)
    assert restarted_store.get_fact("customer_001", "preferred_language") is None
    assert restarted_store.get_facts("customer_001", include_superseded=True) == []


def test_forget_user_only_deletes_that_users_facts(tmp_path):
    store = make_store(tmp_path)
    store.add_fact("customer_001", "preferred_language", "Hinglish", 2)
    store.add_fact("customer_002", "preferred_language", "English", 2)

    assert store.forget_user("customer_001") == 1
    assert store.get_facts("customer_001") == []
    assert store.get_fact("customer_002", "preferred_language")["value"] == "English"


def test_json_has_required_project_fields(tmp_path):
    store = make_store(tmp_path)
    store.add_fact("customer_001", "preferred_language", "Hinglish", 5)

    data = json.loads((tmp_path / "semantic_memory.json").read_text(encoding="utf-8"))
    record = data["records"][0]

    for field in ["user", "key", "value", "source_turn", "date", "status"]:
        assert field in record


def test_annotation_key_aliases_share_canonical_store_key(tmp_path):
    store = make_store(tmp_path)
    store.add_fact("customer_001", "contact_channel", "WhatsApp", 7)
    store.add_fact("customer_001", "contact_preference", "Email", 8)

    versions = store.get_facts("customer_001", include_superseded=True)
    assert {record["key"] for record in versions} == {"contact_preference"}
    assert store.get_fact("customer_001", "contact_channel")["value"] == "Email"


def test_forget_canonical_key_removes_all_versions_but_keeps_unrelated_facts(tmp_path):
    store = make_store(tmp_path)
    store.add_fact("customer_001", "contact_channel", "WhatsApp", 7)
    store.add_fact("customer_001", "contact_preference", "Email", 8)
    store.add_fact("customer_001", "preferred_payment_method", "UPI", 10)

    # Simulate an older persisted record that used the annotation label.
    path = tmp_path / "semantic_memory.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["records"][0]["key"] = "contact_channel"
    path.write_text(json.dumps(data), encoding="utf-8")

    deleted = store.forget_fact("customer_001", "contact_channel", turn=29)
    restarted_store = make_store(tmp_path)
    remaining = restarted_store.get_facts("customer_001", include_superseded=True)

    assert deleted == 2
    assert len(remaining) == 1
    assert remaining[0]["key"] == "payment_preference"
    assert restarted_store.get_fact("customer_001", "contact_preference") is None
    assert restarted_store.get_fact("customer_001", "preferred_payment_method")["value"] == "UPI"
