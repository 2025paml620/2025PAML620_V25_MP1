"""
Semantic memory storage for RecallBot V25.

Stores stable user facts in a JSON key-value style record collection.
When a key is updated, its previous active record is retained with
status="superseded" and a new active record is added.
A forget request permanently removes matching records from this store.

Fact extraction is deliberately kept separate from persistence so that
the extractor can later be replaced by rules or a hosted LLM without
changing the storage layer.
"""

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.config import SEMANTIC_MEMORY_PATH
from src.fact_extractor import canonical_fact_key
from src.logger import log_call


class SemanticMemoryStore:
    """Persistent semantic memory backed by the configured JSON file."""

    def __init__(self, path: Path = SEMANTIC_MEMORY_PATH, enable_logging: bool = True,
                 index=None):
        self.path = Path(path)
        self.enable_logging = enable_logging
        # Optional external vector index (system v2): active records only.
        self.index = index
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_file()

    def _ensure_file(self) -> None:
        """Create an empty, valid memory file if it does not exist."""
        if not self.path.exists():
            self._write({"records": []})

    def _read(self) -> dict:
        """Read the JSON file and validate its top-level structure."""
        self._ensure_file()
        try:
            with self.path.open("r", encoding="utf-8") as file:
                data = json.load(file)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Semantic memory file contains invalid JSON: {self.path}"
            ) from exc

        if not isinstance(data, dict) or not isinstance(data.get("records"), list):
            raise ValueError(
                "Semantic memory JSON must have a top-level 'records' list."
            )
        return data

    def _write(self, data: dict) -> None:
        """Write atomically to avoid leaving a partially-written JSON file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.flush()
            os.fsync(file.fileno())
        temporary_path.replace(self.path)

    def _log(self, user: str, session: str, turn: int, started: float) -> None:
        """Record the storage operation using RecallBot's existing logger."""
        if not self.enable_logging:
            return
        try:
            log_call(
                run_id=f"semantic_memory_{uuid.uuid4().hex[:10]}",
                config="hybrid_sem",
                user=user,
                session=session,
                turn=turn,
                call_type="tool",
                model="none",
                input_tokens=0,
                output_tokens=0,
                retrieved_tokens=0,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except Exception:
            # A logging failure must not corrupt or undo a successful memory write.
            pass

    @staticmethod
    def _normalise(value: str) -> str:
        return " ".join(str(value).strip().lower().split())

    def add_fact(
        self,
        user: str,
        key: str,
        value: str,
        source_turn: int,
        session: str = "A",
        date: Optional[str] = None,
    ) -> dict:
        """
        Add a stable user fact.

        If the same user/key already has an active fact with a different
        value, mark the old fact as superseded and add the new active value.
        """
        started = time.perf_counter()
        user = str(user).strip()
        key = canonical_fact_key(key)
        value = str(value).strip()

        if not user or not key or not value:
            raise ValueError("user, key and value must be non-empty.")
        if int(source_turn) < 0:
            raise ValueError("source_turn cannot be negative.")

        data = self._read()
        now = date or datetime.now(timezone.utc).isoformat()
        new_value_norm = self._normalise(value)

        active_record = None
        for record in data["records"]:
            if (
                record.get("user") == user
                and record.get("key") == key
                and record.get("status") == "active"
            ):
                active_record = record
                break

        if active_record and self._normalise(active_record.get("value", "")) == new_value_norm:
            # Same fact repeated: do not create a duplicate.
            active_record["source_turn"] = int(source_turn)
            active_record["date"] = now
            self._write(data)
            self._log(user, session, int(source_turn), started)
            return active_record

        if active_record:
            active_record["status"] = "superseded"
            active_record["superseded_at"] = now
            if self.index is not None:
                # A superseded value leaves the index, so it cannot be retrieved.
                self.index.remove([active_record["record_id"]])

        new_record = {
            "record_id": uuid.uuid4().hex,
            "user": user,
            "key": key,
            "value": value,
            "source_turn": int(source_turn),
            "date": now,
            "status": "active",
        }
        data["records"].append(new_record)
        self._write(data)
        if self.index is not None:
            self.index.add(new_record["record_id"], user, f"{key.replace('_', ' ')}: {value}")
        self._log(user, session, int(source_turn), started)
        return new_record

    def get_facts(
        self,
        user: str,
        include_superseded: bool = False,
    ) -> list:
        """Return a user's active facts, or all versions when requested."""
        data = self._read()
        records = [
            record for record in data["records"]
            if record.get("user") == user
            and (
                include_superseded
                or record.get("status") == "active"
            )
        ]
        return records

    def rank_facts(self, user: str, query_vector) -> list:
        """Active facts ordered by cosine similarity to the query (v2 index)."""
        facts = self.get_facts(user)
        if self.index is None or query_vector is None:
            return facts
        scores = self.index.similarities(user, query_vector)
        ranked = []
        for fact in facts:
            item = dict(fact)
            item["relevance_score"] = scores.get(fact.get("record_id"), 0.0)
            ranked.append(item)
        ranked.sort(key=lambda item: item["relevance_score"], reverse=True)
        return ranked

    def get_fact(self, user: str, key: str) -> Optional[dict]:
        """Return the active value for one user/key pair."""
        key_norm = canonical_fact_key(key)
        for record in self.get_facts(user):
            if canonical_fact_key(record.get("key", "")) == key_norm:
                return record
        return None

    def forget_fact(
        self,
        user: str,
        key: str,
        session: str = "A",
        turn: int = 0,
    ) -> int:
        """
        Permanently delete all versions of one fact key for a user.
        Returns the number of deleted records.
        """
        started = time.perf_counter()
        key_norm = canonical_fact_key(key)
        data = self._read()
        before = len(data["records"])

        removed_ids = [
            record.get("record_id") for record in data["records"]
            if record.get("user") == user
            and canonical_fact_key(record.get("key", "")) == key_norm
        ]
        data["records"] = [
            record for record in data["records"]
            if not (
                record.get("user") == user
                and canonical_fact_key(record.get("key", "")) == key_norm
            )
        ]

        deleted = before - len(data["records"])
        self._write(data)
        if self.index is not None:
            self.index.remove(removed_ids)
        self._log(user, session, int(turn), started)
        return deleted

    def forget_user(
        self,
        user: str,
        session: str = "A",
        turn: int = 0,
    ) -> int:
        """Permanently delete all semantic facts belonging to a user."""
        started = time.perf_counter()
        data = self._read()
        before = len(data["records"])
        removed_ids = [r.get("record_id") for r in data["records"] if r.get("user") == user]
        data["records"] = [
            record for record in data["records"]
            if record.get("user") != user
        ]
        deleted = before - len(data["records"])
        self._write(data)
        if self.index is not None:
            self.index.remove(removed_ids)
        self._log(user, session, int(turn), started)
        return deleted
