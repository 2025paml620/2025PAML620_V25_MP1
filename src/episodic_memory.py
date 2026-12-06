"""
Episodic memory for RecallBot V25.

Stores timestamped events (bookings, returns, complaints, decisions) as JSONL.
Retrieval combines recency, importance and cosine relevance. The default
relevance vector is a transparent bag-of-words vector; an embedding function
can be injected later without changing the storage interface.
"""

import json
import math
import re
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from src.config import EPISODIC_MEMORY_PATH, REFLECTION_PATH
from src.logger import log_call


class EpisodicMemoryStore:
    def __init__(
        self,
        path: Path = EPISODIC_MEMORY_PATH,
        reflection_path: Path = REFLECTION_PATH,
        enable_logging: bool = True,
        index=None,
    ):
        # Optional external vector index (system v2) for relevance.
        self.index = index
        self.path = Path(path)
        self.reflection_path = Path(reflection_path)
        self.enable_logging = enable_logging
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.reflection_path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    @staticmethod
    def _tokens(text: str) -> Counter:
        return Counter(re.findall(r"[a-z0-9]+", str(text).lower()))

    @classmethod
    def _cosine_similarity(cls, left: str, right: str) -> float:
        """Cosine similarity over token-count vectors (0.0 to 1.0)."""
        a = cls._tokens(left)
        b = cls._tokens(right)
        if not a or not b:
            return 0.0
        common = set(a) & set(b)
        dot = sum(a[token] * b[token] for token in common)
        norm_a = math.sqrt(sum(value * value for value in a.values()))
        norm_b = math.sqrt(sum(value * value for value in b.values()))
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

    def _read_all(self) -> list:
        records = []
        if not self.path.exists():
            return records
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid episodic JSONL at line {line_number}"
                    ) from exc
                if not isinstance(record, dict):
                    raise ValueError(f"Episodic record at line {line_number} is not an object.")
                records.append(record)
        return records

    def _write_all(self, records: list) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        temp_path.replace(self.path)

    def _log(
        self, user: str, session: str, turn: int, started: float,
        call_type: str = "tool",
    ) -> None:
        if not self.enable_logging:
            return
        try:
            log_call(
                run_id=f"episodic_memory_{uuid.uuid4().hex[:10]}",
                config="hybrid_mem",
                user=user,
                session=session,
                turn=turn,
                call_type=call_type,
                model="none",
                input_tokens=0,
                output_tokens=0,
                retrieved_tokens=0,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except Exception:
            # Logging must not undo a successfully persisted episode.
            pass

    def add_episode(
        self,
        user: str,
        event_type: str,
        text: str,
        importance: int,
        session: str,
        turn: int,
        tags: Optional[list] = None,
        timestamp: Optional[str] = None,
    ) -> dict:
        """Append one timestamped event. Importance must be between 1 and 10."""
        started = time.perf_counter()
        user, event_type, text = str(user).strip(), str(event_type).strip(), str(text).strip()
        if not user or not event_type or not text:
            raise ValueError("user, event_type and text must be non-empty.")
        if not 1 <= int(importance) <= 10:
            raise ValueError("importance must be between 1 and 10.")
        if int(turn) < 0:
            raise ValueError("turn cannot be negative.")

        record = {
            "episode_id": uuid.uuid4().hex,
            "user": user,
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
            "session": str(session),
            "turn": int(turn),
            "event_type": event_type,
            "text": text,
            "importance": int(importance),
            "tags": [str(tag).strip().lower() for tag in (tags or []) if str(tag).strip()],
        }
        records = self._read_all()
        records.append(record)
        self._write_all(records)
        if self.index is not None:
            self.index.add(record["episode_id"], user, f"{event_type}: {text}")
        self._log(user, str(session), int(turn), started)
        return record

    def get_episodes(self, user: str, session: Optional[str] = None) -> list:
        records = [r for r in self._read_all() if r.get("user") == user]
        if session is not None:
            records = [r for r in records if r.get("session") == session]
        return records

    def retrieve(
        self,
        user: str,
        query: str,
        top_k: int = 5,
        recency_weight: float = 0.25,
        importance_weight: float = 0.25,
        relevance_weight: float = 0.50,
        half_life_days: float = 30.0,
        now: Optional[datetime] = None,
        query_vector=None,
    ) -> list:
        """
        Rank episodes using a weighted sum:
        recency = exp(-age_days / half_life_days)
        importance = importance / 10
        relevance = cosine similarity of token-count vectors.
        """
        weights = (recency_weight, importance_weight, relevance_weight)
        if any(weight < 0 for weight in weights) or sum(weights) <= 0:
            raise ValueError("Retrieval weights must be non-negative with a positive sum.")
        if half_life_days <= 0:
            raise ValueError("half_life_days must be positive.")

        now = now or datetime.now(timezone.utc)
        total_weight = sum(weights)
        ranked = []
        dense = (
            self.index.similarities(user, query_vector)
            if self.index is not None and query_vector is not None else {}
        )

        for record in self.get_episodes(user):
            try:
                event_time = datetime.fromisoformat(record["timestamp"].replace("Z", "+00:00"))
                if event_time.tzinfo is None:
                    event_time = event_time.replace(tzinfo=timezone.utc)
            except (KeyError, ValueError):
                continue

            age_days = max(0.0, (now - event_time).total_seconds() / 86400.0)
            recency = math.exp(-age_days / half_life_days)
            importance = int(record.get("importance", 1)) / 10.0
            if record.get("episode_id") in dense:
                # v2: cosine of Gemini embeddings, clipped to [0, 1].
                relevance = min(1.0, max(0.0, dense[record["episode_id"]]))
            else:
                relevance = self._cosine_similarity(query, record.get("text", "") + " " + " ".join(record.get("tags", [])))
            score = (
                recency_weight * recency
                + importance_weight * importance
                + relevance_weight * relevance
            ) / total_weight

            result = dict(record)
            result.update({
                "recency_score": recency,
                "importance_score": importance,
                "relevance_score": relevance,
                "retrieval_score": score,
            })
            ranked.append(result)

        ranked.sort(key=lambda item: item["retrieval_score"], reverse=True)
        self._log(user, "unknown", 0, time.perf_counter(), call_type="tool")
        return ranked[:max(0, int(top_k))]

    def create_reflection(self, user: str, session: str = "A",
                          write_to_stream: bool = False) -> dict:
        """
        Persist a deterministic reflection over the user's session episodes.
        With write_to_stream (system v2) the reflection is also appended to the
        memory stream as an episode of type "reflection", so it is retrieved
        and scored like any other memory in later sessions.
        """
        episodes = [
            e for e in self.get_episodes(user, session=session)
            if e.get("event_type") not in {"reflection", "forget_audit"}
        ]
        # Keep the reflection concise and traceable to the source episode IDs.
        selected = sorted(
            episodes,
            key=lambda item: (int(item.get("importance", 1)), item.get("timestamp", "")),
            reverse=True,
        )[:10]
        reflection = {
            "user": user,
            "session": session,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "episode_count": len(episodes),
            "source_episode_ids": [item["episode_id"] for item in selected],
            "reflection": "\n".join(
                f"- [{item['event_type']}; importance {item['importance']}/10] {item['text']}"
                for item in selected
            ) or "No significant episodes were recorded in this session.",
        }

        data = {}
        if self.reflection_path.exists():
            try:
                data = json.loads(self.reflection_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                raise ValueError("Reflection file contains invalid JSON.")
        if not isinstance(data, dict):
            raise ValueError("Reflection file must contain a JSON object.")
        data[user] = reflection

        temp_path = self.reflection_path.with_suffix(self.reflection_path.suffix + ".tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.flush()
        temp_path.replace(self.reflection_path)
        self._log(user, session, 0, time.perf_counter(), call_type="reflect")
        if write_to_stream and selected:
            counts = Counter(item["event_type"] for item in selected)
            insight = (
                f"Reflection on session {session}: "
                + ", ".join(f"{n} {kind} event(s)" for kind, n in counts.most_common())
                + ". Most important: " + "; ".join(
                    f"{item['event_type']} (turn {item['turn']}): {item['text']}"
                    for item in selected[:3]
                )
            )
            stream_record = self.add_episode(
                user=user, event_type="reflection", text=insight,
                importance=7, session=session, turn=max(int(i.get("turn", 0)) for i in selected),
                tags=["reflection"] + [f"source:{i['episode_id']}" for i in selected],
            )
            reflection["stream_episode_id"] = stream_record["episode_id"]
        return reflection

    def _rebuild_reflection(self, user: str, session: str, kept: list) -> None:
        sources = sorted(
            (r for r in kept if r.get("user") == user and r.get("session") == session
             and r.get("event_type") not in {"reflection", "forget_audit"}),
            key=lambda item: (int(item.get("importance", 1)), item.get("timestamp", "")),
            reverse=True,
        )[:10]
        data = json.loads(self.reflection_path.read_text(encoding="utf-8"))
        data[user] = {
            "user": user, "session": session,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "episode_count": len(sources), "redacted_after_forget": True,
            "source_episode_ids": [item["episode_id"] for item in sources],
            "reflection": "\n".join(
                f"- [{item['event_type']}; importance {item['importance']}/10] {item['text']}"
                for item in sources
            ) or "No significant episodes were recorded in this session.",
        }
        self.reflection_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_reflection(self, user: str) -> Optional[dict]:
        if not self.reflection_path.exists():
            return None
        try:
            data = json.loads(self.reflection_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError("Reflection file contains invalid JSON.") from exc
        return data.get(user) if isinstance(data, dict) else None

    def forget_user(self, user: str) -> int:
        """Delete all episodes and the user's reflection."""
        records = self._read_all()
        kept = [record for record in records if record.get("user") != user]
        deleted = len(records) - len(kept)
        self._write_all(kept)
        if self.index is not None:
            self.index.remove([r.get("episode_id") for r in records if r.get("user") == user])

        if self.reflection_path.exists():
            data = json.loads(self.reflection_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and user in data:
                del data[user]
                self.reflection_path.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
                )
        return deleted

    def forget_matching(self, user: str, terms: list, redact_reflection: bool = False) -> int:
        """
        Delete episodes mentioning any supplied term and clear the user's
        reflection conservatively so forgotten details cannot survive in it.

        With redact_reflection (system v2) the reflection is rebuilt from the
        surviving episodes instead of being deleted, and reflection episodes in
        the stream that mention a term are deleted with the other episodes.
        """
        normal_terms = [str(term).strip().lower() for term in terms if str(term).strip()]
        if not normal_terms:
            return 0
        records = self._read_all()
        kept = []
        deleted = 0
        removed_ids = []
        for record in records:
            haystack = (
                str(record.get("text", "")) + " " +
                str(record.get("event_type", "")) + " " +
                " ".join(record.get("tags", []))
            ).lower()
            if record.get("user") == user and any(term in haystack for term in normal_terms):
                deleted += 1
                removed_ids.append(record.get("episode_id"))
            else:
                kept.append(record)
        self._write_all(kept)
        if self.index is not None:
            self.index.remove(removed_ids)

        if redact_reflection:
            existing = self.get_reflection(user)
            if existing:
                text = existing.get("reflection", "").lower()
                surviving = {r.get("episode_id") for r in kept}
                if any(term in text for term in normal_terms) or any(
                    source not in surviving for source in existing.get("source_episode_ids", [])
                ):
                    # Rebuild from what is left; nothing forgotten can survive.
                    self._rebuild_reflection(user, existing.get("session", "A"), kept)
            return deleted

        # A reflection can paraphrase the forgotten detail, so clear it rather
        # than trying to perform unreliable substring redaction.
        if self.reflection_path.exists():
            data = json.loads(self.reflection_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and user in data:
                del data[user]
                self.reflection_path.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
                )
        return deleted
