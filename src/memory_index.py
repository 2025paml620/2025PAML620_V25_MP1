"""
External vector index for user memories (system v2).

A flat cosine index stored on disk (memory/<name>_index.npz): one row per
memory record, keyed by its record or episode ID, with the user ID kept next
to the vector. Semantic facts and episodes are embedded with the same Gemini
model as the knowledge base (gemini-embedding-001, 768-d, L2-normalised).

    add(item_id, user, text)    embed and store (replaces an existing id)
    remove(ids)                 delete rows, e.g. superseded or forgotten records
    similarities(user, qvec)    {item_id: cosine} for that user's rows only

Flat search is the right choice here: a user has tens of memories, so an
exact dot product is cheaper than building and maintaining an HNSW graph.
"""

import json
import os
import time
import uuid
from pathlib import Path

import numpy as np

from src.config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
from src.logger import log_call


class GeminiEmbedder:
    """Embeds memory text and queries with the KB embedding model; logs each call."""

    def __init__(self):
        from google import genai
        from google.genai import types

        self._types = types
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.context = {"config": "unknown", "user": "unknown", "session": "unknown", "turn": 0}

    def __call__(self, text, task_type="RETRIEVAL_DOCUMENT"):
        started = time.perf_counter()
        response = self.client.models.embed_content(
            model=EMBEDDING_MODEL, contents=text,
            config=self._types.EmbedContentConfig(
                task_type=task_type, output_dimensionality=EMBEDDING_DIMENSIONS),
        )
        vector = np.asarray(response.embeddings[0].values, dtype=np.float32)
        vector /= max(float(np.linalg.norm(vector)), 1e-12)
        import tiktoken
        tokens = len(tiktoken.get_encoding("cl100k_base").encode(text))
        log_call(
            run_id=f"memory_embed_{uuid.uuid4().hex[:8]}", config=self.context["config"],
            user=self.context["user"], session=self.context["session"],
            turn=self.context["turn"], call_type="embed", model=EMBEDDING_MODEL,
            input_tokens=tokens, output_tokens=0, retrieved_tokens=0,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            extra_fields={"purpose": f"memory_{task_type.lower()}",
                          "token_count_method": "cl100k_base estimate"},
        )
        return vector


class MemoryVectorIndex:
    def __init__(self, path, embed_fn):
        self.path = Path(path)
        self.embed_fn = embed_fn
        self.ids, self.users, self.texts = [], [], []
        self.vectors = np.zeros((0, EMBEDDING_DIMENSIONS), dtype=np.float32)
        if self.path.exists():
            data = np.load(self.path, allow_pickle=False)
            self.vectors = data["vectors"].astype(np.float32)
            meta = json.loads(str(data["meta"]))
            self.ids, self.users, self.texts = meta["ids"], meta["users"], meta["texts"]

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps({"ids": self.ids, "users": self.users, "texts": self.texts},
                          ensure_ascii=False)
        temp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez(temp, vectors=self.vectors, meta=np.array(meta))
        temp.replace(self.path)

    def add(self, item_id, user, text):
        self.remove([item_id], save=False)
        vector = self.embed_fn(text, "RETRIEVAL_DOCUMENT")
        self.vectors = np.vstack([self.vectors, vector[None, :]]).astype(np.float32)
        self.ids.append(item_id)
        self.users.append(user)
        self.texts.append(text)
        self._save()

    def remove(self, item_ids, save=True):
        drop = set(item_ids)
        keep = [i for i, item in enumerate(self.ids) if item not in drop]
        removed = len(self.ids) - len(keep)
        if removed:
            self.vectors = self.vectors[keep]
            self.ids = [self.ids[i] for i in keep]
            self.users = [self.users[i] for i in keep]
            self.texts = [self.texts[i] for i in keep]
            if save:
                self._save()
        return removed

    def similarities(self, user, query_vector):
        rows = [i for i, u in enumerate(self.users) if u == user]
        if not rows or query_vector is None:
            return {}
        scores = self.vectors[rows] @ query_vector
        return {self.ids[i]: float(s) for i, s in zip(rows, scores)}

    def __contains__(self, item_id):
        return item_id in self.ids
