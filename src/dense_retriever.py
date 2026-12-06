
"""
RecallBot V25 - Gemini Hosted Dense Retrieval.

Embedding provider: Google Gemini API
Model: gemini-embedding-001
Dimensions: 768

Supports:
- 128-token and 512-token indexes
- Batched document embeddings
- Query embeddings
- Cosine similarity
- Persistent NumPy indexes
- JSON metadata
- Embedding call logging
"""

import json
import os
import time
import uuid

import numpy as np
import tiktoken

from datetime import datetime, timezone
from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.config import (
    INDEX_DIR,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_BATCH_SIZE,
    CALL_LOG_PATH
)

# Load API key from .env
load_dotenv()

# Use the same tokenizer used for KB chunking.
# This is a consistent token-count estimate, not
# Google's internal embedding tokenizer.
TOKENIZER = tiktoken.get_encoding("cl100k_base")


class DenseRetriever:

    def __init__(self, chunk_size):
        """Initialize Gemini dense retrieval."""

        self.chunk_size = chunk_size

        self.chunk_path = (
            INDEX_DIR / f"chunks_{chunk_size}.jsonl"
        )

        self.embedding_path = (
            INDEX_DIR / f"embeddings_{chunk_size}.npy"
        )

        self.metadata_path = (
            INDEX_DIR /
            f"embedding_metadata_{chunk_size}.json"
        )

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY not found. "
                "Check your project .env file."
            )

        self.client = genai.Client(api_key=api_key)

        self.documents = []
        self.embeddings = None

    # ----------------------------------------------
    # 1. Log actual embedding API calls
    # ----------------------------------------------

    def log_embedding_call(
        self,
        run_id,
        session,
        turn,
        input_tokens,
        latency_ms
    ):
        """Append one embedding call to calls.jsonl."""

        CALL_LOG_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        record = {
            "ts": datetime.now(
                timezone.utc
            ).isoformat(),

            "run_id": run_id,
            "config": "hybrid",
            "user": "system",
            "session": session,
            "turn": turn,
            "call_type": "embed",
            "model": EMBEDDING_MODEL,
            "input_tokens": input_tokens,
            "output_tokens": 0,
            "retrieved_tokens": 0,
            "latency_ms": latency_ms,
            "token_count_method": "cl100k_base estimate"
        }

        with open(
            CALL_LOG_PATH,
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(record) + "\n"
            )

    # ----------------------------------------------
    # 2. Load KB chunks
    # ----------------------------------------------

    def load_chunks(self):
        """Load chunk records from JSONL."""

        if not self.chunk_path.exists():
            raise FileNotFoundError(
                f"Chunk file not found: {self.chunk_path}"
            )

        self.documents = []

        with open(
            self.chunk_path,
            "r",
            encoding="utf-8"
        ) as file:

            for line in file:

                if line.strip():
                    self.documents.append(
                        json.loads(line)
                    )

        if not self.documents:
            raise ValueError(
                "No knowledge-base chunks found."
            )

        print(
            f"Loaded {len(self.documents)} chunks "
            f"for chunk size {self.chunk_size}."
        )

    # ----------------------------------------------
    # 3. Generate Gemini embeddings
    # ----------------------------------------------

    def generate_embeddings(
        self,
        texts,
        task_type,
        run_id,
        session
    ):
        """Generate embeddings using Gemini API."""

        all_vectors = []

        for batch_number, start in enumerate(
            range(
                0,
                len(texts),
                EMBEDDING_BATCH_SIZE
            ),
            start=1
        ):

            batch = texts[
                start:start + EMBEDDING_BATCH_SIZE
            ]

            print(
                f"Processing batch {batch_number}: "
                f"{len(batch)} texts"
            )

            start_time = time.perf_counter()

            response = self.client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=EMBEDDING_DIMENSIONS
                )
            )

            latency_ms = round(
                (
                    time.perf_counter() - start_time
                ) * 1000,
                2
            )

            if not response.embeddings:
                raise RuntimeError(
                    "Gemini returned no embeddings."
                )

            batch_vectors = [
                embedding.values
                for embedding in response.embeddings
            ]

            if len(batch_vectors) != len(batch):
                raise RuntimeError(
                    "Embedding count does not match input count."
                )

            all_vectors.extend(batch_vectors)

            # Consistent tokenizer estimate for logging.
            estimated_tokens = sum(
                len(TOKENIZER.encode(text))
                for text in batch
            )

            self.log_embedding_call(
                run_id=run_id,
                session=session,
                turn=batch_number,
                input_tokens=estimated_tokens,
                latency_ms=latency_ms
            )

        vectors = np.asarray(
            all_vectors,
            dtype=np.float32
        )

        expected_shape = (
            len(texts),
            EMBEDDING_DIMENSIONS
        )

        if vectors.shape != expected_shape:
            raise ValueError(
                f"Expected shape {expected_shape}, "
                f"received {vectors.shape}"
            )

        # Normalize vectors for cosine similarity.
        norms = np.linalg.norm(
            vectors,
            axis=1,
            keepdims=True
        )

        vectors = vectors / np.maximum(
            norms,
            1e-12
        )

        return vectors

    # ----------------------------------------------
    # 4. Build and save document index
    # ----------------------------------------------

    def build_index(self):
        """Generate and persist document embeddings."""

        INDEX_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        self.load_chunks()

        texts = [
            document["text"]
            for document in self.documents
        ]

        if any(not text.strip() for text in texts):
            raise ValueError(
                "Empty text found in KB chunks."
            )

        run_id = (
            f"gemini_index_{self.chunk_size}_"
            f"{uuid.uuid4().hex[:8]}"
        )

        print("\nGenerating Gemini embeddings...")
        print(f"Model: {EMBEDDING_MODEL}")
        print(f"Dimensions: {EMBEDDING_DIMENSIONS}")

        self.embeddings = self.generate_embeddings(
            texts=texts,
            task_type="RETRIEVAL_DOCUMENT",
            run_id=run_id,
            session=f"index_{self.chunk_size}"
        )

        np.save(
            self.embedding_path,
            self.embeddings
        )

        with open(
            self.metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.documents,
                file,
                ensure_ascii=False,
                indent=2
            )

        print("\nDense index created successfully.")
        print(f"Embedding shape: {self.embeddings.shape}")
        print(f"Vector file: {self.embedding_path}")
        print(f"Metadata file: {self.metadata_path}")

    # ----------------------------------------------
    # 5. Load saved index
    # ----------------------------------------------

    def load_index(self):
        """Load saved vectors and metadata."""

        if not self.embedding_path.exists():
            raise FileNotFoundError(
                "Dense index not found. Build it first."
            )

        if not self.metadata_path.exists():
            raise FileNotFoundError(
                "Embedding metadata not found."
            )

        self.embeddings = np.load(
            self.embedding_path
        )

        with open(
            self.metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.documents = json.load(file)

        if len(self.documents) != len(self.embeddings):
            raise ValueError(
                "Metadata and vector counts differ."
            )

        if self.embeddings.shape[1] != EMBEDDING_DIMENSIONS:
            raise ValueError(
                "Stored embedding dimensions do not match config."
            )

        print(
            f"Loaded dense index: {self.embeddings.shape}"
        )

    # ----------------------------------------------
    # 6. Search using cosine similarity
    # ----------------------------------------------

    def search(self, query, top_k=5):
        """Retrieve relevant chunks using cosine similarity."""

        if not query.strip():
            return []

        if self.embeddings is None:
            self.load_index()

        start_time = time.perf_counter()

        response = self.client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=query,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=EMBEDDING_DIMENSIONS
            )
        )

        latency_ms = round(
            (
                time.perf_counter() - start_time
            ) * 1000,
            2
        )

        if not response.embeddings:
            raise RuntimeError(
                "Gemini returned no query embedding."
            )

        query_vector = np.asarray(
            response.embeddings[0].values,
            dtype=np.float32
        )

        query_norm = np.linalg.norm(query_vector)

        query_vector = query_vector / max(
            float(query_norm),
            1e-12
        )

        if query_vector.shape[0] != self.embeddings.shape[1]:
            raise ValueError(
                "Query and document vector dimensions differ."
            )

        self.log_embedding_call(
            run_id=f"gemini_query_{uuid.uuid4().hex[:8]}",
            session=f"search_{self.chunk_size}",
            turn=1,
            input_tokens=len(
                TOKENIZER.encode(query)
            ),
            latency_ms=latency_ms
        )

        similarities = (
            self.embeddings @ query_vector
        )

        top_indices = np.argsort(
            similarities
        )[::-1][:top_k]

        results = []

        for index in top_indices:

            result = self.documents[
                int(index)
            ].copy()

            result["dense_score"] = float(
                similarities[index]
            )

            results.append(result)

        return results


# ----------------------------------------------
# 7. Build both indexes
# ----------------------------------------------


def build_all_dense_indexes():
    """Build missing dense indexes without repeating completed work."""

    for size in [128, 512]:

        retriever = DenseRetriever(size)

        # Skip an index if both files already exist.
        if (
            retriever.embedding_path.exists()
            and retriever.metadata_path.exists()
        ):
            print(
                f"\nSkipping chunk size {size}: "
                "dense index already exists."
            )
            continue

        print("\n" + "=" * 55)
        print(f"Building Gemini index: {size}-token chunks")
        print("=" * 55)

        retriever.build_index()



# ----------------------------------------------
# 8. Main execution
# ----------------------------------------------

if __name__ == "__main__":

    build_all_dense_indexes()

    retriever = DenseRetriever(128)

    retriever.load_index()

    query = (
        "How many business days does a current refund take?"
    )

    print(f"\nSearch query: {query}")

    results = retriever.search(
        query,
        top_k=5
    )

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"Document: {result['doc_id']}")
        print(f"Version: {result['version']}")
        print(
            f"Dense score: {result['dense_score']:.4f}"
        )
        print(f"Text: {result['text'][:200]}")
