"""Benchmark exact flat search against HNSW on a 100k-vector corpus.

This is an optional benchmark only; it does not change RecallBot's core
retrieval implementation. The corpus combines the actual 128-token KB vectors
with seeded synthetic distractors. Query vectors are generated from the actual
kb_questions.json questions using the configured Gemini embedding model.

Optional dependency (Windows requires a working C++ build toolchain):
    python -m pip install -r benchmark_requirements.txt

Run:
    python -m src.benchmark_vector_index
"""

import csv
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = PROJECT_ROOT / "results" / "vector_benchmarks"
QUESTIONS_PATH = PROJECT_ROOT / "data" / "kb_questions.json"
VECTOR_COUNT = 100_000
DIMENSIONS = 768
SEED = 25
TOP_K = 5
M_VALUES = (8, 16, 32)
EF_SEARCH_VALUES = (50, 100, 200)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_status(run_root: Path, status: str, **fields) -> None:
    record = {
        "run_id": run_root.name,
        "status": status,
        "updated_at": utc_now(),
        **fields,
    }
    (run_root / "status.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def top_k_flat(vectors: np.ndarray, query: np.ndarray, k: int) -> np.ndarray:
    similarities = vectors @ query
    candidate_ids = np.argpartition(similarities, -k)[-k:]
    candidate_ids = candidate_ids[np.argsort(similarities[candidate_ids])[::-1]]
    return candidate_ids.astype(np.int64, copy=False)


def normalize_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


def append_rows(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if path.stat().st_size == 0:
            writer.writeheader()
        writer.writerows(rows)
        handle.flush()


def main() -> int:
    run_id = f"vector_bench_{datetime.now().strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    run_root = RUNS_ROOT / run_id
    run_root.mkdir(exist_ok=False)

    try:
        import hnswlib
    except Exception as exc:
        write_status(
            run_root,
            "blocked_hnsw_runtime",
            error_type=type(exc).__name__,
            error="HNSW dependency could not be imported; no benchmark metrics were produced.",
            hnswlib_install="python -m pip install -r benchmark_requirements.txt",
        )
        print(f"HNSW unavailable ({type(exc).__name__}); run record: {run_root}")
        return 2

    try:
        from src.config import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
        from src.dense_retriever import DenseRetriever
        import src.dense_retriever as dense_module

        if EMBEDDING_DIMENSIONS != DIMENSIONS:
            raise ValueError(
                f"Configured embedding dimension {EMBEDDING_DIMENSIONS} != {DIMENSIONS}."
            )
        question_rows = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        dense_module.CALL_LOG_PATH = run_root / "calls.jsonl"
        retriever = DenseRetriever(128)
        retriever.load_index()
        base_vectors = normalize_rows(retriever.embeddings.astype(np.float32, copy=False))
        if len(base_vectors) >= VECTOR_COUNT:
            raise ValueError("The KB index already meets the target; update the benchmark corpus recipe.")

        query_run_id = f"{run_id}_gemini_queries"
        query_vectors = retriever.generate_embeddings(
            texts=[row["question"] for row in question_rows],
            task_type="RETRIEVAL_QUERY",
            run_id=query_run_id,
            session="vector_benchmark_kb_questions",
        )
        query_vectors = normalize_rows(query_vectors.astype(np.float32, copy=False))

        rng = np.random.default_rng(SEED)
        distractors = rng.standard_normal(
            (VECTOR_COUNT - len(base_vectors), DIMENSIONS), dtype=np.float32
        )
        distractors = normalize_rows(distractors)
        vectors = np.concatenate([base_vectors, distractors], axis=0)
        if vectors.shape != (VECTOR_COUNT, DIMENSIONS):
            raise RuntimeError(f"Unexpected corpus shape: {vectors.shape}")

        write_status(
            run_root,
            "benchmark_running",
            model=EMBEDDING_MODEL,
            dimensions=DIMENSIONS,
            vector_count=VECTOR_COUNT,
            actual_kb_vectors=len(base_vectors),
            seeded_synthetic_vectors=len(distractors),
            seed=SEED,
            query_count=len(query_vectors),
            question_ids=[row["question_id"] for row in question_rows],
            query_embedding_run_id=query_run_id,
            hnswlib_version=getattr(hnswlib, "__version__", "unknown"),
        )

        flat_rows = []
        flat_rankings = []
        for query_index, query in enumerate(query_vectors):
            started = time.perf_counter()
            ids = top_k_flat(vectors, query, TOP_K)
            latency_ms = (time.perf_counter() - started) * 1000
            flat_rankings.append(ids)
            flat_rows.append({
                "run_id": run_id,
                "question_id": question_rows[query_index]["question_id"],
                "method": "flat",
                "M": "",
                "ef_search": "",
                "query_latency_ms": f"{latency_ms:.4f}",
                "recall_at_5_vs_flat": "1.000000",
                "top_vector_ids": ";".join(map(str, ids.tolist())),
            })

        benchmark_rows = []
        for m_value in M_VALUES:
            index = hnswlib.Index(space="cosine", dim=DIMENSIONS)
            index.init_index(
                max_elements=VECTOR_COUNT,
                ef_construction=200,
                M=m_value,
                random_seed=SEED,
            )
            build_started = time.perf_counter()
            index.add_items(vectors, np.arange(VECTOR_COUNT, dtype=np.int64), num_threads=1)
            build_seconds = time.perf_counter() - build_started

            for ef_search in EF_SEARCH_VALUES:
                index.set_ef(ef_search)
                for query_index, query in enumerate(query_vectors):
                    started = time.perf_counter()
                    labels, _ = index.knn_query(query, k=TOP_K, num_threads=1)
                    latency_ms = (time.perf_counter() - started) * 1000
                    hnsw_ids = labels[0].astype(np.int64, copy=False)
                    recall = len(set(hnsw_ids.tolist()) & set(flat_rankings[query_index].tolist())) / TOP_K
                    benchmark_rows.append({
                        "run_id": run_id,
                        "question_id": question_rows[query_index]["question_id"],
                        "method": "hnsw",
                        "M": m_value,
                        "ef_search": ef_search,
                        "build_seconds": f"{build_seconds:.4f}",
                        "query_latency_ms": f"{latency_ms:.4f}",
                        "recall_at_5_vs_flat": f"{recall:.6f}",
                        "top_vector_ids": ";".join(map(str, hnsw_ids.tolist())),
                    })
            del index

        benchmark_root = run_root / "raw_rankings.csv"
        with benchmark_root.open("w", encoding="utf-8", newline="") as handle:
            fields = [
                "run_id", "question_id", "method", "M", "ef_search",
                "build_seconds", "query_latency_ms", "recall_at_5_vs_flat",
                "top_vector_ids",
            ]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in flat_rows:
                row.setdefault("build_seconds", "")
                writer.writerow(row)
            writer.writerows(benchmark_rows)

        aggregate = [{
            "run_id": run_id,
            "method": "flat",
            "M": "",
            "ef_search": "",
            "build_seconds": "",
            "median_query_latency_ms": f"{float(np.median([float(r['query_latency_ms']) for r in flat_rows])):.4f}",
            "mean_recall_at_5_vs_flat": "1.000000",
            "queries": len(flat_rows),
            "vector_count": VECTOR_COUNT,
            "dimensions": DIMENSIONS,
        }]
        for m_value in M_VALUES:
            for ef_search in EF_SEARCH_VALUES:
                sample = [r for r in benchmark_rows if r["M"] == m_value and r["ef_search"] == ef_search]
                aggregate.append({
                    "run_id": run_id,
                    "method": "hnsw",
                    "M": m_value,
                    "ef_search": ef_search,
                    "build_seconds": sample[0]["build_seconds"],
                    "median_query_latency_ms": f"{float(np.median([float(r['query_latency_ms']) for r in sample])):.4f}",
                    "mean_recall_at_5_vs_flat": f"{float(np.mean([float(r['recall_at_5_vs_flat']) for r in sample])):.6f}",
                    "queries": len(sample),
                    "vector_count": VECTOR_COUNT,
                    "dimensions": DIMENSIONS,
                })
        with (run_root / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(aggregate[0]))
            writer.writeheader()
            writer.writerows(aggregate)
        write_status(run_root, "complete", metrics_file="summary.csv", raw_file="raw_rankings.csv")
        print(f"Vector benchmark complete: {run_root}")
        feasible = [
            row for row in aggregate
            if row["method"] == "hnsw"
            and float(row["mean_recall_at_5_vs_flat"]) >= 0.95
        ]
        if feasible:
            recommended = min(
                feasible, key=lambda row: float(row["median_query_latency_ms"])
            )
            (run_root / "recommendation.json").write_text(
                json.dumps({
                    "run_id": run_id,
                    "selection_rule": "lowest median latency among measured HNSW settings with mean recall@5 >= 0.95",
                    "recommended_M": recommended["M"],
                    "recommended_ef_search": recommended["ef_search"],
                    "mean_recall_at_5_vs_flat": recommended["mean_recall_at_5_vs_flat"],
                    "median_query_latency_ms": recommended["median_query_latency_ms"],
                }, indent=2), encoding="utf-8"
            )
        return 0
    except Exception as exc:
        write_status(
            run_root,
            "failed_or_quota_limited",
            error_type=type(exc).__name__,
            error_status=getattr(exc, "status_code", None),
            error="Benchmark stopped before producing a complete comparison.",
        )
        print(f"Vector benchmark stopped ({type(exc).__name__}); run record: {run_root}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
