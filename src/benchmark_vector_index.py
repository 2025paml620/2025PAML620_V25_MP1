"""Task 5(b): flat (exact) search vs HNSW on 100,000 vectors, measured locally.

Corpus: the 90 real 128-token KB chunk vectors (Gemini gemini-embedding-001,
768-d) plus seeded random unit vectors to reach 100,000 (the assignment allows
padding). HNSW is the project's own NumPy implementation in src/hnsw.py,
because compiled HNSW packages cannot be loaded on this machine.

Two query sets
  kb_questions  Gemini query embeddings of data/kb_questions.json (real use).
  synthetic     200 noisy copies of corpus vectors (noise norm ~0.3), so the
                source vector is the clear nearest neighbour.

Recall@5 of HNSW is measured against flat search on the same corpus. Latency
is single-query wall time on this machine. Outputs go to a new folder under
results/vector_benchmarks/ and are summarised in results/vector_index_benchmark.csv.

    python -m src.benchmark_vector_index
"""

import csv
import json
import platform
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.hnsw import HNSWIndex

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = PROJECT_ROOT / "results" / "vector_benchmarks"
QUESTIONS_PATH = PROJECT_ROOT / "data" / "kb_questions.json"
SUMMARY_PATH = PROJECT_ROOT / "results" / "vector_index_benchmark.csv"
VECTOR_COUNT = 100_000
DIMENSIONS = 768
SEED = 25
TOP_K = 5
M_VALUES = (8, 16, 32)
EF_CONSTRUCTION = 100
EF_SEARCH_VALUES = (16, 32, 64, 128, 256)
SYNTHETIC_QUERIES = 200


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def normalize_rows(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def flat_top_k(vectors, query, k):
    sims = vectors @ query
    ids = np.argpartition(sims, -k)[-k:]
    return ids[np.argsort(sims[ids])[::-1]]


def write_status(run_root, status, **fields):
    (run_root / "status.json").write_text(json.dumps(
        {"run_id": run_root.name, "status": status, "updated_at": utc_now(), **fields},
        indent=2), encoding="utf-8")


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--flat-only", action="store_true",
                        help="Re-time exact flat search only (no HNSW build) and append rows.")
    flat_only = parser.parse_args(argv).flat_only
    run_id = f"vector_bench_{datetime.now().strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
    run_root = RUNS_ROOT / run_id
    run_root.mkdir(parents=True, exist_ok=False)

    from src.dense_retriever import DenseRetriever

    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    retriever = DenseRetriever(128)
    retriever.load_index()
    base = normalize_rows(retriever.embeddings.astype(np.float32))
    kb_queries = normalize_rows(retriever.generate_embeddings(
        texts=[q["question"] for q in questions], task_type="RETRIEVAL_QUERY",
        run_id=f"{run_id}_kb_question_embeddings", session="vector_benchmark",
    ).astype(np.float32))

    rng = np.random.default_rng(SEED)
    padding = normalize_rows(
        rng.standard_normal((VECTOR_COUNT - len(base), DIMENSIONS)).astype(np.float32)
    )
    vectors = np.concatenate([base, padding]).astype(np.float32)
    picks = rng.integers(0, VECTOR_COUNT, SYNTHETIC_QUERIES)
    # Noise vector with norm ~0.3, so each query's source vector is its clear
    # nearest neighbour (cosine ~0.96); the other top-5 slots are near-ties.
    noise_sigma = 0.3 / np.sqrt(DIMENSIONS)
    # Cast back to float32: under NumPy 2 a float64 scalar times a float32
    # array is float64, and float64 queries made every flat search upcast
    # the whole 100k x 768 corpus (run vector_bench_20261205T170650_e823e2a9
    # reported 170 ms synthetic flat latency for that reason).
    synthetic = normalize_rows(
        vectors[picks] + noise_sigma * rng.standard_normal((SYNTHETIC_QUERIES, DIMENSIONS)).astype(np.float32)
    ).astype(np.float32)
    query_sets = {"kb_questions": kb_queries, "synthetic": synthetic}
    write_status(run_root, "running", vector_count=VECTOR_COUNT, real_kb_vectors=len(base),
                 random_padding_vectors=len(padding), dimensions=DIMENSIONS, seed=SEED,
                 machine=platform.platform(), processor=platform.processor(),
                 python=platform.python_version())

    raw, summary = [], []
    truth = {}
    for set_name, queries in query_sets.items():
        lat, ids_list, top1 = [], [], []
        for q in queries:
            t = time.perf_counter()
            ids = flat_top_k(vectors, q, TOP_K)
            lat.append((time.perf_counter() - t) * 1000)
            ids_list.append(set(ids.tolist()))
            top1.append(int(ids[0]))
        truth[set_name] = ids_list
        truth[set_name + "_top1"] = top1
        summary.append({
            "run_id": run_id, "query_set": set_name, "method": "flat", "M": "",
            "ef_construction": "", "ef_search": "", "build_seconds": "",
            "median_query_latency_ms": round(float(np.median(lat)), 4),
            "p95_query_latency_ms": round(float(np.percentile(lat, 95)), 4),
            "mean_recall_at_5_vs_flat": 1.0, "mean_recall_at_1_vs_flat": 1.0,
            "queries": len(queries),
            "measured_index_bytes": vectors.nbytes,
            "formula_index_bytes": VECTOR_COUNT * DIMENSIONS * 4,
        })

    if flat_only:
        # Re-time flat search only; keep earlier rows and append these.
        for row in summary:
            row["method"] = "flat_float32_retime"
        with (run_root / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        with SUMMARY_PATH.open("a", encoding="utf-8", newline="") as handle:
            csv.DictWriter(handle, fieldnames=list(summary[0])).writerows(summary)
        write_status(run_root, "complete", summary="summary.csv", mode="flat_only",
                     corrects="vector_bench_20261205T170650_e823e2a9 synthetic flat latency (float64 queries)")
        for row in summary:
            print(row["query_set"], row["median_query_latency_ms"], "ms")
        return 0

    for m_value in M_VALUES:
        index = HNSWIndex(DIMENSIONS, VECTOR_COUNT, M=m_value,
                          ef_construction=EF_CONSTRUCTION, seed=SEED)
        t = time.perf_counter()
        index.add_items(vectors)
        build_seconds = time.perf_counter() - t
        print(f"M={m_value}: built in {build_seconds:.1f}s, levels={index.max_level}", flush=True)
        for set_name, queries in query_sets.items():
            for ef in EF_SEARCH_VALUES:
                lat, recalls, recall1 = [], [], []
                for qi, q in enumerate(queries):
                    t = time.perf_counter()
                    ids, _ = index.knn_query(q, TOP_K, ef)
                    lat.append((time.perf_counter() - t) * 1000)
                    recalls.append(len(set(ids) & truth[set_name][qi]) / TOP_K)
                    recall1.append(float(bool(ids) and ids[0] == truth[set_name + "_top1"][qi]))
                    if set_name == "kb_questions":
                        raw.append({"run_id": run_id, "question_id": questions[qi]["question_id"],
                                    "M": m_value, "ef_search": ef,
                                    "latency_ms": round(lat[-1], 4), "recall_at_5": recalls[-1]})
                summary.append({
                    "run_id": run_id, "query_set": set_name, "method": "hnsw",
                    "M": m_value, "ef_construction": EF_CONSTRUCTION, "ef_search": ef,
                    "build_seconds": round(build_seconds, 1),
                    "median_query_latency_ms": round(float(np.median(lat)), 4),
                    "p95_query_latency_ms": round(float(np.percentile(lat, 95)), 4),
                    "mean_recall_at_5_vs_flat": round(float(np.mean(recalls)), 4),
                    "mean_recall_at_1_vs_flat": round(float(np.mean(recall1)), 4),
                    "queries": len(queries),
                    "measured_index_bytes": index.memory_bytes(),
                    "formula_index_bytes": VECTOR_COUNT * (DIMENSIONS * 4 + 2 * m_value * 4),
                })
                print(f"  {set_name} ef={ef}: recall={summary[-1]['mean_recall_at_5_vs_flat']} "
                      f"r@1={summary[-1]['mean_recall_at_1_vs_flat']} lat={summary[-1]['median_query_latency_ms']}ms", flush=True)
        del index

    for name, rows in (("summary.csv", summary), ("raw_kb_question_queries.csv", raw)):
        with (run_root / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with SUMMARY_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    write_status(run_root, "complete", summary="summary.csv",
                 previous_blocked_attempt="vector_bench_20261205T063743_f7ceca96")
    print(f"Benchmark complete: {run_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
