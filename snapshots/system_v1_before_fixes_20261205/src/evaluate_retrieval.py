"""
RecallBot V25 - Task 3(b) retrieval evaluation.
Evaluates Dense, custom BM25 and custom RRF for 128/512 chunks.
Writes real measurements to results/hit_rate.csv and resumes completed pairs.
"""
import csv
import argparse
import json
import time
import uuid
from pathlib import Path

from src.dense_retriever import DenseRetriever
from src.bm25 import BM25
from src.rrf import reciprocal_rank_fusion

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = ROOT / "data" / "kb_questions.json"
RESULTS_DIR = ROOT / "results"
OUTPUT_PATH = RESULTS_DIR / "hit_rate.csv"
CHUNK_SIZES = [128, 512]
K_VALUES = [1, 3, 5]
TOP_K = 5
PAUSE_SECONDS = 1.2

FIELDS = [
    "run_id", "method", "chunk_size", "k", "question_id",
    "question_type", "category", "gold_doc_id", "hit"
]


def resolve_evaluation_paths(questions_path: Path, output_path: Path) -> tuple[Path, Path]:
    """Resolve dataset/output paths while preserving the historical defaults."""
    questions = questions_path if questions_path.is_absolute() else ROOT / questions_path
    output = output_path if output_path.is_absolute() else ROOT / output_path
    return questions.resolve(), output.resolve()


def load_questions():
    if not QUESTIONS_PATH.exists():
        raise FileNotFoundError(f"Missing question file: {QUESTIONS_PATH}")
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = json.load(f)
    if not isinstance(questions, list) or not questions:
        raise ValueError("kb_questions.json must be a non-empty JSON list.")
    required = {"question_id", "question", "gold_doc_id"}
    for q in questions:
        missing = required - q.keys()
        if missing:
            raise ValueError(f"{q.get('question_id', '?')} missing {sorted(missing)}")
    return questions


def load_completed():
    completed = set()
    if OUTPUT_PATH.exists():
        with open(OUTPUT_PATH, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    completed.add((int(row["chunk_size"]), row["question_id"]))
                except (KeyError, ValueError):
                    pass
    return completed


def append_rows(rows):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    exists = OUTPUT_PATH.exists() and OUTPUT_PATH.stat().st_size > 0
    with open(OUTPUT_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
        f.flush()


def evaluate_question(question, dense, bm25, chunk_map, chunk_size, run_id):
    query = question["question"]
    gold = question["gold_doc_id"]

    # One real Gemini query embedding call for this question/chunk size.
    dense_results = dense.search(query, top_k=TOP_K)
    bm25_results = bm25.search(query, top_k=TOP_K)

    dense_ids = [x["chunk_id"] for x in dense_results if x.get("chunk_id")]
    bm25_ids = [x["chunk_id"] for x in bm25_results if x.get("chunk_id")]

    fused = reciprocal_rank_fusion(
        rankings=[dense_ids, bm25_ids], k=60, top_k=TOP_K
    )
    hybrid_ids = [x["document_id"] for x in fused]

    ranked = {
        "dense": [chunk_map[x] for x in dense_ids if x in chunk_map],
        "bm25": [chunk_map[x] for x in bm25_ids if x in chunk_map],
        "hybrid": [chunk_map[x] for x in hybrid_ids if x in chunk_map],
    }

    rows = []
    for method, chunks in ranked.items():
        for k in K_VALUES:
            hit = any(chunk.get("doc_id") == gold for chunk in chunks[:k])
            rows.append({
                "run_id": run_id,
                "method": method,
                "chunk_size": chunk_size,
                "k": k,
                "question_id": question["question_id"],
                "question_type": question.get("question_type", "unspecified"),
                "category": question.get("category", "unspecified"),
                "gold_doc_id": gold,
                "hit": int(hit),
            })
    return rows


def print_summary():
    if not OUTPUT_PATH.exists():
        return
    with open(OUTPUT_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    print("\n" + "=" * 76)
    print("RECALLBOT V25 - HIT RATE SUMMARY")
    print("=" * 76)

    subsets = [
        ("ALL", lambda r: True),
        ("EXACT CODE", lambda r: r["question_type"] == "exact_code"),
        ("PARAPHRASE", lambda r: r["question_type"] == "paraphrase"),
    ]
    for subset, predicate in subsets:
        print(f"\n{subset}")
        print(f"{'Method':<10} {'Chunk':<8} {'@1':<10} {'@3':<10} {'@5':<10} {'N':<5}")
        for size in CHUNK_SIZES:
            for method in ["dense", "bm25", "hybrid"]:
                qids = {
                    r["question_id"] for r in rows
                    if int(r["chunk_size"]) == size
                    and r["method"] == method
                    and int(r["k"]) == 1
                    and predicate(r)
                }
                if not qids:
                    continue
                rates = {}
                for k in K_VALUES:
                    vals = [
                        int(r["hit"]) for r in rows
                        if int(r["chunk_size"]) == size
                        and r["method"] == method
                        and int(r["k"]) == k
                        and r["question_id"] in qids
                        and predicate(r)
                    ]
                    rates[k] = sum(vals) / len(vals) if vals else 0
                print(
                    f"{method:<10} {size:<8} "
                    f"{rates[1]:<10.3f} {rates[3]:<10.3f} "
                    f"{rates[5]:<10.3f} {len(qids):<5}"
                )
    print("\nResults file:", OUTPUT_PATH)


def main(argv=None):
    global QUESTIONS_PATH, OUTPUT_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--questions", type=Path, default=QUESTIONS_PATH,
        help="Question JSON to evaluate (default: original dataset).",
    )
    parser.add_argument(
        "--output", type=Path, default=OUTPUT_PATH,
        help="Append-only CSV output (default: historical hit_rate.csv).",
    )
    args = parser.parse_args(argv)
    QUESTIONS_PATH, OUTPUT_PATH = resolve_evaluation_paths(args.questions, args.output)

    questions = load_questions()
    completed = load_completed()
    run_id = "retrieval_eval_" + uuid.uuid4().hex[:10]

    print("Questions:", len(questions))
    print("Previously completed pairs:", len(completed))
    print("Each new question/chunk-size pair makes one Gemini query embedding request.")
    print("If quota is reached, completed rows are saved and reruns resume.")

    for size in CHUNK_SIZES:
        print(f"\nLoading {size}-token dense index...")
        dense = DenseRetriever(size)
        dense.load_index()
        docs = dense.documents

        chunk_map = {}
        for doc in docs:
            cid = doc.get("chunk_id")
            if not cid:
                raise ValueError(f"Chunk in {size} index is missing chunk_id.")
            if cid in chunk_map:
                raise ValueError(f"Duplicate chunk_id: {cid}")
            chunk_map[cid] = doc

        bm25 = BM25(docs)

        for i, question in enumerate(questions, start=1):
            pair = (size, question["question_id"])
            if pair in completed:
                print(f"Skip {size}/{question['question_id']} (already saved)")
                continue

            print(
                f"\n[{i}/{len(questions)}] size={size} "
                f"{question['question_id']}: {question['question']}"
            )
            try:
                rows = evaluate_question(
                    question, dense, bm25, chunk_map, size, run_id
                )
                append_rows(rows)
                completed.add(pair)
                print("Saved 9 rows.")
                time.sleep(PAUSE_SECONDS)
            except Exception as exc:
                print("\nStopped on retrieval/API error:", repr(exc))
                print("Completed measurements are preserved in:", OUTPUT_PATH)
                print("Resolve the error/quota, then rerun:")
                print(
                    "python -m src.evaluate_retrieval --questions "
                    f"{args.questions} --output {args.output}"
                )
                print_summary()
                return

    print_summary()
    print("\nEvaluation finished.")


if __name__ == "__main__":
    main()
