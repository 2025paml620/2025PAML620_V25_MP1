"""Ranked lists with scores for Task 3(b) case studies and Twist D (code-mixed).

For each selected query this records the dense (Gemini cosine), BM25 and
hybrid (RRF, k=60) top-5 lists with their scores and the rank of the gold
document, using the same HybridRetriever as the chatbot (candidate_k=10).
Each query makes one Gemini query-embedding call (logged to logs/calls.jsonl).

    python -m src.retrieval_diagnostics
Outputs: results/retrieval_ranked_lists.json, results/twist_d_retrieval_comparison.csv
"""

import csv
import json
from pathlib import Path

from src.chatbot import normalize_query
from src.hybrid_retriever import HybridRetriever

ROOT = Path(__file__).resolve().parents[1]
CASES = [  # (question_id, chunk_size, why it was chosen)
    ("Q005", 512, "hybrid fixed: dense missed the code question at @1, BM25 hit"),
    ("Q015", 128, "hybrid fixed: BM25 missed the code question at @1, dense hit"),
    ("Q028", 128, "hybrid not fixed: BM25 correct at @1, fusion ranked another chunk first"),
    ("Q037", 128, "hybrid not fixed: paraphrase, all three methods miss at @5"),
]
# Hinglish KB turns of the scripted conversation and their gold documents.
TWIST_D = [(6, "KB005"), (22, "KB002"), (24, "KB006"), (32, "KB004"), (36, "KB012")]


def gold_rank(items, gold):
    for rank, item in enumerate(items, 1):
        if item["doc_id"] == gold:
            return rank
    return None


def ranked(retriever, query, gold):
    result = retriever.search(query, top_k=5)
    out = {}
    for method, score_key in (("dense", "dense_score"), ("bm25", "bm25_score"), ("hybrid", "rrf_score")):
        items = result[method][:5]
        out[method] = {
            "gold_rank_top5": gold_rank(items, gold),
            "list": [{
                "rank": r, "chunk_id": i["chunk_id"], "doc_id": i["doc_id"],
                "version": i.get("version"), "score": round(float(i[score_key]), 6),
                **({"dense_score": i.get("dense_score"), "bm25_score": i.get("bm25_score")}
                   if method == "hybrid" else {}),
            } for r, i in enumerate(items, 1)],
        }
    return out


def main():
    questions = {q["question_id"]: q for q in json.loads(
        (ROOT / "data" / "kb_questions.json").read_text(encoding="utf-8"))}
    retrievers = {size: HybridRetriever(chunk_size=size, candidate_k=10) for size in (128, 512)}
    report = {"case_studies": [], "twist_d": []}
    for qid, size, why in CASES:
        q = questions[qid]
        report["case_studies"].append({
            "question_id": qid, "chunk_size": size, "why": why, "question": q["question"],
            "gold_doc_id": q["gold_doc_id"], "gold_answer_span": q["gold_answer_span"],
            "rankings": ranked(retrievers[size], q["question"], q["gold_doc_id"]),
        })

    turns = {t["turn_id"]: t for s in json.loads(
        (ROOT / "data" / "test_conversation.json").read_text(encoding="utf-8"))["sessions"]
        for t in s["turns"]}
    glosses = {}
    with (ROOT / "results" / "hinglish_analysis.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            glosses[int(row["turn_id"])] = row["english_gloss"]
    rows = []
    for turn_id, gold in TWIST_D:
        raw = turns[turn_id]["text"]
        variants = {"raw_code_mixed": raw, "rule_rewrite": normalize_query(raw),
                    "english_gloss": glosses.get(turn_id, "")}
        entry = {"turn_id": turn_id, "gold_doc_id": gold, "variants": {}}
        for name, text in variants.items():
            if not text:
                continue
            r = ranked(retrievers[128], text, gold)
            entry["variants"][name] = {"query": text, "rankings": r}
            rows.append({
                "turn_id": turn_id, "gold_doc_id": gold, "variant": name, "query": text,
                "rewrite_changed_query": int(name == "rule_rewrite" and text != raw.lower().strip()),
                "dense_gold_rank": r["dense"]["gold_rank_top5"],
                "bm25_gold_rank": r["bm25"]["gold_rank_top5"],
                "hybrid_gold_rank": r["hybrid"]["gold_rank_top5"],
                "hybrid_top1_doc": r["hybrid"]["list"][0]["doc_id"] if r["hybrid"]["list"] else "",
            })
        report["twist_d"].append(entry)

    (ROOT / "results" / "retrieval_ranked_lists.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (ROOT / "results" / "twist_d_retrieval_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for case in report["case_studies"]:
        print(case["question_id"], case["chunk_size"], {m: v["gold_rank_top5"] for m, v in case["rankings"].items()})
    for row in rows:
        print(row["turn_id"], row["variant"], row["dense_gold_rank"], row["bm25_gold_rank"], row["hybrid_gold_rank"], row["query"][:60])


if __name__ == "__main__":
    main()
