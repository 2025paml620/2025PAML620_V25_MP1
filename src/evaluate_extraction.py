"""Task 3(c): precision and recall of the semantic-fact extraction step.

Runs the rule-based extractor (src/fact_extractor.py) on every user turn of
data/test_conversation.json and compares the records it would write with the
facts planted in the dataset annotations. A record is correct when its
canonical key and normalised value match a planted fact for that turn.
Filler and question turns must produce no record. No API calls.

    python -m src.evaluate_extraction
"""

import csv
import json
from pathlib import Path

from src.fact_extractor import canonical_fact_key, extract_facts, extract_forget_action

ROOT = Path(__file__).resolve().parents[1]


def norm(value):
    return " ".join(str(value).lower().split())


def main():
    data = json.loads((ROOT / "data" / "test_conversation.json").read_text(encoding="utf-8"))
    ann = data["evaluation_annotations"]
    planted = {}
    for fact in ann["semantic_facts"]:
        planted.setdefault(fact["source_turn"], []).append(
            (canonical_fact_key(fact["key"]), norm(fact["value"])))
    forget_turns = {f["turn_id"]: canonical_fact_key(f["target_key"]) for f in ann["forget_requests"]}
    filler = set(ann["low_importance_turns"])

    rows, tp, fp = [], 0, 0
    found = set()
    for session in data["sessions"]:
        for turn in session["turns"]:
            tid = turn["turn_id"]
            extracted = [(canonical_fact_key(f["key"]), norm(f["value"])) for f in extract_facts(turn["text"])]
            forget = extract_forget_action(turn["text"])
            gold = planted.get(tid, [])
            for record in extracted:
                ok = record in gold
                tp += ok
                fp += not ok
                if ok:
                    found.add((tid, record))
            rows.append({
                "turn_id": tid, "text": turn["text"], "is_filler": int(tid in filler),
                "planted_facts": "; ".join(f"{k}={v}" for k, v in gold),
                "extracted_records": "; ".join(f"{k}={v}" for k, v in extracted),
                "correct_records": sum(r in gold for r in extracted),
                "false_records": sum(r not in gold for r in extracted),
                "missed_facts": "; ".join(f"{k}={v}" for k, v in gold if (k, v) not in extracted),
                "forget_expected": forget_turns.get(tid, ""),
                "forget_detected": (forget or {}).get("key", forget["action"] if forget else ""),
            })
    total_planted = sum(len(v) for v in planted.values())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = len(found) / total_planted
    filler_records = sum(int(r["extracted_records"] != "") for r in rows if r["is_filler"])
    with (ROOT / "results" / "semantic_extraction_per_turn.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "extracted_records": tp + fp, "correct_records": tp, "false_records": fp,
        "planted_facts": total_planted, "planted_facts_found": len(found),
        "precision": round(precision, 4), "recall": round(recall, 4),
        "filler_turns": len(filler), "records_from_filler_turns": filler_records,
        "forget_requests": len(forget_turns),
        "forget_requests_detected": sum(
            1 for r in rows if r["forget_expected"] and r["forget_detected"] == r["forget_expected"]),
        "forget_false_positives": sum(1 for r in rows if r["forget_detected"] and not r["forget_expected"]),
    }
    with (ROOT / "results" / "semantic_extraction_eval.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    print(summary)
    for r in rows:
        if r["false_records"] or r["missed_facts"]:
            print(r["turn_id"], "| extracted:", r["extracted_records"], "| missed:", r["missed_facts"])


if __name__ == "__main__":
    main()
