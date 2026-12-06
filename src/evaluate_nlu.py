"""Task 2(a): accuracy of the rule-based NLU (src/nlu.py) on labelled utterances.

    python -m src.evaluate_nlu
Writes results/nlu_predictions.csv and results/nlu_accuracy.csv. No API calls.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.nlu import detect_intent

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = json.loads((ROOT / "data" / "nlu_labelled.json").read_text(encoding="utf-8"))
    rows = []
    for item in data["items"]:
        predicted = detect_intent(item["text"], item.get("state"))["intent"]
        rows.append({
            "id": item["id"], "source": item["source"], "language": item.get("language"),
            "text": item["text"], "gold_intent": item["gold_intent"],
            "predicted_intent": predicted, "correct": int(predicted == item["gold_intent"]),
        })
    with (ROOT / "results" / "nlu_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    groups = {"all": rows,
              "test_conversation": [r for r in rows if r["source"] == "test_conversation"],
              "held_out": [r for r in rows if r["source"] == "held_out"],
              "English": [r for r in rows if r["language"] == "English"],
              "Hinglish": [r for r in rows if r["language"] == "Hinglish"]}
    for name, group in groups.items():
        summary.append({"subset": name, "n": len(group), "correct": sum(r["correct"] for r in group),
                        "accuracy": round(sum(r["correct"] for r in group) / len(group), 4)})
    per_intent = defaultdict(Counter)
    for r in rows:
        per_intent[r["gold_intent"]]["n"] += 1
        per_intent[r["gold_intent"]]["correct"] += r["correct"]
    for intent, c in sorted(per_intent.items()):
        summary.append({"subset": f"intent:{intent}", "n": c["n"], "correct": c["correct"],
                        "accuracy": round(c["correct"] / c["n"], 4)})
    with (ROOT / "results" / "nlu_accuracy.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for s in summary:
        print(s)
    for r in rows:
        if not r["correct"]:
            print("MISS", r["id"], r["gold_intent"], "->", r["predicted_intent"], "|", r["text"])


if __name__ == "__main__":
    main()
