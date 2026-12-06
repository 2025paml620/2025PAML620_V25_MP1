"""Task 3(d): compare episodic retrieval weightings on the E probes.

Replays EpisodicMemoryStore.retrieve (the scoring used by the chatbot) for each
E probe against the stream of a finished hybrid_mem run, using only episodes
that existed when the probe was asked and the probe's own timestamp as "now".

score = (w_rec * recency + w_imp * importance/10 + w_rel * relevance) / sum(w)
recency = exp(-age_days / half_life_days)     (half-life 30 days)
relevance = cosine(query, episode): bag-of-words in v1; Gemini embeddings
            from memory/episodic_index.npz in v2 (one query embedding each).

    python -m src.episodic_weighting --config-root results/evaluation_runs/<run>/hybrid_mem
"""

import argparse
import csv
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

from src.episodic_memory import EpisodicMemoryStore

ROOT = Path(__file__).resolve().parents[1]
WEIGHTINGS = {
    "default_rel_heavy": (0.25, 0.25, 0.50),
    "recency_heavy": (0.50, 0.25, 0.25),
    "equal_generative_agents": (1 / 3, 1 / 3, 1 / 3),
    "relevance_only": (0.0, 0.0, 1.0),
}
# Which stored episode answers each E probe.
GOLD = {
    "E01": [("complaint", 9)], "E03": [("complaint", 9)],
    "E02": [("booking", 18)], "E04": [("booking", 18), ("complaint", 9)],
}


def parse_ts(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def probe_times(config_root):
    times = {}
    for row in (config_root / "transcripts" / "session_B.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(row)
        if r.get("status") == "ok":
            times[("turn", int(r["turn_id"]))] = (r["user"], parse_ts(r["ts"]))
    for path in config_root.glob("post_session_*/transcripts/post_session.jsonl"):
        for row in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(row)
            if r.get("status") == "ok":
                times[("post", r["probe_id"])] = (r["user"], parse_ts(r["ts"]))
    return times


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-root", required=True)
    parser.add_argument("--session-a-age-days", type=float, default=0.0,
                        help="What-if: treat Session A episodes as this many days older "
                             "(the real runs had Sessions A and B minutes apart).")
    parser.add_argument("--output", default=str(ROOT / "results" / "episodic_weighting_comparison.csv"))
    args = parser.parse_args(argv)
    # v2 runs embed the probe queries with Gemini; the key is in .env.
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    config_root = Path(args.config_root)
    memory = config_root / "working" / "memory"
    stream = [json.loads(l) for l in (memory / "episodic_memory.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    probes = [p for p in json.loads((ROOT / "data" / "probes.json").read_text(encoding="utf-8")) if p["category"] == "E"]
    times = probe_times(config_root)

    index, embedder = None, None
    if (memory / "episodic_index.npz").exists():
        from src.memory_index import GeminiEmbedder, MemoryVectorIndex
        embedder = GeminiEmbedder()
        index = MemoryVectorIndex(memory / "episodic_index.npz", embedder)

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for probe in probes:
            key = ("turn", probe["turn_id"]) if probe["mode"] == "turn" else ("post", probe["probe_id"])
            if key not in times or probe["probe_id"] not in GOLD:
                continue
            query, now = times[key]
            from datetime import timedelta
            visible = []
            for e in stream:
                if parse_ts(e["timestamp"]) >= now:
                    continue
                e = dict(e)
                if e.get("session") == "A" and args.session_a_age_days:
                    e["timestamp"] = (parse_ts(e["timestamp"]) - timedelta(
                        days=args.session_a_age_days)).isoformat()
                visible.append(e)
            path = Path(tmp) / f"{probe['probe_id']}.jsonl"
            path.write_text("".join(json.dumps(e) + "\n" for e in visible), encoding="utf-8")
            store = EpisodicMemoryStore(path, Path(tmp) / "reflection.json", enable_logging=False, index=index)
            qvec = embedder(query, "RETRIEVAL_QUERY") if embedder else None
            gold = GOLD[probe["probe_id"]]
            for name, (w_rec, w_imp, w_rel) in WEIGHTINGS.items():
                ranked = store.retrieve("customer_001", query, top_k=len(visible) or 1,
                                        recency_weight=w_rec, importance_weight=w_imp,
                                        relevance_weight=w_rel, now=now,
                                        **({"query_vector": qvec} if qvec is not None else {}))
                gold_ranks = [
                    next((i for i, e in enumerate(ranked, 1)
                          if e["event_type"] == etype and int(e["turn"]) == turn), None)
                    for etype, turn in gold
                ]
                found = [r for r in gold_ranks if r]
                rows.append({
                    "run": config_root.parent.name, "probe_id": probe["probe_id"], "query": query,
                    "weighting": name, "w_recency": round(w_rec, 3), "w_importance": round(w_imp, 3),
                    "w_relevance": round(w_rel, 3), "half_life_days": 30,
                    "session_a_age_days": args.session_a_age_days,
                    "relevance": "gemini_cosine" if qvec is not None else "bow_cosine",
                    "episodes_visible": len(visible),
                    "gold_episodes": ";".join(f"{t}@turn{n}" for t, n in gold),
                    "gold_present_in_stream": int(len(found) == len(gold)),
                    "gold_ranks": ";".join(str(r) for r in gold_ranks),
                    "all_gold_in_top3": int(len(found) == len(gold) and max(found) <= 3),
                    "gold_at_rank1": int(bool(found) and min(found) == 1),
                    "ranked_list": " | ".join(
                        f"{e['event_type']}@t{e['turn']} s={e['retrieval_score']:.3f}"
                        f"(rec={e['recency_score']:.3f},imp={e['importance_score']:.1f},rel={e['relevance_score']:.3f})"
                        for e in ranked[:5]),
                })
    out = Path(args.output)
    write_header = not out.exists()
    with out.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r["probe_id"], r["weighting"], r["gold_ranks"], "|", r["ranked_list"][:140])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
