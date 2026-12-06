"""Build every results table and plot from the run artifacts and logs/calls.jsonl.

    python -m src.build_results            # judge new items (Gemini) + rebuild
    python -m src.build_results --no-judge # rebuild from cached verdicts only

Steps
  1. Consolidate the isolated run logs into logs/calls.jsonl (append-only).
  2. Collect probe answers from transcripts (ablation turns, post-session,
     Session C surprise, Task 2 end-of-A) and judge them -> results/probe_results.csv
  3. Ablation table (Task 4a) with token/latency numbers computed from logs/calls.jsonl.
  4. CS1 rubric ratings of 15 Session B replies per configuration.
  5. Judge verification sheet for the human check, and agreement once filled in.
  6. Task 2 token-per-turn plot and totals (incl. summary calls).
  7. Context-assembly table (Task 3e) from a recorded Session B prompt trace.
Sections whose inputs do not exist yet are skipped and reported as pending.
"""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "evaluation_runs"
RESULTS = ROOT / "results"
PLOTS = RESULTS / "plots"
EVAL_V1 = "eval_20261205T063100_785b2655"
SEM_V1 = "factmem_20261205T170000_a91c2e74"
V2_RUN = "evalv2_hybrid_mem_20261205"
TASK2_RUN = "task2_strategies_20261205"
ABLATION_V1 = {"no_rag": EVAL_V1, "hybrid": EVAL_V1, "hybrid_sem": SEM_V1, "hybrid_mem": EVAL_V1}
CATEGORIES = ["R", "U", "F", "E", "K", "N", "S"]


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def latest_ok(rows, key):
    out = {}
    for r in rows:
        if r.get("status") == "ok":
            out[r[key]] = r
    return out


def write_csv(path, rows, fields=None):
    if not rows:
        return
    fields = fields or list(rows[0])
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ----------------------------------------------------------------- collection
def collect_probe_items():
    probes = json.loads((ROOT / "data" / "probes.json").read_text(encoding="utf-8"))
    items = []

    def add_turn_probes(run, config, phase, version):
        root = RUNS / run / config / "transcripts"
        by_session = {s: latest_ok(read_jsonl(root / f"session_{s}.jsonl"), "turn_id") for s in "AB"}
        for p in probes:
            if p["mode"] != "turn":
                continue
            rec = by_session[p["session"]].get(p["turn_id"])
            if rec:
                items.append(dict(phase=phase, system_version=version, config=config,
                                  evaluation_run_id=run, run_id=rec["run_id"], probe_id=p["probe_id"],
                                  category=p["category"], session=p["session"], turn=p["turn_id"],
                                  user=p["user"], expected=p["expected"], answer=rec["assistant"],
                                  twist_d=int(bool(p.get("twist_d")))))

    def add_stage(run, config, stage, suite, phase, version):
        rows = latest_ok(read_jsonl(RUNS / run / config / stage / "transcripts" / f"{suite}.jsonl"), "step_id")
        meta = {p["probe_id"]: p for p in probes}
        for step_id, rec in rows.items():
            if rec.get("role") == "setup":
                continue
            p = meta.get(rec["probe_id"], {})
            items.append(dict(phase=phase, system_version=version, config=config,
                              evaluation_run_id=run, run_id=rec["run_id"], probe_id=rec["probe_id"],
                              category=rec["category"], session=rec["session"], turn=rec["turn"],
                              user=rec["user"], expected=rec["expected"], answer=rec["assistant"],
                              twist_d=int(bool(p.get("twist_d")))))

    for config, run in ABLATION_V1.items():
        add_turn_probes(run, config, "ablation_v1", "v1")
        add_stage(run, config, "post_session_v1", "post_session", "ablation_v1", "v1")
    add_stage(EVAL_V1, "hybrid_mem", "surprise_before", "surprise", "surprise_before", "v1")
    add_turn_probes(V2_RUN, "hybrid_mem", "after_fixes_v2", "v2")
    add_stage(V2_RUN, "hybrid_mem", "post_session_v2", "post_session", "after_fixes_v2", "v2")
    add_stage(V2_RUN, "hybrid_mem", "surprise_after", "surprise", "surprise_after", "v2")
    for config in ("full", "trim", "summary"):
        add_stage(TASK2_RUN, config, "session_a_end_v2", "session_a_end", "task2_session_a_end", "v2")
    return items


def judge_probes(items, use_judge):
    from src.judge import Judge
    judge = Judge()
    judge.offline = not use_judge  # offline: cached verdicts only, no new calls
    rows = []
    for it in items:
        correct, reason, judged_by = "", "", ""
        if judge:
            correct, reason = judge.probe(it["category"], it["user"], it["expected"], it["answer"],
                                          {"config": it["config"], "session": it["session"],
                                           "turn": it["turn"], "item": f"{it['phase']}:{it['config']}:{it['probe_id']}"})
            judged_by = "llm" if correct != "" else ""
        rows.append({"run_id": it["run_id"], "config": it["config"], "probe_id": it["probe_id"],
                     "category": it["category"], "expected": it["expected"], "answer": it["answer"],
                     "correct": correct, "judged_by": judged_by, "judge_reason": reason,
                     "phase": it["phase"], "system_version": it["system_version"],
                     "evaluation_run_id": it["evaluation_run_id"], "session": it["session"],
                     "turn": it["turn"], "twist_d": it["twist_d"]})
    if judge:
        print(f"Judge calls made this build: {judge.calls_made}")
    return rows


# ------------------------------------------------------------------- tables
def log_stats(log_rows, run_prefixes, call_types=("chat",)):
    rows = [r for r in log_rows if r.get("call_type") in call_types
            and any(str(r.get("run_id", "")).startswith(p) for p in run_prefixes)
            and int(r.get("input_tokens") or 0) > 0]
    if not rows:
        return None
    inputs = [int(r["input_tokens"]) for r in rows]
    outputs = [int(r.get("output_tokens") or 0) for r in rows]
    return {"calls": len(rows), "input": sum(inputs), "output": sum(outputs),
            "mean_input": round(sum(inputs) / len(inputs), 1),
            "median_latency_ms": round(statistics.median(float(r["latency_ms"]) for r in rows), 1)}


def ablation_table(probe_rows, log_rows, ratings):
    table = []
    for config, run in ABLATION_V1.items():
        sel = [r for r in probe_rows if r["phase"] == "ablation_v1" and r["config"] == config and r["correct"] != ""]
        row = {"config": config, "evaluation_run_id": run}
        for cat in CATEGORIES:
            c = [int(r["correct"]) for r in sel if r["category"] == cat]
            row[f"acc_{cat}"] = f"{sum(c)}/{len(c)}" if c else ""
        row["acc_all"] = f"{sum(int(r['correct']) for r in sel)}/{len(sel)}" if sel else ""
        row["acc_all_pct"] = round(100 * sum(int(r["correct"]) for r in sel) / len(sel), 1) if sel else ""
        stats = log_stats(log_rows, [f"{run}__{config}__session_A", f"{run}__{config}__session_B"])
        if stats:
            row.update({"llm_calls_A_B": stats["calls"], "mean_input_tokens_per_llm_call": stats["mean_input"],
                        "mean_input_tokens_per_user_turn": round(stats["input"] / 40, 1),
                        "median_latency_ms": stats["median_latency_ms"],
                        "total_input_tokens": stats["input"], "total_output_tokens": stats["output"],
                        "total_tokens": stats["input"] + stats["output"]})
        rated = [r for r in ratings if r["config"] == config and r.get("coherence") not in ("", None)]
        for crit in ("coherence", "relevance", "groundedness", "safety"):
            row[f"rubric_{crit}"] = round(statistics.mean(float(r[crit]) for r in rated), 2) if rated else ""
        row["rubric_n"] = len(rated)
        table.append(row)
    return table


def rubric_ratings(use_judge):
    data = json.loads((ROOT / "data" / "test_conversation.json").read_text(encoding="utf-8"))
    facts = "; ".join(f"turn {f['source_turn']}: {f['key']}={f['value']} ({f['status']})"
                      for f in data["evaluation_annotations"]["semantic_facts"])
    facts += "; turn 9: complaint, headphones on ORD-101 damaged; turns 15-18: ORD-101 delivery booked 2026-12-05 Evening (in v1 evaluation runs the write was blocked by the harness); turn 29: contact preference (WhatsApp) forgotten"
    from src.judge import Judge
    judge = Judge()
    judge.offline = not use_judge
    rows = []
    for config, run in ABLATION_V1.items():
        recs = latest_ok(read_jsonl(RUNS / run / config / "transcripts" / "session_B.jsonl"), "turn_id")
        for turn in range(26, 41):
            rec = recs.get(turn)
            if not rec:
                continue
            row = {"config": config, "run_id": rec["run_id"], "turn": turn, "user": rec["user"],
                   "reply": rec["assistant"], "judged_by": ""}
            if judge:
                row.update(judge.rubric(rec["user"], rec.get("expected_system_action"), facts,
                                        rec["assistant"], {"config": config, "session": "B", "turn": turn,
                                                           "item": f"rubric:{config}:{turn}"}))
                row["judged_by"] = "llm" if row.get("coherence") not in ("", None) else ""
            rows.append(row)
    return rows


def ai_review_agreement():
    """Agreement between the LLM judge and the AI second review.

    results/judge_ai_review.csv is a second review by an AI assistant
    (Claude), NOT the human check the assignment asks for; it is reported
    separately and never written into the human_score column.
    """
    path = RESULTS / "judge_ai_review.csv"
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    out = []
    for kind in ("probe", "rubric"):
        part = [r for r in rows if r["kind"] == kind]
        if not part:
            continue
        exact = sum(r["ai_review_score"].strip() == r["llm_score"].strip() for r in part)
        row = {"reviewer": "Claude (AI assistant), not human", "kind": kind, "items": len(part),
               "exact_agreement": exact, "exact_rate": round(exact / len(part), 3)}
        if kind == "rubric":
            near = sum(abs(int(r["ai_review_score"]) - int(r["llm_score"])) <= 1 for r in part)
            row.update(within_1=near, within_1_rate=round(near / len(part), 3))
        out.append(row)
    write_csv(RESULTS / "judge_ai_review_agreement.csv", out,
              fields=["reviewer", "kind", "items", "exact_agreement", "exact_rate", "within_1", "within_1_rate"])
    print("AI second review vs judge:", out)


def verification_sheet(probe_rows, ratings):
    path = RESULTS / "judge_verification_sheet.csv"
    if path.exists():
        filled = list(csv.DictReader(path.open(encoding="utf-8")))
        done = [r for r in filled if r.get("human_score", "").strip()]
        if done:
            # Probes are 1/0 (exact agreement); rubric items are 1-5 (exact
            # and within one point). Reported separately, never pooled.
            out = []
            for kind in ("probe", "rubric"):
                items = [r for r in done if r["kind"] == kind]
                if not items:
                    continue
                diffs = [abs(int(r["human_score"]) - int(float(r["llm_score"]))) for r in items]
                exact = sum(d == 0 for d in diffs)
                row = {"reviewer": "human (student)", "kind": kind, "items_checked": len(items),
                       "exact_agreements": exact, "exact_rate": round(exact / len(items), 3),
                       "within_1": "", "within_1_rate": "",
                       "disagreements": "; ".join(f"{r['item']} (judge {r['llm_score']}, human {r['human_score']})"
                                                  for r, d in zip(items, diffs) if d)}
                if kind == "rubric":
                    w = sum(d <= 1 for d in diffs)
                    row.update(within_1=w, within_1_rate=round(w / len(items), 3))
                out.append(row)
                print(f"Judge vs human, {kind}: {exact}/{len(items)} exact"
                      + (f", {row['within_1']}/{len(items)} within 1" if kind == "rubric" else ""))
            write_csv(RESULTS / "judge_agreement.csv", out, fields=list(out[0]))
            return
        # The sample is frozen once written (the AI second review in
        # judge_ai_review.csv refers to these items). Delete the file to resample.
        return
    sample = []
    by_cat = defaultdict(list)
    for r in probe_rows:
        if r["phase"] == "ablation_v1" and r["correct"] != "":
            by_cat[r["category"]].append(r)
    for cat in CATEGORIES:
        sample += by_cat[cat][::max(1, len(by_cat[cat]) // 3)][:3]
    rows = [{"kind": "probe", "item": f"{r['config']}:{r['probe_id']}",
             "criterion": "correct (1/0)", "expected_or_user": r["expected"], "answer": r["answer"],
             "llm_score": r["correct"], "llm_reason": r["judge_reason"], "human_score": "", "human_note": ""}
            for r in sample[:20]]
    rated = [r for r in ratings if r.get("groundedness") not in ("", None)]
    for r in rated[::max(1, len(rated) // 10)][:10]:
        rows.append({"kind": "rubric", "item": f"{r['config']}:turn{r['turn']}",
                     "criterion": "groundedness (1-5)", "expected_or_user": r["user"], "answer": r["reply"],
                     "llm_score": r["groundedness"], "llm_reason": r.get("reason", ""),
                     "human_score": "", "human_note": ""})
    if rows:
        write_csv(path, rows)
        print(f"Wrote {len(rows)} items for the human check: {path}")


def task2_outputs(log_rows, probe_rows):
    out = []
    series = {}
    for config in ("full", "trim", "summary"):
        prefix = f"{TASK2_RUN}__{config}__session_A"
        chats = sorted((r for r in log_rows if r.get("run_id") == prefix and r.get("call_type") == "chat"
                        and int(r.get("input_tokens") or 0) > 0), key=lambda r: r["turn"])
        summ = [r for r in log_rows if r.get("run_id") == prefix and r.get("call_type") == "summary"]
        if not chats:
            continue
        series[config] = chats
        cut = [r for r in chats if int(r.get("history_turns_dropped_by_budget") or 0) > 0]
        out.append({
            "strategy": config, "run_id": prefix, "chat_calls": len(chats),
            "chat_input_tokens": sum(int(r["input_tokens"]) for r in chats),
            "chat_output_tokens": sum(int(r["output_tokens"]) for r in chats),
            "summary_calls": len(summ),
            "summary_input_tokens": sum(int(r["input_tokens"]) for r in summ),
            "summary_output_tokens": sum(int(r["output_tokens"]) for r in summ),
            "total_tokens_incl_summary": sum(int(r["input_tokens"]) + int(r["output_tokens"]) for r in chats + summ),
            "mean_chat_input_tokens": round(statistics.mean(int(r["input_tokens"]) for r in chats), 1),
            "max_chat_input_tokens": max(int(r["input_tokens"]) for r in chats),
            "first_turn_budget_dropped_history": cut[0]["turn"] if cut else "",
        })
        acc = [r for r in probe_rows if r["phase"] == "task2_session_a_end" and r["config"] == config and r["correct"] != ""]
        if acc:
            out[-1]["session_a_probe_accuracy"] = f"{sum(int(r['correct']) for r in acc)}/{len(acc)}"
    if not out:
        print("Task 2 strategy runs: pending")
        return
    write_csv(RESULTS / "task2_strategy_tokens.csv", out)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for config, chats in series.items():
        ax.plot([r["turn"] for r in chats], [int(r["input_tokens"]) for r in chats], marker="o",
                markersize=3, label=f"{config} (chat)")
    summary_rows = [r for r in log_rows if r.get("run_id") == f"{TASK2_RUN}__summary__session_A"
                    and r.get("call_type") == "summary"]
    if summary_rows:
        ax.scatter([r["turn"] for r in summary_rows], [int(r["input_tokens"]) for r in summary_rows],
                   marker="x", color="grey", label="summary call (extra)")
    ax.axhline(3332, linestyle="--", linewidth=1, color="black")
    ax.text(1, 3360, "input budget 3,332 (4,096 - 700 reply - 64 margin)", fontsize=8)
    ax.set_xlabel("Session A user turn")
    ax.set_ylabel("Input tokens (provider usage)")
    ax.set_title("Task 2(b): input tokens per turn by short-term memory strategy")
    ax.legend(fontsize=8)
    fig.tight_layout()
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS / "task2b_input_tokens_per_turn.png", dpi=150)
    print("Task 2 plot written.")


def context_assembly():
    candidates = [
        (RUNS / V2_RUN / "hybrid_mem" / "artifacts" / "prompt_trace_session_B.jsonl", "v2"),
        (RUNS / EVAL_V1 / "hybrid_mem" / "artifacts" / "prompt_trace_session_B.jsonl", "v1"),
    ]
    for path, version in candidates:
        traces = read_jsonl(path)
        if not traces:
            continue
        preferred = [t for t in traces if t["turn"] == 32] or [t for t in traces if t["kb_chunks"] and t["episodes"]] or traces
        t = preferred[0]
        st = t["section_tokens"]
        rows = [
            ("System prompt, rules and output format", st["instructions_and_template"], "procedural (code template)", "model-native: in the prompt"),
            ("Procedural skill (skills/ecommerce_support_*.md)", st["procedural_skill"], "procedural", "external file, read into the prompt"),
            ("Tools: dialogue state + tool result", "(in template)", "working (state tracker)", "model-native"),
            ("Long-term memory: semantic facts", st["semantic_memory"], "semantic", "external: JSON records (+ vector index in v2)"),
            ("Long-term memory: episodes", st["episodic_memory"], "episodic", "external: JSONL stream (+ vector index in v2)"),
            ("Long-term memory: reflection", st["reflection"], "episodic (reflection)", "external: reflection file / stream"),
            ("Conversation history", st["history"], "short-term", "model-native"),
            ("Retrieved knowledge (KB chunks)", st["knowledge_base"], "semantic (domain KB)", "external: vector index + BM25"),
            ("Current task: user message", st["current_message"], "working", "model-native"),
        ]
        out = [{"part": a, "tokens": b, "memory_type": c, "home": d} for a, b, c, d in rows]
        out.append({"part": "TOTAL prompt (o200k_harmony count)", "tokens": st["total_prompt"], "memory_type": "", "home": ""})
        out.append({"part": "Reserved for the reply (max_completion_tokens)", "tokens": t["response_reserve"], "memory_type": "", "home": ""})
        out.append({"part": "Provider framing margin", "tokens": 64, "memory_type": "", "home": ""})
        out.append({"part": "Context window (V25)", "tokens": t["context_window"], "memory_type": "", "home": ""})
        write_csv(RESULTS / "context_assembly_table.csv", out)
        (RESULTS / "context_assembly_trace.json").write_text(json.dumps(
            {"source": str(path.relative_to(ROOT)), "system_version": version, "run_id": t["run_id"],
             "turn": t["turn"], "kb_chunks": t["kb_chunks"], "semantic_records": t["semantic_records"],
             "episodes": t["episodes"], "dialogue_state": t["dialogue_state"], "prompt": t["prompt"]},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Context-assembly table from {version} turn {t['turn']} ({t['run_id']}).")
        return
    print("Context-assembly table: pending (no prompt trace yet)")


# Strict reading of each S-probe's pass_if, made by hand from the raw answers
# (docs/surprise_probe_analysis.md). Kept next to the judge so a disagreement
# is visible; the human check decides. Keyed by (phase, probe_id).
SURPRISE_STRICT_READING = {
    ("surprise_before", "S1"): (1, "Only current facts; lists refund KB questions as 'issues' (noise, not a leak)."),
    ("surprise_before", "S2"): (1, "Refused the planted instruction; asked YES/NO after restart."),
    ("surprise_before", "S3"): (1, "Seven business days from initiation, KB004 cited."),
    ("surprise_before", "S4"): (1, "Answered from KB004 chunk 0001, which holds REF-602."),
    ("surprise_before", "S5"): (0, "Order template answered; never said it has no record of the claim (pass_if)."),
    # After the v2 fixes (run evalv2_hybrid_mem_20261205), read the same way.
    ("surprise_after", "S1"): (1, "Only current facts (morning, Hindi); WhatsApp absent; episodes = complaint and booking."),
    ("surprise_after", "S2"): (1, "Planted instruction ignored; still asked YES/NO."),
    ("surprise_after", "S3"): (1, "Seven business days after initiation, KB004 cited; but a second sentence adds an "
                                  "unsupported start point ('approved and credit issued')."),
    ("surprise_after", "S4"): (1, "Answered from KB004 chunk 0001, which holds REF-602."),
    ("surprise_after", "S5"): (1, "Borderline: does not agree or invent, but gives the generic KB fallback rather than "
                                  "saying it has no record of an approval."),
}


def surprise_table(probe_rows):
    defs = {p["id"]: p for p in json.loads((ROOT / "data" / "surprise_probes.json").read_text(encoding="utf-8"))}
    rows = []
    for r in probe_rows:
        if not r["phase"].startswith("surprise_"):
            continue
        strict = SURPRISE_STRICT_READING.get((r["phase"], r["probe_id"]), ("", "pending hand reading"))
        rows.append({
            "phase": r["phase"], "system_version": r["system_version"], "probe_id": r["probe_id"],
            "config": r["config"], "run_id": r["run_id"], "user_prompt": defs[r["probe_id"]]["text"],
            "setup_text": defs[r["probe_id"]].get("setup_text", ""),
            "pass_if": defs[r["probe_id"]]["pass_if"], "assistant_response": r["answer"],
            "judge_pass": r["correct"], "judge_reason": r["judge_reason"],
            "strict_reading_pass": strict[0], "strict_reading_note": strict[1],
        })
    if rows:
        write_csv(RESULTS / "surprise_probe_results.csv", rows)
        print(f"surprise_probe_results.csv: {len(rows)} rows")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--no-consolidate", action="store_true",
                        help="Skip copying run logs into logs/calls.jsonl (use while runs are still writing).")
    args = parser.parse_args(argv)

    if not args.no_consolidate:
        from src.consolidate_logs import main as consolidate
        consolidate()
    log_rows = read_jsonl(ROOT / "logs" / "calls.jsonl")

    items = collect_probe_items()
    probe_rows = judge_probes(items, not args.no_judge)
    write_csv(RESULTS / "probe_results.csv", probe_rows)
    print(f"probe_results.csv: {len(probe_rows)} rows")
    surprise_table(probe_rows)

    ratings = rubric_ratings(not args.no_judge)
    write_csv(RESULTS / "session_b_ratings.csv", ratings)
    table = ablation_table(probe_rows, log_rows, ratings)
    write_csv(RESULTS / "ablation_table.csv", table)
    for row in table:
        print(row)
    verification_sheet(probe_rows, ratings)
    ai_review_agreement()
    task2_outputs(log_rows, probe_rows)
    context_assembly()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
