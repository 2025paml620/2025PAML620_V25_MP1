"""Run a fixed list of resumable LLM jobs, waiting out provider quota pauses.

Each job is a command from this project that is safe to rerun: completed
turns/probes are skipped on resume. Exit code 2 from a job means a quota pause
(HTTP 429 with a long retry-after); the queue waits and reruns the same job.
Progress is written to results/llm_queue_status_<name>.json.

    python -m src.llm_queue --plan before_fixes
    python -m src.llm_queue --plan after_fixes
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_RUN = "eval_20261205T063100_785b2655"
SEM_RUN = "factmem_20261205T170000_a91c2e74"
V2_RUN = "evalv2_hybrid_mem_20261205"
TASK2_RUN = "task2_strategies_20261205"
PY = [sys.executable, "-m"]


def probe(run_id, config, suite, label, *extra):
    return PY + ["src.probe_runner", "--run-id", run_id, "--config", config,
                 "--suite", suite, "--label", label, *extra]


def create_or_resume(run_id, *create_args):
    """Create the run on first use; resume it (skipping finished turns) after that."""
    def build():
        if (PROJECT_ROOT / "results" / "evaluation_runs" / run_id / "manifest.json").exists():
            return PY + ["src.isolated_evaluation", "--resume-run-id", run_id]
        return PY + ["src.isolated_evaluation", "--run-id", run_id, *create_args]
    return build


def task2(strategy):
    """Task 2 run (trim, summary, full; Session A only), one strategy per job."""
    def build():
        if (PROJECT_ROOT / "results" / "evaluation_runs" / TASK2_RUN / "manifest.json").exists():
            return PY + ["src.isolated_evaluation", "--resume-run-id", TASK2_RUN, "--config", strategy]
        return PY + ["src.isolated_evaluation", "--run-id", TASK2_RUN, "--configs", "trim,summary,full",
                     "--config", strategy, "--system-version", "v2", "--allow-booking-writes"]
    return build


PLANS = {
    # Run on the unchanged (v1) system, before any fix is applied.
    "before_fixes": [
        ("hybrid_mem Session B turns 39-40",
         PY + ["src.isolated_evaluation", "--resume-run-id", EVAL_RUN,
               "--config", "hybrid_mem", "--session", "B"]),
        ("summary CSVs", PY + ["src.isolated_evaluation", "--summarize-run-id", EVAL_RUN]),
        ("Session C surprise probes (before)", probe(EVAL_RUN, "hybrid_mem", "surprise", "before")),
        ("post-session probes no_rag", probe(EVAL_RUN, "no_rag", "post_session", "v1")),
        ("post-session probes hybrid", probe(EVAL_RUN, "hybrid", "post_session", "v1")),
        ("post-session probes hybrid_sem", probe(SEM_RUN, "hybrid_sem", "post_session", "v1")),
        ("post-session probes hybrid_mem", probe(EVAL_RUN, "hybrid_mem", "post_session", "v1")),
    ],
    # System v2 (fixes from 4b/4c). Booking writes go to each run's own DB copy.
    "after_fixes": [
        ("v2 hybrid_mem Sessions A+B",
         create_or_resume(V2_RUN, "--configs", "hybrid_mem", "--system-version", "v2",
                          "--allow-booking-writes")),
        ("Session C surprise probes (after)", probe(V2_RUN, "hybrid_mem", "surprise", "after")),
        # Task 2, one strategy at a time (cheapest first), each followed by its
        # end-of-A probes, so every finished pair is a complete result.
        ("Task 2 trim Session A", task2("trim")),
        ("end-of-A probes trim", probe(TASK2_RUN, "trim", "session_a_end", "v2")),
        ("Task 2 summary Session A", task2("summary")),
        ("end-of-A probes summary", probe(TASK2_RUN, "summary", "session_a_end", "v2")),
        ("Task 2 full Session A", task2("full")),
        ("end-of-A probes full", probe(TASK2_RUN, "full", "session_a_end", "v2")),
        ("post-session probes v2 hybrid_mem", probe(V2_RUN, "hybrid_mem", "post_session", "v2")),
    ],
}


def write_status(name, status):
    path = PROJECT_ROOT / "results" / f"llm_queue_status_{name}.json"
    status["updated_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(status, indent=2), encoding="utf-8")


def run_plan(name, jobs, quota_sleep, max_hours):
    deadline = time.time() + max_hours * 3600
    status = {"plan": name, "jobs": [{"name": n, "state": "pending"} for n, _ in jobs]}
    env = dict(os.environ)
    env.setdefault("RECALLBOT_EVAL_429_MAX_WAIT_SECONDS", "600")
    env.setdefault("RECALLBOT_EVAL_MIN_REQUEST_INTERVAL_SECONDS", "34")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    for index, (job_name, command) in enumerate(jobs):
        attempts = 0
        while True:
            attempts += 1
            status["jobs"][index].update(state="running", attempts=attempts)
            write_status(name, status)
            print(f"\n=== [{name}] {job_name} (attempt {attempts}) ===", flush=True)
            argv = command() if callable(command) else command
            code = subprocess.run(argv, cwd=PROJECT_ROOT, env=env, check=False).returncode
            if code == 0:
                status["jobs"][index]["state"] = "done"
                break
            if code == 2 and time.time() + quota_sleep < deadline:
                status["jobs"][index]["state"] = "waiting_for_quota"
                write_status(name, status)
                print(f"Quota pause; sleeping {quota_sleep}s before resuming.", flush=True)
                time.sleep(quota_sleep)
                continue
            status["jobs"][index].update(state="failed", exit_code=code)
            write_status(name, status)
            return code
    status["finished"] = True
    write_status(name, status)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, choices=sorted(PLANS))
    parser.add_argument("--quota-sleep-seconds", type=int, default=900)
    parser.add_argument("--max-hours", type=float, default=30)
    parser.add_argument("--wait-for", help="Start only after this plan's status file says finished.")
    args = parser.parse_args(argv)
    if args.wait_for:
        status_path = PROJECT_ROOT / "results" / f"llm_queue_status_{args.wait_for}.json"
        while True:
            if status_path.exists():
                status = json.loads(status_path.read_text(encoding="utf-8"))
                if status.get("finished"):
                    break
                if any(j.get("state") == "failed" for j in status.get("jobs", [])):
                    print(f"Plan {args.wait_for} failed; not starting.")
                    return 1
            time.sleep(60)
    return run_plan(args.plan, PLANS[args.plan], args.quota_sleep_seconds, args.max_hours)


if __name__ == "__main__":
    raise SystemExit(main())
