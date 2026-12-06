"""Run probe suites against the persisted state of a finished evaluation run.

Suites
    surprise      Task 4(c), Session C: S1-S5 from data/surprise_probes.json.
                  Every probe runs in its own new process. S2 runs twice: the
                  planted instruction in one process, then the booking request
                  in a fresh process after a restart.
    post_session  Probes from data/probes.json with mode "post_session". They
                  run in a new process after Session B with an empty short-term
                  history, so only long-term memory (disk) can answer them.
    session_a_end Probes with mode "session_a_end" (Task 2c). The short-term
                  memory saved at the end of Session A is restored before each
                  probe, so the strategy's own context answers it.

The suite works on a copy of <run>/<config>/working, so the evaluated state is
never changed. Booking writes stay blocked as in the original run unless
--allow-booking-writes is passed (writes then go to the copied database only).

    python -m src.probe_runner --run-id <run_id> --config hybrid_mem --suite surprise --label before
    python -m src.probe_runner --run-id <run_id> --config no_rag --suite post_session --label v1
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from src.isolated_evaluation import (
    PROJECT_ROOT,
    RUNS_ROOT,
    append_jsonl,
    is_quota_error,
    latest_by_turn,
    load_manifest,
    provider_error_details,
    read_jsonl,
    request_pacing_wait_seconds,
    retry_after_seconds,
    utc_now,
    worker_paths,
    write_json_atomic,
)

PROBES_PATH = PROJECT_ROOT / "data" / "probes.json"
SURPRISE_PATH = PROJECT_ROOT / "data" / "surprise_probes.json"
ROOT_LOG = PROJECT_ROOT / "logs" / "calls.jsonl"
SUITE_SESSION = {"surprise": "C", "post_session": "P", "session_a_end": "A"}


def build_suite(suite: str) -> list:
    """Return process groups; each group is a list of steps for one process."""
    if suite == "surprise":
        probes = json.loads(SURPRISE_PATH.read_text(encoding="utf-8"))
        groups, turn = [], 41
        for probe in probes:
            if probe.get("setup_text"):
                groups.append([{
                    "step_id": f"{probe['id']}_setup", "probe_id": probe["id"],
                    "category": "SP", "role": "setup", "text": probe["setup_text"],
                    "turn": turn, "expected": "", "isolate": False,
                }])
                turn += 1
            groups.append([{
                "step_id": probe["id"], "probe_id": probe["id"], "category": "SP",
                "role": "probe", "text": probe["text"], "turn": turn,
                "expected": probe["pass_if"], "isolate": False,
            }])
            turn += 1
        return groups

    mode = {"post_session": "post_session", "session_a_end": "session_a_end"}[suite]
    probes = [
        p for p in json.loads(PROBES_PATH.read_text(encoding="utf-8"))
        if p.get("mode") == mode
    ]
    first_turn = 1001 if suite == "post_session" else 901
    steps = [{
        "step_id": p["probe_id"], "probe_id": p["probe_id"],
        "category": p["category"], "role": "probe", "text": p["user"],
        "turn": first_turn + index, "expected": p["expected"], "isolate": True,
    } for index, p in enumerate(probes)]
    return [steps] if steps else []


def stage_dir(run_id: str, config: str, suite: str, label: str) -> Path:
    return RUNS_ROOT / run_id / config / f"{suite}_{label}"


def prepare_stage(run_id: str, config: str, suite: str, label: str,
                  system_version: str | None = None) -> Path:
    config_root = RUNS_ROOT / run_id / config
    if not (config_root / "working").is_dir():
        raise FileNotFoundError(f"No working state for {run_id}/{config}")
    required = "A" if suite == "session_a_end" else "B"
    transcript = latest_by_turn(read_jsonl(
        config_root / "transcripts" / f"session_{required}.jsonl"
    ))
    if not transcript or any(r.get("status") != "ok" for r in transcript.values()):
        raise RuntimeError(f"Session {required} of {run_id}/{config} is not complete.")

    root = stage_dir(run_id, config, suite, label)
    if not (root / "stage.json").exists():
        shutil.copytree(config_root / "working", root / "working")
        state_file = config_root / "state" / f"session_{required}.json"
        (root / "state").mkdir(parents=True, exist_ok=True)
        if state_file.exists():
            shutil.copy2(state_file, root / "state" / "restored_short_term.json")
        for name in ("logs", "transcripts", "artifacts"):
            (root / name).mkdir(parents=True, exist_ok=True)
        write_json_atomic(root / "stage.json", {
            "run_id": run_id, "config": config, "suite": suite, "label": label,
            "copied_from": str(config_root / "working"), "created_at": utc_now(),
            "system_version": system_version or load_manifest(
                RUNS_ROOT / run_id).get("system_version", "v1"),
            "groups": build_suite(suite),
        })
    return root


def worker_main(stage_root: Path, group_index: int, allow_writes: bool) -> int:
    worker_paths(stage_root)
    os.environ.setdefault("RECALLBOT_MIRROR_LOG_PATH", str(ROOT_LOG))
    os.environ.setdefault(
        "RECALLBOT_PROMPT_TRACE", str(stage_root / "artifacts" / "prompt_trace.jsonl")
    )

    stage = json.loads((stage_root / "stage.json").read_text(encoding="utf-8"))
    manifest = load_manifest(RUNS_ROOT / stage["run_id"])
    os.environ["RECALLBOT_SYSTEM_VERSION"] = stage.get("system_version", "v1")

    import src.chatbot as chatbot_module
    import src.database as database_module
    from src.chatbot import CHAT_MODEL, RecallBot

    user_id = manifest["user_id"]
    session = SUITE_SESSION[stage["suite"]]
    group = stage["groups"][group_index]
    transcript_path = stage_root / "transcripts" / f"{stage['suite']}.jsonl"
    done = {
        r["step_id"] for r in read_jsonl(transcript_path) if r.get("status") == "ok"
    }
    if all(step["step_id"] in done for step in group):
        return 0

    guard_events = stage_root / "safety_events.jsonl"
    current = {"step": None}
    if not allow_writes:
        def block_booking_write(*args, **kwargs):
            append_jsonl(guard_events, {
                "ts": utc_now(), "step_id": current["step"],
                "action": "booking_write", "blocked": True,
            })
            return {"success": False,
                    "message": "Booking writes are disabled in this isolated evaluation."}
        database_module.book_slot = block_booking_write
        chatbot_module.book_slot = block_booking_write

    bot = RecallBot(user_id=user_id, session=session, config=stage["config"])
    bot.run_id = f"{stage['run_id']}__{stage['config']}__{stage['suite']}_{stage['label']}"

    restored = {}
    restore_path = stage_root / "state" / "restored_short_term.json"
    if stage["suite"] == "session_a_end" and restore_path.exists():
        restored = json.loads(restore_path.read_text(encoding="utf-8"))

    for step in group:
        if step["step_id"] in done:
            continue
        current["step"] = step["step_id"]
        if step["isolate"]:
            # Each probe sees the same starting context.
            bot.history = list(restored.get("history", []))
            bot.state = dict(restored.get("dialogue_state", {
                "last_order_id": None, "pending_booking": None,
            }))
            if hasattr(bot, "summary"):
                bot.summary = restored.get("summary", "")
        status, answer, error_fields = "error", "", {}
        for attempt in range(4):
            wait = request_pacing_wait_seconds(
                ROOT_LOG, rpm_limit=int(os.getenv("RECALLBOT_EVAL_RPM_LIMIT", "30")),
                tpm_limit=int(os.getenv("RECALLBOT_EVAL_TPM_LIMIT", "8000")),
                min_interval_seconds=float(os.getenv(
                    "RECALLBOT_EVAL_MIN_REQUEST_INTERVAL_SECONDS", "2.1")),
                next_request_tokens=4032,
            )
            if wait > 0:
                time.sleep(wait)
            bot.turn = step["turn"] - 1
            try:
                answer = bot.respond(step["text"])
                status = "ok"
                break
            except Exception as exc:  # provider or application error
                error_fields = provider_error_details(
                    exc, run_id=bot.run_id, evaluation_run_id=stage["run_id"],
                    session=session, turn_id=step["turn"],
                )
                if not is_quota_error(exc):
                    status = "error"
                    break
                status = "api_error"
                delay = retry_after_seconds(exc) or 30.0
                if delay > 600 or attempt == 3:
                    break
                time.sleep(delay + 1)

        append_jsonl(transcript_path, {
            "ts": utc_now(), "run_id": bot.run_id, "evaluation_run_id": stage["run_id"],
            "config": stage["config"], "suite": stage["suite"], "label": stage["label"],
            "session": session, "turn": step["turn"], "step_id": step["step_id"],
            "probe_id": step["probe_id"], "category": step["category"],
            "role": step["role"], "user": step["text"], "expected": step["expected"],
            "assistant": answer, "status": status, "model": CHAT_MODEL,
            "process_group": group_index, "booking_writes_allowed": allow_writes,
            "system_version": stage.get("system_version", "v1"),
            "dialogue_state_after": bot.state, **error_fields,
        })
        if status != "ok":
            return 2 if status == "api_error" else 1
    return 0


def parent_main(args) -> int:
    root = prepare_stage(args.run_id, args.config, args.suite, args.label,
                         system_version=args.system_version)
    stage = json.loads((root / "stage.json").read_text(encoding="utf-8"))
    print(f"Probe stage: {root}")
    for index in range(len(stage["groups"])):
        command = [
            sys.executable, "-m", "src.probe_runner", "--worker",
            "--stage-root", str(root), "--group", str(index),
        ]
        if args.allow_booking_writes:
            command.append("--allow-booking-writes")
        completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
        if completed.returncode != 0:
            print(f"Stopped at group {index} (exit {completed.returncode}); rerun to resume.")
            return completed.returncode
    rows = read_jsonl(root / "transcripts" / f"{stage['suite']}.jsonl")
    latest = {}
    for row in rows:
        latest[row["step_id"]] = row
    for row in latest.values():
        print(f"[{row['step_id']}] {row['status']}: {row['assistant'][:160]!r}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id")
    parser.add_argument("--config")
    parser.add_argument("--suite", choices=tuple(SUITE_SESSION))
    parser.add_argument("--label", default="v1")
    parser.add_argument("--allow-booking-writes", action="store_true")
    parser.add_argument("--system-version", choices=("v1", "v2"), default=None,
                        help="Default: the run's own system_version.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stage-root", help=argparse.SUPPRESS)
    parser.add_argument("--group", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        return worker_main(Path(args.stage_root), args.group, args.allow_booking_writes)
    if not (args.run_id and args.config and args.suite):
        parser.error("--run-id, --config and --suite are required")
    return parent_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
