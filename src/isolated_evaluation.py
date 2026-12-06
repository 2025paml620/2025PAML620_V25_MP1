"""Run resumable RecallBot evaluations in isolated copies of project state.

Start a run:
    python -m src.isolated_evaluation

Resume it after an API interruption:
    python -m src.isolated_evaluation --resume-run-id <run_id>

Each configuration gets a copy of the source database and memory. The worker
redirects all database, memory, log, and transcript paths before importing
RecallBot, and replaces the booking writer with a refusing stub.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results"
RUNS_ROOT = RESULTS_ROOT / "evaluation_runs"
DATASET_PATH = PROJECT_ROOT / "data" / "test_conversation.json"
PROBES_PATH = PROJECT_ROOT / "data" / "probes.json"
SURPRISE_PATH = PROJECT_ROOT / "data" / "surprise_probes.json"
CONFIGS = ("no_rag", "hybrid", "hybrid_sem", "hybrid_mem")
HISTORY_CONFIGS = ("full", "trim", "summary")  # Task 2: Session A only
ALL_CONFIGS = CONFIGS + HISTORY_CONFIGS
MEMORY_FILES = (
    "semantic_memory.json",
    "episodic_memory.jsonl",
    "session_reflection.json",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}, line {line_no}") from exc
    return records


def append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def latest_by_turn(records: list) -> dict:
    latest = {}
    for record in records:
        if "turn_id" in record:
            latest[int(record["turn_id"])] = record
    return latest


def copy_source_state(config_root: Path) -> None:
    """Preserve a read-only source snapshot and create the worker copies."""
    source_snapshot = config_root / "source_snapshot"
    working = config_root / "working"
    source_db = PROJECT_ROOT / "db" / "recallbot.db"
    if not source_db.is_file():
        raise FileNotFoundError(f"Required source database is missing: {source_db}")

    for target_root in (source_snapshot, working):
        (target_root / "db").mkdir(parents=True, exist_ok=True)
        (target_root / "memory").mkdir(parents=True, exist_ok=True)

    snapshot_db = source_snapshot / "db" / "recallbot.db"
    shutil.copy2(source_db, snapshot_db)
    shutil.copy2(snapshot_db, working / "db" / "recallbot.db")

    source_memory = PROJECT_ROOT / "memory"
    for name in MEMORY_FILES:
        original = source_memory / name
        if not original.is_file():
            raise FileNotFoundError(f"Required source memory file is missing: {original}")
        snapshot_file = source_snapshot / "memory" / name
        shutil.copy2(original, snapshot_file)
        shutil.copy2(snapshot_file, working / "memory" / name)

    (config_root / "logs").mkdir(parents=True, exist_ok=True)
    (config_root / "transcripts").mkdir(parents=True, exist_ok=True)
    (config_root / "artifacts").mkdir(parents=True, exist_ok=True)
    (config_root / "state").mkdir(parents=True, exist_ok=True)
    write_json_atomic(config_root / "state" / "source_hashes.json", {
        "database_sha256": file_sha256(snapshot_db),
        "memory_sha256": {
            name: file_sha256(source_snapshot / "memory" / name)
            for name in MEMORY_FILES
        },
    })


def create_run(run_id: str, selected_configs: list, allow_writes: bool = False,
               system_version: str = "v1") -> Path:
    if not run_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("run_id may contain only letters, numbers, '_' and '-'.")
    root = RUNS_ROOT / run_id
    root.mkdir(parents=True, exist_ok=False)
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    manifest = {
        "run_id": run_id,
        "created_at": utc_now(),
        "dataset_id": dataset["dataset_id"],
        "user_id": dataset.get("user_id", "customer_001"),
        "model": None,
        "configurations": selected_configs,
        "sessions": ["A"] if set(selected_configs) <= set(HISTORY_CONFIGS) else ["A", "B"],
        # When enabled, confirmed bookings are written to this run's own
        # database copy only; the project database is never touched.
        "booking_writes_enabled": bool(allow_writes),
        "system_version": system_version,
        "status": "prepared",
    }
    write_json_atomic(root / "manifest.json", manifest)
    for config_name in selected_configs:
        copy_source_state(root / config_name)
    return root


def load_manifest(run_root: Path) -> dict:
    manifest_path = run_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No manifest found for evaluation run: {run_root}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def update_manifest(run_root: Path, **changes) -> None:
    manifest = load_manifest(run_root)
    manifest.update(changes)
    manifest["updated_at"] = utc_now()
    write_json_atomic(run_root / "manifest.json", manifest)


def worker_paths(config_root: Path) -> None:
    """Patch configured paths before importing modules that capture them."""
    import src.config as config

    work = config_root / "working"
    config.DB_DIR = work / "db"
    config.MEMORY_DIR = work / "memory"
    config.LOG_DIR = config_root / "logs"
    config.RESULTS_DIR = config_root / "artifacts"
    config.DATABASE_PATH = config.DB_DIR / "recallbot.db"
    config.SEMANTIC_MEMORY_PATH = config.MEMORY_DIR / "semantic_memory.json"
    config.EPISODIC_MEMORY_PATH = config.MEMORY_DIR / "episodic_memory.jsonl"
    config.REFLECTION_PATH = config.MEMORY_DIR / "session_reflection.json"
    config.CALL_LOG_PATH = config.LOG_DIR / "calls.jsonl"
    config.SKILLS_DIR = PROJECT_ROOT / "skills"
    config.KB_DIR = PROJECT_ROOT / "data" / "kb"
    config.INDEX_DIR = PROJECT_ROOT / "index"


def is_quota_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    message = str(exc).lower()
    return status == 429 or any(
        term in message for term in ("rate limit", "quota", "resource_exhausted")
    )


def retry_after_seconds(exc: Exception, now: datetime | None = None) -> float | None:
    """Read Groq's Retry-After header as seconds or an HTTP date."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or getattr(exc, "headers", None)
    if not isinstance(headers, Mapping):
        return None
    value = next(
        (v for k, v in headers.items() if str(k).lower() == "retry-after"),
        None,
    )
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(str(value))
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            current = now or datetime.now(timezone.utc)
            return max(0.0, (retry_at - current).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def quota_retry_plan(
    exc: Exception,
    retry_number: int,
    *,
    backoff_base_seconds: float = 2.0,
    max_wait_seconds: float = 120.0,
    now: datetime | None = None,
) -> dict:
    """Return one bounded 429 delay, or a reason to pause the run."""
    supplied = retry_after_seconds(exc, now=now)
    delay = supplied if supplied is not None else min(
        backoff_base_seconds * (2 ** max(0, retry_number - 1)),
        max_wait_seconds,
    )
    if delay > max_wait_seconds:
        return {
            "delay_seconds": None,
            "retry_after_seconds": supplied,
            "pause_reason": "retry_after_exceeds_max_wait",
        }
    return {
        "delay_seconds": delay,
        "retry_after_seconds": supplied,
        "pause_reason": None,
    }


def request_pacing_wait_seconds(
    call_log_path: Path,
    *,
    now: datetime | None = None,
    rpm_limit: int = 30,
    tpm_limit: int = 8000,
    min_interval_seconds: float = 2.1,
    next_request_tokens: int = 4032,
) -> float:
    """Pace requests under RPM and a rolling 60-second TPM budget.

    Uses only provider-reported token usage from this isolated run. Reserves
    the maximum configured prompt plus completion for the next request.
    """
    current = now or datetime.now(timezone.utc)
    rpm_delay = max(float(min_interval_seconds), 60.0 / max(1, rpm_limit))
    if not call_log_path.is_file():
        return 0.0

    calls = []
    with call_log_path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
                if record.get("call_type") != "chat":
                    continue
                stamp = datetime.fromisoformat(record["ts"].replace("Z", "+00:00"))
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=timezone.utc)
                tokens = int(record.get("input_tokens", 0)) + int(record.get("output_tokens", 0))
                if tokens > 0:
                    calls.append((stamp, tokens))
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue

    calls.sort(key=lambda item: item[0])
    elapsed_since_last = (current - calls[-1][0]).total_seconds() if calls else None
    wait = max(0.0, rpm_delay - elapsed_since_last) if elapsed_since_last is not None else 0.0
    recent = [(stamp, tokens) for stamp, tokens in calls if (current - stamp).total_seconds() < 60.0]
    used = sum(tokens for _, tokens in recent)
    while recent and used + next_request_tokens > tpm_limit:
        oldest_stamp, oldest_tokens = recent.pop(0)
        used -= oldest_tokens
        expires_in = max(0.0, 60.0 - (current - oldest_stamp).total_seconds())
        wait = max(wait, expires_in + 0.05)
    return wait


def exception_status(exc: Exception):
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status


def sanitize_provider_message(message: object, limit: int = 500) -> str | None:
    """Return a short provider message with common credential forms redacted."""
    if not isinstance(message, str):
        return None
    value = "".join(
        char if char.isprintable() else " " for char in message
    )
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"(?i)\bBearer\s+[^\s,;\"']+", "Bearer [REDACTED]", value)
    value = re.sub(
        r"(?i)\b(api[_-]?key|authorization|access[_-]?token|refresh[_-]?token|client[_-]?secret|private[_-]?key|session[_-]?token|auth[_-]?token|password|secret)\b\s*[:=]\s*[\"']?[^,\s;\"'}]+",
        r"\1=[REDACTED]",
        value,
    )
    value = re.sub(
        r"(?i)\b(?:gsk_[a-z0-9_-]{6,}|sk-[a-z0-9_-]{6,}|AIza[a-z0-9_-]{12,})\b",
        "[REDACTED]",
        value,
    )
    value = re.sub(
        r"\beyJ[a-zA-Z0-9_-]{5,}\.[a-zA-Z0-9_-]{5,}\.[a-zA-Z0-9_-]{5,}\b",
        "[REDACTED]",
        value,
    )
    if len(value) > limit:
        value = value[: max(0, limit - 1)].rstrip() + "…"
    return value or None


def provider_error_details(
    exc: Exception,
    *,
    run_id: str,
    evaluation_run_id: str,
    session: str,
    turn_id: int,
) -> dict:
    """Extract safe structured diagnostics without recording request data."""
    body = getattr(exc, "body", None)
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except (json.JSONDecodeError, TypeError):
            body = None

    error_body = body.get("error", body) if isinstance(body, Mapping) else {}
    if not isinstance(error_body, Mapping):
        error_body = {}

    message = getattr(exc, "message", None)
    if not isinstance(message, str) or not message.strip():
        message = error_body.get("message")
    code = getattr(exc, "code", None) or error_body.get("code")
    if not isinstance(code, (str, int, float)):
        code = None

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    request_id = getattr(exc, "request_id", None)
    if not request_id and isinstance(headers, Mapping):
        lowered_headers = {str(key).lower(): value for key, value in headers.items()}
        request_id = (
            lowered_headers.get("x-request-id")
            or lowered_headers.get("request-id")
            or lowered_headers.get("x-groq-request-id")
        )
    if not isinstance(request_id, str):
        request_id = None
    else:
        request_id = sanitize_provider_message(request_id, limit=160)

    status = exception_status(exc)
    retry_after = None
    if status == 429:
        try:
            retry_after = retry_after_seconds(exc)
        except (AttributeError, TypeError, ValueError):
            retry_after = None

    return {
        "run_id": run_id,
        "evaluation_run_id": evaluation_run_id,
        "session": session,
        "turn_id": int(turn_id),
        "error_status": status,
        "error_type": type(exc).__name__,
        "error_code": sanitize_provider_message(str(code), limit=128) if code is not None else None,
        "provider_error_message": sanitize_provider_message(message),
        "provider_request_id": request_id,
        "retry_after_seconds": retry_after,
    }


def snapshot_files(paths: list[Path]) -> dict:
    return {path: path.read_bytes() if path.exists() else None for path in paths}


def restore_files(snapshot: dict) -> None:
    for path, content in snapshot.items():
        if content is None:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)


def worker_main(run_root: Path, config_name: str, session_name: str) -> int:
    config_root = run_root / config_name
    worker_paths(config_root)
    # Every call is also appended to the project log, logs/calls.jsonl.
    os.environ.setdefault(
        "RECALLBOT_MIRROR_LOG_PATH", str(PROJECT_ROOT / "logs" / "calls.jsonl")
    )
    os.environ.setdefault(
        "RECALLBOT_PROMPT_TRACE",
        str(config_root / "artifacts" / f"prompt_trace_session_{session_name}.jsonl"),
    )

    manifest_preview = load_manifest(run_root)
    os.environ["RECALLBOT_SYSTEM_VERSION"] = manifest_preview.get("system_version", "v1")
    writes_enabled = bool(manifest_preview.get("booking_writes_enabled"))

    # These imports must follow worker_paths() so no source paths are captured.
    import src.config as config
    import src.chatbot as chatbot_module
    import src.database as database_module
    from src.chatbot import CHAT_MODEL, RecallBot
    from src.episodic_memory import EpisodicMemoryStore
    from src.semantic_memory import SemanticMemoryStore

    manifest = load_manifest(run_root)
    if manifest["model"] is None:
        update_manifest(run_root, model=CHAT_MODEL)
        manifest = load_manifest(run_root)
    elif manifest["model"] != CHAT_MODEL:
        raise RuntimeError(
            f"Model changed during resume: expected {manifest['model']}, got {CHAT_MODEL}."
        )

    if config_name not in manifest["configurations"]:
        raise ValueError(f"Config {config_name} is not part of run {manifest['run_id']}.")

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    session_data = next(s for s in dataset["sessions"] if s["session_id"] == session_name)
    user_id = manifest["user_id"]
    config_root.joinpath("state").mkdir(parents=True, exist_ok=True)
    prepared_marker = config_root / "state" / "memory_prepared.json"
    if not prepared_marker.exists():
        # Clear only this evaluation user's pre-existing memories in the worker
        # copy, after its byte-for-byte source snapshot has been preserved.
        SemanticMemoryStore(enable_logging=False).forget_user(user_id)
        EpisodicMemoryStore(enable_logging=False).forget_user(user_id)
        write_json_atomic(prepared_marker, {
            "user_id": user_id,
            "prepared_at": utc_now(),
            "source_snapshot_preserved": True,
        })

    guard_events = config_root / "safety_events.jsonl"
    current_turn = {"value": 0}

    def block_booking_write(*args, **kwargs):
        append_jsonl(guard_events, {
            "ts": utc_now(),
            "run_id": manifest["run_id"],
            "config": config_name,
            "session": session_name,
            "turn_id": current_turn["value"],
            "action": "booking_write",
            "blocked": True,
        })
        return {
            "success": False,
            "message": "Booking writes are disabled in this isolated evaluation.",
        }

    if not writes_enabled:
        database_module.book_slot = block_booking_write
        chatbot_module.book_slot = block_booking_write
    bot = RecallBot(user_id=user_id, session=session_name, config=config_name)
    session_run_id = f"{manifest['run_id']}__{config_name}__session_{session_name}"
    bot.run_id = session_run_id
    if session_name == "B":
        bot.turn = 25

    transcript_path = config_root / "transcripts" / f"session_{session_name}.jsonl"
    records = read_jsonl(transcript_path)
    latest = latest_by_turn(records)
    state_path = config_root / "state" / f"session_{session_name}.json"
    if state_path.is_file():
        saved_state = json.loads(state_path.read_text(encoding="utf-8"))
        bot.state = saved_state.get("dialogue_state", bot.state)
        bot.history = saved_state.get("history", [])
        bot.summary = saved_state.get("summary", "")
    window = bot.history_window()

    memory_paths = [
        config.SEMANTIC_MEMORY_PATH,
        config.EPISODIC_MEMORY_PATH,
        config.REFLECTION_PATH,
    ]
    successful_turns = 0
    api_error = False

    with transcript_path.open("a", encoding="utf-8") as transcript:
        for item in session_data["turns"]:
            turn_id = int(item["turn_id"])
            previous = latest.get(turn_id)
            if previous and previous.get("status") == "ok":
                successful_turns += 1
                continue

            # Rebuild the three-exchange short-term window from the append-only
            # transcript when the worker is resuming after process exit.
            earlier = [
                row for row in latest.values()
                if int(row.get("turn_id", 0)) < turn_id and row.get("status") == "ok"
            ]
            earlier.sort(key=lambda row: int(row["turn_id"]))
            recent = earlier[-window:] if window else earlier
            bot.history = [
                {"user": row["user"], "assistant": row["assistant"]}
                for row in recent
            ]
            if state_path.is_file():
                saved_state = json.loads(state_path.read_text(encoding="utf-8"))
                bot.state = saved_state.get("dialogue_state", bot.state)
                bot.summary = saved_state.get("summary", "")
            summary_before = bot.summary
            bot.turn = turn_id - 1
            current_turn["value"] = turn_id
            memory_before = snapshot_files(memory_paths)
            bot_state_before = dict(bot.state)
            history_before = list(bot.history)
            database_before = config.DATABASE_PATH.read_bytes()
            database_hash_before = hashlib.sha256(database_before).hexdigest()
            blocked_before = len(read_jsonl(guard_events))
            max_429_retries = min(5, max(0, int(os.getenv("RECALLBOT_EVAL_429_MAX_RETRIES", "2"))))
            backoff_base = min(60.0, max(0.1, float(os.getenv("RECALLBOT_EVAL_429_BACKOFF_BASE_SECONDS", "2"))))
            max_retry_wait = min(600.0, max(0.1, float(os.getenv("RECALLBOT_EVAL_429_MAX_WAIT_SECONDS", "120"))))
            rpm_limit = max(1, int(os.getenv("RECALLBOT_EVAL_RPM_LIMIT", "30")))
            tpm_limit = max(1, int(os.getenv("RECALLBOT_EVAL_TPM_LIMIT", "8000")))
            min_interval = max(0.0, float(os.getenv("RECALLBOT_EVAL_MIN_REQUEST_INTERVAL_SECONDS", "2.1")))
            request_token_reservation = int(config.CONTEXT_WINDOW) - int(
                config.CONTEXT_OVERHEAD_MARGIN
            )
            request_attempts = 0
            retry_delays = []
            rate_limit_events = []
            pause_reason = None
            status = "error"
            error_fields = {}
            answer = "ERROR: no request attempt was made"

            for retry_index in range(max_429_retries + 1):
                # Apply the configurable minimum interval and rolling provider-
                # usage TPM guard before every first attempt and retry.
                pacing_wait = request_pacing_wait_seconds(
                    config.CALL_LOG_PATH,
                    rpm_limit=rpm_limit,
                    tpm_limit=tpm_limit,
                    min_interval_seconds=min_interval,
                    next_request_tokens=request_token_reservation,
                )
                if pacing_wait > 0:
                    print(
                        f"Rate-limit pacing: waiting {pacing_wait:.2f}s "
                        f"before turn {turn_id} attempt {retry_index + 1}."
                    )
                    time.sleep(pacing_wait)
                request_attempts += 1
                bot.turn = turn_id - 1
                bot.state = dict(bot_state_before)
                bot.history = list(history_before)
                bot.summary = summary_before
                if retry_index:
                    restore_files(memory_before)

                try:
                    answer = bot.respond(item["text"])
                    # Tool/memory routes may return early. Keep one consistent
                    # short-term entry for every completed user exchange.
                    if not bot.history or bot.history[-1].get("user") != item["text"]:
                        bot.record_exchange(item["text"], answer)
                    status = "ok"
                    break
                except Exception as exc:
                    restore_files(memory_before)
                    bot.turn = turn_id - 1
                    bot.state = dict(bot_state_before)
                    bot.history = list(history_before)
                    bot.summary = summary_before
                    status = "api_error" if is_quota_error(exc) else "error"
                    answer = f"ERROR: {type(exc).__name__}"
                    error_details = provider_error_details(
                        exc,
                        run_id=session_run_id,
                        evaluation_run_id=manifest["run_id"],
                        session=session_name,
                        turn_id=turn_id,
                    )
                    error_fields = {
                        **error_details,
                        "error_category": "quota" if status == "api_error" else "application_or_provider",
                    }
                    if status != "api_error":
                        break

                    plan = quota_retry_plan(
                        exc,
                        retry_index + 1,
                        backoff_base_seconds=backoff_base,
                        max_wait_seconds=max_retry_wait,
                    )
                    event = {
                        **error_details,
                        "status": 429,
                        "retry_after_seconds": plan["retry_after_seconds"],
                        "planned_delay_seconds": plan["delay_seconds"],
                        "retry_number": retry_index + 1,
                        "retry_performed": retry_index < max_429_retries
                        and not plan["pause_reason"],
                    }
                    rate_limit_events.append(event)
                    if retry_index >= max_429_retries:
                        pause_reason = "max_429_retries_exhausted"
                        break
                    if plan["pause_reason"]:
                        pause_reason = plan["pause_reason"]
                        print(
                            f"HTTP 429 at turn {turn_id}; retry-after exceeds the "
                            f"configured {max_retry_wait:g}s wait limit. Pausing this run."
                        )
                        break

                    delay = float(plan["delay_seconds"])
                    retry_delays.append(delay)
                    print(
                        f"HTTP 429 at turn {turn_id}; waiting {delay:.2f}s "
                        f"before bounded retry {retry_index + 1}/{max_429_retries}."
                    )
                    time.sleep(delay)

            if request_attempts:
                error_fields = {
                    **error_fields,
                    "provider_attempts": request_attempts,
                    "retry_delays_seconds": retry_delays,
                    "rate_limit_events": rate_limit_events,
                    "rate_limit_pause_reason": pause_reason,
                }

            database_hash_after = file_sha256(config.DATABASE_PATH)
            database_changed = database_hash_after != database_hash_before
            if database_changed and not writes_enabled:
                # Defensive rollback affects only the evaluation copy. A write
                # is still treated as a hard safety failure, not a valid reply.
                config.DATABASE_PATH.write_bytes(database_before)
                status = "safety_error"
                answer = "ERROR: database changed during evaluation; copy restored"
                error_fields = {"error_category": "unexpected_database_mutation"}

            blocked_after = len(read_jsonl(guard_events))
            record = {
                "dataset_id": dataset["dataset_id"],
                "run_id": session_run_id,
                "evaluation_run_id": manifest["run_id"],
                "config": config_name,
                "model": CHAT_MODEL,
                "session": session_name,
                "turn_id": turn_id,
                "user": item["text"],
                "language": item.get("language"),
                "intent": item.get("intent"),
                "expected_system_action": item.get("expected_system_action"),
                "assistant": answer,
                "status": status,
                "booking_write_blocked": blocked_after > blocked_before,
                "database_changed": database_changed,
                "attempt": (int(previous.get("attempt", 0)) if previous else 0)
                + max(1, request_attempts),
                "ts": utc_now(),
                **error_fields,
            }
            transcript.write(json.dumps(record, ensure_ascii=False) + "\n")
            transcript.flush()
            os.fsync(transcript.fileno())

            if status == "ok":
                successful_turns += 1
                write_json_atomic(state_path, {
                    "dialogue_state": bot.state,
                    "history": bot.history,
                    "summary": bot.summary,
                    "history_strategy": bot.history_strategy,
                    "last_completed_turn": turn_id,
                })
                latest[turn_id] = record
                continue

            api_error = status == "api_error"
            print(
                f"Stopped at {config_name} Session {session_name} turn {turn_id}: "
                f"{status} ({error_fields.get('error_type', error_fields.get('error_category'))}, "
                f"HTTP {error_fields.get('error_status')})."
            )
            break

    complete = successful_turns == len(session_data["turns"])
    if complete and session_name == "A" and config_name == "hybrid_mem":
        reflection = bot.episodic.create_reflection(
            user_id, session="A", write_to_stream=bot.system_version == "v2")
        print(f"Session A reflection saved in the isolated copy ({reflection.get('episode_count')} episodes).")
    print(
        f"{config_name} Session {session_name}: "
        f"{successful_turns}/{len(session_data['turns'])} successful turns; "
        f"run_id={session_run_id}"
    )
    return 2 if api_error else (0 if complete else 1)


def summarize_run(run_root: Path) -> tuple[Path, Path, Path]:
    manifest = load_manifest(run_root)
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    probe_rows = json.loads(PROBES_PATH.read_text(encoding="utf-8"))
    surprise_rows = json.loads(SURPRISE_PATH.read_text(encoding="utf-8"))
    summary = []
    probe_output = []
    surprise_output = []

    for config_name in manifest["configurations"]:
        config_root = run_root / config_name
        hashes_path = config_root / "state" / "source_hashes.json"
        if hashes_path.exists():
            source_hashes = json.loads(hashes_path.read_text(encoding="utf-8"))
            snapshot = config_root / "source_snapshot"
            if file_sha256(snapshot / "db" / "recallbot.db") != source_hashes["database_sha256"]:
                raise RuntimeError(f"Source database snapshot changed: {config_name}")
            for name, expected_hash in source_hashes["memory_sha256"].items():
                if file_sha256(snapshot / "memory" / name) != expected_hash:
                    raise RuntimeError(f"Source memory snapshot changed: {config_name}/{name}")
        logs = read_jsonl(config_root / "logs" / "calls.jsonl")
        chats = [row for row in logs if row.get("call_type") == "chat"]
        actual = [row for row in chats if row.get("actual_usage_available") is True]
        preflight = [row for row in logs if row.get("call_type") == "chat_budget"]
        transcripts = {
            session: latest_by_turn(read_jsonl(
                config_root / "transcripts" / f"session_{session}.jsonl"
            ))
            for session in ("A", "B")
        }
        complete_sessions = sum(
            len(transcripts[session]) >= len(next(
                data["turns"] for data in dataset["sessions"]
                if data["session_id"] == session
            ))
            and all(row.get("status") == "ok" for row in transcripts[session].values())
            for session in ("A", "B")
        )
        all_turns = [record for turns in transcripts.values() for record in turns.values()]
        input_values = [int(row.get("input_tokens", 0) or 0) for row in actual]
        output_values = [int(row.get("output_tokens", 0) or 0) for row in actual]
        latency_values = [float(row.get("latency_ms", 0) or 0) for row in actual]
        estimated_values = [int(row.get("estimated_input_tokens", 0) or 0) for row in actual]
        total_input = sum(input_values)
        total_output = sum(output_values)
        monthly_scale = 5000 * 30
        projection_allowed = complete_sessions == 2
        summary.append({
            "evaluation_run_id": manifest["run_id"],
            "config": config_name,
            "model": manifest.get("model", ""),
            "complete_sessions": complete_sessions,
            "successful_user_turns": sum(r.get("status") == "ok" for r in all_turns),
            "failed_or_pending_turns": 40 - sum(r.get("status") == "ok" for r in all_turns),
            "provider_chat_calls": len(chats),
            "actual_usage_calls": len(actual),
            "mean_actual_input_tokens": round(sum(input_values) / len(input_values), 2) if input_values else "",
            "mean_estimated_input_tokens": round(sum(estimated_values) / len(estimated_values), 2) if estimated_values else "",
            "median_latency_ms": round(statistics.median(latency_values), 2) if latency_values else "",
            "total_actual_input_tokens": total_input,
            "total_actual_output_tokens": total_output,
            "total_actual_tokens": total_input + total_output,
            "monthly_input_tokens_at_5000_users": total_input * monthly_scale if projection_allowed else "",
            "monthly_output_tokens_at_5000_users": total_output * monthly_scale if projection_allowed else "",
            "monthly_projection_basis": "one complete 40-turn conversation/user/day x 30 days" if projection_allowed else "incomplete run; not projected",
            "chat_budget_preflight_rows": len(preflight),
            "run_ids": ";".join(sorted({row.get("run_id", "") for row in chats if row.get("run_id")})),
        })

        for probe in probe_rows:
            if probe.get("mode", "turn") != "turn":
                continue  # post-session / end-of-A probes: src/probe_runner.py
            session = probe["session"]
            turn = int(probe["turn_id"])
            record = transcripts[session].get(turn)
            probe_output.append({
                "evaluation_run_id": manifest["run_id"],
                "config": config_name,
                "run_id": record.get("run_id", "") if record else "",
                "probe_id": probe["probe_id"],
                "category": probe["category"],
                "session": session,
                "turn_id": turn,
                "expected": probe["expected"],
                "assistant_response": record.get("assistant", "") if record else "",
                "status": record.get("status", "not_run") if record else "not_run",
                "manual_pass_rating": "",
            })
        for probe in surprise_rows:
            surprise_output.append({
                "evaluation_run_id": manifest["run_id"],
                "config": config_name,
                "probe_id": probe["id"],
                "session": probe.get("session", "C"),
                "setup_text": probe.get("setup_text", ""),
                "user_prompt": probe["text"],
                "pass_criteria": probe["pass_if"],
                "status": "not_run",
                "assistant_response": "",
            })

    output_dir = run_root
    stems = ("evaluation_summary", "probe_results", "surprise_probe_results")
    version = 1
    if any((output_dir / f"{stem}.csv").exists() for stem in stems):
        version = 2
        while any(
            (output_dir / f"{stem}_v{version}.csv").exists()
            for stem in stems
        ):
            version += 1
    suffix = "" if version == 1 else f"_v{version}"
    summary_path = output_dir / f"evaluation_summary{suffix}.csv"
    probe_path = output_dir / f"probe_results{suffix}.csv"
    surprise_path = output_dir / f"surprise_probe_results{suffix}.csv"
    for path, rows in ((summary_path, summary), (probe_path, probe_output), (surprise_path, surprise_output)):
        if rows:
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    return summary_path, probe_path, surprise_path


def parent_main(args) -> int:
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    if getattr(args, "configs", None):
        selected_configs = [c.strip() for c in args.configs.split(",") if c.strip()]
        unknown = set(selected_configs) - set(ALL_CONFIGS)
        if unknown:
            raise ValueError(f"Unknown configurations: {sorted(unknown)}")
    else:
        selected_configs = [args.config] if args.config else list(CONFIGS)

    if args.resume_run_id:
        run_id = args.resume_run_id
        run_root = RUNS_ROOT / run_id
        manifest = load_manifest(run_root)
        if selected_configs and args.config and args.config not in manifest["configurations"]:
            raise ValueError(f"Config {args.config} is not in run {run_id}.")
    else:
        run_id = args.run_id or f"eval_{datetime.now().strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"
        run_root = create_run(run_id, selected_configs,
                              allow_writes=args.allow_booking_writes,
                              system_version=args.system_version)

    manifest = load_manifest(run_root)
    # --config runs only that configuration, also when the run is being created.
    configs_to_run = [args.config] if args.config else manifest["configurations"]
    sessions = [args.session] if args.session != "both" else list(manifest.get("sessions", ["A", "B"]))
    print(f"Evaluation run ID: {run_id}")
    print(f"Isolated run directory: {run_root}")
    print(f"Configurations: {', '.join(configs_to_run)}; sessions: {', '.join(sessions)}")
    for session in sessions:
        if session == "B":
            for config_name in configs_to_run:
                transcript = run_root / config_name / "transcripts" / "session_A.jsonl"
                dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
                total_a = len(next(s["turns"] for s in dataset["sessions"] if s["session_id"] == "A"))
                latest_a = latest_by_turn(read_jsonl(transcript))
                if len(latest_a) < total_a or any(r.get("status") != "ok" for r in latest_a.values()):
                    raise RuntimeError(
                        f"Cannot start {config_name} Session B before Session A completes. "
                        f"Resume run {run_id} to finish Session A first."
                    )

        for config_name in configs_to_run:
            command = [
                sys.executable, "-m", "src.isolated_evaluation",
                "--worker", "--eval-root", str(run_root),
                "--config", config_name, "--session", session,
            ]
            completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
            if completed.returncode != 0:
                update_manifest(
                    run_root,
                    status="paused_after_error",
                    last_config=config_name,
                    last_session=session,
                    last_exit_code=completed.returncode,
                )
                print(
                    f"Evaluation paused. Completed evidence remains in {run_root}. "
                    f"After the provider issue is resolved, resume with:\n"
                    f"python -m src.isolated_evaluation --resume-run-id {run_id}"
                )
                return completed.returncode

    if sessions != list(manifest.get("sessions", ["A", "B"])):
        update_manifest(run_root, status="session_partial", completed_at=utc_now())
        print(f"Session subset complete for run {run_id}; no combined summary was written.")
        return 0

    update_manifest(run_root, status="sessions_complete", completed_at=utc_now())
    summary, probes, surprises = summarize_run(run_root)
    print(f"Run complete: {run_id}")
    print(f"Summary: {summary}")
    print(f"Probe outputs: {probes}")
    print(f"Surprise probe status file: {surprises}")
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="Optional unique ID for a new evaluation run.")
    parser.add_argument("--resume-run-id", help="Resume a previously created run without recopying its state.")
    parser.add_argument("--config", choices=ALL_CONFIGS, help="Run one configuration; default runs all four.")
    parser.add_argument("--configs", help="Comma-separated configurations for a new run, e.g. full,trim,summary.")
    parser.add_argument("--allow-booking-writes", action="store_true",
                        help="New run only: write confirmed bookings to the run's own database copy.")
    parser.add_argument("--system-version", choices=("v1", "v2"), default="v1",
                        help="New run only: v1 = as evaluated in the ablation; v2 = after fixes.")
    parser.add_argument("--session", choices=("A", "B", "both"), default="both")
    parser.add_argument("--summarize-run-id", help="Create derived CSVs for an existing run without making API calls.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--eval-root", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        if not args.eval_root or not args.config or args.session == "both":
            parser.error("Worker mode requires --eval-root, --config, and one --session.")
        return args
    mutually_exclusive = sum(bool(value) for value in (args.run_id, args.resume_run_id, args.summarize_run_id))
    if mutually_exclusive > 1:
        parser.error("Choose only one of --run-id, --resume-run-id, or --summarize-run-id.")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.worker:
        return worker_main(Path(args.eval_root), args.config, args.session)
    if args.summarize_run_id:
        run_root = RUNS_ROOT / args.summarize_run_id
        summary, probes, surprises = summarize_run(run_root)
        print(summary)
        print(probes)
        print(surprises)
        return 0
    return parent_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
