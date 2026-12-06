
"""
JSONL logging module for RecallBot V25.

Records LLM, embedding and tool calls.
Each call is stored as one JSON object per line.
"""

import json
import os
import time

from datetime import datetime, timezone
from pathlib import Path

from src.config import CALL_LOG_PATH


def log_call(
    run_id,
    config,
    user,
    session,
    turn,
    call_type,
    model,
    input_tokens=0,
    output_tokens=0,
    retrieved_tokens=0,
    latency_ms=0,
    extra_fields=None,
):
    """
    Record one application call in calls.jsonl.

    Token values must come from actual provider usage
    or a tokenizer measurement, not invented values.
    """

    CALL_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "config": config,
        "user": user,
        "session": session,
        "turn": turn,
        "call_type": call_type,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "retrieved_tokens": retrieved_tokens,
        "latency_ms": latency_ms
    }

    # Additive metadata keeps older JSONL records and the established fields
    # intact while allowing budget estimates to be distinguished from usage.
    if extra_fields:
        record.update(extra_fields)

    line = json.dumps(record, ensure_ascii=False) + "\n"
    with open(CALL_LOG_PATH, "a", encoding="utf-8") as file:
        file.write(line)

    # Isolated evaluation runs keep a per-run log and also append the same
    # line to the project log (logs/calls.jsonl) when this is set.
    mirror = os.getenv("RECALLBOT_MIRROR_LOG_PATH")
    if mirror and Path(mirror).resolve() != Path(CALL_LOG_PATH).resolve():
        Path(mirror).parent.mkdir(parents=True, exist_ok=True)
        with open(mirror, "a", encoding="utf-8") as file:
            file.write(line)


if __name__ == "__main__":
    start_time = time.perf_counter()

    log_call(
        run_id="setup_test_001",
        config="trim",
        user="test_user",
        session="A",
        turn=1,
        call_type="tool",
        model="none",
        latency_ms=round(
            (time.perf_counter() - start_time) * 1000,
            2
        )
    )

    print("Logging module tested successfully.")
    print(f"Log file: {CALL_LOG_PATH}")
