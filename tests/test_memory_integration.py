"""
Process-level integration tests for RecallBot V25 semantic memory.

The tests launch separate Python processes to prove that Session B reads
Session A's persisted JSON file rather than relying on shared Python state.
"""

import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_memory_session(memory_file, session, start_turn, messages):
    command = [
        sys.executable,
        "-m",
        "src.main",
        "--user-id",
        "integration_customer",
        "--session",
        session,
        "--start-turn",
        str(start_turn),
        "--memory-path",
        str(memory_file),
    ]

    return subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        input="\n".join(messages) + "\n",
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )


def test_session_b_reads_and_updates_session_a_memory(tmp_path):
    memory_file = tmp_path / "semantic_memory.json"

    # Process 1: Session A stores a preference.
    session_a = run_memory_session(
        memory_file,
        "A",
        1,
        ["Please reply in Hindi", ":quit"],
    )
    assert "Saved preferred_language = hindi" in session_a.stdout
    assert memory_file.exists()

    # Process 2: Session B is a separate process and must load from disk.
    session_b = run_memory_session(
        memory_file,
        "B",
        26,
        ["Please reply in Hinglish", ":quit"],
    )
    assert "preferred_language = hindi" in session_b.stdout
    assert "Updated preferred_language: 'hindi' -> 'hinglish'" in session_b.stdout
    assert "preferred_language = hinglish" in session_b.stdout

    # Process 3: Verify the latest value still exists after another restart.
    session_b_restart = run_memory_session(
        memory_file,
        "B",
        27,
        [":quit"],
    )
    assert "preferred_language = hinglish" in session_b_restart.stdout


def test_forget_request_removes_memory_after_restart(tmp_path):
    memory_file = tmp_path / "semantic_memory.json"

    run_memory_session(
        memory_file,
        "A",
        1,
        ["Please reply in Hindi", ":quit"],
    )

    forget_session = run_memory_session(
        memory_file,
        "B",
        26,
        ["Forget my language preference", ":quit"],
    )
    assert "Forget request processed" in forget_session.stdout
    assert "No active semantic memories stored." in forget_session.stdout

    verification_session = run_memory_session(
        memory_file,
        "B",
        27,
        [":quit"],
    )
    assert "No active semantic memories stored." in verification_session.stdout
