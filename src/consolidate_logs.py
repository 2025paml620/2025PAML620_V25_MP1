"""Copy every call line from the isolated run logs into logs/calls.jsonl.

Isolated evaluation runs write their own logs/calls.jsonl inside
results/evaluation_runs/<run>/... . This appends each line that is not
already present in the project log, byte-for-byte, so logs/calls.jsonl holds
every LLM, embedding and tool call. It never edits or deletes a line and is
safe to run repeatedly (lines are matched exactly). Run-log lines are added
in file order; use the "ts" field, not the line position, for time order.

    python -m src.consolidate_logs
"""

import glob
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT_LOG = ROOT / "logs" / "calls.jsonl"
PATTERNS = (
    "results/evaluation_runs/*/*/logs/calls.jsonl",
    "results/evaluation_runs/*/*/*/logs/calls.jsonl",
    "results/vector_benchmarks/*/calls.jsonl",
)


def main():
    existing = set()
    if PROJECT_LOG.exists():
        existing = {line.rstrip("\n") for line in PROJECT_LOG.open(encoding="utf-8")}
    added, sources = 0, 0
    with PROJECT_LOG.open("a", encoding="utf-8") as out:
        for pattern in PATTERNS:
            for path in sorted(glob.glob(str(ROOT / pattern))):
                sources += 1
                for line in Path(path).open(encoding="utf-8"):
                    line = line.rstrip("\n")
                    if line.strip() and line not in existing:
                        out.write(line + "\n")
                        existing.add(line)
                        added += 1
    print(f"Scanned {sources} run logs; appended {added} new lines to {PROJECT_LOG}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
