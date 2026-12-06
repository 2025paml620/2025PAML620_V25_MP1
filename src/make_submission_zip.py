"""Build the submission zip: <BITS_ID>_V25_MP1.zip with one top folder of that name.

Includes the folders and files the brief lists (plus docs/ and snapshots/,
which the tests and the report refer to). Never includes .env, the virtual
environment, caches, the throwaway demo copy or the assignment PDFs.

Before writing, every included file is scanned for the actual secret values in
.env (and for common API-key patterns); the build stops if any is found. The
values themselves are never printed.

    python -m src.make_submission_zip            (needs video_link.txt)
    python -m src.make_submission_zip --draft    (builds without it, for checking)
"""

import argparse
import re
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BITS_ID = "2025PAML620"
NAME = f"{BITS_ID}_V25_MP1"
OUTPUT = PROJECT_ROOT.parent / f"{NAME}.zip"

INCLUDE = ["README.md", "requirements.txt", ".gitignore", "report.pdf", "video_link.txt",
           "src", "skills", "tests", "data", "db", "index", "memory", "logs", "results",
           "docs", "snapshots"]
EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", ".venv", "demo_run", ".git"}
EXCLUDE_NAMES = {".env"}
KEY_PATTERNS = [re.compile(rb"gsk_[A-Za-z0-9]{20,}"), re.compile(rb"AIza[0-9A-Za-z_\-]{30,}"),
                re.compile(rb"sk-[A-Za-z0-9]{20,}")]


def secret_values():
    env = PROJECT_ROOT / ".env"
    values = []
    if env.is_file():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                name, value = line.split("=", 1)
                value = value.strip().strip('"').strip("'")
                # Only secret-like variables: settings such as the model name are public.
                if any(w in name.upper() for w in ("KEY", "TOKEN", "SECRET", "PASSWORD")) and len(value) >= 12:
                    values.append(value.encode("utf-8"))
    return values


def collect():
    files = []
    for item in INCLUDE:
        path = PROJECT_ROOT / item
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            for f in sorted(path.rglob("*")):
                rel = f.relative_to(PROJECT_ROOT)
                if f.is_file() and not (set(rel.parts) & EXCLUDE_DIRS) and f.name not in EXCLUDE_NAMES \
                        and not f.name.startswith(".env"):
                    files.append(f)
    return files


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--draft", action="store_true", help="Build even if video_link.txt is missing.")
    args = parser.parse_args(argv)

    missing = [n for n in ("README.md", "requirements.txt", "report.pdf", "logs/calls.jsonl",
                           "results/probe_results.csv", "results/hit_rate.csv",
                           "data/surprise_probes.json", "video_link.txt")
               if not (PROJECT_ROOT / n).exists()]
    if missing and not (args.draft and missing == ["video_link.txt"]):
        sys.exit(f"Missing required files: {missing}")

    files = collect()
    secrets = secret_values()
    leaks = []
    for f in files:
        data = f.read_bytes()
        if any(s in data for s in secrets) or any(p.search(data) for p in KEY_PATTERNS):
            leaks.append(str(f.relative_to(PROJECT_ROOT)))
    if leaks:
        sys.exit(f"Stopped: possible API key found in {leaks} (values not shown).")

    with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, f"{NAME}/{f.relative_to(PROJECT_ROOT).as_posix()}")
    size_mb = OUTPUT.stat().st_size / 1e6
    print(f"Wrote {OUTPUT} ({len(files)} files, {size_mb:.1f} MB); secret scan clean "
          f"({len(secrets)} .env values and {len(KEY_PATTERNS)} key patterns checked).")
    if missing:
        print("DRAFT: video_link.txt is missing; rebuild after adding it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
