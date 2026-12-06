
import json
from pathlib import Path

for size in [128, 512]:

    path = Path(f"index/chunks_{size}.jsonl")

    with open(path, encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file if line.strip()]

    counts = [chunk["token_count"] for chunk in chunks]

    print(f"\nChunk size: {size}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Smallest chunk: {min(counts)} tokens")
    print(f"Largest chunk: {max(counts)} tokens")
    print(f"Average chunk: {sum(counts) / len(counts):.2f} tokens")

    print("First chunk metadata:")
    print({
        "doc_id": chunks[0]["doc_id"],
        "version": chunks[0]["version"],
        "section": chunks[0]["section"],
        "token_count": chunks[0]["token_count"]
    })
