
"""
RecallBot V25 - Knowledge Base Loader and Chunker.

Responsibilities:
1. Load all Markdown knowledge-base documents.
2. Extract document metadata.
3. Preserve section information.
4. Create 128-token and 512-token chunks.
5. Apply 15% overlap between chunks.
6. Save chunk indexes as JSONL files.

Tokenizer: cl100k_base
Domain: E-commerce orders and returns
"""

import json
import re

from pathlib import Path
from datetime import datetime, timezone

import tiktoken

from src.config import (
    KB_DIR,
    INDEX_DIR,
    CHUNK_SIZES,
    CHUNK_OVERLAP
)


# --------------------------------------------------
# 1. Initialize tokenizer
# --------------------------------------------------

ENCODING = tiktoken.get_encoding("cl100k_base")


# --------------------------------------------------
# 2. Extract document metadata
# --------------------------------------------------

def extract_metadata(text, filename):
    """
    Extract document ID, version and effective date.
    """

    doc_id = re.search(r"Document ID:\s*(.+)", text)
    version = re.search(r"Version:\s*(.+)", text)
    effective_date = re.search(r"Effective date:\s*(.+)", text)

    return {
        "doc_id": (
            doc_id.group(1).strip()
            if doc_id else filename[:5]
        ),
        "version": (
            version.group(1).strip()
            if version else "unknown"
        ),
        "effective_date": (
            effective_date.group(1).strip()
            if effective_date else "unknown"
        )
    }


# --------------------------------------------------
# 3. Extract document sections
# --------------------------------------------------

def extract_sections(text):
    """
    Divide a Markdown document using its headings.

    Each section retains its heading and content.
    """

    sections = []

    current_section = "Introduction"
    current_content = []

    for line in text.splitlines():

        if line.startswith("#"):

            if current_content:
                sections.append({
                    "section": current_section,
                    "text": "\n".join(
                        current_content
                    ).strip()
                })

            current_section = line.lstrip("#").strip()
            current_content = []

        else:
            current_content.append(line)

    # Store the final section
    if current_content:
        sections.append({
            "section": current_section,
            "text": "\n".join(
                current_content
            ).strip()
        })

    return sections


# --------------------------------------------------
# 4. Create document-level token sequence
# --------------------------------------------------

def prepare_document_tokens(sections):
    """
    Combine all sections into one token sequence.

    Also maintain token positions for each section
    so that chunk metadata can identify its sections.
    """

    all_tokens = []
    section_positions = []

    for section in sections:

        section_text = (
            f"## {section['section']}\n"
            f"{section['text']}"
        )

        section_tokens = ENCODING.encode(section_text)

        if not section_tokens:
            continue

        start_position = len(all_tokens)

        all_tokens.extend(section_tokens)

        end_position = len(all_tokens)

        section_positions.append({
            "section": section["section"],
            "start": start_position,
            "end": end_position
        })

        # Add a separator between sections
        separator_tokens = ENCODING.encode("\n\n")
        all_tokens.extend(separator_tokens)

    return all_tokens, section_positions


# --------------------------------------------------
# 5. Create token-based chunks
# --------------------------------------------------

def create_chunks(tokens, chunk_size, overlap_ratio=0.15):
    """
    Split a complete document into token chunks.

    Example:
        Chunk size = 128
        Overlap = approximately 19 tokens

        Chunk size = 512
        Overlap = approximately 77 tokens
    """

    if not tokens:
        return []

    overlap = int(chunk_size * overlap_ratio)

    step = chunk_size - overlap

    if step <= 0:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    chunks = []

    for start in range(0, len(tokens), step):

        end = min(start + chunk_size, len(tokens))

        chunk_tokens = tokens[start:end]

        chunk_text = ENCODING.decode(chunk_tokens)

        chunks.append({
            "text": chunk_text,
            "token_count": len(chunk_tokens),
            "start_token": start,
            "end_token": end
        })

        # Stop after reaching the end of the document
        if end == len(tokens):
            break

    return chunks


# --------------------------------------------------
# 6. Load knowledge-base documents
# --------------------------------------------------

def load_documents():
    """
    Read all KB Markdown documents from data/kb.
    """

    documents = []

    if not KB_DIR.exists():
        raise FileNotFoundError(
            f"Knowledge base directory not found: {KB_DIR}"
        )

    for file_path in sorted(KB_DIR.glob("KB*.md")):

        text = file_path.read_text(
            encoding="utf-8"
        )

        metadata = extract_metadata(
            text,
            file_path.name
        )

        documents.append({
            "filename": file_path.name,
            "text": text,
            **metadata
        })

    return documents


# --------------------------------------------------
# 7. Identify sections present in a chunk
# --------------------------------------------------

def find_chunk_sections(
    chunk_start,
    chunk_end,
    section_positions
):
    """
    Identify document sections overlapping a chunk.
    """

    matched_sections = []

    for section in section_positions:

        overlaps = (
            chunk_start < section["end"]
            and chunk_end > section["start"]
        )

        if overlaps:
            matched_sections.append(
                section["section"]
            )

    return matched_sections


# --------------------------------------------------
# 8. Build chunk indexes
# --------------------------------------------------

def build_chunk_index():
    """
    Build separate indexes for each configured
    chunk size and save them as JSONL files.
    """

    INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    documents = load_documents()

    if not documents:
        raise FileNotFoundError(
            f"No KB documents found in {KB_DIR}"
        )

    print("=" * 55)
    print("RecallBot V25 - Knowledge Base Processing")
    print("=" * 55)

    print(
        f"Documents loaded: {len(documents)}"
    )

    for chunk_size in CHUNK_SIZES:

        output_path = (
            INDEX_DIR / f"chunks_{chunk_size}.jsonl"
        )

        total_chunks = 0

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as output:

            for document in documents:

                # Extract sections
                sections = extract_sections(
                    document["text"]
                )

                # Prepare one token sequence for the
                # complete document
                tokens, section_positions = (
                    prepare_document_tokens(sections)
                )

                # Apply configured chunk size
                chunks = create_chunks(
                    tokens,
                    chunk_size,
                    CHUNK_OVERLAP
                )

                # Save each chunk
                for chunk_number, chunk in enumerate(chunks):

                    matched_sections = find_chunk_sections(
                        chunk["start_token"],
                        chunk["end_token"],
                        section_positions
                    )

                    section_name = (
                        ", ".join(matched_sections)
                        if matched_sections
                        else "Document content"
                    )

                    record = {
                        "chunk_id": (
                            f"{document['doc_id']}_"
                            f"{chunk_size}_"
                            f"{chunk_number:04d}"
                        ),

                        "doc_id": document["doc_id"],
                        "filename": document["filename"],
                        "version": document["version"],
                        "effective_date": document["effective_date"],

                        "section": section_name,

                        "chunk_size": chunk_size,
                        "chunk_number": chunk_number,

                        "token_count": chunk["token_count"],
                        "start_token": chunk["start_token"],
                        "end_token": chunk["end_token"],

                        "text": chunk["text"],

                        "created_at": datetime.now(
                            timezone.utc
                        ).isoformat()
                    }

                    output.write(
                        json.dumps(
                            record,
                            ensure_ascii=False
                        ) + "\n"
                    )

                    total_chunks += 1

        print("\n---------------------------------------")
        print(f"Chunk size: {chunk_size}")
        print(f"Total chunks: {total_chunks}")
        print(f"Saved file: {output_path.name}")

    print("\nKnowledge-base chunking completed!")
    print("=" * 55)


# --------------------------------------------------
# 9. Main execution
# --------------------------------------------------

if __name__ == "__main__":
    build_chunk_index()
