
"""
RecallBot V25 - BM25 Retrieval Engine.

Implements BM25 keyword retrieval from scratch.
No external BM25 retrieval library is used.
"""

import json
import math
import re
from collections import Counter, defaultdict

from pathlib import Path


def tokenize(text):
    """
    Convert text into lowercase word tokens.

    Keeps alphanumeric identifiers such as ORD-100
    useful for exact-code retrieval.
    """

    return re.findall(
        r"[a-z0-9]+(?:-[a-z0-9]+)*",
        text.lower()
    )


def bm25_idf(df, total_documents):
    """BM25 inverse document frequency, log(1 + (N - df + 0.5) / (df + 0.5))."""
    return math.log(1 + (total_documents - df + 0.5) / (df + 0.5))


def bm25_term_score(tf, df, total_documents, document_length,
                    average_document_length, k1=1.5, b=0.75, idf=None):
    """
    Score contribution of one query term to one document:

        idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))

    `idf` may be passed directly (e.g. to reproduce a worked example whose
    IDF is given); otherwise it is computed with bm25_idf().
    """
    if tf <= 0:
        return 0.0
    if idf is None:
        idf = bm25_idf(df, total_documents)
    length_normalization = 1 - b + b * document_length / average_document_length
    return idf * tf * (k1 + 1) / (tf + k1 * length_normalization)


class BM25:

    def __init__(self, documents, k1=1.5, b=0.75):
        """
        Initialize BM25 using a list of documents.

        Each document must contain:
            chunk_id
            text
        """

        self.documents = documents
        self.k1 = k1
        self.b = b

        self.tokenized_documents = [
            tokenize(doc["text"])
            for doc in documents
        ]

        self.document_lengths = [
            len(tokens)
            for tokens in self.tokenized_documents
        ]

        self.total_documents = len(documents)

        self.average_document_length = (
            sum(self.document_lengths) / self.total_documents
            if self.total_documents else 0
        )

        self.document_frequency = defaultdict(int)

        self.term_frequencies = []

        self._build_index()

    def _build_index(self):
        """Build term-frequency and document-frequency indexes."""

        for tokens in self.tokenized_documents:

            frequencies = Counter(tokens)

            self.term_frequencies.append(frequencies)

            for term in frequencies:
                self.document_frequency[term] += 1

    def calculate_idf(self, term):
        """
        Calculate positive BM25 inverse document frequency.
        """

        return bm25_idf(self.document_frequency.get(term, 0), self.total_documents)

    def score_document(self, query_tokens, index):
        """Calculate BM25 score for one document."""

        frequencies = self.term_frequencies[index]

        document_length = self.document_lengths[index]

        score = 0.0

        for term in query_tokens:

            frequency = frequencies.get(term, 0)

            if frequency == 0:
                continue

            score += bm25_term_score(
                tf=frequency,
                df=self.document_frequency.get(term, 0),
                total_documents=self.total_documents,
                document_length=document_length,
                average_document_length=self.average_document_length,
                k1=self.k1,
                b=self.b,
            )

        return score

    def search(self, query, top_k=5):
        """
        Search documents using BM25 ranking.

        Returns documents ordered by descending score.
        """

        query_tokens = list(set(tokenize(query)))

        if not query_tokens or not self.documents:
            return []

        if self.average_document_length == 0:
            return []

        results = []

        for index, document in enumerate(self.documents):

            score = self.score_document(
                query_tokens,
                index
            )

            if score > 0:

                results.append({
                    **document,
                    "bm25_score": score
                })

        results.sort(
            key=lambda item: item["bm25_score"],
            reverse=True
        )

        return results[:top_k]


def load_chunks(chunk_size):
    """Load chunk records from a JSONL index."""

    path = Path(
        f"index/chunks_{chunk_size}.jsonl"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    documents = []

    with open(path, encoding="utf-8") as file:

        for line in file:

            if line.strip():
                documents.append(json.loads(line))

    return documents


if __name__ == "__main__":

    print("RecallBot V25 - BM25 Retrieval Test")

    documents = load_chunks(128)

    bm25 = BM25(documents)

    query = "How many business days does a current refund take?"

    results = bm25.search(query, top_k=5)

    print(f"\nQuery: {query}")

    for rank, result in enumerate(results, start=1):

        print(
            f"\nRank: {rank}"
            f"\nDocument: {result['doc_id']}"
            f"\nVersion: {result['version']}"
            f"\nScore: {result['bm25_score']:.4f}"
            f"\nText: {result['text'][:200]}"
        )
