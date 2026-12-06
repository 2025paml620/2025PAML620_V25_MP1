
"""
RecallBot V25 - Hybrid Retrieval

Combines:
1. Gemini dense retrieval
2. Custom BM25 keyword retrieval
3. Custom Reciprocal Rank Fusion (RRF)

RRF combines rankings using chunk_id so that
individual chunks remain distinguishable.
"""

from src.dense_retriever import DenseRetriever
from src.bm25 import BM25
from src.rrf import reciprocal_rank_fusion


class HybridRetriever:

    def __init__(self, chunk_size=128, candidate_k=10):
        """
        Initialize dense, BM25 and RRF retrieval.

        chunk_size: 128 or 512
        candidate_k: candidates collected from each retriever
        """

        self.chunk_size = chunk_size
        self.candidate_k = candidate_k

        # Initialize dense retriever and load saved vectors.
        self.dense = DenseRetriever(chunk_size)
        self.dense.load_index()

        # Use the same chunk collection for BM25.
        self.documents = self.dense.documents
        self.bm25 = BM25(self.documents)

        # Map each chunk ID to its original document.
        self.document_map = {}

        for document in self.documents:

            chunk_id = document.get("chunk_id")

            if not chunk_id:
                raise ValueError(
                    "A KB chunk is missing its chunk_id."
                )

            if chunk_id in self.document_map:
                raise ValueError(
                    f"Duplicate chunk_id found: {chunk_id}"
                )

            self.document_map[chunk_id] = document

    def search(self, query, top_k=5):
        """
        Retrieve results using dense, BM25 and RRF.
        """

        if not query or not query.strip():
            return {
                "dense": [],
                "bm25": [],
                "hybrid": []
            }

        # 1. Dense retrieval.
        dense_results = self.dense.search(
            query,
            top_k=self.candidate_k
        )

        # 2. BM25 retrieval.
        bm25_results = self.bm25.search(
            query,
            top_k=self.candidate_k
        )

        # Extract chunk IDs in ranked order.
        dense_ranking = [
            item["chunk_id"]
            for item in dense_results
        ]

        bm25_ranking = [
            item["chunk_id"]
            for item in bm25_results
        ]

        # 3. Reciprocal Rank Fusion.
        fused_results = reciprocal_rank_fusion(
            rankings=[
                dense_ranking,
                bm25_ranking
            ],
            k=60,
            top_k=top_k
        )

        # Map RRF results back to complete KB chunks.
        dense_scores = {
            item["chunk_id"]: item["dense_score"]
            for item in dense_results
        }

        bm25_scores = {
            item["chunk_id"]: item["bm25_score"]
            for item in bm25_results
        }

        hybrid_results = []

        for rank, fused in enumerate(
            fused_results,
            start=1
        ):

            chunk_id = fused["document_id"]

            document = self.document_map[chunk_id].copy()

            document["hybrid_rank"] = rank
            document["rrf_score"] = fused["rrf_score"]

            document["dense_score"] = dense_scores.get(
                chunk_id
            )

            document["bm25_score"] = bm25_scores.get(
                chunk_id
            )

            hybrid_results.append(document)

        return {
            "dense": dense_results,
            "bm25": bm25_results,
            "hybrid": hybrid_results
        }


# ------------------------------------------------
# Test hybrid retrieval
# ------------------------------------------------

if __name__ == "__main__":

    query = (
        "How many business days does a current refund take?"
    )

    # Start with 128-token chunks.
    retriever = HybridRetriever(
        chunk_size=512,
        candidate_k=10
    )

    results = retriever.search(
        query,
        top_k=5
    )

    print("\n" + "=" * 65)
    print("RECALLBOT V25 - HYBRID RETRIEVAL")
    print("=" * 65)

    print(f"\nQuery: {query}")

    for method in ["dense", "bm25", "hybrid"]:

        print("\n" + "-" * 65)
        print(f"{method.upper()} RESULTS")
        print("-" * 65)

        for rank, result in enumerate(
            results[method],
            start=1
        ):

            print(f"\nRank: {rank}")
            print(f"Chunk ID: {result['chunk_id']}")
            print(f"Document ID: {result['doc_id']}")
            print(f"Version: {result['version']}")

            if method == "dense":
                print(
                    f"Dense score: "
                    f"{result['dense_score']:.4f}"
                )

            elif method == "bm25":
                print(
                    f"BM25 score: "
                    f"{result['bm25_score']:.4f}"
                )

            else:
                print(
                    f"Dense score: "
                    f"{result['dense_score']}"
                )
                print(
                    f"BM25 score: "
                    f"{result['bm25_score']}"
                )
                print(
                    f"RRF score: "
                    f"{result['rrf_score']:.6f}"
                )

            print(f"Text: {result['text'][:250]}")
