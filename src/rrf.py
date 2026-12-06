
"""
RecallBot V25 - Reciprocal Rank Fusion.

Combines rankings from multiple retrieval systems.

Formula:

RRF_score(document) =
    Sum(1 / (k + rank))

The default k value is 60.
"""


def reciprocal_rank_fusion(
    rankings,
    k=60,
    top_k=10
):
    """
    Combine multiple ranked lists using RRF.

    Parameters:
        rankings: List of ranked document ID lists
        k: RRF constant
        top_k: Number of final results

    Returns:
        Documents ordered by descending RRF score.
    """

    scores = {}
    first_seen = {}
    position = 0

    for ranking in rankings:

        for rank, document_id in enumerate(
            ranking,
            start=1
        ):

            if document_id not in scores:

                scores[document_id] = 0.0
                first_seen[document_id] = position
                position += 1

            scores[document_id] += (
                1 / (k + rank)
            )

    results = [
        {
            "document_id": document_id,
            "rrf_score": score
        }
        for document_id, score in scores.items()
    ]

    # Stable tie-breaking preserves first appearance.
    results.sort(
        key=lambda item: (
            -item["rrf_score"],
            first_seen[item["document_id"]]
        )
    )

    return results[:top_k]


if __name__ == "__main__":

    bm25_ranking = [
        "A", "B", "C", "D", "E", "F"
    ]

    dense_ranking = [
        "A", "B", "C", "D", "F", "E"
    ]

    results = reciprocal_rank_fusion(
        [bm25_ranking, dense_ranking],
        k=60
    )

    print("RRF Combined Ranking")

    for rank, result in enumerate(results, start=1):

        print(
            rank,
            result["document_id"],
            round(result["rrf_score"], 6)
        )
