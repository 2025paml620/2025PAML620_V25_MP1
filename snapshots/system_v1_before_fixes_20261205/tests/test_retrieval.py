
import pytest

from src.bm25 import BM25
from src.rrf import reciprocal_rank_fusion
from src.chatbot import normalize_query


def test_hinglish_order_rewrite_preserves_order_id():
    assert normalize_query("Mera order ORD-101 kahan hai?") == (
        "where is my order ORD-101?"
    )


def test_hinglish_refund_query_rewrites_for_policy_retrieval():
    assert normalize_query(
        "Refund ab kitne business days mein complete ho sakta hai?"
    ) == "how many business days can the refund take to complete now?"


def test_bm25_returns_relevant_document():

    documents = [
        {
            "chunk_id": "C1",
            "text": "Current refund takes seven business days."
        },
        {
            "chunk_id": "C2",
            "text": "Delivery tracking provides parcel updates."
        },
        {
            "chunk_id": "C3",
            "text": "Returns require product eligibility checks."
        }
    ]

    engine = BM25(documents)

    results = engine.search(
        "refund business days",
        top_k=3
    )

    assert len(results) > 0

    assert results[0]["chunk_id"] == "C1"


def test_bm25_empty_query():

    documents = [
        {
            "chunk_id": "C1",
            "text": "Refund policy information."
        }
    ]

    engine = BM25(documents)

    assert engine.search("") == []


def test_rrf_ranking():

    ranking1 = ["A", "B", "C", "D", "E", "F"]

    ranking2 = ["A", "B", "C", "D", "F", "E"]

    results = reciprocal_rank_fusion(
        [ranking1, ranking2],
        k=60
    )

    ids = [
        item["document_id"]
        for item in results
    ]

    assert ids == ["A", "B", "C", "D", "E", "F"]


def test_rrf_scores_are_descending():

    ranking1 = ["A", "B", "C"]

    ranking2 = ["A", "C", "B"]

    results = reciprocal_rank_fusion(
        [ranking1, ranking2],
        k=60
    )

    scores = [
        item["rrf_score"]
        for item in results
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )
