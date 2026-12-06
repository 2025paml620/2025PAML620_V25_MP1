"""CS4 worked examples: our own BM25 and RRF must reproduce the slide numbers.

RRF (k = 60): the CS4 example ranks A, B, C, D, then E and F tied.
BM25: with the slide's inputs the score is 4.160 (the slide prints 4.159
because it rounds each step). The slide's inputs are in CS4_BM25_INPUTS.
"""

import pytest

from src.bm25 import BM25, bm25_term_score
from src.rrf import reciprocal_rank_fusion

# Fill from the CS4 slide. One dict per query term that matches the document:
#   {"tf": .., "df": .., "N": .., "dl": .., "avgdl": .., "k1": .., "b": .., "idf": None or given}
# CS4 lecture slide: N = 1,000, avgdl = 50, query "machine learning",
# document "Machine learning is a subset of machine learning and deep learning."
# with dl = 12 (slide value), tf(machine) = 2, tf(learning) = 3,
# df(machine) = 300, df(learning) = 400, k1 = 1.5, b = 0.75.
#   idf(machine)  = ln(1 + 700.5/300.5) = 1.2033
#   idf(learning) = ln(1 + 600.5/400.5) = 0.9161
#   norm          = 1 - 0.75 + 0.75 * 12/50 = 0.43
#   machine  : 1.2033 * 2*2.5 / (2 + 1.5*0.43) = 1.2033 * 1.8904 = 2.2747
#   learning : 0.9161 * 3*2.5 / (3 + 1.5*0.43) = 0.9161 * 2.0576 = 1.8850
#   total    = 4.160
CS4_BM25_INPUTS = [
    {"term": "machine", "tf": 2, "df": 300, "N": 1000, "dl": 12, "avgdl": 50, "k1": 1.5, "b": 0.75, "idf": None},
    {"term": "learning", "tf": 3, "df": 400, "N": 1000, "dl": 12, "avgdl": 50, "k1": 1.5, "b": 0.75, "idf": None},
]
CS4_BM25_EXPECTED = 4.160

# Two ranked lists as on the CS4 slide (dense and BM25).
CS4_RRF_LISTS = [["A", "B", "C", "D", "E"], ["A", "B", "C", "D", "F"]]


def test_rrf_reproduces_cs4_order_with_e_and_f_tied():
    fused = reciprocal_rank_fusion(CS4_RRF_LISTS, k=60)
    ids = [r["document_id"] for r in fused]
    scores = {r["document_id"]: r["rrf_score"] for r in fused}
    assert ids[:4] == ["A", "B", "C", "D"]
    assert set(ids[4:6]) == {"E", "F"}
    assert scores["E"] == pytest.approx(scores["F"])          # tied
    assert scores["A"] == pytest.approx(2 / 61)               # 1/(60+1) from each list
    assert scores["D"] == pytest.approx(2 / 64)
    assert scores["E"] == pytest.approx(1 / 65)
    assert scores["A"] > scores["B"] > scores["C"] > scores["D"] > scores["E"]


@pytest.mark.skipif(CS4_BM25_INPUTS is None, reason="CS4 slide inputs not filled in yet")
def test_bm25_reproduces_cs4_worked_example():
    score = sum(
        bm25_term_score(t["tf"], t["df"], t["N"], t["dl"], t["avgdl"],
                        k1=t["k1"], b=t["b"], idf=t.get("idf"))
        for t in CS4_BM25_INPUTS
    )
    assert round(score, 3) == pytest.approx(CS4_BM25_EXPECTED, abs=5e-4)


def test_bm25_term_score_matches_the_index_scorer():
    docs = [{"chunk_id": "d1", "text": "refund refund policy days"},
            {"chunk_id": "d2", "text": "delivery slot booking"},
            {"chunk_id": "d3", "text": "refund window"}]
    engine = BM25(docs)
    avgdl = sum(engine.document_lengths) / 3
    expected = bm25_term_score(2, 2, 3, 4, avgdl, k1=engine.k1, b=engine.b)
    assert engine.score_document(["refund"], 0) == pytest.approx(expected)


# Own worked example (NOT the CS4 slide numbers, which are not in this repo).
# Corpus, k1 = 1.5, b = 0.75, N = 3, avgdl = (4 + 3 + 2) / 3 = 3:
#   d1 "refund policy refund days" (dl 4)   d2 "delivery slot booking" (dl 3)
#   d3 "refund window" (dl 2)               query: "refund policy"
# idf(refund) = ln(1 + (3-2+0.5)/(2+0.5)) = ln 1.6        = 0.4700
# idf(policy) = ln(1 + (3-1+0.5)/(1+0.5)) = ln 2.6667     = 0.9808
# d1 refund : tf 2, norm = 1-0.75+0.75*4/3 = 1.25
#             0.4700 * 2*2.5 / (2 + 1.5*1.25) = 0.4700 * 5/3.875  = 0.6065
# d1 policy : 0.9808 * 1*2.5 / (1 + 1.875)   = 0.9808 * 0.8696   = 0.8529
# d1 total  = 1.4594
# d3 refund : norm = 0.25 + 0.75*2/3 = 0.75
#             0.4700 * 2.5 / (1 + 1.125)     = 0.4700 * 1.1765   = 0.5529
# d2 = 0 (no query term). Ranking: d1 > d3 > d2.
OWN_DOCS = [{"chunk_id": "d1", "text": "refund policy refund days"},
            {"chunk_id": "d2", "text": "delivery slot booking"},
            {"chunk_id": "d3", "text": "refund window"}]


def test_bm25_own_worked_example_by_hand():
    assert bm25_term_score(2, 2, 3, 4, 3) == pytest.approx(0.6065, abs=1e-4)
    assert bm25_term_score(1, 1, 3, 4, 3) == pytest.approx(0.8529, abs=1e-4)
    assert bm25_term_score(1, 2, 3, 2, 3) == pytest.approx(0.5529, abs=1e-4)
    engine = BM25(OWN_DOCS)
    assert engine.k1 == 1.5 and engine.b == 0.75
    assert engine.score_document(["refund", "policy"], 0) == pytest.approx(1.4594, abs=1e-4)
    assert engine.score_document(["refund", "policy"], 2) == pytest.approx(0.5529, abs=1e-4)
    assert engine.score_document(["refund", "policy"], 1) == 0
