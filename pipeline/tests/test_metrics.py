import math

import pytest

from paperscope.metrics import mrr_at_k, ndcg_at_k, recall_at_k


def test_recall_counts_relevant_found_in_top_k():
    assert recall_at_k(["a", "b", "c"], {"b", "z"}, k=2) == 0.5
    assert recall_at_k(["a", "b", "c"], {"c"}, k=2) == 0.0


def test_mrr_uses_first_relevant_rank():
    assert mrr_at_k(["a", "b", "c"], {"c", "b"}, k=10) == 0.5
    assert mrr_at_k(["a", "b", "c"], {"c"}, k=2) == 0.0


def test_ndcg_matches_hand_computation():
    # relevant at ranks 1 and 3, two relevant docs
    dcg = 1 / math.log2(2) + 1 / math.log2(4)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(["a", "x", "b"], {"a", "b"}, k=10) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["a"], {"a"}, k=10) == 1.0
