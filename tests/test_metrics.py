from src.metrics import ndcg_at_k, recall_at_k, reciprocal_rank


def test_metrics_perfect_ranking():
    qrels = {"a": 3, "b": 1}
    ranked = ["a", "b"]
    assert ndcg_at_k(ranked, qrels, 2) == 1.0
    assert reciprocal_rank(ranked, qrels) == 1.0
    assert recall_at_k(ranked, qrels, 2) == 1.0


def test_metrics_empty_results():
    qrels = {"a": 1}
    assert ndcg_at_k([], qrels, 10) == 0.0
    assert reciprocal_rank([], qrels) == 0.0
    assert recall_at_k([], qrels, 10) == 0.0
