import math


def dcg(relevances: list[int], k: int) -> float:
    return sum(
        (2 ** rel - 1) / math.log2(i + 2)
        for i, rel in enumerate(relevances[:k])
    )


def ndcg_at_k(ranked_ids: list[str], qrels: dict[str, int], k: int = 10) -> float:
    actual = [qrels.get(doc_id, 0) for doc_id in ranked_ids[:k]]
    ideal = sorted(qrels.values(), reverse=True)[:k]
    denominator = dcg(ideal, k)
    return dcg(actual, k) / denominator if denominator else 0.0


def reciprocal_rank(ranked_ids: list[str], qrels: dict[str, int]) -> float:
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def recall_at_k(ranked_ids: list[str], qrels: dict[str, int], k: int = 10) -> float:
    relevant = {doc_id for doc_id, grade in qrels.items() if grade > 0}
    if not relevant:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)
