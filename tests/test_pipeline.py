
import numpy as np

from src.pipeline.search_pipeline import SearchPipeline


class FakeBM25:
    def __init__(self, documents):
        self.documents = documents

    def retrieve(self, query, top_k):
        return [(0, 2.0), (1, 1.0)]

    def score_all(self, query):
        return [2.0, 1.0, 0.0]


class FakeDense:
    def __init__(self, documents, model_name):
        self.documents = documents

    def retrieve(self, query, top_k):
        return [(2, 0.95), (1, 0.80)]

    def score_all(self, query):
        return [0.10, 0.80, 0.95]


class FakeRanker:
    def __init__(self, model_path):
        self.received_features = None

    def predict(self, features):
        self.received_features = features
        return np.array([0.1, 0.3, 0.9])


def test_hybrid_pipeline_combines_candidates_and_ranks(monkeypatch):
    documents = [
        {"doc_id": "D1", "text": "machine learning basics"},
        {"doc_id": "D2", "text": "neural networks"},
        {"doc_id": "D3", "text": "transformer architecture"},
    ]

    monkeypatch.setattr(
        "src.pipeline.search_pipeline.BM25Retriever",
        FakeBM25,
    )

    monkeypatch.setattr(
        "src.retrieval.dense_retriever.DenseRetriever",
        FakeDense,
    )

    monkeypatch.setattr(
        "src.pipeline.search_pipeline.Ranker",
        FakeRanker,
    )

    config = {
        "retrieval": {
            "sparse_top_k": 2,
            "dense_top_k": 2,
            "candidate_top_k": 3,
            "dense_enabled": True,
            "embedding_model": "fake-model",
        },
        "ranking": {
            "model_path": "fake-model.txt",
        },
        "reranking": {
            "enabled": False,
            "top_k": 10,
        },
    }

    pipeline = SearchPipeline(documents, config)

    results = pipeline.search("neural networks", top_k=3)

    assert [row["doc_id"] for row in results] == [
        "D3",
        "D2",
        "D1",
    ]

    assert len(results) == 3
    assert all(row["stage"] == "lightgbm" for row in results)


def test_pipeline_returns_empty_for_blank_query(monkeypatch):
    documents = [
        {"doc_id": "D1", "text": "machine learning"},
    ]

    monkeypatch.setattr(
        "src.pipeline.search_pipeline.BM25Retriever",
        FakeBM25,
    )

    monkeypatch.setattr(
        "src.pipeline.search_pipeline.Ranker",
        FakeRanker,
    )

    config = {
        "retrieval": {
            "sparse_top_k": 2,
            "dense_top_k": 2,
            "candidate_top_k": 3,
            "dense_enabled": False,
            "embedding_model": "fake-model",
        },
        "ranking": {
            "model_path": "fake-model.txt",
        },
        "reranking": {
            "enabled": False,
            "top_k": 10,
        },
    }

    pipeline = SearchPipeline(documents, config)

    assert pipeline.search("   ") == []
