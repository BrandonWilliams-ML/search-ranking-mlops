from src.retrieval.bm25 import BM25Retriever


def test_bm25_returns_matching_document():
    docs = [
        {"doc_id": "1", "text": "machine learning models"},
        {"doc_id": "2", "text": "cooking pasta recipe"},
    ]

    retriever = BM25Retriever(docs)
    results = retriever.retrieve("machine learning", top_k=2)

    assert results
    assert results[0][0] == 0


def test_bm25_returns_empty_for_unmatched_query():
    docs = [
        {"doc_id": "1", "text": "machine learning models"},
        {"doc_id": "2", "text": "cooking pasta recipe"},
    ]

    retriever = BM25Retriever(docs)

    assert retriever.retrieve("automobile engineering") == []


def test_bm25_handles_zero_idf_scores():
    docs = [
        {"doc_id": "1", "text": "machine learning models"},
        {"doc_id": "2", "text": "cooking pasta recipe"},
    ]

    retriever = BM25Retriever(docs)
    results = retriever.retrieve("machine learning")

    assert len(results) == 1
    assert results[0][0] == 0
    assert results[0][1] == 0.0
