from src.retrieval.bm25 import tokenize

FEATURE_NAMES = [
    "bm25_score",
    "dense_score",
    "query_token_count",
    "document_token_count",
    "token_overlap",
    "document_char_count",
]


def build_feature_row(query: str, document: str, bm25_score: float,
                      dense_score: float) -> list[float]:
    q_tokens = set(tokenize(query))
    d_tokens = set(tokenize(document))
    overlap = len(q_tokens & d_tokens) / max(len(q_tokens), 1)
    return [
        float(bm25_score),
        float(dense_score),
        float(len(tokenize(query))),
        float(len(tokenize(document))),
        float(overlap),
        float(len(document)),
    ]


def build_feature_matrix(query: str, documents: list[dict],
                         bm25_scores: list[float],
                         dense_scores: list[float]) -> list[list[float]]:
    return [
        build_feature_row(query, row["text"], bm25_scores[i], dense_scores[i])
        for i, row in enumerate(documents)
    ]
