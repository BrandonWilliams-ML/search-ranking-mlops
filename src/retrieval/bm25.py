
import re

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    """Lexical retrieval using the BM25Okapi algorithm."""

    def __init__(self, documents: list[dict]):
        self.documents = documents
        self.tokens = [
            tokenize(row["text"])
            for row in documents
        ]

        if not any(self.tokens):
            raise ValueError(
                "Cannot build BM25 index from empty documents"
            )

        self.index = BM25Okapi(self.tokens)

    def score_all(self, query: str) -> list[float]:
        terms = tokenize(query)

        if not terms:
            return [0.0] * len(self.documents)

        return [
            float(score)
            for score in self.index.get_scores(terms)
        ]

    def retrieve(
        self,
        query: str,
        top_k: int = 10
    ) -> list[tuple[int, float]]:

        terms = set(tokenize(query))

        if not terms:
            return []

        scores = self.score_all(query)

        # Only return documents sharing query terms.
        matching_indices = [
            i
            for i, document_tokens in enumerate(self.tokens)
            if terms.intersection(document_tokens)
        ]

        # Rank by BM25 score.
        # Use index as a deterministic tie-breaker.
        ranked = sorted(
            matching_indices,
            key=lambda i: (-scores[i], i)
        )

        return [
            (i, scores[i])
            for i in ranked[:top_k]
        ]

