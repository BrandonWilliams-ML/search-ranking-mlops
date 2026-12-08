from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, documents: list[dict]) -> list[tuple[dict, float]]:
        if not documents:
            return []
        pairs = [(query, row["text"]) for row in documents]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(documents, scores), key=lambda item: float(item[1]), reverse=True)
        return [(row, float(score)) for row, score in ranked]
