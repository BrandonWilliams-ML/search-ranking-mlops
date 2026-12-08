import faiss
from sentence_transformers import SentenceTransformer



class DenseRetriever:
    """Semantic retrieval using normalized sentence embeddings and FAISS IP."""

    def __init__(self, documents: list[dict], model_name: str):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.documents = documents
        self.model = SentenceTransformer(model_name)
        texts = [row["text"] for row in documents]
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def score_all(self, query: str) -> list[float]:
        query_vector = self.model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        scores, indices = self.index.search(query_vector, len(self.documents))
        output = [0.0] * len(self.documents)
        for score, index in zip(scores[0], indices[0]):
            if index >= 0:
                output[int(index)] = float(score)
        return output

    def retrieve(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        scores = self.score_all(query)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(i, scores[i]) for i in order[:top_k]]

