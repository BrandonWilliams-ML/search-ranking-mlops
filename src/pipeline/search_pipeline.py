
from src.features.feature_builder import build_feature_matrix
from src.ranking.lgbm_ranker import Ranker
from src.retrieval.bm25 import BM25Retriever


class SearchPipeline:
    def __init__(self, documents: list[dict], config: dict):
        self.documents = documents

        retrieval = config["retrieval"]
        self.sparse_top_k = int(retrieval["sparse_top_k"])
        self.dense_top_k = int(retrieval["dense_top_k"])
        self.candidate_top_k = int(retrieval["candidate_top_k"])

        self.bm25 = BM25Retriever(documents)

        self.dense = None
        if retrieval.get("dense_enabled", False):
            from src.retrieval.dense_retriever import DenseRetriever

            self.dense = DenseRetriever(
                documents,
                retrieval["embedding_model"],
            )

        self.ranker = Ranker(config["ranking"]["model_path"])

        rerank_cfg = config["reranking"]
        self.reranker_enabled = bool(rerank_cfg["enabled"])
        self.rerank_top_k = int(rerank_cfg["top_k"])

        self.reranker = None
        if self.reranker_enabled:
            from src.rerank.cross_encoder import CrossEncoderReranker

            self.reranker = CrossEncoderReranker(
                rerank_cfg["model_name"]
            )

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        if not query.strip():
            return []

        sparse = self.bm25.retrieve(query, self.sparse_top_k)
        sparse_scores = self.bm25.score_all(query)

        if self.dense is not None:
            dense = self.dense.retrieve(query, self.dense_top_k)
            dense_scores = self.dense.score_all(query)
        else:
            dense = []
            dense_scores = [0.0] * len(self.documents)

        candidate_ids = list(
            dict.fromkeys(
                [idx for idx, _ in sparse]
                + [idx for idx, _ in dense]
            )
        )[:self.candidate_top_k]

        if not candidate_ids:
            return []

        candidates = [self.documents[i] for i in candidate_ids]

        features = build_feature_matrix(
            query,
            candidates,
            [sparse_scores[i] for i in candidate_ids],
            [dense_scores[i] for i in candidate_ids],
        )

        scores = self.ranker.predict(features)

        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )

        ranked_docs = [row for row, _ in ranked]

        if self.reranker is not None:
            final = self.reranker.rerank(
                query,
                ranked_docs[:self.rerank_top_k],
            )

            results = [
                {
                    "doc_id": row["doc_id"],
                    "text": row["text"],
                    "score": score,
                    "stage": "cross_encoder",
                }
                for row, score in final
            ]
        else:
            results = [
                {
                    "doc_id": row["doc_id"],
                    "text": row["text"],
                    "score": float(score),
                    "stage": "lightgbm",
                }
                for row, score in ranked
            ]

        return results[:top_k] if top_k else results

