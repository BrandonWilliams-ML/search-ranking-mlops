
import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np

from src.config import get_config
from src.data_loader import load_corpus, load_qrels
from src.features.feature_builder import (
    build_feature_matrix,
)
from src.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from src.retrieval.bm25 import BM25Retriever

TOP_K = 10


def build_candidates(query, bm25, dense=None, config=None):
    retrieval = config["retrieval"]

    sparse = bm25.retrieve(query, retrieval["sparse_top_k"])
    candidate_ids = [idx for idx, _ in sparse]

    if dense is not None:
        dense_results = dense.retrieve(
            query,
            retrieval["dense_top_k"],
        )
        candidate_ids.extend(idx for idx, _ in dense_results)

    return list(dict.fromkeys(candidate_ids))[
        : retrieval["candidate_top_k"]
    ]


def build_features(query, candidate_ids, documents, bm25, dense=None):
    bm25_scores = bm25.score_all(query)

    if dense is not None:
        dense_scores = dense.score_all(query)
    else:
        dense_scores = [0.0] * len(documents)

    candidates = [documents[idx] for idx in candidate_ids]

    return build_feature_matrix(
        query,
        candidates,
        [bm25_scores[idx] for idx in candidate_ids],
        [dense_scores[idx] for idx in candidate_ids],
    )


def train_fold_ranker(
    training_queries,
    documents,
    bm25,
    dense,
    config,
):
    rows = []
    labels = []
    groups = []

    for item in training_queries:
        query = item["query"]

        candidate_ids = build_candidates(
            query,
            bm25,
            dense,
            config,
        )

        if not candidate_ids:
            continue

        features = build_features(
            query,
            candidate_ids,
            documents,
            bm25,
            dense,
        )

        judgments = item["relevance"]

        rows.extend(features)
        labels.extend(
            judgments.get(documents[idx]["doc_id"], 0)
            for idx in candidate_ids
        )
        groups.append(len(candidate_ids))

    if not rows or not groups:
        raise ValueError("No training candidates were generated")

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=60,
        learning_rate=0.05,
        num_leaves=7,
        min_child_samples=1,
        random_state=42,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )

    model.fit(
        np.asarray(rows, dtype=float),
        np.asarray(labels, dtype=int),
        group=groups,
    )

    return model


def rank_with_model(
    query,
    model,
    documents,
    bm25,
    dense,
    config,
):
    candidate_ids = build_candidates(
        query,
        bm25,
        dense,
        config,
    )

    if not candidate_ids:
        return []

    features = build_features(
        query,
        candidate_ids,
        documents,
        bm25,
        dense,
    )

    scores = model.predict(
        np.asarray(features, dtype=float),
    )

    ranked = sorted(
        zip(candidate_ids, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    return [
        documents[idx]["doc_id"]
        for idx, _ in ranked[:TOP_K]
    ]


def rank_with_bm25(query, bm25, documents, top_k=TOP_K):
    results = bm25.retrieve(query, top_k)

    return [
        documents[idx]["doc_id"]
        for idx, _ in results
    ]


def score_ranking(ranked_ids, judgments):
    return {
        "ndcg@10": ndcg_at_k(ranked_ids, judgments, TOP_K),
        "mrr": reciprocal_rank(ranked_ids, judgments),
        "recall@10": recall_at_k(ranked_ids, judgments, TOP_K),
    }


def evaluate(
    documents,
    qrels,
    config,
    include_dense=False,
    include_cross_encoder=False,
):
    bm25 = BM25Retriever(documents)

    dense = None
    if include_dense:
        from src.retrieval.dense_retriever import DenseRetriever

        print("Loading dense retrieval model...")
        dense = DenseRetriever(
            documents,
            config["retrieval"]["embedding_model"],
        )

    reranker = None
    if include_cross_encoder:
        if dense is None:
            raise ValueError(
                "Cross-encoder evaluation requires --dense"
            )

        from src.rerank.cross_encoder import CrossEncoderReranker

        print("Loading cross-encoder model...")
        reranker = CrossEncoderReranker(
            config["reranking"]["model_name"]
        )

    systems = ["bm25", "bm25_lightgbm"]

    if include_dense:
        systems.append("hybrid_lightgbm")

    if include_cross_encoder:
        systems.append("hybrid_cross_encoder")

    fold_results = {name: [] for name in systems}
    query_items = list(qrels.items())

    for fold_index, (held_out_id, held_out) in enumerate(
        query_items,
        start=1,
    ):
        print(
            f"Fold {fold_index}/{len(query_items)}: "
            f"holding out {held_out_id}"
        )

        training_queries = [
            item
            for query_id, item in query_items
            if query_id != held_out_id
        ]

        bm25_ids = rank_with_bm25(
            held_out["query"],
            bm25,
            documents,
        )

        fold_results["bm25"].append(
            score_ranking(bm25_ids, held_out["relevance"])
        )

        sparse_model = train_fold_ranker(
            training_queries,
            documents,
            bm25,
            None,
            config,
        )

        sparse_ids = rank_with_model(
            held_out["query"],
            sparse_model,
            documents,
            bm25,
            None,
            config,
        )

        fold_results["bm25_lightgbm"].append(
            score_ranking(sparse_ids, held_out["relevance"])
        )

        if dense is not None:
            hybrid_model = train_fold_ranker(
                training_queries,
                documents,
                bm25,
                dense,
                config,
            )

            hybrid_ids = rank_with_model(
                held_out["query"],
                hybrid_model,
                documents,
                bm25,
                dense,
                config,
            )

            fold_results["hybrid_lightgbm"].append(
                score_ranking(hybrid_ids, held_out["relevance"])
            )

            if reranker is not None:
                document_lookup = {
                    doc["doc_id"]: doc
                    for doc in documents
                }

                candidate_docs = [
                    document_lookup[doc_id]
                    for doc_id in hybrid_ids
                ]

                reranked = reranker.rerank(
                    held_out["query"],
                    candidate_docs,
                )

                cross_encoder_ids = [
                    doc["doc_id"]
                    for doc, _ in reranked
                ]

                fold_results["hybrid_cross_encoder"].append(
                    score_ranking(
                        cross_encoder_ids,
                        held_out["relevance"],
                    )
                )

    print("\nPer-query results")
    print("-" * 65)

    for system, folds in fold_results.items():
        print(f"\n{system}")

        for index, fold in enumerate(folds):
            query_id = query_items[index][0]

            print(
                f"  {query_id}: "
                f"NDCG={fold['ndcg@10']:.3f}, "
                f"MRR={fold['mrr']:.3f}, "
                f"Recall={fold['recall@10']:.3f}"
            )

    summary = {}

    for system, folds in fold_results.items():
        summary[system] = {
            metric: float(
                np.mean([fold[metric] for fold in folds])
            )
            for metric in ("ndcg@10", "mrr", "recall@10")
        }

    return summary


def log_results(summary, config, query_count):
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        config["mlflow"]["tracking_uri"],
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    for system, metrics in summary.items():
        with mlflow.start_run(run_name=f"benchmark-{system}"):
            mlflow.set_tags({
                "run_type": "cross_validation_benchmark",
                "evaluation_protocol": "leave_one_query_out",
                "evaluation_dataset": "sample_qrels",
                "system": system,
            })

            mlflow.log_param("evaluation_queries", query_count)
            mlflow.log_param("top_k", TOP_K)

            mlflow.log_metrics({
                "ndcg_at_10": metrics["ndcg@10"],
                "mrr": metrics["mrr"],
                "recall_at_10": metrics["recall@10"],
            })


def main():
    parser = argparse.ArgumentParser(
        description="Compare search and ranking systems."
    )

    parser.add_argument(
        "--dense",
        action="store_true",
        help="Include dense retrieval and hybrid ranking.",
    )

    parser.add_argument(
        "--cross-encoder",
        action="store_true",
        help="Include cross-encoder reranking; requires --dense.",
    )

    args = parser.parse_args()

    if args.cross_encoder and not args.dense:
        parser.error("--cross-encoder requires --dense")

    config = get_config()
    documents = load_corpus(config["data"]["corpus_path"])
    qrels = load_qrels(config["data"]["qrels_path"])

    if len(qrels) < 2:
        raise ValueError(
            "At least two queries are required for leave-one-query-out evaluation"
        )

    print(f"Documents: {len(documents)}")
    print(f"Queries: {len(qrels)}")
    print("Evaluation: leave-one-query-out cross-validation")

    summary = evaluate(
        documents,
        qrels,
        config,
        include_dense=args.dense,
        include_cross_encoder=args.cross_encoder,
    )

    output = Path("artifacts/benchmark_results.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    log_results(summary, config, len(qrels))

    print("\nBenchmark results")
    print("-" * 65)

    for system, metrics in summary.items():
        print(f"\n{system}")

        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")

    print(f"\nSaved report: {output.resolve()}")
    print("MLflow runs logged successfully.")


if __name__ == "__main__":
    main()

