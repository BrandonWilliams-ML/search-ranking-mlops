import os
from pathlib import Path

import lightgbm as lgb
import mlflow
import pandas as pd

from src.config import get_config
from src.data_loader import load_corpus, load_qrels
from src.features.feature_builder import FEATURE_NAMES, build_feature_row
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense_retriever import DenseRetriever


def build_training_frame(documents, qrels, config):
    bm25 = BM25Retriever(documents)
    dense = DenseRetriever(documents, config["retrieval"]["embedding_model"])
    rows, groups = [], []
    for query_id, query_info in qrels.items():
        query = query_info["query"]
        judgments = query_info["relevance"]
        sparse_scores = bm25.score_all(query)
        dense_scores = dense.score_all(query)
        count = 0
        for i, document in enumerate(documents):
            features = build_feature_row(
                query, document["text"], sparse_scores[i], dense_scores[i]
            )
            rows.append({
                **dict(zip(FEATURE_NAMES, features)),
                "label": int(judgments.get(document["doc_id"], 0)),
                "query_id": query_id,
            })
            count += 1
        groups.append(count)
    return pd.DataFrame(rows), groups


def train():
    config = get_config()
    documents = load_corpus(config["data"]["corpus_path"])
    qrels = load_qrels(config["data"]["qrels_path"])
    frame, groups = build_training_frame(documents, qrels, config)
    features = config["ranking"]["feature_names"]
    X, y = frame[features], frame["label"]

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", config["mlflow"]["tracking_uri"])
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["mlflow"]["experiment_name"])
    with mlflow.start_run():
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "n_estimators": 120,
            "learning_rate": 0.05,
            "num_leaves": 15,
            "random_state": 42,
        }
        model = lgb.LGBMRanker(**params)
        model.fit(X, y, group=groups)
        output = Path(config["ranking"]["model_path"])
        output.parent.mkdir(parents=True, exist_ok=True)
        model.booster_.save_model(str(output))
        mlflow.log_params(params)
        mlflow.log_param("training_rows", len(frame))
        mlflow.log_param("feature_names", ",".join(features))
        mlflow.log_artifact(str(output))
        print(f"Saved model to {output.resolve()}")
        print(f"Training rows: {len(frame)} | queries: {len(groups)}")


if __name__ == "__main__":
    train()
