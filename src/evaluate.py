
import json
import os
from pathlib import Path

import mlflow

from src.config import get_config
from src.data_loader import load_corpus, load_qrels
from src.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from src.pipeline.search_pipeline import SearchPipeline


def evaluate():
    config = get_config()

    documents = load_corpus(config["data"]["corpus_path"])
    qrels = load_qrels(config["data"]["qrels_path"])

    if not qrels:
        raise ValueError("Cannot evaluate an empty set of queries")

    pipeline = SearchPipeline(documents, config)

    metrics = {
        "ndcg@10": [],
        "mrr": [],
        "recall@10": [],
    }

    for item in qrels.values():
        results = pipeline.search(item["query"], top_k=10)

        ids = [row["doc_id"] for row in results]
        judgments = item["relevance"]

        metrics["ndcg@10"].append(
            ndcg_at_k(ids, judgments, 10)
        )
        metrics["mrr"].append(
            reciprocal_rank(ids, judgments)
        )
        metrics["recall@10"].append(
            recall_at_k(ids, judgments, 10)
        )

    summary = {
        key: sum(values) / len(values)
        for key, values in metrics.items()
    }

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        config["mlflow"]["tracking_uri"],
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(
        config["mlflow"]["experiment_name"]
    )

    # MLflow does not allow @ in metric names.
    # Preserve readable original names in the report.
    mlflow_metrics = {
        "ndcg_at_10": summary["ndcg@10"],
        "mrr": summary["mrr"],
        "recall_at_10": summary["recall@10"],
    }

    with mlflow.start_run(
        run_name="ranking-evaluation"
    ) as run:

        mlflow.set_tags({
            "run_type": "evaluation",
            "evaluation_dataset": "sample_qrels",
        })

        mlflow.log_metrics(mlflow_metrics)

        mlflow.log_param(
            "evaluation_queries",
            len(qrels),
        )

        mlflow.log_param(
            "evaluation_top_k",
            10,
        )

        output = Path(
            "artifacts/evaluation_metrics.json"
        )

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output.write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

        mlflow.log_artifact(str(output))

        for name, value in summary.items():
            print(f"{name}: {value:.4f}")

        print(
            f"MLflow evaluation run ID: {run.info.run_id}"
        )

        print(
            f"Saved evaluation metrics to {output.resolve()}"
        )


if __name__ == "__main__":
    evaluate()

