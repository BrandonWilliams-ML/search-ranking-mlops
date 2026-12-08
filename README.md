# Hybrid Search and Learning-to-Rank System

A reproducible hybrid search engine that combines lexical retrieval, dense vector retrieval, and machine-learned ranking to return relevant documents for natural-language queries.

The system uses BM25 for keyword-based retrieval, Sentence Transformers and FAISS for semantic retrieval, and LightGBM LambdaRank to rank the combined candidate set. A cross-encoder reranking stage is also available as an optional component.

## Overview

Traditional keyword search can miss relevant documents when a query uses different wording from the document. Semantic search can identify related concepts but may overlook exact keyword matches.

This project combines both retrieval approaches and uses a learning-to-rank model to produce a final ranking.

**Search pipeline:**

1. Receive a search query.
2. Retrieve candidates using BM25.
3. Retrieve candidates using dense vector similarity.
4. Combine the candidate sets.
5. Generate ranking features for each query-document pair.
6. Rank candidates using a trained LightGBM LambdaRank model.
7. Optionally rerank the top results with a cross-encoder.
8. Return ranked results through a FastAPI endpoint.

## Architecture

```text
                   Search Query
                        |
             +----------+----------+
             |                     |
        BM25 Retrieval        Dense Retrieval
        (Lexical Search)     (Semantic Search)
             |                     |
             +----------+----------+
                        |
                Candidate Union
                        |
                Feature Engineering
                        |
             +----------------------+
             |                      |
             |   Shared Features   |
             |                      |
             |   - BM25 score       |
             |   - Dense score      |
             |   - Query token count|
             |   - Document tokens  |
             |   - Token overlap    |
             |   - Document length  |
             +----------------------+
                        |
                LightGBM LambdaRank
                        |
              Optional Cross-Encoder
                        |
                 Ranked Results
                        |
                   FastAPI
```

## Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| API | FastAPI | Search service and HTTP endpoints |
| Lexical retrieval | BM25 (`rank_bm25`) | Keyword-based document retrieval |
| Dense retrieval | Sentence Transformers | Semantic text embeddings |
| Vector search | FAISS | Similarity search over embeddings |
| Feature engineering | Python, NumPy | Query-document ranking features |
| Learning to rank | LightGBM LambdaRank | Supervised ranking optimization |
| Optional reranking | Cross-Encoder | More detailed relevance scoring |
| Experiment tracking | MLflow | Training experiment tracking |
| Configuration | YAML | Centralized system configuration |
| Testing | pytest | Automated test coverage |
| Code quality | Ruff | Linting |
| Deployment | Docker | Containerized API service |

## Retrieval and Ranking

### BM25 lexical retrieval

BM25 retrieves documents based on term matching and term importance. It provides a strong lexical baseline and helps preserve exact keyword relevance.

### Dense semantic retrieval

Sentence Transformers converts queries and documents into vector embeddings. FAISS performs similarity search over document embeddings to retrieve semantically related candidates.

Dense retrieval is configurable and can be enabled or disabled through `config.yaml`.

### Hybrid candidate generation

The system combines BM25 and dense retrieval candidates before ranking. This approach gives the ranking model access to documents identified through both lexical and semantic relevance.

### Feature engineering

Each query-document candidate pair is represented using a consistent six-feature schema:

| Feature | Description |
|---|---|
| `bm25_score` | BM25 lexical relevance score |
| `dense_score` | Dense vector similarity score |
| `query_token_count` | Number of tokens in the query |
| `document_token_count` | Number of tokens in the document |
| `token_overlap` | Overlap between query and document tokens |
| `document_char_count` | Document character count |

The same feature schema is used during training and inference to maintain consistency between model development and serving.

### LightGBM LambdaRank

LightGBM LambdaRank is the primary ranking model. It learns to order candidate documents using query-document features and relevance labels.

The model is trained to optimize ranking quality rather than treating relevance as a conventional classification problem.

The trained model is stored at:

```text
artifacts/ranker.txt
```

### Optional cross-encoder reranking

A cross-encoder can score query-document pairs after the initial ranking stage. Because this requires additional model inference, it is configurable and disabled by default.

The benchmark results show that the cross-encoder configuration does not outperform the hybrid LightGBM configuration on the included evaluation dataset. The default pipeline therefore uses hybrid retrieval followed by LightGBM ranking.

## Project Structure

```text
search-ranking-system/
├── artifacts/
│   ├── benchmark_results.json
│   └── ranker.txt
├── data/
│   ├── corpus.json
│   └── qrels.json
├── src/
│   ├── api/
│   │   ├── __init__.py
│   │   └── main.py
│   ├── features/
│   │   ├── __init__.py
│   │   └── feature_builder.py
│   ├── pipeline/
│   │   └── search_pipeline.py
│   ├── ranking/
│   │   └── lgbm_ranker.py
│   ├── rerank/
│   │   └── cross_encoder.py
│   ├── retrieval/
│   │   ├── bm25.py
│   │   └── dense_retriever.py
│   ├── benchmark.py
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── metrics.py
│   └── train.py
├── tests/
│   ├── test_api.py
│   ├── test_features.py
│   ├── test_metrics.py
│   ├── test_pipeline.py
│   └── test_retrieval.py
├── .github/
│   └── workflows/
├── config.yaml
├── Dockerfile
├── pyproject.toml
└── README.md
```

## Installation

### Requirements

- Python 3.10 or newer
- pip
- Git
- Docker (for containerized deployment)

### Clone the repository

```bash
git clone https://github.com/BrandonWilliams-ML/search-ranking-mlops.git
cd search-ranking-system
```

### Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

Install the training and development dependencies:

```bash
pip install -e ".[training,dev]"
```

The serving dependency group includes the packages required for dense retrieval:

```bash
pip install -e ".[serving]"
```

## Configuration

The system is configured through `config.yaml`.

Important configuration sections include:

| Section | Purpose |
|---|---|
| `data` | Corpus and relevance-judgment paths |
| `retrieval` | Sparse and dense retrieval settings |
| `ranking` | Model path and feature schema |
| `reranking` | Cross-encoder configuration |
| `mlflow` | Experiment name and tracking URI |

Example:

```yaml
retrieval:
  sparse_top_k: 20
  dense_top_k: 20
  candidate_top_k: 30
  dense_enabled: true
  embedding_model: sentence-transformers/all-MiniLM-L6-v2

ranking:
  model_path: artifacts/ranker.txt

reranking:
  enabled: false
  model_name: cross-encoder/ms-marco-MiniLM-L-6-v2
  top_k: 10

mlflow:
  experiment_name: hybrid-search-ranking
  tracking_uri: sqlite:///mlflow.db
```

## Model Training

Train the LightGBM ranking model:

```bash
python -m src.train
```

The trained model is written to:

```text
artifacts/ranker.txt
```

Training experiments are tracked with MLflow using the configured tracking URI.

## Evaluation

Run the benchmark:

```bash
python -m src.benchmark
```

The benchmark compares four ranking configurations:

- BM25
- BM25 with LightGBM
- Hybrid retrieval with LightGBM
- Hybrid retrieval with cross-encoder reranking

Evaluation results are written to:

```text
artifacts/benchmark_results.json
```

### Benchmark Results

The following results were measured on the included sample corpus and relevance judgments.

| Configuration | NDCG@10 | MRR | Recall@10 |
|---|---:|---:|---:|
| BM25 | 0.8637 | 1.0000 | 0.8571 |
| BM25 + LightGBM | 0.6655 | 0.7381 | 0.8571 |
| Hybrid + LightGBM | **0.9832** | **1.0000** | **1.0000** |
| Hybrid + Cross-Encoder | 0.9578 | 1.0000 | 1.0000 |

The hybrid LightGBM configuration achieved the strongest NDCG@10 and Recall@10 results in this benchmark.

The results demonstrate the potential benefit of combining lexical and semantic candidate retrieval before applying a learned ranking model.

**Evaluation limitation:** The included dataset is intentionally small, containing 12 documents and 7 queries. These benchmark results demonstrate the implementation and evaluation workflow; they should not be interpreted as evidence of generalization to large-scale production search workloads.

## API

The search service is implemented with FastAPI.

Start the API locally:

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks whether the API process is running |
| GET | `/ready` | Checks whether the search pipeline can initialize |
| GET | `/search` | Retrieves and ranks documents for a query |

### Health check

```bash
curl http://127.0.0.1:8000/health
```

### Readiness check

```bash
curl http://127.0.0.1:8000/ready
```

### Search request

```bash
curl -G "http://127.0.0.1:8000/search" \
  --data-urlencode "q=neural networks and transformers" \
  --data-urlencode "top_k=5"
```

The search endpoint returns the original query, the number of results, and a ranked list of matching documents.

## Docker Deployment

The project includes a Dockerfile for containerized deployment.

Build the image:

```bash
docker build --progress=plain -t search-ranking-system:1.1 .
```

Run the API:

```bash
docker run -d \
  --name search-ranking-api \
  -p 8001:8000 \
  -v search-ranking-hf-cache:/root/.cache/huggingface \
  search-ranking-system:1.1
```

The Hugging Face cache is stored in a Docker volume so downloaded embedding models can be reused across container restarts.

The API is available at:

```text
http://127.0.0.1:8001
```

Check container health:

```bash
curl http://127.0.0.1:8001/health
```

Check pipeline readiness:

```bash
curl http://127.0.0.1:8001/ready
```

Example search:

```bash
curl -G "http://127.0.0.1:8001/search" \
  --data-urlencode "q=neural networks and transformers" \
  --data-urlencode "top_k=5"
```

## Testing and Code Quality

Run the automated test suite:

```bash
python -m pytest -v
```

Run Ruff:

```bash
ruff check src tests
```

The test suite covers API behavior, feature schema consistency, ranking metrics, pipeline behavior, and BM25 retrieval.

## Design Considerations

- **Hybrid retrieval:** Combines exact keyword matching with semantic similarity to broaden candidate coverage.
- **Candidate union:** Allows either retrieval method to contribute relevant documents to the ranking stage.
- **Consistent features:** Maintains the same feature definitions between training and inference.
- **Learning to rank:** Uses LambdaRank to optimize document ordering rather than binary relevance classification.
- **Optional reranking:** Keeps the cross-encoder available without imposing its additional inference cost on the default pipeline.
- **Centralized configuration:** Separates operational settings from application logic.
- **Experiment tracking:** Uses MLflow to record model training experiments.
- **Containerized serving:** Packages the API and serving dependencies for reproducible deployment.
- **Automated tests:** Verifies key retrieval, feature, metric, pipeline, and API behavior.

## Limitations and Future Improvements

The current implementation is a reproducible prototype rather than a production-scale search platform.

Potential areas for further development include:

- Evaluation on larger, real-world information retrieval datasets.
- More extensive query and relevance-judgment coverage.
- Offline and online ranking evaluation.
- Persistent vector indexes instead of rebuilding embeddings in memory.
- Incremental document ingestion and index updates.
- Search latency and throughput benchmarking.
- Model and data versioning.
- Search relevance monitoring and user-feedback integration.
- Production deployment with authentication, observability, and resource management.

The included benchmark uses a small synthetic dataset. Production performance would require broader evaluation, representative traffic, and workload-specific testing.

## License

No license has been specified for this project.
