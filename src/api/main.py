from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from src.config import get_config
from src.data_loader import load_corpus
from src.pipeline.search_pipeline import SearchPipeline

app = FastAPI(
    title="Hybrid Search & Ranking API",
    description="BM25 + dense retrieval, LightGBM learning-to-rank and cross-encoder reranking.",
    version="1.0.0",
)


class SearchResponse(BaseModel):
    query: str
    count: int
    results: list[dict]


@lru_cache
def get_pipeline():
    config = get_config()
    corpus = load_corpus(config["data"]["corpus_path"])
    return SearchPipeline(corpus, config)


@app.get("/health")
def health():
    return {"status": "ok", "service": "search-ranking-api"}


@app.get("/ready")
def ready():
    try:
        get_pipeline()
        return {"status": "ready"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/search", response_model=SearchResponse)
def search(q: str = Query(min_length=1, max_length=500),
           top_k: int = Query(default=10, ge=1, le=50)):
    try:
        results = get_pipeline().search(q, top_k=top_k)
        return {"query": q, "count": len(results), "results": results}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
