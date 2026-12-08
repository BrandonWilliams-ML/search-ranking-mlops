import json
from pathlib import Path


def load_corpus(path: str | Path) -> list[dict]:
    with Path(path).open() as f:
        records = json.load(f)
    if not isinstance(records, list) or not records:
        raise ValueError("Corpus must be a non-empty JSON list")
    for row in records:
        if not {"doc_id", "text"} <= row.keys():
            raise ValueError("Each corpus record requires doc_id and text")
    return records


def load_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    with Path(path).open() as f:
        qrels = json.load(f)
    if not isinstance(qrels, dict) or not qrels:
        raise ValueError("Qrels must be a non-empty query-id mapping")
    return qrels
