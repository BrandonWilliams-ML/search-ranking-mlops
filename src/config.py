from functools import lru_cache
from pathlib import Path

import yaml


@lru_cache
def get_config():
    path = Path(__import__("os").getenv("CONFIG_PATH", "config.yaml"))
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open() as f:
        return yaml.safe_load(f)


def resolve_path(value: str) -> Path:
    return Path(value).expanduser()
