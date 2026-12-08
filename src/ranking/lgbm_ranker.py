from pathlib import Path

import lightgbm as lgb
import numpy as np


class Ranker:
    def __init__(self, model_path: str | Path):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Ranker artifact not found at {path}. Run `python -m src.train` first."
            )
        self.model = lgb.Booster(model_file=str(path))

    def predict(self, features: list[list[float]]) -> np.ndarray:
        if not features:
            return np.array([])
        return np.asarray(self.model.predict(np.asarray(features, dtype=float)))
