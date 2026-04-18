"""score shipments with the trained bundle.

    from src.predict import get_predictor
    p = get_predictor()
    p.score_df(df)         # df with any subset of INPUT_COLUMNS
    p.score_one(dict)
"""
from functools import lru_cache
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
from .config import BUNDLE, FEATURES, CATEGORICAL, SCHEMA_VERSION, BAND_LOW, BAND_HIGH
from .features import build_serving


def band(score: float) -> str:
    if score < BAND_LOW: return "low"
    if score < BAND_HIGH: return "medium"
    return "high"


class Predictor:
    def __init__(self, path=BUNDLE):
        if not path.exists():
            raise FileNotFoundError(f"bundle not found: {path}. run `uv run python -m src.train` first.")
        b = joblib.load(path)
        if b["schema_version"] != SCHEMA_VERSION:
            raise RuntimeError(f"bundle schema {b['schema_version']} != code {SCHEMA_VERSION}. retrain.")
        self.booster = lgb.Booster(model_str=b["booster"])
        self.iso = b["calibrator"]
        self.lookups = b["lookups"]
        self.features = b["features"]
        self.categorical = b["categorical"]
        cat_in_features = [f for f in self.features if f in self.categorical]
        self.cat_categories = dict(zip(cat_in_features, b["pandas_categorical"]))
        self.metrics = b["metrics"]
        self.trained_at = b["trained_at"]

    def _to_x(self, df: pd.DataFrame) -> pd.DataFrame:
        feat = build_serving(df, self.lookups)
        X = feat[self.features].copy()
        for c in self.categorical:
            cats = self.cat_categories.get(c)
            X[c] = pd.Categorical(X[c], categories=cats) if cats is not None else X[c].astype("category")
        return X

    def score_df(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self._to_x(df)
        raw = self.booster.predict(X)
        prob = self.iso.predict(raw) if self.iso is not None else raw
        out = df.copy()
        out["rto_prob"] = np.round(prob, 2)
        out["risk_band"] = [band(p) for p in prob]
        return out

    def score_one(self, row: dict) -> dict:
        df = pd.DataFrame([row])
        out = self.score_df(df).iloc[0]
        return {"rto_prob": float(out["rto_prob"]), "risk_band": out["risk_band"]}


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    return Predictor()
