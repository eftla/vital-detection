"""Signal-quality classifier (hybrid ML + Kalman).

Weak labels (training subjects only): a second is **clean** for HR if the
median-Welch HR is within 5 bpm of the ECG reference, and clean for BR if the
median-Welch BR is within 2 brpm of the impedance reference. The labels are
"was the Fourier estimate trustworthy here?", which is exactly what Kalman
Model A needs to know. Its probability p_clean then sets R = r0 / p_clean,
replacing the hand-designed R = r0 · conf_ref / peak_ratio.

The classifier is LightGBM on the features in ``features.QUALITY_FEATURES``.
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..features import QUALITY_FEATURES

LABEL_TOL = {"hr": 5.0, "br": 2.0}


def weak_labels(track: pd.DataFrame, rate: str) -> np.ndarray:
    """1 = clean, 0 = corrupted, NaN = reference undefined."""
    err = (track[rate] - track[f"ref_{rate}"]).abs().to_numpy()
    y = (err <= LABEL_TOL[rate]).astype(float)
    y[~np.isfinite(err)] = np.nan
    return y


class QualityModel:
    def __init__(self, booster: lgb.Booster | None = None, params: dict | None = None):
        self.booster = booster
        self.params = params or {}

    @staticmethod
    def default_params(**kw) -> dict:
        p = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 100,
             "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
             "verbose": -1, "num_threads": 4, "seed": 0}
        p.update(kw)
        return p

    def fit(self, X: pd.DataFrame, y: np.ndarray, num_rounds: int = 300, **params) -> "QualityModel":
        self.params = self.default_params(**params)
        ds = lgb.Dataset(X[QUALITY_FEATURES].to_numpy(np.float32), label=y)
        self.booster = lgb.train(self.params, ds, num_boost_round=num_rounds)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(X[QUALITY_FEATURES].to_numpy(np.float32))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, path: Path) -> "QualityModel":
        return cls(lgb.Booster(model_file=str(path)))
