"""Harmonic disambiguation (hybrid ML).

Every second the median-Welch cardiac spectrum provides its top-k peaks. The
rule-based method discards peaks near 2×/3× BR and takes the strongest of the
rest. Here a LightGBM classifier instead scores each candidate ("is this the
true HR?", label: within 3 bpm of the ECG reference) from its frequency,
relative power, distances to 2/3/4 × BR and to the recent HR history, and the
highest-scoring candidate wins.
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..features import CANDIDATE_FEATURES, candidate_features

LABEL_TOL = 3.0


def candidate_labels(cands: pd.DataFrame, ref_hr_by_t: pd.Series) -> np.ndarray:
    ref = ref_hr_by_t.reindex(cands.t.to_numpy()).to_numpy()
    y = (np.abs(cands.f.to_numpy() - ref) <= LABEL_TOL).astype(float)
    y[~np.isfinite(ref) | ~cands.valid.to_numpy()] = np.nan
    return y


class HarmonicPicker:
    def __init__(self, booster: lgb.Booster | None = None, k: int = 5):
        self.booster, self.k = booster, k

    @staticmethod
    def default_params(**kw) -> dict:
        p = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 100,
             "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1,
             "num_threads": 4, "seed": 0}
        p.update(kw)
        return p

    def fit(self, X: pd.DataFrame, y: np.ndarray, num_rounds: int = 300, **params) -> "HarmonicPicker":
        ds = lgb.Dataset(X[CANDIDATE_FEATURES].to_numpy(np.float32), label=y)
        self.booster = lgb.train(self.default_params(**params), ds, num_boost_round=num_rounds)
        return self

    def score(self, cands: pd.DataFrame) -> np.ndarray:
        s = self.booster.predict(cands[CANDIDATE_FEATURES].to_numpy(np.float32))
        s[~cands.valid.to_numpy()] = -np.inf
        return s

    def pick(self, track: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """HR (per min) and its score for every row of a median-Welch track."""
        cands = candidate_features(track, self.k)
        s = self.score(cands).reshape(self.k, -1)           # [cand, time]
        f = cands.f.to_numpy().reshape(self.k, -1)
        best = np.argmax(s, axis=0)
        cols = np.arange(s.shape[1])
        return f[best, cols], s[best, cols]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, path: Path) -> "HarmonicPicker":
        return cls(lgb.Booster(model_file=str(path)))
