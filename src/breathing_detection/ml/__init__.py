"""Method 3: machine-learning components.

* ``quality``  – LightGBM signal-quality classifier (clean vs corrupted window);
  its probability sets Kalman Model A's measurement noise R.
* ``harmonic`` – LightGBM ranker that picks the true HR peak among the top-k
  cardiac-band candidates (vs. the rule-based harmonic rejection).
* ``cnn``      – small 1D CNN regressing HR from 16 s of displacement.

All are trained on the 24 training subjects only, with hyper-parameters chosen
by grouped-by-subject cross-validation (``python -m breathing_detection.ml.train``).
"""

from __future__ import annotations

from ..config import MODELS_DIR


def load_ml_models():
    """Load whatever trained models exist (missing ones are None -> methods skipped)."""
    from ..stream import MLModels
    from .cnn import CNNRegressor
    from .harmonic import HarmonicPicker
    from .quality import QualityModel

    def _try(fn, path):
        return fn(path) if path.exists() else None

    return MLModels(
        quality_hr=_try(QualityModel.load, MODELS_DIR / "quality_hr.txt"),
        quality_br=_try(QualityModel.load, MODELS_DIR / "quality_br.txt"),
        harmonic=_try(HarmonicPicker.load, MODELS_DIR / "harmonic.txt"),
        cnn=_try(CNNRegressor.load, MODELS_DIR / "cnn_hr.pt"),
    )
