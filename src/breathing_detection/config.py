"""Project-wide constants and paths (one place to look them up)."""

from __future__ import annotations

import os
from pathlib import Path

# --- paths ------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("VD_DATA_DIR", REPO_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
MAT_DIR = RAW_DIR / "mat"
PROCESSED_DIR = DATA_DIR / "processed"   # one .npz per recording (gitignored)
SPLIT_FILE = REPO_ROOT / "data" / "split.json"
RESULTS_DIR = REPO_ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
FIG_DIR = RESULTS_DIR / "figures"
CACHE_DIR = RESULTS_DIR / "cache"       # replay data for the dashboard (gitignored)

# --- physics ----------------------------------------------------------------
C = 299_792_458.0          # speed of light, m/s
F_CARRIER = 24.0e9         # radar carrier frequency, Hz
WAVELENGTH_MM = C / F_CARRIER * 1e3   # ~12.49 mm

# --- signal processing ------------------------------------------------------
FS = 50.0                  # working sample rate of the displacement signal, Hz
BAND = (0.1, 3.0)          # overall band-limit, Hz
RESP_BAND = (0.1, 0.7)     # 6-42 breaths/min
CARD_BAND = (0.8, 3.0)     # 48-180 beats/min
CALIB_S = 20.0             # first seconds of each recording used to fit the I/Q ellipse
EVAL_START_S = 30.0        # estimates are emitted (and scored) from this time on

SCENARIOS = ("Resting", "Valsalva", "Apnea", "TiltUp", "TiltDown")
