"""Causal streaming runner: one BR/HR estimate per second per method.

Causality contract: an estimate stamped ``t`` uses only displacement samples
with time ≤ t.

* All filters are causal IIR filters run over the recording once. A causal
  filter's output at sample n depends only on inputs ≤ n, so filtering the whole
  record and then reading the window that ends at t is identical to filtering
  sample by sample in real time.
* Each window is the trailing slice ending at t.
* Kalman filters are recursive: their state at t depends on measurements ≤ t.

``tests/test_causality.py`` checks this by changing the data after t and
asserting that the estimates up to t do not change.

Methods (names used in results/estimates.parquet):

==========================  ===================================================
raw_fft                     single FFT per window
mean_welch                  mean-Welch
median_welch                median-Welch + segment rejection (Method 1)
median_welch+kfA            Method 1 + Kalman Model A
kfB                         Kalman Model B (oscillator EKF)
median_welch+kfA_mlR        Method 1 + Kalman A with ML quality-adaptive R
median_welch+mlharm+kfA     Method 1 + ML harmonic picker + Kalman A
cnn                         end-to-end CNN (HR); BR from Method 1
cnn+kfA                     CNN HR + Kalman A; BR from Method 1 + Kalman A
==========================  ===================================================
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CALIB_S, CARD_BAND, EVAL_START_S, MODELS_DIR, RESP_BAND
from .fourier import FourierParams, causal_motion_mask, estimate_window, jump_flags, subbands
from .kalman import OscEKFParams, RateKFParams, run_oscillator_ekf, run_rate_kalman

METHODS = [
    "raw_fft", "mean_welch", "median_welch", "median_welch+kfA", "kfB",
    "median_welch+kfA_mlR", "median_welch+mlharm+kfA", "cnn", "cnn+kfA",
]
# Ablations evaluated next to the 9 methods (not part of the comparison):
# median-Welch with every rejection switched off, alone and with Kalman A.
ABLATIONS = ["abl_median_welch_norej", "abl_median_welch_norej+kfA"]
K_CANDS = 5
START_S = CALIB_S          # trackers start right after the calibration segment


@dataclass
class StreamConfig:
    """Every tunable number of the classical pipeline (tuned on training subjects only)."""

    fourier: FourierParams = field(default_factory=FourierParams)
    kfa_hr: RateKFParams = field(default_factory=lambda: RateKFParams(q=0.5, r0=4.0))
    kfa_br: RateKFParams = field(default_factory=lambda: RateKFParams(q=0.1, r0=1.0))
    conf_ref_hr: float = 10.0       # Fourier confidence that maps to weight 1 in Model A
    conf_ref_br: float = 30.0
    kfa_hr_ml: RateKFParams = field(default_factory=lambda: RateKFParams(q=0.5, r0=4.0))
    kfa_br_ml: RateKFParams = field(default_factory=lambda: RateKFParams(q=0.1, r0=1.0))
    kfa_hr_cnn: RateKFParams = field(default_factory=lambda: RateKFParams(q=0.5, r0=4.0))
    kfb: OscEKFParams = field(default_factory=OscEKFParams)
    kfb_decim: int = 2              # Model B runs at 50/2 = 25 Hz

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: Path) -> "StreamConfig":
        d = json.loads(Path(path).read_text())
        fp = d["fourier"]
        fp["harmonics"] = tuple(fp["harmonics"])
        return cls(
            fourier=FourierParams(**fp),
            kfa_hr=RateKFParams(**d["kfa_hr"]), kfa_br=RateKFParams(**d["kfa_br"]),
            conf_ref_hr=d["conf_ref_hr"], conf_ref_br=d["conf_ref_br"],
            kfa_hr_ml=RateKFParams(**d["kfa_hr_ml"]), kfa_br_ml=RateKFParams(**d["kfa_br_ml"]),
            kfa_hr_cnn=RateKFParams(**d.get("kfa_hr_cnn", d["kfa_hr"])),
            kfb=OscEKFParams(**d["kfb"]), kfb_decim=d["kfb_decim"],
        )


CONFIG_FILE = MODELS_DIR / "stream_config.json"


def load_config() -> StreamConfig:
    return StreamConfig.from_json(CONFIG_FILE) if CONFIG_FILE.exists() else StreamConfig()


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def time_grid(n_samples: int, fs: float, start_s: float = START_S) -> np.ndarray:
    """Integer seconds from start_s to the last full second of the recording."""
    return np.arange(int(start_s), int(np.floor((n_samples - 1) / fs)) + 1)


def window_end(t: float, fs: float) -> int:
    """Exclusive end index of the window ending at time t (samples with k/fs <= t)."""
    return int(np.floor(t * fs + 1e-9)) + 1


def fourier_track(sig: dict[str, np.ndarray], fs: float, prm: FourierParams,
                  t_grid: np.ndarray) -> pd.DataFrame:
    """Run the one-window Fourier estimator at every t of the grid."""
    nhist = int(round(max(prm.br_win_s, prm.ref_span_s) * fs))
    jump = jump_flags(sig["disp"], fs, prm.v_max) if np.isfinite(prm.v_max) else np.zeros(len(sig["card"]), bool)
    rows = []
    prev_br = prev_hr = np.nan
    for t in t_grid:
        e = window_end(t, fs)
        s = max(0, e - nhist)
        w = estimate_window(sig["resp"][s:e], sig["card"][s:e], fs, prm, jump=jump[s:e])
        # every segment rejected -> hold the previous estimate (confidence is already 0);
        # at start-up, with nothing to hold, fall back to the unrejected spectrum
        br = w.br if np.isfinite(w.br) else (prev_br if np.isfinite(prev_br) else w.br_all)
        hr = w.hr if np.isfinite(w.hr) else (prev_hr if np.isfinite(prev_hr) else w.hr_all)
        prev_br, prev_hr = br, hr
        row = {"t": int(t), "br": br, "hr": hr, "br_conf": w.br_conf, "hr_conf": w.hr_conf,
               "reject_frac": w.reject_frac, "motion_frac": w.motion_frac,
               "n_harm_rejected": len(w.hr_rejected)}
        for k in range(K_CANDS):
            f, p = w.hr_cands[k] if k < len(w.hr_cands) else (np.nan, np.nan)
            row[f"cand_f{k}"], row[f"cand_p{k}"] = 60 * f, p
        rows.append(row)
    return pd.DataFrame(rows)


def kalman_a(z: np.ndarray, weight: np.ndarray, prm: RateKFParams, band_per_min: tuple[float, float]):
    return run_rate_kalman(np.asarray(z, float), np.asarray(weight, float), prm, *band_per_min)


def kfb_track(sig: dict[str, np.ndarray], fs: float, cfg: StreamConfig, t_grid: np.ndarray,
              f_resp0: float, f_card0: float, keep_waveforms: bool = False):
    """Run Model B on the decimated sub-band signals; sample its output at each t."""
    d = cfg.kfb_decim
    fsd = fs / d
    resp, card, band = sig["resp"][::d], sig["card"][::d], sig["band"][::d]
    fp = cfg.fourier
    motion = causal_motion_mask(sig["card"], sig["disp"], fs, fp.reject_factor, fp.ref_span_s, fp.v_max)[::d]
    start = window_end(t_grid[0], fsd) - 1
    out = run_oscillator_ekf(resp, card, band, fsd, cfg.kfb, f_resp0, f_card0, start=start, motion=motion)
    idx = np.array([window_end(t, fsd) - 1 for t in t_grid])
    # average the instantaneous frequency over the last second (still causal)
    per = int(fsd)
    fr = np.array([np.nanmean(out["f_resp"][max(start, i - per + 1):i + 1]) for i in idx])
    fc = np.array([np.nanmean(out["f_card"][max(start, i - per + 1):i + 1]) for i in idx])
    df = pd.DataFrame({"t": t_grid, "br": 60 * fr, "hr": 60 * fc,
                       "br_conf": 1.0 / (out["fr_std"][idx] + 1e-6), "hr_conf": 1.0 / (out["fc_std"][idx] + 1e-6)})
    return (df, out, fsd) if keep_waveforms else df


# ---------------------------------------------------------------------------
# Whole-recording runner
# ---------------------------------------------------------------------------
@dataclass
class MLModels:
    """Trained ML components (any may be None -> method skipped)."""

    quality_hr: object = None
    quality_br: object = None
    harmonic: object = None
    cnn: object = None


def run_recording(disp: np.ndarray, fs: float, cfg: StreamConfig, methods=METHODS,
                  ml: MLModels | None = None, causal: bool = True, iq_resid: np.ndarray | None = None,
                  start_s: float = START_S) -> pd.DataFrame:
    """All requested methods on one recording -> long DataFrame (t, method, br, hr, br_conf, hr_conf, ...)."""
    sig = subbands(disp, fs, causal=causal)
    t_grid = time_grid(len(disp), fs, start_s)
    out = []
    # Median-Welch feeds almost every method (Kalman A, ML, Model B's initial
    # frequencies), so it is always computed; the other two only on request.
    tracks: dict[str, pd.DataFrame] = {}
    for spec in ["median_welch"] + [s for s in ("raw_fft", "mean_welch") if s in methods]:
        prm = FourierParams(**{**asdict(cfg.fourier), "spectrum": spec.split("_")[0]})
        tracks[spec] = fourier_track(sig, fs, prm, t_grid)

    def emit(name, df):
        d = df[["t", "br", "hr"] + [c for c in ("br_conf", "hr_conf", "reject_frac", "motion_frac") if c in df]].copy()
        d["method"] = name
        out.append(d)

    for spec in ("raw_fft", "mean_welch", "median_welch"):
        if spec in methods:
            emit(spec, tracks[spec])

    mw = tracks.get("median_welch")
    if mw is not None and any(m.endswith("kfA") or "kfA" in m for m in methods):
        w_hr = mw["hr_conf"] / cfg.conf_ref_hr
        w_br = mw["br_conf"] / cfg.conf_ref_br
        hr_a, acc_h = kalman_a(mw["hr"], w_hr, cfg.kfa_hr, (60 * CARD_BAND[0], 60 * CARD_BAND[1]))
        br_a, acc_b = kalman_a(mw["br"], w_br, cfg.kfa_br, (60 * RESP_BAND[0], 60 * RESP_BAND[1]))
        if "median_welch+kfA" in methods:
            emit("median_welch+kfA", mw.assign(hr=hr_a, br=br_a, hr_accepted=acc_h, br_accepted=acc_b))
        tracks["median_welch+kfA"] = mw.assign(hr=hr_a, br=br_a)

    # Ablation (not one of the 9 methods): the same median-Welch track with
    # segment, step and harmonic rejection all switched off, alone and with Kalman A.
    if any(m in methods for m in ABLATIONS):
        prm = replace(cfg.fourier, reject_factor=1e9, v_max=float("inf"), harmonic_tol_hz=0.0)
        nr = fourier_track(sig, fs, prm, t_grid)
        if "abl_median_welch_norej" in methods:
            emit("abl_median_welch_norej", nr)
        if "abl_median_welch_norej+kfA" in methods:
            hr_n, _ = kalman_a(nr["hr"], nr["hr_conf"] / cfg.conf_ref_hr, cfg.kfa_hr,
                               (60 * CARD_BAND[0], 60 * CARD_BAND[1]))
            br_n, _ = kalman_a(nr["br"], nr["br_conf"] / cfg.conf_ref_br, cfg.kfa_br,
                               (60 * RESP_BAND[0], 60 * RESP_BAND[1]))
            emit("abl_median_welch_norej+kfA", nr.assign(hr=hr_n, br=br_n))

    if "kfB" in methods:
        first = mw.iloc[0]   # Model B starts at the first grid time from the Fourier estimate there
        emit("kfB", kfb_track(sig, fs, cfg, t_grid, first["br"] / 60, first["hr"] / 60))

    if ml is not None and mw is not None:
        from .features import window_features

        feats = window_features(mw, sig, fs, t_grid, cfg.fourier, iq_resid)
        if "median_welch+kfA_mlR" in methods and ml.quality_hr is not None:
            p_hr = ml.quality_hr.predict_proba(feats)
            p_br = ml.quality_br.predict_proba(feats)
            hr_m, _ = kalman_a(mw["hr"], p_hr, cfg.kfa_hr_ml, (60 * CARD_BAND[0], 60 * CARD_BAND[1]))
            br_m, _ = kalman_a(mw["br"], p_br, cfg.kfa_br_ml, (60 * RESP_BAND[0], 60 * RESP_BAND[1]))
            emit("median_welch+kfA_mlR", mw.assign(hr=hr_m, br=br_m, hr_conf=p_hr, br_conf=p_br))
        if "median_welch+mlharm+kfA" in methods and ml.harmonic is not None:
            hr_pick, p_pick = ml.harmonic.pick(mw)
            w_hr = mw["hr_conf"] / cfg.conf_ref_hr
            w_br = mw["br_conf"] / cfg.conf_ref_br
            hr_h, _ = kalman_a(hr_pick, w_hr, cfg.kfa_hr, (60 * CARD_BAND[0], 60 * CARD_BAND[1]))
            br_h, _ = kalman_a(mw["br"], w_br, cfg.kfa_br, (60 * RESP_BAND[0], 60 * RESP_BAND[1]))
            emit("median_welch+mlharm+kfA", mw.assign(hr=hr_h, br=br_h))
        if ml.cnn is not None and ({"cnn", "cnn+kfA"} & set(methods)):
            hr_c = ml.cnn.predict_stream(sig, fs, t_grid)
            if "cnn" in methods:
                emit("cnn", mw.assign(hr=hr_c))
            if "cnn+kfA" in methods:
                w = np.ones(len(hr_c))     # the CNN has no confidence output: constant R
                hr_ck, _ = kalman_a(hr_c, w, cfg.kfa_hr_cnn, (60 * CARD_BAND[0], 60 * CARD_BAND[1]))
                emit("cnn+kfA", tracks["median_welch+kfA"].assign(hr=hr_ck))

    df = pd.concat(out, ignore_index=True)
    return df[df.t >= EVAL_START_S].reset_index(drop=True) if start_s <= EVAL_START_S else df
