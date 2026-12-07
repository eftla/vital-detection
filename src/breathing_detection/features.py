"""Per-second window features for the ML models (all causal: trailing windows only).

Signal-quality features (one row per second t):

=====================  ======================================================
hr_conf, br_conf       Fourier peak-to-median power ratios (log10)
reject_frac            fraction of Welch segments rejected as motion
motion_frac            fraction of motion-flagged samples in the HR window
log_var_band           log10 variance of the 0.1–3 Hz displacement (HR window)
log_var_resp/_card     same for the respiration / cardiac sub-band
card_ratio             cardiac-band / 0.1–3 Hz variance
hf_ratio               > 3 Hz / 0.1–3 Hz variance of the raw displacement (noise, motion)
iq_resid               mean |radial residual| of the calibrated I/Q (off-circle = bad fit/motion)
peak_dominance         log10(power of best / second-best cardiac candidate)
harm_dist              distance (per min) of the chosen HR peak to the nearest 2×/3×/4× BR
n_harm_rejected        candidates discarded as BR harmonics
d_hr, d_br             |change| of the Fourier estimate since the previous second
hr_std10, br_std10     std of the Fourier estimates over the last 10 s
=====================  ======================================================
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.signal as ss

from .fourier import FourierParams

QUALITY_FEATURES = [
    "hr_conf", "br_conf", "reject_frac", "motion_frac", "log_var_band", "log_var_resp", "log_var_card",
    "card_ratio", "hf_ratio", "iq_resid", "peak_dominance", "harm_dist", "n_harm_rejected",
    "d_hr", "d_br", "hr_std10", "br_std10",
]


def _trailing_mean(x: np.ndarray, n: int) -> np.ndarray:
    """Mean of the last n samples at every sample (causal; shorter at the start)."""
    c = np.cumsum(np.r_[0.0, np.asarray(x, float)])
    idx = np.arange(1, len(x) + 1)
    return (c[idx] - c[np.maximum(idx - n, 0)]) / np.minimum(idx, n)


def window_features(track: pd.DataFrame, sig: dict[str, np.ndarray], fs: float, t_grid: np.ndarray,
                    prm: FourierParams, iq_resid: np.ndarray | None = None) -> pd.DataFrame:
    """Features for every t of `track` (a median-Welch Fourier track from stream.fourier_track)."""
    tr = track.set_index("t").loc[t_grid]
    n = int(prm.hr_win_s * fs)
    end = np.floor(t_grid * fs + 1e-9).astype(int)     # index of the last sample <= t

    def tvar(x):  # trailing variance over the HR window, sampled at each t
        m1, m2 = _trailing_mean(x, n), _trailing_mean(np.asarray(x) ** 2, n)
        return np.maximum(m2 - m1**2, 1e-12)[end]

    v_band, v_resp, v_card = tvar(sig["band"]), tvar(sig["resp"]), tvar(sig["card"])
    hp = ss.sosfilt(ss.butter(4, 3.0, "highpass", fs=fs, output="sos"), sig["disp"] - sig["disp"][0])
    v_hf = tvar(hp)
    f = pd.DataFrame(index=pd.Index(t_grid, name="t"))
    f["hr_conf"] = np.log10(tr.hr_conf.to_numpy() + 1e-3)
    f["br_conf"] = np.log10(tr.br_conf.to_numpy() + 1e-3)
    f["reject_frac"] = tr.reject_frac.to_numpy()
    f["motion_frac"] = tr.motion_frac.to_numpy()
    f["log_var_band"], f["log_var_resp"], f["log_var_card"] = np.log10(v_band), np.log10(v_resp), np.log10(v_card)
    f["card_ratio"] = v_card / v_band
    f["hf_ratio"] = v_hf / v_band
    if iq_resid is not None:
        f["iq_resid"] = _trailing_mean(np.abs(iq_resid), n)[np.minimum(end, len(iq_resid) - 1)]
    else:
        f["iq_resid"] = np.nan
    p0, p1 = tr.cand_p0.to_numpy(), tr.cand_p1.to_numpy()
    f["peak_dominance"] = np.log10((p0 + 1e-30) / (np.nan_to_num(p1, nan=1e-30) + 1e-30))
    br, hr = tr.br.to_numpy(), tr.hr.to_numpy()
    f["harm_dist"] = np.min(np.abs(hr[:, None] - br[:, None] * np.array([2, 3, 4])[None, :]), axis=1)
    f["n_harm_rejected"] = tr.n_harm_rejected.to_numpy()
    f["d_hr"] = np.abs(np.diff(hr, prepend=hr[0]))
    f["d_br"] = np.abs(np.diff(br, prepend=br[0]))
    f["hr_std10"] = pd.Series(hr).rolling(10, min_periods=1).std().fillna(0).to_numpy()
    f["br_std10"] = pd.Series(br).rolling(10, min_periods=1).std().fillna(0).to_numpy()
    return f.reset_index(drop=True)[QUALITY_FEATURES]


def candidate_features(track: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Long table (one row per second x candidate) for the harmonic picker.

    Columns: t, cand (rank 0..k-1), f (per min), rel_logp (log10 power relative
    to the strongest candidate), d2/d3/d4 (distance to 2/3/4 x BR), d_hist
    (distance to the median Fourier HR of the previous 10 s - causal), br,
    hr_conf, valid (candidate exists).
    """
    tr = track.reset_index(drop=True)
    hist = tr.hr.shift(1).rolling(10, min_periods=1).median().bfill().to_numpy()
    rows = []
    p0 = tr.cand_p0.to_numpy()
    for j in range(k):
        fj = tr[f"cand_f{j}"].to_numpy()
        pj = tr[f"cand_p{j}"].to_numpy()
        rows.append(pd.DataFrame({
            "t": tr.t.to_numpy(), "cand": j, "f": fj,
            "rel_logp": np.log10((pj + 1e-30) / (p0 + 1e-30)),
            "d2": np.abs(fj - 2 * tr.br.to_numpy()), "d3": np.abs(fj - 3 * tr.br.to_numpy()),
            "d4": np.abs(fj - 4 * tr.br.to_numpy()), "d_hist": np.abs(fj - hist),
            "br": tr.br.to_numpy(), "hr_conf": np.log10(tr.hr_conf.to_numpy() + 1e-3),
            "valid": np.isfinite(fj),
        }))
    return pd.concat(rows, ignore_index=True)


CANDIDATE_FEATURES = ["cand", "f", "rel_logp", "d2", "d3", "d4", "d_hist", "br", "hr_conf"]
