"""Ground-truth heart rate (ECG) and breathing rate (thoracic impedance).

Both references are put on the same 1 s grid as the estimates, ``t = 0, 1, 2, … s``.

Heart rate
----------
1. Both ECG leads are downsampled to 500 Hz and R-peaks are found with
   ``neurokit2`` (``ecg_clean`` + ``ecg_peaks`` with artefact correction).
2. The lead whose RR series is more plausible (more RR intervals in
   0.33–1.5 s, smaller successive differences) is used.
3. Instantaneous HR = 60 / RR over each interval. RR intervals outside
   0.33–1.5 s or deviating > 25 % from the local median (11 beats) are treated
   as detection errors and marked invalid (not used, filled by the smoothing).
4. HR is interpolated to 4 Hz and averaged over a centred **8 s** window
   (removing respiratory sinus arrhythmia, which is "real" but not what a rate
   estimator measures), then sampled at integer seconds. Where there is no beat
   for > 3 s (ECG gap), HR is NaN.

Breathing rate
--------------
1. Z0 (100 Hz) is band-passed 0.05–0.7 Hz (4th order, zero-phase; the
   reference may look ahead – it is the truth, not an estimator).
2. Inspirations are local maxima at least 1.4 s apart (≤ 42 brpm) whose
   prominence exceeds 25 % of the local breathing amplitude (5th–95th
   percentile range within ±15 s). This rejects the cardiac ripples riding on
   Z0 during expiratory pauses, which otherwise double the count.
3. Instantaneous BR = 60 / breath interval, interpolated and averaged over a
   centred **15 s** window.
4. Breath-holds: if two breaths are > 20 s apart, or the interval overlaps a
   marked apnea or Valsalva interval (the breath is held during the strain),
   BR is undefined (NaN) between them. Gaps of 10–20 s do occur as genuine
   slow, irregular breathing (e.g. GDN0003, GDN0009 breathe at ~6 brpm with
   long expiratory pauses) and are kept. Those seconds
   are excluded from BR scoring but kept for HR.

The centred windows mean the reference at time t uses data after t. That is
fine for the reference. The *estimators* are causal, so their inherent lag
counts as error, which is the honest number for a live monitor.
"""

from __future__ import annotations

import warnings

import numpy as np
import scipy.signal as ss

HR_SMOOTH_S = 8.0
BR_SMOOTH_S = 15.0
APNEA_GAP_S = 20.0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _fill_nan(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linear-interpolate NaNs (for filtering); return filled signal and NaN mask."""
    x = np.asarray(x, float).copy()
    bad = ~np.isfinite(x)
    if bad.any() and (~bad).any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    elif bad.all():
        x[:] = 0.0
    return x, bad


def _centered_mean(t_grid: np.ndarray, values: np.ndarray, width_s: float, step: float) -> np.ndarray:
    """NaN-aware centred moving average on a uniform grid."""
    n = max(1, int(round(width_s / step)))
    v = np.where(np.isfinite(values), values, 0.0)
    w = np.isfinite(values).astype(float)
    k = np.ones(n)
    num = np.convolve(v, k, mode="same")
    den = np.convolve(w, k, mode="same")
    out = np.full_like(values, np.nan, dtype=float)
    ok = den >= 0.5 * n
    out[ok] = num[ok] / den[ok]
    return out


def events_to_seconds(events, n_sec: int) -> np.ndarray:
    """Boolean mask on the 1 s grid that is True inside any (start, end) interval."""
    mask = np.zeros(n_sec, bool)
    t = np.arange(n_sec)
    for s, e in events:
        mask |= (t >= s) & (t <= e)
    return mask


def rate_on_grid(event_times: np.ndarray, duration: float, smooth_s: float,
                 max_gap_s: float, invalid=None, valid: np.ndarray | None = None) -> np.ndarray:
    """Event times (beats or breaths) -> smoothed rate per minute on the 1 s grid.

    ``invalid`` is an optional list of (start, end) intervals where the rate is
    undefined (e.g. marked breath-holds); intervals overlapping them are dropped.
    ``valid`` optionally marks each inter-event interval as usable (len = n_events - 1).
    """
    n_sec = int(np.floor(duration)) + 1
    out = np.full(n_sec, np.nan)
    if len(event_times) < 3:
        return out
    t_ev = np.asarray(event_times, float)
    ibi = np.diff(t_ev)
    inst = 60.0 / ibi
    ok = ibi <= max_gap_s
    if valid is not None:
        ok &= np.asarray(valid, bool)
    if invalid:
        for s, e in invalid:
            ok &= ~((t_ev[1:] > s) & (t_ev[:-1] < e))
    # 4 Hz grid; each interval's rate holds from the previous event to this one.
    step = 0.25
    g = np.arange(0, duration + step, step)
    idx = np.searchsorted(t_ev, g, side="right")        # interval index for each grid point
    rate = np.full(len(g), np.nan)
    inside = (idx >= 1) & (idx < len(t_ev))
    j = idx[inside] - 1
    good = ok[j]
    tmp = np.full(j.shape, np.nan)
    tmp[good] = inst[j[good]]
    rate[inside] = tmp
    sm = _centered_mean(g, rate, smooth_s, step)
    # also undefined where the raw rate is undefined (keeps gaps sharp)
    sm[~np.isfinite(rate)] = np.nan
    sec_idx = np.round(np.arange(n_sec) / step).astype(int)
    sec_idx = np.clip(sec_idx, 0, len(g) - 1)
    out[:] = sm[sec_idx]
    return out


# ---------------------------------------------------------------------------
# heart rate from ECG
# ---------------------------------------------------------------------------
def _rr_quality(rpeaks_s: np.ndarray) -> float:
    if len(rpeaks_s) < 10:
        return -np.inf
    rr = np.diff(rpeaks_s)
    plausible = np.mean((rr > 0.33) & (rr < 1.5))
    jitter = np.median(np.abs(np.diff(rr))) / np.median(rr)
    return float(plausible - jitter)


def detect_rpeaks(ecg: np.ndarray, fs: float, fs_work: float = 500.0) -> np.ndarray:
    """R-peak times (s) of one ECG lead using neurokit2."""
    import neurokit2 as nk

    x, bad = _fill_nan(ecg)
    factor = int(round(fs / fs_work))
    x = ss.decimate(x, factor, ftype="fir", zero_phase=True) if factor > 1 else x
    bad = bad[::factor] if factor > 1 else bad
    fsw = fs / factor
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clean = nk.ecg_clean(x, sampling_rate=fsw, method="neurokit")
        _, info = nk.ecg_peaks(clean, sampling_rate=fsw, method="neurokit", correct_artifacts=True)
    peaks = np.asarray(info["ECG_R_Peaks"], int)
    # drop peaks inside / next to NaN gaps (the filled signal there is fake)
    if bad.any():
        near_bad = np.convolve(bad.astype(float), np.ones(int(0.5 * fsw)), mode="same") > 0
        peaks = peaks[~near_bad[peaks]]
    return peaks / fsw


def valid_rr(rpeaks_s: np.ndarray, tol: float = 0.25) -> np.ndarray:
    """Mask of plausible RR intervals: 0.33-1.5 s and within ``tol`` of the local median (11 beats).

    Implausible intervals (a missed beat makes one ~2x too long, a false
    detection splits one in two) are marked invalid rather than deleting beats:
    deleting a beat would merge two intervals into one long, wrong interval.
    """
    rr = np.diff(np.asarray(rpeaks_s, float))
    if len(rr) < 5:
        return (rr > 0.33) & (rr < 1.5)
    med = ss.medfilt(rr, 11) if len(rr) >= 11 else np.full_like(rr, np.median(rr))
    return (rr > 0.33) & (rr < 1.5) & (np.abs(rr - med) <= tol * med)


def hr_reference(ecg1: np.ndarray, ecg2: np.ndarray, fs: float, duration: float):
    """Return (hr_1s, rpeaks_s, lead_used)."""
    cands = []
    for name, lead in (("ecg1", ecg1), ("ecg2", ecg2)):
        rp = detect_rpeaks(lead, fs)
        cands.append((_rr_quality(rp), name, rp))
    q, lead, rp = max(cands, key=lambda c: c[0])
    hr = rate_on_grid(rp, duration, HR_SMOOTH_S, max_gap_s=3.0, valid=valid_rr(rp))
    return hr, rp, lead


# ---------------------------------------------------------------------------
# breathing rate from thoracic impedance
# ---------------------------------------------------------------------------
def detect_breaths(z0: np.ndarray, fs: float, rel_prominence: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Inspiration times (s) from Z0; also returns the band-passed signal.

    Z0 also carries small cardiac pulsations (~1 Hz). During long expiratory
    pauses they form local maxima that a naive peak picker counts as breaths,
    which doubles BR. Two defences:

    * a 4th-order 0.05-0.7 Hz band-pass (zero-phase), and
    * a prominence threshold relative to the *local breathing amplitude*: the
      5th-95th percentile range of the signal within +-15 s.
    """
    x, _ = _fill_nan(z0)
    sos = ss.butter(4, [0.05, 0.7], btype="band", fs=fs, output="sos")
    y = ss.sosfiltfilt(sos, x - np.median(x))
    pk, props = ss.find_peaks(y, distance=int(1.4 * fs), prominence=0)
    if len(pk) < 3:
        return pk / fs, y
    # local amplitude on a coarse 1 s grid, then looked up at each peak
    half = int(15 * fs)
    centers = np.arange(0, len(y), int(fs))
    amp = np.array([np.subtract(*np.percentile(y[max(0, c - half):c + half], [95, 5])) for c in centers])
    loc_amp = amp[np.minimum(pk // int(fs), len(amp) - 1)]
    keep = props["prominences"] >= rel_prominence * loc_amp
    return pk[keep] / fs, y


def br_reference(z0: np.ndarray, fs: float, duration: float, apnea_events=()):
    """Return (br_1s, breath_times_s)."""
    breaths, _ = detect_breaths(z0, fs)
    br = rate_on_grid(breaths, duration, BR_SMOOTH_S, max_gap_s=APNEA_GAP_S, invalid=list(apnea_events))
    return br, breaths
