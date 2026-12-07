"""Fourier methods (1–3): motion-robust spectral estimation of BR and HR.

Pipeline for one trailing analysis window (all functions below are pure; the
streaming runner in ``stream.py`` calls them once per second):

1. **Band-limiting** the displacement to 0.1–3 Hz, then splitting it into the
   respiration (0.1–0.7 Hz) and cardiac (0.8–3.0 Hz) sub-bands. Causal IIR
   filters in streaming mode, zero-phase (``filtfilt``) in offline mode.
2. The window is cut into **overlapping segments** (50 %, Hann, linear detrend).
3. **Segment rejection**: motion appears as short broadband bursts. In the
   cardiac band they raise the energy 25-50x, while the breathing-dominated
   0.1-3 Hz signal changes only ~1.6x, so motion is detected in the cardiac
   band. A sample is flagged when the trailing 1 s cardiac-band energy exceeds
   ``reject_factor`` (~3) times its median over a trailing reference span
   (120 s). Flags are extended 1 s forward in time to cover filter ringing;
   this is causal, since only the future is extended. A segment containing any
   flagged sample is dropped. Measuring energy per segment against the
   window's own median fails here: a 16 s HR window has only 3 segments, a
   2.5 s burst contaminates 2 of them, and the median is then itself
   contaminated. A second, physical detector catches sudden position changes
   (steps): the chest moves at < ~20 mm/s when breathing, so samples where the
   raw displacement changes faster than ``v_max`` (25 mm/s) are flagged too,
   held 2 s forward. If every segment of a window is rejected, the estimator
   holds its previous value with confidence 0.
4. The remaining segment periodograms are combined with the **median**
   (median-Welch). Mean-Welch and a single raw FFT are provided for comparison.
5. **Peak picking** in the sub-band only, with zero-padding and parabolic
   interpolation on the log spectrum for sub-bin accuracy.
6. **HR harmonic rejection**: cardiac candidates within ``tol`` of 2× or 3× the
   current BR are discarded; the strongest remaining peak wins.
7. **Confidence** = peak power / median power in the sub-band.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.signal as ss

from .config import BAND, CARD_BAND, RESP_BAND

NFFT = 8192  # zero-padding: 50 Hz / 8192 = 0.006 Hz per bin before interpolation


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
def _sos(band: tuple[float, float] | float, fs: float, kind: str, order: int) -> np.ndarray:
    return ss.butter(order, band, btype=kind, fs=fs, output="sos")


def filt(x: np.ndarray, sos: np.ndarray, causal: bool) -> np.ndarray:
    """Apply an SOS filter causally (sosfilt) or zero-phase (sosfiltfilt).

    In causal mode the first sample is subtracted first, so the filter starts
    from rest instead of seeing a huge step from 0 to the initial displacement.
    That uses only x[0], so it stays causal.
    """
    x = np.asarray(x, float)
    if causal:
        return ss.sosfilt(sos, x - x[0])
    return ss.sosfiltfilt(sos, x - np.mean(x))


def band_limit(x: np.ndarray, fs: float, causal: bool = True, band=BAND) -> np.ndarray:
    """High-pass 0.1 Hz + low-pass 3 Hz (4th-order Butterworth each)."""
    hp = _sos(band[0], fs, "highpass", 4)
    lp = _sos(band[1], fs, "lowpass", 4)
    x = np.asarray(x, float)
    if causal:
        return ss.sosfilt(lp, ss.sosfilt(hp, x - x[0]))
    return ss.sosfiltfilt(lp, ss.sosfiltfilt(hp, x - np.mean(x)))


V_MAX_MM_S = 25.0   # faster displacement changes are not chest motion from breathing/heartbeat


def jump_flags(x: np.ndarray, fs: float, v_max: float = V_MAX_MM_S, hold_s: float = 2.0) -> np.ndarray:
    """Causal flags where |dx/dt| > v_max (mm/s), extended hold_s forward in time."""
    v = np.abs(np.diff(np.asarray(x, float), prepend=x[0])) * fs
    flag = v > v_max
    h = int(hold_s * fs)
    if h and flag.any():
        flag = np.convolve(flag.astype(float), np.ones(h + 1))[: len(flag)] > 0
    return flag


def subbands(x: np.ndarray, fs: float, causal: bool = True) -> dict[str, np.ndarray]:
    """Return {'band': 0.1-3 Hz, 'resp': 0.1-0.7 Hz, 'card': 0.8-3 Hz, 'disp': raw x} versions of x."""
    xb = band_limit(x, fs, causal)
    if causal:
        resp = ss.sosfilt(_sos(RESP_BAND, fs, "bandpass", 3), xb)
        card = ss.sosfilt(_sos(CARD_BAND, fs, "bandpass", 3), xb)
    else:
        resp = ss.sosfiltfilt(_sos(RESP_BAND, fs, "bandpass", 3), xb)
        card = ss.sosfiltfilt(_sos(CARD_BAND, fs, "bandpass", 3), xb)
    return {"band": xb, "resp": resp, "card": card, "disp": np.asarray(x, float)}


# ---------------------------------------------------------------------------
# Spectra
# ---------------------------------------------------------------------------
@dataclass
class Spectrum:
    f: np.ndarray                 # frequency axis (Hz)
    p: np.ndarray                 # combined power spectrum
    n_seg: int = 1                # segments in the window
    n_used: int = 1               # segments kept after rejection
    seg_kept: np.ndarray = field(default_factory=lambda: np.ones(1, bool))
    seg_starts: np.ndarray = field(default_factory=lambda: np.zeros(1, int))  # sample offsets in window


def segment_starts(n: int, seg_len: int, overlap: float = 0.5) -> np.ndarray:
    """Start indices of overlapping segments, aligned to the *end* of the window.

    Aligning to the end guarantees the newest samples are always analysed.
    """
    hop = max(1, int(round(seg_len * (1 - overlap))))
    if seg_len >= n:
        return np.array([0])
    starts = np.arange(n - seg_len, -1, -hop)[::-1]
    return starts


def _periodograms(segs: np.ndarray, nfft: int) -> np.ndarray:
    segs = ss.detrend(segs, axis=-1, type="linear")
    w = np.hanning(segs.shape[-1])
    return np.abs(np.fft.rfft(segs * w, n=nfft, axis=-1)) ** 2 / np.sum(w**2)


def segment_energies(x: np.ndarray, fs: float, seg_s: float, overlap: float = 0.5) -> np.ndarray:
    """Variance of each (detrended) segment of x, segments aligned to the end of x."""
    x = np.asarray(x, float)
    seg_len = min(len(x), int(round(seg_s * fs)))
    starts = segment_starts(len(x), seg_len, overlap)
    idx = starts[:, None] + np.arange(seg_len)[None, :]
    return np.var(ss.detrend(x[idx], axis=-1), axis=-1)


def motion_mask(card: np.ndarray, fs: float, factor: float, block_s: float = 1.0,
                hold_s: float = 1.0) -> np.ndarray:
    """Causal per-sample motion flags from the cardiac-band signal (see module docstring)."""
    x = np.asarray(card, float) ** 2
    n = max(1, int(block_s * fs))
    c = np.cumsum(np.r_[0.0, x])
    idx = np.arange(1, len(x) + 1)
    e = (c[idx] - c[np.maximum(idx - n, 0)]) / np.minimum(idx, n)   # trailing mean energy
    flag = e > factor * (np.median(e) + 1e-30)
    h = int(hold_s * fs)
    if h and flag.any():  # extend each flag h samples forward (never backward)
        run = np.convolve(flag.astype(float), np.ones(h + 1))[: len(flag)]
        flag = run > 0
    return flag


def causal_motion_mask(card: np.ndarray, disp: np.ndarray, fs: float, factor: float,
                       ref_span_s: float = 120.0, v_max: float = V_MAX_MM_S) -> np.ndarray:
    """Whole-recording motion flags that are causal: the reference energy for the
    samples in second (t-1, t] is the median trailing energy over [t - ref_span, t].

    Used by Model B (skip updates while flagged) and for flagging motion in the
    dashboard. The Fourier estimator applies the same rule inside each window.
    """
    x = np.asarray(card, float) ** 2
    n = max(1, int(fs))
    c = np.cumsum(np.r_[0.0, x])
    idx = np.arange(1, len(x) + 1)
    e = (c[idx] - c[np.maximum(idx - n, 0)]) / np.minimum(idx, n)
    flag = np.zeros(len(x), bool)
    span = int(ref_span_s * fs)
    for s0 in range(0, len(x), n):
        s1 = min(len(x), s0 + n)
        ref = np.median(e[max(0, s1 - span):s1])
        flag[s0:s1] = e[s0:s1] > factor * (ref + 1e-30)
    h = int(fs)
    if flag.any():
        flag = np.convolve(flag.astype(float), np.ones(h + 1))[: len(flag)] > 0
    if np.isfinite(v_max):
        flag |= jump_flags(disp, fs, v_max)
    return flag


def welch(x: np.ndarray, fs: float, seg_s: float, combine: str = "median",
          motion: np.ndarray | None = None, overlap: float = 0.5, nfft: int = NFFT) -> Spectrum:
    """Segment-combined spectrum of one window.

    combine: 'median' (robust) or 'mean' (classic Welch).
    motion:  optional per-sample motion flags; segments containing a flag are
             dropped. If all are dropped, ``n_used`` is 0 and the spectrum is
             the median over all segments (callers should treat it as invalid).
    """
    x = np.asarray(x, float)
    seg_len = min(len(x), int(round(seg_s * fs)))
    starts = segment_starts(len(x), seg_len, overlap)
    idx = starts[:, None] + np.arange(seg_len)[None, :]
    P = _periodograms(x[idx], nfft)
    kept = np.ones(len(starts), bool)
    if motion is not None:
        kept = ~np.asarray(motion, bool)[idx].any(axis=1)
    n_used = int(kept.sum())
    Pk = P[kept] if n_used else P
    p = np.median(Pk, axis=0) if combine == "median" else np.mean(Pk, axis=0)
    f = np.fft.rfftfreq(nfft, 1 / fs)
    return Spectrum(f, p, len(starts), n_used, kept, starts)


def raw_fft(x: np.ndarray, fs: float, nfft: int = NFFT) -> Spectrum:
    """Single Hann-windowed, detrended FFT over the whole window (no averaging)."""
    x = np.asarray(x, float)
    p = _periodograms(x[None, :], max(nfft, len(x)))[0]
    return Spectrum(np.fft.rfftfreq(max(nfft, len(x)), 1 / fs), p)


# ---------------------------------------------------------------------------
# Peaks
# ---------------------------------------------------------------------------
def parabolic_peak(f: np.ndarray, p: np.ndarray, i: int) -> tuple[float, float]:
    """Refine a spectral peak at bin i by fitting a parabola to log-power at i-1, i, i+1."""
    if i <= 0 or i >= len(p) - 1:
        return float(f[i]), float(p[i])
    a, b, c = np.log(p[i - 1:i + 2] + 1e-30)
    den = a - 2 * b + c
    delta = 0.5 * (a - c) / den if den != 0 else 0.0
    delta = float(np.clip(delta, -0.5, 0.5))
    df = f[1] - f[0]
    return float(f[i] + delta * df), float(np.exp(b - 0.25 * (a - c) * delta))


def band_peaks(spec: Spectrum, band: tuple[float, float], k: int = 5) -> list[tuple[float, float]]:
    """Up to k local maxima inside `band`, strongest first, as (freq_hz, power)."""
    m = (spec.f >= band[0]) & (spec.f <= band[1])
    idx = np.flatnonzero(m)
    pb = spec.p[idx]
    loc, _ = ss.find_peaks(pb)
    if loc.size == 0:  # monotonic in band: take the max (edge)
        loc = np.array([int(np.argmax(pb))])
    order = loc[np.argsort(pb[loc])[::-1]][:k]
    return [parabolic_peak(spec.f, spec.p, int(idx[j])) for j in order]


def band_confidence(spec: Spectrum, band: tuple[float, float], peak_power: float) -> float:
    m = (spec.f >= band[0]) & (spec.f <= band[1])
    return float(peak_power / (np.median(spec.p[m]) + 1e-30))


def reject_harmonics(cands: list[tuple[float, float]], br_hz: float, tol_hz: float = 0.05,
                     harmonics: tuple[int, ...] = (2, 3)):
    """Split candidates into (kept, rejected): rejected ones lie within tol of k·BR."""
    kept, rejected = [], []
    for fc, pc in cands:
        if br_hz > 0 and any(abs(fc - h * br_hz) <= tol_hz for h in harmonics):
            rejected.append((fc, pc))
        else:
            kept.append((fc, pc))
    return kept, rejected


# ---------------------------------------------------------------------------
# One-window estimator
# ---------------------------------------------------------------------------
@dataclass
class FourierParams:
    spectrum: str = "median"     # 'median' | 'mean' | 'raw'
    br_win_s: float = 45.0
    br_seg_s: float = 20.0
    hr_win_s: float = 16.0
    hr_seg_s: float = 8.0
    reject_factor: float = 3.0
    ref_span_s: float = 120.0    # trailing span for the motion detector's reference energy
    v_max: float = V_MAX_MM_S    # step detector threshold (mm/s); inf disables
    harmonic_tol_hz: float = 0.05
    harmonics: tuple[int, ...] = (2, 3)
    k_candidates: int = 5


@dataclass
class WindowEstimate:
    br: float                      # breaths/min (NaN if every BR segment was rejected)
    hr: float                      # beats/min   (NaN if every HR segment was rejected)
    br_conf: float
    hr_conf: float
    hr_cands: list[tuple[float, float]]      # top-k cardiac peaks (Hz, power), before rejection
    hr_rejected: list[tuple[float, float]]   # candidates discarded as BR harmonics
    reject_frac: float             # fraction of HR+BR segments rejected as motion
    motion_frac: float = 0.0       # fraction of flagged samples in the HR window
    br_all: float = np.nan         # estimates ignoring rejection (fallback when nothing to hold)
    hr_all: float = np.nan
    spec_br: Spectrum | None = None
    spec_hr: Spectrum | None = None


def estimate_window(resp: np.ndarray, card: np.ndarray, fs: float, prm: FourierParams,
                    keep_spectra: bool = False, jump: np.ndarray | None = None) -> WindowEstimate:
    """BR and HR at the end of the given trailing history of the sub-band signals.

    `resp` and `card` hold up to max(br_win_s, ref_span_s) seconds ending at t.
    The analysis windows are their last br_win_s / hr_win_s seconds; the whole
    history serves as reference for the motion detector.
    """
    nb = int(round(prm.br_win_s * fs))
    nh = int(round(prm.hr_win_s * fs))
    mot = None
    if prm.spectrum == "median":
        mot = motion_mask(card, fs, prm.reject_factor)
        if jump is not None and np.isfinite(prm.v_max):
            mot = mot | np.asarray(jump, bool)
    if prm.spectrum == "raw":
        sb = raw_fft(resp[-nb:], fs)
        sh = raw_fft(card[-nh:], fs)
    else:
        sb = welch(resp[-nb:], fs, prm.br_seg_s, prm.spectrum, None if mot is None else mot[-nb:])
        sh = welch(card[-nh:], fs, prm.hr_seg_s, prm.spectrum, None if mot is None else mot[-nh:])
    # (if every segment was rejected, welch() returns the spectrum of all
    # segments; its peaks are then only used as a start-up fallback)
    br_pk = band_peaks(sb, RESP_BAND, 1)[0]
    br_hz = br_pk[0]
    cands = band_peaks(sh, CARD_BAND, prm.k_candidates)
    kept, rejected = reject_harmonics(cands, br_hz, prm.harmonic_tol_hz, prm.harmonics)
    hr_pk = kept[0] if kept else cands[0]
    n_seg = sb.n_seg + sh.n_seg
    rej = 1.0 - (sb.n_used + sh.n_used) / n_seg
    return WindowEstimate(
        br=60 * br_hz if sb.n_used else np.nan,
        hr=60 * hr_pk[0] if sh.n_used else np.nan,
        br_conf=band_confidence(sb, RESP_BAND, br_pk[1]) if sb.n_used else 0.0,
        hr_conf=band_confidence(sh, CARD_BAND, hr_pk[1]) if sh.n_used else 0.0,
        hr_cands=cands, hr_rejected=rejected, reject_frac=float(rej),
        motion_frac=float(mot[-nh:].mean()) if mot is not None else 0.0,
        br_all=60 * br_hz, hr_all=60 * hr_pk[0],
        spec_br=sb if keep_spectra else None, spec_hr=sh if keep_spectra else None,
    )


def autocorr_rate(x: np.ndarray, fs: float, band: tuple[float, float], seg_s: float) -> float:
    """Optional cross-check: averaged normalised autocorrelation estimator (rate per minute).

    The window is split into 50 %-overlapping segments; each segment's
    autocorrelation is normalised by its zero-lag value, the segments are
    averaged, and the highest peak at a lag inside the band's period range is
    taken (with parabolic refinement).
    """
    seg_len = min(len(x), int(seg_s * fs))
    starts = segment_starts(len(x), seg_len)
    acs = []
    for s0 in starts:
        seg = ss.detrend(x[s0:s0 + seg_len])
        ac = np.correlate(seg, seg, "full")[seg_len - 1:]
        acs.append(ac / (ac[0] + 1e-30))
    ac = np.mean(acs, axis=0)
    lo, hi = int(fs / band[1]), min(len(ac) - 2, int(fs / band[0]))
    if hi <= lo + 1:
        return np.nan
    i = lo + int(np.argmax(ac[lo:hi]))
    a, b, c = ac[i - 1:i + 2]
    den = a - 2 * b + c
    lag = i + (0.5 * (a - c) / den if den != 0 else 0.0)
    return 60.0 * fs / lag
