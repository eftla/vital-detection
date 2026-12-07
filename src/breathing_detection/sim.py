"""Synthetic CW-radar simulator for tests and notebooks.

Chest displacement = breathing (default 0.25 Hz, 5 mm) + heartbeat (1.2 Hz,
0.3 mm) + optional breathing harmonics, motion bursts, step offsets and noise.
It is pushed through a realistic I/Q model:

    I = A·cos(θ) + DC_I + n_I
    Q = g·A·sin(θ + ε) + DC_Q + n_Q,      θ = 4π·d/λ + θ0

with DC offset (DC_I, DC_Q), gain imbalance g and phase imbalance ε.
Rates may be constants or functions of time (for ramp tests); the phase is the
integral of the instantaneous frequency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import WAVELENGTH_MM

Rate = float | Callable[[np.ndarray], np.ndarray]   # per minute, constant or f(t)


def _rate_array(rate: Rate, t: np.ndarray) -> np.ndarray:
    return np.asarray(rate(t), float) if callable(rate) else np.full_like(t, float(rate))


@dataclass
class SimResult:
    fs: float
    t: np.ndarray
    disp: np.ndarray        # true displacement (mm)
    i: np.ndarray
    q: np.ndarray
    br: np.ndarray          # true BR on the 1 s grid (per minute)
    hr: np.ndarray          # true HR on the 1 s grid


def simulate(duration: float = 120.0, fs: float = 2000.0, br: Rate = 15.0, hr: Rate = 72.0,
             a_resp: float = 5.0, a_card: float = 0.3,
             resp_harmonics: dict[int, float] | None = None,
             motion_bursts: list[tuple[float, float, float]] = (),
             steps: list[tuple[float, float]] = (),
             noise_mm: float = 0.01, iq_snr_db: float = 40.0,
             dc: tuple[float, float] = (1.8, -1.1), gain_imb: float = 1.15, phase_imb_deg: float = 8.0,
             seed: int = 0) -> SimResult:
    """Simulate raw radar I/Q.

    resp_harmonics: {k: relative amplitude} of breathing harmonics (k·f_resp).
    motion_bursts:  [(t_start, duration, amplitude_mm)] aperiodic random movements.
    steps:          [(t, offset_mm)] sudden position changes.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * fs)) / fs
    fr = _rate_array(br, t) / 60.0
    fc = _rate_array(hr, t) / 60.0
    phr = 2 * np.pi * np.cumsum(fr) / fs + rng.uniform(0, 2 * np.pi)
    phc = 2 * np.pi * np.cumsum(fc) / fs + rng.uniform(0, 2 * np.pi)

    d = a_resp * np.sin(phr)
    for k, rel in (resp_harmonics or {}).items():
        d += a_resp * rel * np.sin(k * phr + rng.uniform(0, 2 * np.pi))
    d += a_card * np.sin(phc)
    d += noise_mm * rng.standard_normal(len(t))

    for t0, dur, amp in motion_bursts:
        m = (t >= t0) & (t < t0 + dur)
        n = int(m.sum())
        if n:
            # smoothed random walk -> aperiodic, broadband movement
            w = np.cumsum(rng.standard_normal(n))
            w = np.convolve(w, np.ones(int(0.1 * fs)) / int(0.1 * fs), mode="same")
            w -= np.linspace(w[0], w[-1], n)          # start and end at 0 (no extra step)
            d[m] += amp * w / (np.max(np.abs(w)) + 1e-12)
    for t0, off in steps:
        d[t >= t0] += off

    theta = 4 * np.pi * d / WAVELENGTH_MM + rng.uniform(0, 2 * np.pi)
    i = np.cos(theta) + dc[0]
    q = gain_imb * np.sin(theta + np.deg2rad(phase_imb_deg)) + dc[1]
    sigma = 10 ** (-iq_snr_db / 20)
    i += sigma * rng.standard_normal(len(t))
    q += sigma * rng.standard_normal(len(t))

    sec = np.arange(int(np.floor(duration)) + 1)
    return SimResult(fs, t, d, i, q, _rate_array(br, sec.astype(float)), _rate_array(hr, sec.astype(float)))


def simulate_displacement(duration: float = 120.0, fs: float = 50.0, **kw) -> SimResult:
    """Same model, but sampled directly at the working rate (skip the I/Q stage)."""
    r = simulate(duration=duration, fs=fs, **kw)
    return r
