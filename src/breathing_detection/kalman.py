"""Method 2: Kalman filters.

Two very different uses of the same tool:

**Model A – rate tracker (after the Fourier step).**
Its input is *one number per second*, e.g. "HR ≈ 72.4 bpm (confidence 8.1)".
State = [rate, rate-of-change], nearly-constant-velocity dynamics. It does not
touch the waveform: it smooths a series of estimates and, above all, rejects
implausible ones. A heart cannot go from 70 to 140 bpm in one second, so if the
spectral peak suddenly jumps to a breathing harmonic, the innovation is huge
compared to its predicted spread and the measurement is ignored (gated).
Low-confidence measurements get a large measurement noise R, so the filter
mostly coasts on its prediction during motion.

**Model B – signal-level oscillator EKF (replaces the Fourier step).**
Its input is *every displacement sample*. State =
[φ_resp, f_resp, A_resp, b2s, b2c, b3s, b3c, φ_card, f_card, A_card, drift];
the measurement model is

    resp(t) = A_resp·sin φ_resp + b2s·sin 2φ_resp + b2c·cos 2φ_resp
    card(t) = A_card·sin φ_card + b3s·sin 3φ_resp + b3c·cos 3φ_resp
    z(t)    = resp + card + drift                     ("joint" mode), or
    z(t)    = [resp-band signal, cardiac-band signal]  ("split" mode)

(the 3rd breathing harmonic sits in the cardiac band and is modelled there,
phase-locked to the respiration oscillator)

with phases advancing at 2π·f per second and f, A random walks. Because the
model is nonlinear (sin of a state) we linearise it every sample (Extended
Kalman Filter). It outputs *instantaneous frequencies* and *denoised component
waveforms* – it estimates the oscillation itself, not a rate derived from a
spectrum.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CARD_BAND, RESP_BAND


# ===========================================================================
# Model A
# ===========================================================================
@dataclass
class RateKFParams:
    q: float = 0.5          # process noise: spectral density of rate acceleration ((per min)²/s³)
    r0: float = 4.0         # measurement variance (per min)² at weight 1
    gate: float = 3.0       # reject measurements beyond gate·σ of the prediction
    rho: float = 0.9        # velocity damping per step (keeps coasting from running away)
    max_reject: int = 10    # after this many consecutive rejections: re-initialise
    p0: float = 100.0       # initial rate variance


class RateKalman:
    """[rate, rate-of-change] tracker with confidence-scaled R and innovation gating."""

    def __init__(self, prm: RateKFParams, lo: float, hi: float, dt: float = 1.0):
        self.prm, self.lo, self.hi, self.dt = prm, lo, hi, dt
        self.F = np.array([[1.0, dt], [0.0, prm.rho]])
        # discrete white-acceleration noise
        self.Q = prm.q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
        self.H = np.array([[1.0, 0.0]])
        self.x: np.ndarray | None = None
        self.P = np.diag([prm.p0, 1.0])
        self.n_reject = 0
        self.recent: list[float] = []

    def step(self, z: float, weight: float = 1.0) -> tuple[float, bool]:
        """Advance one step with measurement z (NaN = none). Returns (rate, accepted)."""
        if np.isfinite(z):
            self.recent = (self.recent + [z])[-self.prm.max_reject:]
        if self.x is None:
            if not np.isfinite(z):
                return np.nan, False
            self.x = np.array([z, 0.0])
            return float(z), True

        # predict
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        accepted = False
        if np.isfinite(z) and weight > 0:
            R = self.prm.r0 / max(weight, 1e-3)
            y = z - self.x[0]
            S = self.P[0, 0] + R
            if y * y <= self.prm.gate**2 * S:
                K = self.P[:, 0] / S
                self.x = self.x + K * y
                self.P = self.P - np.outer(K, self.H @ self.P)
                self.n_reject = 0
                accepted = True
            else:
                self.n_reject += 1
                if self.n_reject >= self.prm.max_reject:
                    # we have disagreed with the data for a while: trust the data again
                    self.x = np.array([float(np.median(self.recent)), 0.0])
                    self.P = np.diag([self.prm.r0, 1.0])
                    self.n_reject = 0
        self.x[0] = float(np.clip(self.x[0], self.lo, self.hi))
        return float(self.x[0]), accepted


def run_rate_kalman(z: np.ndarray, w: np.ndarray, prm: RateKFParams, lo: float, hi: float):
    """Filter a whole series. Returns (rates, accepted_mask)."""
    kf = RateKalman(prm, lo, hi)
    out = np.empty(len(z))
    acc = np.zeros(len(z), bool)
    for k in range(len(z)):
        out[k], acc[k] = kf.step(float(z[k]), float(w[k]))
    return out, acc


# ===========================================================================
# Model B
# ===========================================================================
@dataclass
class OscEKFParams:
    mode: str = "joint"        # "joint" (1 measurement) or "split" (2: resp- and cardiac-band)
    harmonic: bool = True      # model the 2nd respiration harmonic (resp channel)
    harmonic3: bool = True     # model the 3rd respiration harmonic (cardiac channel)
    q_phase: float = 1e-3      # rad²/s   phase diffusion
    q_fr: float = 1e-4         # Hz²/s    respiration frequency random walk
    q_fc: float = 1e-3         # Hz²/s    cardiac frequency random walk
    q_ar: float = 0.5          # mm²/s    respiration amplitude random walk
    q_ac: float = 1e-3         # mm²/s    cardiac amplitude random walk
    q_drift: float = 1e-2      # mm²/s
    r_resp: float = 0.05       # mm²      measurement noise (resp / joint channel)
    r_card: float = 1e-3       # mm²      measurement noise (cardiac channel, split mode)
    gate: float = 4.0          # skip the update if the normalised innovation exceeds gate² (0 = off)


# state layout
(IDX_PR, IDX_FR, IDX_AR, IDX_B2S, IDX_B2C, IDX_B3S, IDX_B3C,
 IDX_PC, IDX_FC, IDX_AC, IDX_D) = range(11)
NX = 11


class OscillatorEKF:
    """Extended Kalman filter for a respiration + cardiac oscillator model.

    Measurement model (split mode):
        resp channel = A_r sin φ_r + b2s sin 2φ_r + b2c cos 2φ_r + drift
        card channel = A_c sin φ_c + b3s sin 3φ_r + b3c cos 3φ_r
    The 3rd breathing harmonic usually falls into the cardiac band (e.g. 18 brpm
    -> 54 per min) and can be several times stronger than the heartbeat. Without
    a term that explains it, the cardiac oscillator locks onto it; modelling it
    as phase-locked to the respiration oscillator removes that trap.
    In joint mode all terms add up to a single measurement.
    """

    def __init__(self, prm: OscEKFParams, fs: float, f_resp0: float, f_card0: float,
                 a_resp0: float = 3.0, a_card0: float = 0.2, ph_resp0: float = 0.0, ph_card0: float = 0.0,
                 phase_known: bool = False):
        self.prm, self.dt = prm, 1.0 / fs
        dt = self.dt
        self.x = np.zeros(NX)
        self.x[IDX_FR], self.x[IDX_FC] = f_resp0, f_card0
        self.x[IDX_AR], self.x[IDX_AC] = a_resp0, a_card0
        self.x[IDX_PR], self.x[IDX_PC] = ph_resp0, ph_card0
        # With a known initial phase (fitted on the samples before the start) the
        # filter starts locked; with an unknown phase (variance pi^2) the first
        # large phase corrections leak into the frequency state and can knock
        # it onto a sub-harmonic.
        pv = 0.1 if phase_known else np.pi**2
        h2 = 0.1 * a_resp0**2 if prm.harmonic else 0.0
        h3 = 0.1 * a_resp0**2 if prm.harmonic3 else 0.0
        self.P = np.diag([pv, 0.02**2, (0.3 * a_resp0) ** 2, h2, h2, h3, h3,
                          pv, 0.05**2, (0.3 * a_card0) ** 2, 0.1])
        self.F = np.eye(NX)
        self.F[IDX_PR, IDX_FR] = 2 * np.pi * dt
        self.F[IDX_PC, IDX_FC] = 2 * np.pi * dt
        q2 = prm.q_ar * 0.1 if prm.harmonic else 0.0
        q3 = prm.q_ar * 0.1 if prm.harmonic3 else 0.0
        self.Q = np.diag([prm.q_phase, prm.q_fr, prm.q_ar, q2, q2, q3, q3,
                          prm.q_phase, prm.q_fc, prm.q_ac, prm.q_drift]) * dt
        self.R = (np.diag([prm.r_resp, prm.r_card]) if prm.mode == "split" else np.array([[prm.r_resp]]))
        self.I = np.eye(NX)
        self.rejected = False

    def _terms(self):
        x = self.x
        pr, pc = x[IDX_PR], x[IDX_PC]
        s1, c1, s2, c2, s3, c3 = np.sin(pr), np.cos(pr), np.sin(2 * pr), np.cos(2 * pr), np.sin(3 * pr), np.cos(3 * pr)
        sc, cc = np.sin(pc), np.cos(pc)
        resp = x[IDX_AR] * s1 + x[IDX_B2S] * s2 + x[IDX_B2C] * c2
        harm3 = x[IDX_B3S] * s3 + x[IDX_B3C] * c3
        card = x[IDX_AC] * sc
        return resp, harm3, card, (s1, c1, s2, c2, s3, c3, sc, cc)

    def components(self) -> tuple[float, float]:
        """(respiration waveform incl. harmonics, cardiac waveform) in mm."""
        resp, harm3, card, _ = self._terms()
        return float(resp + harm3), float(card)

    def step(self, z: np.ndarray, skip_update: bool = False) -> None:
        """One predict + update with measurement z (shape (2,) split or (1,) joint).

        skip_update=True only predicts (used while motion is flagged).
        """
        x = self.x
        # ---- predict
        x[IDX_PR] += 2 * np.pi * x[IDX_FR] * self.dt
        x[IDX_PC] += 2 * np.pi * x[IDX_FC] * self.dt
        P = self.F @ self.P @ self.F.T + self.Q
        self.rejected = skip_update
        if not skip_update:
            # ---- linearised measurement
            resp, harm3, card, (s1, c1, s2, c2, s3, c3, sc, cc) = self._terms()
            h_resp = np.zeros(NX)
            h_resp[IDX_PR] = x[IDX_AR] * c1 + 2 * x[IDX_B2S] * c2 - 2 * x[IDX_B2C] * s2
            h_resp[IDX_AR], h_resp[IDX_B2S], h_resp[IDX_B2C], h_resp[IDX_D] = s1, s2, c2, 1.0
            h_card = np.zeros(NX)
            h_card[IDX_PR] = 3 * x[IDX_B3S] * c3 - 3 * x[IDX_B3C] * s3
            h_card[IDX_B3S], h_card[IDX_B3C] = s3, c3
            h_card[IDX_PC], h_card[IDX_AC] = x[IDX_AC] * cc, sc
            if self.prm.mode == "split":
                H = np.vstack([h_resp, h_card])
                hx = np.array([resp + x[IDX_D], card + harm3])
            else:
                H = (h_resp + h_card)[None, :]
                hx = np.array([resp + harm3 + card + x[IDX_D]])
            # ---- update with innovation gating (motion bursts produce innovations
            # far outside the predicted spread; we then coast on the prediction)
            S = H @ P @ H.T + self.R
            S_inv = np.linalg.inv(S)
            y = z - hx
            self.rejected = bool(self.prm.gate > 0 and y @ S_inv @ y > self.prm.gate**2 * len(y))
            if not self.rejected:
                K = P @ H.T @ S_inv
                x += K @ y
                P = (self.I - K @ H) @ P
                P = 0.5 * (P + P.T)
        # ---- keep the state physical
        x[IDX_FR] = np.clip(x[IDX_FR], *RESP_BAND)
        x[IDX_FC] = np.clip(x[IDX_FC], *CARD_BAND)
        x[IDX_PR] %= 2 * np.pi
        x[IDX_PC] %= 2 * np.pi
        self.x, self.P = x, P


def fit_sinusoid(x: np.ndarray, fs: float, f0: float, end: int, dur_s: float) -> tuple[float, float]:
    """Causal initialisation: least-squares fit of a·sin(2πf0 t + φ) to x[end-dur : end].

    Returns (amplitude, phase at sample `end`), with phase defined so the model
    component is amplitude·sin(phase), as in the EKF.
    """
    n = int(dur_s * fs)
    lo = max(0, end - n)
    if end - lo < 4 or not np.isfinite(f0):
        return 1.0, 0.0
    tt = (np.arange(lo, end) - end) / fs           # time relative to `end` (<= 0)
    w = 2 * np.pi * f0
    A = np.c_[np.sin(w * tt), np.cos(w * tt)]
    (a, b), *_ = np.linalg.lstsq(A, x[lo:end], rcond=None)
    # a sin(wt) + b cos(wt) = r sin(wt + phi) with r = hypot(a, b), phi = atan2(b, a)
    return float(np.hypot(a, b)), float(np.arctan2(b, a) % (2 * np.pi))


def run_oscillator_ekf(resp: np.ndarray, card: np.ndarray, band: np.ndarray, fs: float,
                       prm: OscEKFParams, f_resp0: float, f_card0: float, start: int = 0,
                       motion: np.ndarray | None = None):
    """Run Model B over a signal from sample `start` on (coasting where `motion` is True).

    Returns dict of per-sample arrays (NaN before `start`): f_resp, f_card (Hz),
    resp_hat, card_hat (mm), fc_std / fr_std (Hz, posterior std of the frequencies).
    """
    n = len(band)
    out = {k: np.full(n, np.nan) for k in ("f_resp", "f_card", "resp_hat", "card_hat", "fc_std", "fr_std")}
    a_r, ph_r = fit_sinusoid(resp, fs, f_resp0, start, max(2.0 / f_resp0, 4.0))
    a_c, ph_c = fit_sinusoid(card, fs, f_card0, start, max(3.0 / f_card0, 2.0))
    ekf = OscillatorEKF(prm, fs, f_resp0, f_card0, max(a_r, 0.1), max(a_c, 0.01), ph_r, ph_c,
                        phase_known=start > 0)
    split = prm.mode == "split"
    for k in range(start, n):
        z = np.array([resp[k], card[k]]) if split else np.array([band[k]])
        ekf.step(z, skip_update=bool(motion[k]) if motion is not None else False)
        r, c = ekf.components()
        out["f_resp"][k], out["f_card"][k] = ekf.x[IDX_FR], ekf.x[IDX_FC]
        out["resp_hat"][k], out["card_hat"][k] = r, c
        out["fc_std"][k] = np.sqrt(max(ekf.P[IDX_FC, IDX_FC], 0.0))
        out["fr_std"][k] = np.sqrt(max(ekf.P[IDX_FR, IDX_FR], 0.0))
    return out
