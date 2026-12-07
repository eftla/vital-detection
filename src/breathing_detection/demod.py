"""I/Q calibration (ellipse/circle fit) and arctangent demodulation.

Physics in one paragraph
------------------------
A CW radar at wavelength λ sees the chest at distance d(t). The baseband signal
is ideally ``I + jQ = A·exp(j·4π·d(t)/λ) + DC``: as the chest moves by λ/2
(~6.2 mm) the I/Q point goes once around a circle. Real receivers add

* a **DC offset** (static reflections, mixer leakage) that moves the circle's
  centre away from the origin, and
* **I/Q imbalance** (gain and phase mismatch between the channels) that squashes
  the circle into a tilted ellipse.

If we fit that ellipse, we can map it back to the unit circle centred on the
origin, take the angle of each sample, unwrap it, and convert phase to
displacement with ``d = λ·φ / (4π)``.

Causality
---------
The fit uses only the first ``calib_s`` seconds of a recording (a calibration
segment, like a device would do after being switched on). After that every
sample is processed with causal operations only: a causal anti-alias filter,
decimation, a fixed affine map, ``angle`` and a cumulative unwrap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.signal as ss

from .config import CALIB_S, FS, WAVELENGTH_MM


# ---------------------------------------------------------------------------
# Conic fitting
# ---------------------------------------------------------------------------
def fit_ellipse_direct(x: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    """Direct least-squares ellipse fit (Fitzgibbon 1999, Halir & Flusser 1998 form).

    Returns conic coefficients ``[a, b, c, d, e, f]`` of
    ``a x² + b xy + c y² + d x + e y + f = 0`` constrained to be an ellipse
    (``4ac - b² = 1``), or None if the fit is degenerate.
    """
    # Normalise for numerical stability.
    mx, my = x.mean(), y.mean()
    s = np.sqrt(np.mean((x - mx) ** 2 + (y - my) ** 2)) + 1e-12
    xn, yn = (x - mx) / s, (y - my) / s

    d1 = np.c_[xn**2, xn * yn, yn**2]           # quadratic part
    d2 = np.c_[xn, yn, np.ones_like(xn)]        # linear part
    s1, s2, s3 = d1.T @ d1, d1.T @ d2, d2.T @ d2
    try:
        t = -np.linalg.solve(s3, s2.T)
    except np.linalg.LinAlgError:
        return None
    m = s1 + s2 @ t
    c1_inv = np.array([[0, 0, 0.5], [0, -1, 0], [0.5, 0, 0]])
    m = c1_inv @ m
    evals, evecs = np.linalg.eig(m)
    evecs = np.real(evecs)
    cond = 4 * evecs[0] * evecs[2] - evecs[1] ** 2
    idx = np.flatnonzero(cond > 0)
    if idx.size == 0:
        return None
    a1 = evecs[:, idx[0]]
    a2 = t @ a1
    an = np.r_[a1, a2]  # conic in normalised coordinates

    # Undo the normalisation: substitute xn = (x-mx)/s, yn = (y-my)/s.
    A, B, Cc, D, E, F = an
    a = A / s**2
    b = B / s**2
    c = Cc / s**2
    d = -2 * A * mx / s**2 - B * my / s**2 + D / s
    e = -2 * Cc * my / s**2 - B * mx / s**2 + E / s
    f = (A * mx**2 + B * mx * my + Cc * my**2) / s**2 - (D * mx + E * my) / s + F
    return np.array([a, b, c, d, e, f])


def conic_to_geometry(coef: np.ndarray) -> tuple[float, float, float, float, float] | None:
    """Ellipse conic -> (xc, yc, semi_axis_1, semi_axis_2, angle)."""
    a, b, c, d, e, f = coef
    den = b * b - 4 * a * c
    if den >= 0:
        return None
    xc = (2 * c * d - b * e) / den
    yc = (2 * a * e - b * d) / den
    # Value of the conic at the centre gives the scale.
    f0 = a * xc**2 + b * xc * yc + c * yc**2 + d * xc + e * yc + f
    mat = np.array([[a, b / 2], [b / 2, c]])
    evals, evecs = np.linalg.eigh(mat)
    if np.any(evals * (-f0) <= 0):
        return None
    axes = np.sqrt(-f0 / evals)
    angle = float(np.arctan2(evecs[1, 0], evecs[0, 0]))
    return float(xc), float(yc), float(axes[0]), float(axes[1]), angle


def fit_circle(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Algebraic (Kasa) circle fit -> (xc, yc, r)."""
    a = np.c_[2 * x, 2 * y, np.ones_like(x)]
    b = x**2 + y**2
    (xc, yc, k), *_ = np.linalg.lstsq(a, b, rcond=None)
    return float(xc), float(yc), float(np.sqrt(max(k + xc**2 + yc**2, 1e-12)))


# ---------------------------------------------------------------------------
# Calibration = affine map that sends the fitted ellipse to the unit circle
# ---------------------------------------------------------------------------
@dataclass
class Calibration:
    center: np.ndarray        # (2,) ellipse centre in raw I/Q units
    transform: np.ndarray     # (2, 2) maps centred raw I/Q -> unit circle
    method: str               # "ellipse" or "circle"
    radius: float             # mean radius (raw units) - for reference only
    fit_residual: float       # RMS relative radial residual on the calibration data

    def apply(self, i: np.ndarray, q: np.ndarray) -> np.ndarray:
        """Return calibrated complex baseband (ideally on the unit circle)."""
        v = np.vstack([i - self.center[0], q - self.center[1]])
        w = self.transform @ v
        return w[0] + 1j * w[1]


def calibrate(i: np.ndarray, q: np.ndarray, max_axis_ratio: float = 3.0) -> Calibration:
    """Fit an ellipse to a calibration segment of I/Q; fall back to a circle.

    The ellipse is rejected (-> circle fit) if it is degenerate, its axis ratio
    is implausible for a real receiver's imbalance, or it fits worse than a circle.
    """
    xc, yc, r = fit_circle(i, q)
    circ = Calibration(np.array([xc, yc]), np.eye(2) / r, "circle", r, 0.0)
    circ.fit_residual = _radial_rms(circ, i, q)

    coef = fit_ellipse_direct(i, q)
    geo = conic_to_geometry(coef) if coef is not None else None
    if geo is None:
        return circ
    exc, eyc, a1, a2, ang = geo
    if max(a1, a2) / min(a1, a2) > max_axis_ratio:
        return circ
    # Rotate by -angle, scale each axis to 1, rotate back (keeps phase reference).
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    transform = rot @ np.diag([1 / a1, 1 / a2]) @ rot.T
    ell = Calibration(np.array([exc, eyc]), transform, "ellipse", float(np.sqrt(a1 * a2)), 0.0)
    ell.fit_residual = _radial_rms(ell, i, q)
    return ell if ell.fit_residual <= circ.fit_residual else circ


def _radial_rms(cal: Calibration, i: np.ndarray, q: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.abs(cal.apply(i, q)) - 1.0) ** 2)))


# ---------------------------------------------------------------------------
# Demodulation
# ---------------------------------------------------------------------------
def phase_to_displacement_mm(phi: np.ndarray) -> np.ndarray:
    """d = λ·φ / (4π), in millimetres."""
    return WAVELENGTH_MM * phi / (4 * np.pi)


def decimate_causal(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Causal anti-alias low-pass (Butterworth, order 6, 0.6·Nyquist_out) + decimation.

    The filter starts in its steady state for the first sample (``sosfilt_zi``
    scaled by x[0]); starting from zero would turn the large I/Q DC offset into
    a big start-up transient. Using x[0] keeps it causal.
    """
    factor = int(round(fs_in / fs_out))
    assert abs(fs_in / factor - fs_out) < 1e-9, "fs_in must be an integer multiple of fs_out"
    sos = ss.butter(6, 0.6 * fs_out / 2, fs=fs_in, output="sos")
    y, _ = ss.sosfilt(sos, x, zi=ss.sosfilt_zi(sos) * x[0])
    return y[::factor]


@dataclass
class Demodulated:
    fs: float
    disp: np.ndarray          # chest displacement (mm), causal
    iq: np.ndarray            # calibrated complex baseband
    iq_resid: np.ndarray      # |iq| - 1 (relative radial residual)
    calibration: Calibration  # the initial calibration
    recal_times: list[float]  # times (s) at which a new calibration took effect


def demodulate(i_raw: np.ndarray, q_raw: np.ndarray, fs_in: float, fs_out: float = FS,
               calib_s: float = CALIB_S, recalibrate: bool = True, block_s: float = 10.0,
               window_s: float = 20.0, resid_thresh: float = 0.25) -> Demodulated:
    """Raw radar I/Q -> calibrated I/Q -> unwrapped phase -> displacement (mm).

    Causal re-calibration (``recalibrate=True``): the scene can change during a
    recording (e.g. the tilt table moves), which shifts the DC offset so the
    initial ellipse no longer fits. At every block boundary b (every
    ``block_s`` s) we look at the *trailing* ``window_s`` seconds [b - window, b).
    If their median radial residual exceeds ``resid_thresh``, a new ellipse is
    fitted to that trailing window and used from b on. The phase is offset so it
    continues smoothly across the switch. Only samples before b are used to
    decide and fit, so the result stays causal.
    """
    i = decimate_causal(np.asarray(i_raw, float), fs_in, fs_out)
    q = decimate_causal(np.asarray(q_raw, float), fs_in, fs_out)
    # Skip the first 0.5 s (filter start-up transient) inside the calibration segment.
    n0, n1 = int(0.5 * fs_out), int(calib_s * fs_out)
    cal0 = cal = calibrate(i[n0:n1], q[n0:n1])

    n = len(i)
    z = np.empty(n, complex)
    phi = np.empty(n)
    recal_times: list[float] = []
    block, win = int(block_s * fs_out), int(window_s * fs_out)
    start = 0
    bounds = list(range(n1, n, block)) if recalibrate else []
    for b in bounds + [n]:
        if b <= start:
            continue
        zz = cal.apply(i[start:b], q[start:b])
        ph = np.unwrap(np.angle(zz))
        if start > 0:
            # Continue the phase from the previous block: the first sample of this
            # block is the previous phase plus the (wrapped) angular step between
            # them. With an unchanged calibration this equals ordinary unwrapping.
            ph += phi[start - 1] + np.angle(zz[0] * np.conj(z[start - 1])) - ph[0]
        z[start:b], phi[start:b] = zz, ph
        start = b
        if b >= n:
            break
        lo = max(0, b - win)
        resid = np.median(np.abs(np.abs(cal.apply(i[lo:b], q[lo:b])) - 1.0))
        if resid > resid_thresh:
            new = calibrate(i[lo:b], q[lo:b])
            if new.fit_residual < resid:
                cal = new
                recal_times.append(b / fs_out)
    return Demodulated(fs_out, phase_to_displacement_mm(phi), z, np.abs(z) - 1.0, cal0, recal_times)
