"""I/Q calibration and arctangent demodulation on simulated radar data."""

import numpy as np

from breathing_detection.demod import calibrate, conic_to_geometry, demodulate, fit_ellipse_direct
from breathing_detection.sim import simulate


def test_ellipse_fit_recovers_geometry():
    th = np.linspace(0, 1.5 * np.pi, 400)               # 270 degree arc only
    a, b, ang, xc, yc = 3.0, 2.0, 0.4, 5.0, -2.0
    x = xc + a * np.cos(th) * np.cos(ang) - b * np.sin(th) * np.sin(ang)
    y = yc + a * np.cos(th) * np.sin(ang) + b * np.sin(th) * np.cos(ang)
    g = conic_to_geometry(fit_ellipse_direct(x, y))
    assert np.allclose(g[:2], (xc, yc), atol=1e-6)
    assert np.allclose(sorted(g[2:4]), (b, a), atol=1e-6)


def test_calibration_maps_imbalanced_iq_to_unit_circle():
    r = simulate(duration=30, gain_imb=1.3, phase_imb_deg=12, iq_snr_db=60, seed=3)
    cal = calibrate(r.i[::40], r.q[::40])
    assert cal.method == "ellipse"
    assert cal.fit_residual < 0.01


def test_displacement_matches_truth():
    r = simulate(duration=60, seed=4)
    dm = demodulate(r.i, r.q, r.fs, 50.0)
    true = r.disp[::40][: len(dm.disp)]
    # compare after removing the (arbitrary) offset; skip the filter start-up
    a, b = dm.disp[100:] - dm.disp[100:].mean(), true[100:] - true[100:].mean()
    lag = np.argmax(np.correlate(a[:2000], b[:2000], "full")) - 1999   # anti-alias filter delay
    a2, b2 = (a[lag:], b[: len(b) - lag]) if lag >= 0 else (a[:lag], b[-lag:])
    assert np.corrcoef(a2, b2)[0, 1] > 0.995
    assert abs(np.std(a2) / np.std(b2) - 1) < 0.05


def test_demodulation_is_causal():
    r = simulate(duration=90, seed=5, motion_bursts=[(40, 2, 10)])
    full = demodulate(r.i, r.q, r.fs, 50.0)
    cut = int(60 * r.fs)
    i2, q2 = r.i.copy(), r.q.copy()
    rng = np.random.default_rng(0)
    i2[cut:] += rng.normal(0, 3, len(i2) - cut)          # wreck the future
    q2[cut:] = q2[cut:][::-1]
    alt = demodulate(i2, q2, r.fs, 50.0)
    n = int(60 * 50.0)                                     # samples with t < 60 s
    assert np.array_equal(full.disp[:n], alt.disp[:n])
