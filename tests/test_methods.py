"""Synthetic-signal tests required by the project spec.

* clean recovery: all classical methods within 0.5 per minute
* motion: median-Welch + rejection stays within 1 bpm through a burst and a step
  (at the default and at the most lenient tuned threshold); raw FFT does not,
  and neither does median-Welch with rejection switched off
* harmonic trap: strong breathing harmonics near HR do not capture the estimate
* ramp: both Kalman models track a slowly changing rate
"""

import numpy as np
import pytest

from breathing_detection.fourier import FourierParams
from breathing_detection.stream import ABLATIONS, StreamConfig, run_recording
from conftest import CLASSICAL, FS, sim_disp


def _errors(df, br, hr):
    out = {}
    for m, g in df.groupby("method"):
        out[m] = (np.abs(g.hr.to_numpy() - hr[g.t.to_numpy()]), np.abs(g.br.to_numpy() - br[g.t.to_numpy()]))
    return out


def test_clean_recovery_all_methods(cfg):
    disp, r = sim_disp(duration=120, br=15.0, hr=72.0, seed=1)
    err = _errors(run_recording(disp, FS, cfg, methods=CLASSICAL), r.br, r.hr)
    assert set(err) == set(CLASSICAL)
    for m, (e_hr, e_br) in err.items():
        assert e_hr.mean() <= 0.5, (m, e_hr.mean())
        assert e_br.mean() <= 0.5, (m, e_br.mean())


@pytest.mark.parametrize("reject_factor", [3.0, 20.0])   # default and the most lenient tuning value
@pytest.mark.parametrize("seed", [0, 2, 3, 8])
def test_motion_burst_and_step(seed, reject_factor):
    cfg = StreamConfig(fourier=FourierParams(reject_factor=reject_factor))
    disp, r = sim_disp(duration=150, seed=seed, motion_bursts=[(70, 2.5, 15.0)], steps=[(100, 8.0)])
    df = run_recording(disp, FS, cfg, methods=["raw_fft", "median_welch", *ABLATIONS])
    df = df[df.t >= 70]                               # every window that sees the disturbances
    err = _errors(df, r.br, r.hr)
    e_hr, e_br = err["median_welch"]
    assert e_hr.max() <= 1.0 and e_br.max() <= 1.0
    assert err["raw_fft"][0].max() > 5.0              # the naive estimator is fooled
    # the median alone is not enough: with rejection switched off it fails too
    assert err["abl_median_welch_norej"][0].max() > 5.0


def test_ablation_clean_recovery(cfg):
    disp, r = sim_disp(duration=120, br=15.0, hr=72.0, seed=1)
    for m, (e_hr, e_br) in _errors(run_recording(disp, FS, cfg, methods=ABLATIONS), r.br, r.hr).items():
        assert e_hr.mean() <= 0.5 and e_br.mean() <= 0.5, m


def test_harmonic_trap(cfg):
    # BR 18/min: the 3rd breathing harmonic (54/min) is in the cardiac band and
    # 5x stronger than the heartbeat (75/min).
    kw = dict(duration=120, br=18.0, hr=75.0, resp_harmonics={2: 0.4, 3: 0.3}, seed=0)
    disp, r = sim_disp(**kw)
    # without harmonic rejection the trap is real ...
    naive = StreamConfig(fourier=FourierParams(harmonics=()))
    g = run_recording(disp, FS, naive, methods=["median_welch"])
    assert np.median(np.abs(g.hr - 54.0)) < 1.0
    # ... with it, no method locks onto the harmonic
    df = run_recording(disp, FS, cfg, methods=["median_welch", "median_welch+kfA", "kfB"])
    for m, (e_hr, _) in _errors(df, r.br, r.hr).items():
        assert e_hr.max() <= 2.0, (m, e_hr.max())


def test_ramp_tracking(cfg):
    dur = 240.0
    disp, r = sim_disp(duration=dur, br=lambda t: 12 + 6 * t / dur, hr=lambda t: 60 + 30 * t / dur, seed=6)
    df = run_recording(disp, FS, cfg, methods=["median_welch+kfA", "kfB"])
    for m, (e_hr, e_br) in _errors(df[df.t >= 45], r.br, r.hr).items():
        # trailing windows lag a moving rate by ~half their length (0.125 bpm/s * 8 s = 1 bpm)
        assert e_hr.mean() <= 2.0, (m, e_hr.mean())
        assert e_br.mean() <= 1.0, (m, e_br.mean())
