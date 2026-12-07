"""Streaming-mode estimates at time t must not change when data after t changes."""

import numpy as np

from breathing_detection.stream import run_recording
from conftest import CLASSICAL, FS, sim_disp


def test_estimates_ignore_the_future(cfg):
    disp, _ = sim_disp(duration=120, seed=7, motion_bursts=[(50, 2, 10.0)])
    t_cut = 80
    alt = disp.copy()
    k = int(t_cut * FS) + 1                      # first sample after t_cut
    rng = np.random.default_rng(1)
    alt[k:] = alt[k:] * 3 + rng.normal(0, 5, len(alt) - k)   # wreck everything after t_cut
    a = run_recording(disp, FS, cfg, methods=CLASSICAL)
    b = run_recording(alt, FS, cfg, methods=CLASSICAL)
    for m in CLASSICAL:
        x = a[(a.method == m) & (a.t <= t_cut)].reset_index(drop=True)
        y = b[(b.method == m) & (b.t <= t_cut)].reset_index(drop=True)
        assert len(x) > 0
        np.testing.assert_array_equal(x[["br", "hr"]].to_numpy(), y[["br", "hr"]].to_numpy(), err_msg=m)
        # ... and the future really was different
    later_a = a[(a.method == "median_welch") & (a.t > t_cut + 20)].hr.to_numpy()
    later_b = b[(b.method == "median_welch") & (b.t > t_cut + 20)].hr.to_numpy()
    assert not np.array_equal(later_a, later_b)
