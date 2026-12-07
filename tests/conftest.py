"""Shared fixtures: simulated radar recordings (no dataset needed)."""

import numpy as np
import pytest

from breathing_detection.demod import demodulate
from breathing_detection.sim import simulate
from breathing_detection.stream import StreamConfig

FS = 50.0
CLASSICAL = ["raw_fft", "mean_welch", "median_welch", "median_welch+kfA", "kfB"]


def sim_disp(**kw):
    """Simulate raw I/Q at 2 kHz and demodulate it -> (displacement at 50 Hz, SimResult)."""
    r = simulate(**kw)
    return demodulate(r.i, r.q, r.fs, FS).disp, r


@pytest.fixture(scope="session")
def cfg():
    return StreamConfig()   # defaults, independent of anything tuned on real data
