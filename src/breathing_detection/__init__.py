"""Breathing- and heart-rate estimation from 24 GHz CW radar (Schellenberger et al. 2020).

Module map
----------
io          load the MATLAB recordings
demod       I/Q ellipse fit + arctangent demodulation -> chest displacement
reference   ground-truth HR (ECG R-peaks) and BR (thoracic impedance)
split       subject-wise train/test split
fourier     band-limiting, raw/mean/median Welch spectra, peak picking
kalman      Model A (rate tracker) and Model B (signal-level EKF)
features    window features for the ML models
ml/         signal-quality classifier, harmonic picker, CNN regressor
stream      causal streaming runner -> per-second estimates
evaluate    metrics and Bland-Altman analysis
run         command line interface
"""

__version__ = "0.1.0"
