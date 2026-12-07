# vital-detection

Breathing rate (BR) and heart rate (HR) from a 24 GHz continuous-wave radar aimed at the chest.
Fourier, Kalman and machine-learning estimators are compared on a **locked held-out test set**
(6 of 30 subjects), in **streaming (causal) mode**, against ECG- and impedance-derived references.

Data: Schellenberger *et al.*, *A dataset of clinically recorded radar vital signs with synchronised
reference sensor signals*, Sci Data 7, 291 (2020), figshare 12186516, CC-BY 4.0. The data is never
committed; see [docs/data.md](docs/data.md) for the file structure, scenarios, and how the
references are built and validated.

<!-- RESULTS -->

## Quick start

```bash
make setup        # .venv (Python 3.12) + package + CPU PyTorch  (needs uv)
make data         # download (~6 GB from figshare, resumable, MD5-checked) + preprocess
make train        # tune the classical methods, then train the ML models (training subjects only)
make evaluate     # all 9 methods on the 6 test subjects -> results/
make dashboard    # live replay of the test recordings in the browser
make test         # unit tests on synthetic signals (no dataset needed)
```

If figshare is blocked, download the three zips elsewhere and run
`python scripts/download_data.py --from-zip <zip> [<zip> ...]`.

One recording from the command line (streaming mode; `--mode offline` for zero-phase filters):

```bash
python -m breathing_detection.run --subject GDN0003 --scenario Resting --method median_welch+kfA kfB cnn+kfA
```

It prints MAE/RMSE per method and saves `results/figures/run_GDN0003_Resting.png`.

## Pipeline

1. **Demodulation** (`demod.py`). The raw I/Q (2 kHz) is calibrated with a direct least-squares
   ellipse fit (Fitzgibbon/Halír–Flusser, Kåsa circle fallback) on the first 20 s, mapped to the unit
   circle, and the arctangent phase is unwrapped: d = λφ/4π (λ = 12.49 mm). The fit is re-checked
   causally every 10 s and redone on the trailing 20 s when the radial residual exceeds 0.25 (the
   table movement in TiltDown shifts the I/Q centre), keeping the phase continuous. The signal is then
   decimated causally to 50 Hz.
2. **Sub-bands** (`fourier.subbands`): 0.1–3 Hz displacement, respiration 0.1–0.7 Hz, cardiac
   0.8–3 Hz. Streaming mode uses causal Butterworth filters, offline mode `filtfilt`.
3. **Estimators** (below) produce one BR and one HR estimate per second, each using only samples
   up to that second. `tests/test_causality.py` changes the data after t and asserts the estimates up
   to t do not move.
4. **References** (`reference.py`). HR: R-peaks from the better of the two ECG leads (neurokit2),
   physiologically invalid RR intervals masked, 8 s centred mean on a 1 s grid. BR: breaths detected
   on the thoracic impedance with a local-amplitude prominence threshold, 15 s mean. Breath-holds and
   Valsalva strain are undefined for BR and excluded from scoring.
5. **Scoring** (`evaluate.py`): every second from t = 30 s on, per subject, per scenario and overall:
   MAE, RMSE, % of seconds within ±2 bpm (HR) / ±1 brpm (BR), Bland–Altman bias and limits of
   agreement.

## The nine methods

| # | name in results | what it is |
|---|---|---|
| 1 | `raw_fft` | one FFT of the trailing window, highest peak in the band |
| 2 | `mean_welch` | Welch: Hann-windowed segments, power averaged |
| 3 | `median_welch` | Welch with the **median** across segments, **segment rejection** and **harmonic rejection** |
| 4 | `median_welch+kfA` | method 3 followed by Kalman **Model A** |
| 5 | `kfB` | Kalman **Model B**, an oscillator EKF on the waveform (replaces the Fourier step) |
| 6 | `median_welch+kfA_mlR` | method 4 with R set by an ML signal-quality classifier |
| 7 | `median_welch+mlharm+kfA` | an ML candidate scorer picks the HR peak, then Kalman A |
| 8 | `cnn` | 1D CNN on 16 s of displacement → HR (BR from method 3) |
| 9 | `cnn+kfA` | CNN HR followed by Kalman A (BR from method 4) |

**Segment rejection** (method 3). A sample is flagged as motion when the trailing 1 s cardiac-band
energy exceeds `reject_factor` × its median over the trailing 120 s, or when the displacement moves
faster than 25 mm/s (steps, which the phase unwrap turns into fast jumps). Welch segments containing
flagged samples are dropped; if every segment is dropped the previous estimate is held.
**Harmonic rejection** discards HR candidates within `harmonic_tol_hz` of 2× or 3× the current BR.

### Kalman Model A vs Model B

They use the same filter for very different jobs.

* **Model A, a rate tracker.** Its input is *one number per second*, the Fourier estimate, plus a
  confidence (peak-to-median spectral power). State = [rate, rate change] with damped velocity.
  It never sees the waveform. It smooths the series and above all **gates** implausible jumps: if the
  peak suddenly moves to a breathing harmonic, the innovation is far outside the predicted spread
  (3σ) and the measurement is ignored. Low confidence means large R, so the filter coasts on its
  prediction. After 10 consecutive rejections it re-initialises on the measurement (a real change).
* **Model B, a signal model.** Its input is *every displacement sample* (25 Hz). State =
  [φ_resp, f_resp, A_resp, 2nd-harmonic sin/cos, 3rd-harmonic sin/cos, φ_card, f_card, A_card,
  drift]. The measurement is the sum of a respiration oscillator with harmonics, a cardiac oscillator
  and a drift. The model is nonlinear (sine of a state), so it is an Extended Kalman Filter. It outputs
  instantaneous frequencies and the separated respiration and cardiac waveforms (toggle "Kalman B
  reconstruction" in the dashboard). Modelling the 3rd breathing harmonic explicitly in the cardiac
  channel is what stops it locking onto that harmonic (`tests/test_methods.py::test_harmonic_trap`).
  It coasts (prediction only) during flagged motion.

Model A is cheap and robust but can only be as good as the spectral peaks it receives. Model B can
in principle follow fast changes and separate overlapping components, but it has many more
parameters and can lose lock.

### ML components (training subjects only)

* **Quality classifier** (LightGBM, 17 causal window features: spectral confidences, rejection
  fractions, band powers, I/Q residual, peak dominance, distance to BR harmonics, recent variability).
  Weak labels: an HR second is "clean" when the Fourier estimate is within 5 bpm of the reference
  (BR: 2 brpm). Its probability p sets Kalman A's R = r0/p. (q, r0) were tuned on **out-of-fold**
  probabilities, so the filter is tuned on predictions the classifier never saw in training.
* **Harmonic picker** (LightGBM): scores the 5 HR candidate peaks; the best one goes to Kalman A.
* **CNN**: 5 conv blocks, global average pooling, ~25 k parameters. Input: 16 s (400 samples at 25 Hz)
  of the 0.1–3 Hz displacement and the cardiac band, z-scored per window. Augmentation: amplitude
  scaling, noise, polarity flip, time-stretch (the label scales with it). Huber loss, AdamW, one-cycle LR.

## Tuning protocol

Everything is tuned on the 24 training subjects only (`tune.py`, `ml/train.py`). For every parameter
group the grid is scored per subject, the chosen configuration is the best mean over all training
subjects, and a **4-fold grouped-by-subject CV** (select on 3 folds, score on the held-out fold) gives an
honest estimate of the selection itself. The Fourier groups (BR window, HR window, rejection
thresholds) are tuned by coordinate descent, repeated until a pass changes nothing (at most 3
passes). All grids, scores and the chosen values are in `results/tuning/`
(`summary.json`, `ml_summary.json`, `cnn_summary.json`); the final configuration is
`results/models/stream_config.json`.

<!-- TUNING -->

## Dashboard

```bash
make dashboard     # = streamlit run app/dashboard.py, then open http://localhost:8501
```

It replays a test recording "live" at 1×, 5× or 20× (pause to seek). Everything shown at playback time t
was computed causally:

* readout cards per method, coloured by distance from the reference (green < 2, amber < 5, red ≥ 5 per min);
* the scrolling radar displacement with respiration/cardiac bands (and optionally the Kalman B
  reconstruction), motion flags shaded, and the ECG and impedance references underneath;
* the current spectrum of the trailing window with the HR candidates, the rejected harmonics and
  the 2×/3× BR lines;
* HR and BR tracks of the selected methods against the reference up to t, with interventions and
  rejected segments shaded;
* a running error table and absolute-error traces;
* a second tab with the test-set tables and Bland–Altman plots.

Streamlit was chosen over Dash because the replay needs only a timer that re-renders one panel
(`st.fragment(run_every=…)`), and everything stays in plain Python with no callback wiring.

<!-- SCREENSHOTS -->

## Tests

`make test` runs on synthetic signals from `sim.py` (raw I/Q with ellipse distortion, respiration
with harmonics, heartbeat, motion bursts, steps, noise), so no dataset is needed:

* **clean recovery:** all classical methods within 0.5 per min;
* **motion:** through a 15 mm motion burst and an 8 mm step, median-Welch with rejection stays within
  1 bpm at both the default and the most lenient tuned threshold, while raw FFT fails (asserted
  > 5 bpm) and so does median-Welch with rejection switched off;
* **harmonic trap:** a 3rd breathing harmonic 5× stronger than the heartbeat captures the naive
  estimator, but no method with harmonic handling locks onto it;
* **ramp:** both Kalman models track a slowly rising HR and BR;
* **causality:** changing the future does not change the past (all methods, including the ML ones);
* **split integrity:** no subject in both train and test.

## Repository layout

```
src/breathing_detection/   config, io, split, demod, reference, preprocess, sim,
                           fourier, kalman, stream, features, tune, evaluate, replay, run
src/breathing_detection/ml quality.py, harmonic.py, cnn.py, train.py
app/dashboard.py           Streamlit replay
scripts/                   download_data.py, make_notebooks.py, screenshots.mjs
notebooks/                 01 explore · 02 Fourier · 03 Kalman · 04 ML · 05 comparison
tests/                     synthetic-signal tests
data/split.json            the locked split (data/raw, data/processed are gitignored)
results/                   metrics.csv, figures/, tuning/, models/ (estimates.parquet)
docs/data.md               dataset structure, references, calibration notes
```

<!-- LIMITATIONS -->
