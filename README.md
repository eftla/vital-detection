# vital-detection

Breathing rate (BR) and heart rate (HR) from a 24 GHz continuous-wave radar aimed at the chest.
Fourier, Kalman and machine-learning estimators are compared on a **locked held-out test set**
(6 of 30 subjects), in **streaming (causal) mode**, against ECG- and impedance-derived references.

Data: Schellenberger *et al.*, *A dataset of clinically recorded radar vital signs with synchronised
reference sensor signals*, Sci Data 7, 291 (2020), figshare 12186516, CC-BY 4.0. The data is never
committed; see [docs/data.md](docs/data.md) for the file structure, scenarios, and how the
references are built and validated.

## Results: which method wins, where, and by how much

Locked test set: **6 subjects** (GDN0003, 0013, 0018, 0021, 0026, 0029), 25 recordings, 15 699 scored
seconds for HR and 15 077 for BR. Streaming (causal) mode, every second from t = 30 s on. Errors are in
beats/min (HR) and breaths/min (BR). Full tables: [`results/metrics.csv`](results/metrics.csv) (overall,
per subject, per scenario, per subject × scenario) and [`results/comparison.csv`](results/comparison.csv);
per-second estimates in `results/estimates.parquet`.

**Heart rate: the CNN wins everywhere, by about half.**
* MAE **3.13 bpm**, against 6.08–7.35 for every Fourier/Kalman pipeline. The best of those is method 6,
  median-Welch + Kalman A with ML R (6.08); method 3 alone scores 6.41.
* Taking each subject's MAE and averaging over the 6 subjects, the CNN is **3.0 bpm better than
  median-Welch** (95 % bootstrap CI over subjects: −5.0 … −1.5).
* It is better for **6/6 subjects** and best in **all 5 scenarios**, and it puts 55 % of seconds within
  ±2 bpm (29–36 % for the other methods).
* It is also nearly unbiased: −0.6 bpm, against −1.8 to −5.3 bpm for the rest.
* Its largest win is in **TiltUp**: 5.6 bpm against 12.9–14.2. Tilted, HR averages 84 bpm (62 when
  resting), and the spectral estimates fall well below it (method 4: bias −13.4 bpm in TiltUp).
* Kalman A on top of the CNN changes nothing (≤ 0.01 bpm). The CNN output is already smooth; the tuned
  filter only gates outliers.

**Breathing rate: median-Welch + Kalman A wins, by a small margin.**
* MAE **2.08 brpm** against 2.20 for median-Welch alone: −0.12 brpm per subject (CI −0.25 … −0.02),
  better for 5/6 subjects.
* It is best in Resting, TiltDown and Valsalva. Raw FFT is best in Apnea (4.50 vs 4.86) and TiltUp
  (1.86 vs 1.97).
* Methods 7 and 9 take their BR from method 4, so they tie with it. The CNN estimates HR only.
* All Fourier variants are within 0.3 brpm of each other. What limits BR is irregular breathing and the
  smoothed impedance reference, not the spectral estimator.

**The others:**
* **Kalman B (EKF)** is the worst at BR: 4.28 brpm. It underestimates BR systematically (bias −3.6 brpm).
  For HR it is inconsistent: better than median-Welch for 5/6 subjects, but it loses lock on
  GDN0013 (16.5 bpm), so its mean is worse (+0.7, CI −0.8 … +3.3). It is the best BR method for one
  subject (GDN0003: 1.68 vs 2.69).
* **ML quality-adaptive R (method 6)** gives a small HR gain over Kalman A with the hand-made confidence:
  6.08 vs 6.26, and −0.31 per subject vs method 3 (CI −0.59 … −0.07, 5/6 subjects). In training CV it was
  slightly *worse* (5.33 vs 5.28), so this is within noise. The classifier ranks good seconds better
  (out-of-fold AUC 0.75 vs 0.68 for the peak ratio), but that barely moves the error.
* **ML harmonic picker (method 7):** no effect. 6.26 vs 6.26; CV 5.78 vs 5.87 before Kalman.
* **Fourier variants (HR):** raw FFT 6.19, median-Welch 6.41, mean-Welch 7.32. The 60 s window gives a
  single FFT plenty of resolution. The **median** combination mainly protects against outlier segments,
  which ruin the mean (RMSE 14.6 for mean-Welch vs 11.0).
* **Segment rejection (ablation):** switching all rejection off makes HR 0.14 bpm worse (CI −0.02 … +0.34,
  worse for 5/6 subjects) and BR 0.09 brpm better. Overall that is a wash on these still, supine subjects,
  as in training. Rejection earns its place under real motion: in the synthetic burst + step test,
  median-Welch without rejection is 10–22 bpm off, with rejection 0.01.

Six test subjects is few. The bootstrap intervals above resample subjects, and any difference whose
interval spans 0 should be read as "no evidence of a difference". The CNN's HR lead is the only large,
consistent effect.

### Overall (all test seconds pooled)

| method                     | HR MAE   |   HR RMSE | HR within ±2   | HR bias ± LoA   | BR MAE   |   BR RMSE | BR within ±1   | BR bias ± LoA   |
|:---------------------------|:---------|----------:|:---------------|:----------------|:---------|----------:|:---------------|:----------------|
| 1 raw FFT                  | 6.19     |     10.75 | 36 %           | -3.3 ± 20.0     | 2.27     |      3.04 | 31 %           | +0.5 ± 5.9      |
| 2 mean-Welch               | 7.32     |     14.57 | 35 %           | -1.8 ± 28.3     | 2.38     |      3.54 | 33 %           | +0.6 ± 6.8      |
| 3 median-Welch + rejection | 6.41     |     11.05 | 32 %           | -3.9 ± 20.3     | 2.20     |      2.94 | 32 %           | +0.7 ± 5.6      |
| 4 + Kalman A               | 6.26     |      9.84 | 29 %           | -3.9 ± 17.7     | **2.08** |      2.7  | 31 %           | +0.5 ± 5.2      |
| 5 Kalman B (EKF)           | 7.35     |     11.1  | 34 %           | -5.3 ± 19.2     | 4.28     |      5.21 | 14 %           | -3.6 ± 7.4      |
| 6 + KF-A, ML R             | 6.08     |      9.78 | 30 %           | -3.8 ± 17.7     | 2.14     |      2.79 | 31 %           | +0.6 ± 5.3      |
| 7 ML harmonic + KF-A       | 6.26     |      9.95 | 29 %           | -3.8 ± 18.0     | **2.08** |      2.7  | 31 %           | +0.5 ± 5.2      |
| 8 CNN                      | **3.13** |      5.7  | 55 %           | -0.6 ± 11.1     | 2.20     |      2.94 | 32 %           | +0.7 ± 5.6      |
| 9 CNN + KF-A               | **3.13** |      5.7  | 55 %           | -0.6 ± 11.1     | **2.08** |      2.7  | 31 %           | +0.5 ± 5.2      |

Bias ± LoA = Bland–Altman bias ± 1.96 SD. Within = % of seconds within ±2 bpm / ±1 brpm. Bold = best.
Plots: [HR](results/figures/bland_altman_hr.png), [BR](results/figures/bland_altman_br.png).

| variant                              |   HR MAE |   BR MAE |
|:-------------------------------------|---------:|---------:|
| ablation: median-Welch, no rejection |     6.57 |     2.1  |
| ablation: no rejection + KF-A        |     6.45 |     2.05 |

### Per scenario (MAE)

HR

|                            | Apnea    | Resting   | TiltDown   | TiltUp   | Valsalva   |
|:---------------------------|:---------|:----------|:-----------|:---------|:-----------|
| 1 raw FFT                  | 6.14     | 3.52      | 3.79       | 12.89    | 5.23       |
| 2 mean-Welch               | 6.42     | 4.82      | 5.27       | 13.42    | 6.48       |
| 3 median-Welch + rejection | 4.71     | 3.91      | 3.72       | 13.91    | 5.11       |
| 4 + Kalman A               | 4.91     | 3.24      | 3.61       | 14.15    | 5.03       |
| 5 Kalman B (EKF)           | 3.70     | 5.42      | 5.94       | 13.10    | 6.12       |
| 6 + KF-A, ML R             | 4.78     | 3.23      | 3.54       | 13.64    | 4.88       |
| 7 ML harmonic + KF-A       | 4.98     | 3.18      | 3.75       | 14.24    | 4.92       |
| 8 CNN                      | **2.76** | **2.17**  | **2.15**   | **5.62** | **2.85**   |
| 9 CNN + KF-A               | **2.76** | **2.17**  | **2.15**   | **5.62** | **2.85**   |

BR

|                            | Apnea    | Resting   | TiltDown   | TiltUp   | Valsalva   |
|:---------------------------|:---------|:----------|:-----------|:---------|:-----------|
| 1 raw FFT                  | **4.50** | 2.00      | 2.67       | **1.86** | 2.47       |
| 2 mean-Welch               | 5.08     | 1.96      | 2.78       | 1.98     | 2.70       |
| 3 median-Welch + rejection | 4.82     | 2.02      | 2.21       | 2.02     | 2.43       |
| 4 + Kalman A               | 4.86     | **1.88**  | **2.07**   | 1.97     | **2.28**   |
| 5 Kalman B (EKF)           | 6.65     | 4.23      | 4.32       | 4.25     | 4.29       |
| 6 + KF-A, ML R             | 4.66     | 1.93      | 2.15       | 2.07     | 2.32       |
| 7 ML harmonic + KF-A       | 4.86     | **1.88**  | **2.07**   | 1.97     | **2.28**   |
| 8 CNN                      | 4.82     | 2.02      | 2.21       | 2.02     | 2.43       |
| 9 CNN + KF-A               | 4.86     | **1.88**  | **2.07**   | 1.97     | **2.28**   |

### Per test subject (MAE)

HR

|                            | GDN0003   | GDN0013   | GDN0018   | GDN0021   | GDN0026   | GDN0029   |
|:---------------------------|:----------|:----------|:----------|:----------|:----------|:----------|
| 1 raw FFT                  | 8.48      | 6.75      | 4.56      | 8.56      | 2.77      | 4.54      |
| 2 mean-Welch               | 8.46      | 12.40     | 3.79      | 9.87      | 2.76      | 3.98      |
| 3 median-Welch + rejection | 7.45      | 9.43      | 3.81      | 8.85      | 3.00      | 3.97      |
| 4 + Kalman A               | 6.76      | 9.32      | 3.62      | 8.92      | 3.01      | 3.96      |
| 5 Kalman B (EKF)           | 7.28      | 16.50     | 2.74      | 8.12      | 2.25      | 3.91      |
| 6 + KF-A, ML R             | 6.81      | 8.54      | 3.69      | 8.87      | 2.91      | 3.82      |
| 7 ML harmonic + KF-A       | 6.71      | 8.95      | 3.64      | 9.18      | 3.04      | 4.06      |
| 8 CNN                      | **5.18**  | 1.65      | **2.50**  | **4.77**  | **1.66**  | **2.51**  |
| 9 CNN + KF-A               | 5.19      | **1.65**  | **2.51**  | **4.77**  | **1.66**  | **2.51**  |

BR

|                            | GDN0003   | GDN0013   | GDN0018   | GDN0021   | GDN0026   | GDN0029   |
|:---------------------------|:----------|:----------|:----------|:----------|:----------|:----------|
| 1 raw FFT                  | 2.93      | 2.12      | 2.43      | 2.09      | 1.63      | 2.34      |
| 2 mean-Welch               | 3.94      | 2.11      | 2.32      | 2.04      | 1.58      | **2.10**  |
| 3 median-Welch + rejection | 3.13      | 2.14      | 2.36      | 1.79      | **1.46**  | 2.27      |
| 4 + Kalman A               | 2.69      | 2.06      | 2.26      | **1.72**  | 1.48      | 2.24      |
| 5 Kalman B (EKF)           | **1.68**  | 3.36      | 4.92      | 8.32      | 5.02      | 2.63      |
| 6 + KF-A, ML R             | 2.99      | **2.02**  | **2.24**  | **1.71**  | 1.52      | 2.29      |
| 7 ML harmonic + KF-A       | 2.69      | 2.06      | 2.26      | **1.72**  | 1.48      | 2.24      |
| 8 CNN                      | 3.13      | 2.14      | 2.36      | 1.79      | **1.46**  | 2.27      |
| 9 CNN + KF-A               | 2.69      | 2.06      | 2.26      | **1.72**  | 1.48      | 2.24      |

### Subject-level comparison with method 3 (median-Welch + rejection)

Mean of per-subject MAE, its difference from method 3 (negative = better) with a 95 % bootstrap CI over
the 6 test subjects, and on how many subjects the method is better.

HR

| method                               |   mean of per-subject MAE | Δ vs method 3 (95 % CI)   | subjects better   |
|:-------------------------------------|--------------------------:|:--------------------------|:------------------|
| 1 raw FFT                            |                      5.94 | -0.14 (-1.26 … +0.68)     | 3/6               |
| 2 mean-Welch                         |                      6.88 | +0.79 (+0.05 … +1.78)     | 2/6               |
| 4 + Kalman A                         |                      5.93 | -0.15 (-0.37 … +0.00)     | 4/6               |
| 5 Kalman B (EKF)                     |                      6.8  | +0.71 (-0.79 … +3.32)     | 5/6               |
| 6 + KF-A, ML R                       |                      5.77 | -0.31 (-0.59 … -0.07)     | 5/6               |
| 7 ML harmonic + KF-A                 |                      5.93 | -0.15 (-0.46 … +0.12)     | 3/6               |
| 8 CNN                                |                      3.05 | -3.04 (-5.04 … -1.50)     | 6/6               |
| 9 CNN + KF-A                         |                      3.05 | -3.04 (-5.04 … -1.50)     | 6/6               |
| ablation: median-Welch, no rejection |                      6.23 | +0.14 (-0.02 … +0.34)     | 1/6               |
| ablation: no rejection + KF-A        |                      6.09 | +0.01 (-0.37 … +0.36)     | 3/6               |

BR

| method                               |   mean of per-subject MAE | Δ vs method 3 (95 % CI)   | subjects better   |
|:-------------------------------------|--------------------------:|:--------------------------|:------------------|
| 1 raw FFT                            |                      2.26 | +0.07 (-0.06 … +0.19)     | 2/6               |
| 2 mean-Welch                         |                      2.35 | +0.16 (-0.05 … +0.44)     | 3/6               |
| 4 + Kalman A                         |                      2.07 | -0.12 (-0.25 … -0.02)     | 5/6               |
| 5 Kalman B (EKF)                     |                      4.32 | +2.13 (+0.19 … +4.32)     | 1/6               |
| 6 + KF-A, ML R                       |                      2.13 | -0.06 (-0.12 … +0.00)     | 4/6               |
| 7 ML harmonic + KF-A                 |                      2.07 | -0.12 (-0.25 … -0.02)     | 5/6               |
| 8 CNN                                |                      2.19 | +0.00 (+0.00 … +0.00)     | 0/6               |
| 9 CNN + KF-A                         |                      2.07 | -0.12 (-0.25 … -0.02)     | 5/6               |
| ablation: median-Welch, no rejection |                      2.1  | -0.09 (-0.19 … -0.00)     | 4/6               |
| ablation: no rejection + KF-A        |                      2.05 | -0.14 (-0.33 … +0.03)     | 4/6               |

### Training-set CV versus test

| | HR, training CV | HR, test | BR, training CV | BR, test |
|---|---:|---:|---:|---:|
| median-Welch + rejection (3) | 5.98 | 6.41 | 2.63 | 2.20 |
| + Kalman A (4) | 5.29 | 6.26 | 2.39 | 2.08 |
| + KF-A, ML R (6) | 5.41 | 6.08 | 2.47 | 2.14 |
| CNN (8) | 4.31 | 3.13 | – | – |
| CNN + KF-A (9) | 4.22 | 3.13 | – | – |

Classical rows are grouped-CV estimates of the selection procedure (mean of per-subject MAE); Kalman B
was tuned on the first 300 s of each recording only (HR 5.68, BR 3.79 there). The test subjects turned
out easier than average for the CNN and slightly harder for the spectral HR methods. The ranking is
the same.

## Quick start

```bash
make setup        # .venv (Python 3.12) + package + CPU PyTorch  (needs uv)
make data         # download (~6 GB from figshare, resumable, MD5-checked) + preprocess
make train        # tune the classical methods, then train the ML models (training subjects only)
make evaluate     # all 9 methods on the 6 test subjects -> results/
make dashboard    # live replay of the test recordings in the browser
make test         # unit tests on synthetic signals (no dataset needed)
make demo         # dashboard only: one test subject (~2 GB), committed models and results
```

If you only want to **see the dashboard**, `make demo` needs ~2 GB, not 6. It downloads the one zip that
holds test subject GDN0003, preprocesses those 4 recordings, builds their replay cache and starts the
dashboard with the committed models and results. Good 30–45 s demo windows:
* **GDN0003 · Valsalva, 370 → 415 s.** HR jumps from ~60 to ~94 bpm during the manoeuvre. The CNN follows;
  the spectral methods do not.
* **GDN0003 · Resting, 45 → 85 s.** A calm baseline: the CNN is ~3 bpm off, median-Welch ~6.

(Pause, drag the time slider to the start, choose 1×, press Play.)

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
* **CNN**: 5 conv blocks, global average pooling, ~26 k parameters at width 16 and ~99 k at width 32
  (selected by CV). Input: 16 s (400 samples at 25 Hz)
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

### Tuned configuration (`results/models/stream_config.json`)

| group | chosen | notes |
|---|---|---|
| BR window / segment | 120 s / 30 s | 60, 90 and 120 s windows (30 s segments) are within 0.06 brpm (2.57 / 2.54 / 2.51); the 30 s segment is what matters |
| HR window / segment | 60 s / 6 s | **capped at 60 s on purpose.** Training MAE was still falling (30 s: 6.46, 45 s: 6.14, 60 s: 5.90), but a longer trailing window would make the monitor react even more slowly |
| segment rejection | factor 20, step detector 25 mm/s | the most lenient threshold allowed. Method 3 keeps rejection on by definition; the "off" rows are the ablation |
| harmonic rejection | 0.01 Hz around 2× and 3× BR | also the most lenient. Wider tolerances discard the true HR peak when it sits near 3× BR |
| Kalman A, HR | q = 0.001, r0 = 256 | flat for q ≤ 0.003; heavy smoothing (HR is mostly steady in these recordings) |
| Kalman A, BR | q = 0.0005, r0 = 64 | inside the grid |
| Kalman B | joint measurement, q_fc = 1e-3, q_fr = 3e-6, r = 0.1 | coarse grid, then a local grid around its optimum; split mode is far worse (HR+BR ≥ 15 vs ≈ 10) |
| quality classifier | HR: 15 leaves × 100 rounds; BR: 3 × 100 | out-of-fold AUC 0.75 (HR) and 0.65 (BR) vs 0.68 / 0.64 for the peak ratio |
| CNN | width 32 (CV 4.31 vs 4.33 for width 16), 12 epochs | ~99 k parameters; the two widths are within run-to-run noise |
| Kalman A on the CNN | q = 300, r0 = 16 | plateau for q ≥ 100: it acts as an outlier gate, not a smoother |

Several first-round optima landed on a grid edge. Each time the grid was widened and the stage re-run;
`results/tuning/*_pass{1,2,3}.csv` and the commit history show every round. The edges that remain are
either deliberate design limits (the HR window and the rejection thresholds, explained above) or flat
plateaus where going further changes nothing: Kalman A's q for HR, the CNN's Kalman q, and the leaf count
of the BR quality classifier.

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
* HR and BR tracks of the selected methods against the reference up to t, with interventions (purple)
  and motion-flagged seconds (orange) shaded;
* a running error table and absolute-error traces;
* a second tab with the test-set tables and Bland–Altman plots.

Streamlit was chosen over Dash because the replay needs only a timer that re-renders one panel
(`st.fragment(run_every=…)`), and everything stays in plain Python with no callback wiring.

### Screenshots

Live replay: GDN0003, Resting, paused at 170 s. Readout cards, the scrolling signal and references, the
live spectrum with HR candidates, the tracks up to t and the running errors.

![live replay](docs/img/dashboard_live.png)

GDN0003, Valsalva, at 410 s. During the manoeuvre (purple band, motion flagged orange) HR jumps to 94 bpm.
The CNN follows (93), the spectral methods stay near 60.

![valsalva](docs/img/dashboard_live_valsalva.png)

The "Test-set results" tab:

![results tab](docs/img/dashboard_results.png)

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

## Limitations

* **Six test subjects.** Only effects with bootstrap intervals clear of zero are claimed. Of those, only
  the CNN's HR lead is large.
* **Still, supine subjects.** Real motion is rare in this dataset, so segment rejection is validated on
  synthetic motion only. On real data it neither helps nor hurts much.
* **Slow trackers.** The tuned windows (60 s for HR, 120 s for BR) and the heavy Kalman A smoothing favour
  steady rates, because that is what most of these recordings contain. They lag behind fast changes
  (Valsalva, tilt; see the diagonal streaks in the Bland–Altman plots). A monitor that must follow fast
  changes should cap the windows lower and accept a higher average error.
* **BR reference.** The reference is a 15 s average of breaths detected on thoracic impedance. Irregular
  breathing makes it noisy, and some subjects breathe below the 6 brpm lower band edge (0.1 Hz). Breath-holds
  and Valsalva strain are excluded. Apnea has the largest BR errors (4.5–6.7 brpm).
* **HR reference.** An 8 s centred mean of ECG RR intervals. It agrees with the Task Force Monitor's
  beat-to-beat HR to 0.32 bpm median absolute difference (docs/data.md).
* **Model B** was tuned on the first 300 s of each training recording (cost), so it may under-perform on
  long recordings, and it can lose lock (GDN0013). Split-measurement mode does not work here.
* **CNN.** It estimates HR only, it was trained on 24 subjects, and the CV MAE varies by about ±0.05 bpm
  between training runs.
* **Streaming only.** All results are causal. Zero-phase (offline) filtering is available through
  `python -m breathing_detection.run --mode offline` for comparison, but is not part of the evaluation.
* **What is committed.** Models, configuration, metrics and the per-second estimates (with reference rates
  derived from the CC-BY dataset). No raw or processed signals are committed.

