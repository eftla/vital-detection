#!/usr/bin/env python
"""Generate the five teaching notebooks (then execute them with `make notebooks`).

Notebooks 01-04 only use *training* subjects; 05 reads the final test-set results.
"""

from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
SETUP = """\
%matplotlib inline
import json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from breathing_detection.config import *
from breathing_detection.split import load_split
from breathing_detection.tune import load_processed
plt.rcParams.update({"figure.dpi": 90, "axes.grid": True, "grid.alpha": 0.3})
split = load_split()
print("train:", len(split["train"]), "subjects · test:", split["test"])"""


def nb(cells):
    n = nbf.v4.new_notebook()
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    return n


explore = [
    ("md", "# 01 · Exploring the radar dataset\n\nOne *training* recording from raw I/Q to displacement, "
           "next to the reference sensors. See `docs/data.md` for the file format."),
    ("code", SETUP),
    ("code", """\
from breathing_detection.io import load_recording
from breathing_detection.demod import demodulate, decimate_causal
rec = load_recording("GDN0005", "Resting")
print(f"{rec.duration:.0f} s, radar {rec.fs_radar:.0f} Hz, ECG {rec.fs_ecg:.0f} Hz, Z0 {rec.fs_z0:.0f} Hz, events {rec.events}")"""),
    ("md", "## I/Q constellation and ellipse calibration\nThe raw points lie on an offset, slightly squashed ellipse "
           "(DC offset + I/Q imbalance). The calibration maps it back to the unit circle."),
    ("code", """\
dem = demodulate(rec.radar_i, rec.radar_q, rec.fs_radar)
i50 = decimate_causal(rec.radar_i, rec.fs_radar, 50); q50 = decimate_causal(rec.radar_q, rec.fs_radar, 50)
fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
ax[0].plot(i50[:3000], q50[:3000], ".", ms=1); ax[0].set_title("raw I/Q (first 60 s)"); ax[0].axis("equal")
ax[1].plot(dem.iq.real[:3000], dem.iq.imag[:3000], ".", ms=1); ax[1].set_title(f"calibrated ({dem.calibration.method})"); ax[1].axis("equal")
th = np.linspace(0, 2*np.pi, 200); ax[1].plot(np.cos(th), np.sin(th), "r", lw=0.8)
print("recalibrations at", dem.recal_times)"""),
    ("md", "## Displacement vs. references"),
    ("code", """\
d = load_processed("GDN0005", "Resting")
t50 = np.arange(len(d["disp"])) / 50
fig, ax = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
ax[0].plot(t50, d["disp"]); ax[0].set_ylabel("displacement (mm)")
ax[1].plot(np.arange(len(d["z0"])) / 25, d["z0"], color="teal"); ax[1].set_ylabel("Z0 (ohm)")
ax[2].plot(np.arange(len(d["ecg"])) / 100, d["ecg"], color="crimson", lw=0.5); ax[2].set_ylabel("ECG")
ax[2].set_xlim(100, 130); ax[2].set_xlabel("time (s)")"""),
    ("code", """\
fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
ax[0].plot(d["hr_ref"]); ax[0].plot(d["tfm_hr_t"], d["tfm_hr"], lw=0.5, alpha=0.6, label="TFM beat-to-beat")
ax[0].set_ylabel("HR ref (bpm)"); ax[0].legend()
ax[1].plot(d["br_ref"]); ax[1].set_ylabel("BR ref (brpm)"); ax[1].set_xlabel("time (s)")"""),
    ("md", "## Whole-dataset summary (from preprocessing)"),
    ("code", """\
summ = pd.read_csv(PROCESSED_DIR / "summary.csv")
summ.groupby("scenario")[["s_duration", "s_hr_mean", "s_br_mean", "s_hr_vs_tfm_mae", "s_br_vs_z0spectrum_mae", "s_iq_resid_median"]].median().round(2)"""),
]

fourier = [
    ("md", "# 02 · Fourier estimation (methods 1–3)\n\nRaw FFT vs. mean-Welch vs. median-Welch with motion rejection, "
           "and harmonic rejection, on synthetic and training data."),
    ("code", SETUP),
    ("code", """\
from breathing_detection.fourier import subbands, welch, raw_fft, estimate_window, FourierParams, motion_mask
from breathing_detection.sim import simulate
from breathing_detection.demod import demodulate
r = simulate(duration=150, seed=0, motion_bursts=[(70, 2.5, 15.0)], steps=[(100, 8.0)])
disp = demodulate(r.i, r.q, r.fs).disp
sig = subbands(disp, 50.0)
e = 80 * 50 + 1; nh = 16 * 50
mot = motion_mask(sig["card"][max(0, e - 6000):e], 50.0, 3.0)[-nh:]
x = sig["card"][e - nh:e]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(np.arange(nh) / 50, x); ax[0].fill_between(np.arange(nh) / 50, x.min(), x.max(), where=mot, color="orange", alpha=0.3)
ax[0].set_title("cardiac band, 16 s window at t = 80 s (orange: flagged motion)")
for name, sp in [("raw FFT", raw_fft(x, 50)), ("mean-Welch", welch(x, 50, 8, "mean")), ("median-Welch + rejection", welch(x, 50, 8, "median", mot))]:
    m = (sp.f > 0.7) & (sp.f < 3); ax[1].plot(60 * sp.f[m], sp.p[m] / sp.p[m].max(), label=name)
ax[1].axvline(72, color="k", ls=":"); ax[1].legend(); ax[1].set_xlabel("per min"); ax[1].set_title("true HR 72 bpm")"""),
    ("md", "## Harmonic rejection\nBR 18/min with a strong 3rd harmonic at 54/min; true HR 75/min."),
    ("code", """\
r = simulate(duration=120, seed=0, br=18.0, hr=75.0, resp_harmonics={2: 0.4, 3: 0.3})
sig = subbands(demodulate(r.i, r.q, r.fs).disp, 50.0)
w = estimate_window(sig["resp"][:5001], sig["card"][:5001], 50.0, FourierParams(), keep_spectra=True)
s = w.spec_hr; m = (s.f > 0.7) & (s.f < 3)
plt.figure(figsize=(8, 3.5)); plt.plot(60 * s.f[m], s.p[m])
for f, p in w.hr_rejected: plt.plot(60 * f, p, "kx", ms=10, label="rejected (k×BR)")
plt.axvline(w.hr, color="g", label=f"chosen HR {w.hr:.1f}"); plt.legend(); plt.xlabel("per min")
print("candidates:", [(round(60 * f, 1)) for f, _ in w.hr_cands], "BR:", round(w.br, 2))"""),
    ("md", "## Tuning results (training subjects, grouped CV)"),
    ("code", """\
summary = json.loads((RESULTS_DIR / "tuning" / "summary.json").read_text())
for k in ("fourier_br", "fourier_hr_window", "fourier_rejection"):
    print(k, summary[k])
# rejection grid: 'selectable' rows have segment and harmonic rejection switched on (method 3);
# the others are the ablation (reported, never selected)
rej = pd.read_csv(RESULTS_DIR / "tuning" / "fourier_rejection.csv")
rej.assign(sum=rej.hr_train_mae + rej.br_train_mae).sort_values("sum").head(10)"""),
    ("md", "## Raw vs. mean vs. median on a training recording"),
    ("code", """\
from breathing_detection.stream import run_recording, load_config
d = load_processed("GDN0007", "Valsalva")
df = run_recording(d["disp"], 50.0, load_config(), ["raw_fft", "mean_welch", "median_welch"])
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(d["hr_ref"], "k", lw=2, label="ECG")
for m, g in df.groupby("method"): ax.plot(g.t, g.hr, lw=0.8, label=f"{m} (MAE {np.nanmean(np.abs(g.hr - d['hr_ref'][g.t])):.1f})")
ax.legend(); ax.set_ylabel("HR (bpm)"); ax.set_xlabel("time (s)")"""),
]

kalman = [
    ("md", "# 03 · Kalman filters\n\n**Model A** tracks the *rate* (one Fourier number per second) and rejects "
           "implausible jumps. **Model B** is an EKF on the *waveform* that replaces the Fourier step."),
    ("code", SETUP),
    ("code", """\
from breathing_detection.stream import load_config, run_recording, kfb_track, fourier_track, time_grid
from breathing_detection.fourier import subbands
cfg = load_config()
print("Model A HR:", cfg.kfa_hr, "\\nModel A BR:", cfg.kfa_br, "\\nModel B:", cfg.kfb)
d = load_processed("GDN0010", "TiltDown")
df = run_recording(d["disp"], 50.0, cfg, ["median_welch", "median_welch+kfA", "kfB"])
fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
for a, rate in zip(ax, ("hr", "br")):
    a.plot(d[f"{rate}_ref"], "k", lw=2, label="reference")
    for m, g in df.groupby("method"):
        a.plot(g.t, g[rate], lw=0.9, label=f"{m} (MAE {np.nanmean(np.abs(g[rate] - d[f'{rate}_ref'][g.t])):.2f})")
    a.legend(fontsize=8); a.set_ylabel(rate.upper())"""),
    ("md", "## Model B's reconstructed waveforms"),
    ("code", """\
sig = subbands(d["disp"], 50.0); tg = time_grid(len(d["disp"]), 50.0)
f0 = fourier_track(sig, 50.0, cfg.fourier, tg[:1]).iloc[0]
_, wav, fsd = kfb_track(sig, 50.0, cfg, tg, f0.br / 60, f0.hr / 60, keep_waveforms=True)
t0, t1 = 200, 230
tt = np.arange(len(wav["resp_hat"])) / fsd; m = (tt > t0) & (tt < t1)
t50 = np.arange(len(sig["band"])) / 50; m50 = (t50 > t0) & (t50 < t1)
fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
ax[0].plot(t50[m50], sig["band"][m50], "k", lw=1, label="0.1-3 Hz displacement"); ax[0].plot(tt[m], wav["resp_hat"][m], "g", label="KF-B respiration"); ax[0].legend()
ax[1].plot(t50[m50], sig["card"][m50], "k", lw=1, label="cardiac band"); ax[1].plot(tt[m], wav["card_hat"][m], "r", label="KF-B cardiac"); ax[1].legend()"""),
    ("md", "## Tuning tables"),
    ("code", """\
summary = json.loads((RESULTS_DIR / "tuning" / "summary.json").read_text())
for k in ("kalman_a_hr", "kalman_a_br", "kalman_b", "kalman_b_refine"): print(k, summary[k])
kb = pd.read_csv(RESULTS_DIR / "tuning" / "kalman_b_refine.csv")
kb.assign(sum=kb.hr_train_mae + kb.br_train_mae).sort_values("sum").head(8)"""),
]

ml = [
    ("md", "# 04 · Machine learning\n\nQuality classifier (sets Kalman A's R), harmonic picker, and the CNN regressor. "
           "All numbers are grouped-by-subject CV on the 24 training subjects."),
    ("code", SETUP),
    ("code", """\
s = json.loads((RESULTS_DIR / "tuning" / "ml_summary.json").read_text())
pd.DataFrame({k: s[k] for k in ("quality_hr", "quality_br")}).T"""),
    ("code", """\
from breathing_detection.ml import load_ml_models
from breathing_detection.features import QUALITY_FEATURES
ml = load_ml_models()
imp = pd.Series(ml.quality_hr.booster.feature_importance("gain"), index=QUALITY_FEATURES).sort_values()
imp.plot.barh(figsize=(6, 5), title="HR quality classifier: feature importance (gain)")"""),
    ("code", "pd.Series(s['harmonic'])"),
    ("code", "pd.Series(json.loads((RESULTS_DIR / 'tuning' / 'cnn_summary.json').read_text()))"),
    ("md", "## The ML methods on a training recording (in-sample for the models — illustration only)"),
    ("code", """\
from breathing_detection.stream import run_recording, load_config
d = load_processed("GDN0004", "Valsalva")
df = run_recording(d["disp"], 50.0, load_config(), ["median_welch+kfA", "median_welch+kfA_mlR", "median_welch+mlharm+kfA", "cnn", "cnn+kfA"], ml=ml, iq_resid=d["iq_resid"])
fig, ax = plt.subplots(figsize=(12, 4)); ax.plot(d["hr_ref"], "k", lw=2, label="ECG")
for m, g in df.groupby("method"): ax.plot(g.t, g.hr, lw=0.8, label=m)
ax.legend(fontsize=8); ax.set_ylabel("HR (bpm)")"""),
]

comparison = [
    ("md", "# 05 · Final comparison on the locked test set\n\nSix subjects never used for tuning or training; "
           "all estimates in streaming (causal) mode. Produced by `make evaluate`."),
    ("code", SETUP),
    ("code", """\
from breathing_detection.stream import METHODS
met = pd.read_csv(RESULTS_DIR / "metrics.csv")
ov = met[met.level == "overall"].set_index("method").loc[METHODS]
ov[["hr_mae", "hr_rmse", "hr_within", "br_mae", "br_rmse", "br_within"]].round(2)"""),
    ("code", """\
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for a, rate in zip(ax, ("hr", "br")):
    t = met[met.level == "scenario"].pivot(index="method", columns="group", values=f"{rate}_mae").loc[METHODS]
    t.plot.bar(ax=a); a.set_title(f"{rate.upper()} MAE by scenario"); a.set_ylabel("MAE (per min)")
plt.tight_layout()"""),
    ("code", """\
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
for a, rate in zip(ax, ("hr", "br")):
    t = met[met.level == "subject"].pivot(index="method", columns="group", values=f"{rate}_mae").loc[METHODS]
    t.T.plot(ax=a, marker="o"); a.set_title(f"{rate.upper()} MAE per test subject"); a.legend(fontsize=7)
plt.tight_layout()"""),
    ("md", "Subject-level comparison with median-Welch (method 3): mean of per-subject MAE, difference "
           "(negative = better), 95 % bootstrap CI over the 6 test subjects, subjects improved."),
    ("code", """pd.read_csv(RESULTS_DIR / "comparison.csv").round(2)"""),
    ("code", """\
from IPython.display import Image, display
for r in ("hr", "br"): display(Image(filename=str(FIG_DIR / f"bland_altman_{r}.png"), width=900))"""),
]

for name, cells in [("01_explore", explore), ("02_fourier", fourier), ("03_kalman", kalman), ("04_ml", ml),
                    ("05_comparison", comparison)]:
    NB_DIR.mkdir(exist_ok=True)
    nbf.write(nb(cells), NB_DIR / f"{name}.ipynb")
    print("wrote", NB_DIR / f"{name}.ipynb")
