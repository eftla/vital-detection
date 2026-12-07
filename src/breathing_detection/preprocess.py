"""Preprocess every recording once: demodulated radar + references -> data/processed/*.npz.

    python -m breathing_detection.preprocess [--jobs 4] [--force]

The expensive, method-independent work happens here: decimation from 2 kHz,
I/Q calibration, demodulation, R-peak and breath detection. All estimators
then work on the 50 Hz displacement signal.
A summary table (``data/processed/summary.csv``) records calibration quality
and reference sanity checks for every recording.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal as ss

from .config import FS, PROCESSED_DIR
from .demod import demodulate
from .io import list_recordings, load_recording
from .reference import br_reference, events_to_seconds, hr_reference


def processed_path(subject: str, scenario: str) -> Path:
    return PROCESSED_DIR / f"{subject}_{scenario}.npz"


def _spectral_br(z0: np.ndarray, fs: float, n_sec: int, win_s: float = 60.0) -> np.ndarray:
    """Independent BR cross-check: peak of the Z0 spectrum in a centred 60 s window (every 10 s)."""
    out = np.full(n_sec, np.nan)
    sos = ss.butter(2, [0.05, 0.8], btype="band", fs=fs, output="sos")
    y = ss.sosfiltfilt(sos, np.nan_to_num(z0 - np.nanmedian(z0)))
    half = int(win_s / 2 * fs)
    for t in range(int(win_s / 2), n_sec - int(win_s / 2), 10):
        seg = y[int(t * fs) - half:int(t * fs) + half]
        f, p = ss.welch(seg, fs=fs, nperseg=len(seg), nfft=8192)
        band = (f >= 0.1) & (f <= 0.7)
        out[t] = 60 * f[band][np.argmax(p[band])]
    return out


def process_one(subject: str, scenario: str, force: bool = False) -> dict:
    out = processed_path(subject, scenario)
    rec = load_recording(subject, scenario)
    n_sec = int(np.floor(rec.duration)) + 1
    if out.exists() and not force:
        d = np.load(out, allow_pickle=False)
        return {k: d[k].item() for k in d.files if d[k].ndim == 0 and k.startswith("s_")} | {
            "subject": subject, "scenario": scenario}

    dem = demodulate(rec.radar_i, rec.radar_q, rec.fs_radar, FS)
    hr, rpeaks, lead = hr_reference(rec.ecg1, rec.ecg2, rec.fs_ecg, rec.duration)
    apnea = rec.events if scenario in ("Apnea", "Valsalva") else []
    br, breaths = br_reference(rec.z0, rec.fs_z0, rec.duration, apnea)

    # Reference waveforms for the dashboard (lightly decimated).
    ecg = rec.ecg1 if lead == "ecg1" else rec.ecg2
    ecg_ds = ss.decimate(np.nan_to_num(ecg), 20, ftype="fir")          # 100 Hz
    z0_ds = ss.decimate(np.nan_to_num(rec.z0, nan=np.nanmedian(rec.z0)), 4, ftype="fir")  # 25 Hz

    # Sanity statistics.
    stats = {"subject": subject, "scenario": scenario}
    br_spec = _spectral_br(rec.z0, rec.fs_z0, n_sec)
    m = np.isfinite(br_spec) & np.isfinite(br)
    stats["s_br_vs_z0spectrum_mae"] = float(np.mean(np.abs(br[m] - br_spec[m]))) if m.any() else np.nan
    if rec.tfm_hr is not None and len(rec.tfm_hr) > 10:
        ok = np.isfinite(rec.tfm_hr) & np.isfinite(rec.tfm_hr_time)
        g = np.arange(n_sec)
        tfm = np.convolve(np.interp(g, rec.tfm_hr_time[ok], rec.tfm_hr[ok]), np.ones(8) / 8, "same")
        mm = np.isfinite(hr) & (g > 10) & (g < min(rec.tfm_hr_time[ok][-1], n_sec) - 10)
        stats["s_hr_vs_tfm_mae"] = float(np.mean(np.abs(hr[mm] - tfm[mm])))
    else:
        stats["s_hr_vs_tfm_mae"] = np.nan
    stats.update({
        "s_duration": float(rec.duration),
        "s_calib_method": dem.calibration.method,
        "s_calib_resid": dem.calibration.fit_residual,
        "s_iq_resid_median": float(np.median(np.abs(dem.iq_resid))),
        "s_hr_nan_frac": float(np.mean(~np.isfinite(hr))),
        "s_br_nan_frac": float(np.mean(~np.isfinite(br))),
        "s_hr_mean": float(np.nanmean(hr)),
        "s_br_mean": float(np.nanmean(br)),
        "s_ecg_lead": lead,
        "s_disp_ptp_mm": float(np.ptp(dem.disp)),
    })

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ev = np.array(rec.events, float).reshape(-1, 2)
    np.savez_compressed(
        out,
        fs=FS,
        disp=dem.disp.astype(np.float32),
        iq=dem.iq.astype(np.complex64),
        iq_resid=dem.iq_resid.astype(np.float32),
        hr_ref=hr.astype(np.float32),
        br_ref=br.astype(np.float32),
        event_mask=events_to_seconds(rec.events, n_sec),
        events=ev,
        rpeaks=rpeaks,
        breaths=breaths,
        ecg=ecg_ds.astype(np.float32),
        fs_ecg=100.0,
        z0=z0_ds.astype(np.float32),
        fs_z0=25.0,
        tfm_hr=(rec.tfm_hr if rec.tfm_hr is not None else np.array([])).astype(np.float32),
        tfm_hr_t=(rec.tfm_hr_time if rec.tfm_hr_time is not None else np.array([])),
        **{k: np.array(v) for k, v in stats.items() if k.startswith("s_")},
    )
    return stats


def _job(args):
    return process_one(*args)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--subjects", nargs="+", metavar="GDNxxxx", help="only these subjects")
    args = ap.parse_args()
    recs = [(s, sc, args.force) for s, sc, _ in list_recordings() if not args.subjects or s in args.subjects]
    if not recs:
        raise SystemExit("No .mat files found - run `python scripts/download_data.py` first.")
    with ProcessPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(_job, recs))
    df = pd.DataFrame(rows).sort_values(["subject", "scenario"])
    if args.subjects:     # partial run: update the summary rows of these subjects only
        old = PROCESSED_DIR / "summary.csv"
        if old.exists():
            prev = pd.read_csv(old)
            df = pd.concat([prev[~prev.subject.isin(args.subjects)], df]).sort_values(["subject", "scenario"])
    df.to_csv(PROCESSED_DIR / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.describe(include="all").T[["count", "mean", "min", "max"]])
    print(f"wrote {len(df)} recordings to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
