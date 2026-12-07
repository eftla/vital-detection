"""Build the dashboard's replay cache for the test recordings.

    python -m breathing_detection.replay [--jobs 4]

For each test recording, ``results/cache/replay/<subject>_<scenario>.npz`` holds
everything the dashboard draws besides the per-second estimates (which come from
results/estimates.parquet):

* causal sub-band signals at 50 Hz (displacement, 0.1–3 Hz, respiration, cardiac),
* causal motion flags (the detector used by median-Welch and Model B),
* Model B's reconstructed respiration and cardiac waveforms (25 Hz),
* reference ECG (100 Hz) and impedance Z0 (25 Hz), R-peaks, breaths, events.

All of it is computed causally, so what the dashboard shows at playback time t
never depends on data after t (the spectrum is recomputed live from the
trailing window).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .config import CACHE_DIR
from .fourier import causal_motion_mask, subbands
from .stream import fourier_track, kfb_track, load_config, time_grid

REPLAY_DIR = CACHE_DIR / "replay"


def replay_path(subject: str, scenario: str):
    return REPLAY_DIR / f"{subject}_{scenario}.npz"


def build(args) -> str:
    subject, scenario = args
    from .tune import load_processed

    cfg = load_config()
    d = load_processed(subject, scenario)
    fs = d["fs"]
    sig = subbands(d["disp"], fs)
    fp = cfg.fourier
    motion = causal_motion_mask(sig["card"], sig["disp"], fs, fp.reject_factor, fp.ref_span_s, fp.v_max)
    tg = time_grid(len(d["disp"]), fs)
    first = fourier_track(sig, fs, fp, tg[:1]).iloc[0]
    _, wav, fsd = kfb_track(sig, fs, cfg, tg, first.br / 60, first.hr / 60, keep_waveforms=True)
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        replay_path(subject, scenario),
        fs=fs, disp=d["disp"], band=sig["band"].astype(np.float32), resp=sig["resp"].astype(np.float32),
        card=sig["card"].astype(np.float32), motion=motion,
        fs_kfb=fsd, kfb_resp=wav["resp_hat"].astype(np.float32), kfb_card=wav["card_hat"].astype(np.float32),
        ecg=d["ecg"], fs_ecg=d["fs_ecg"], z0=d["z0"], fs_z0=d["fs_z0"],
        rpeaks=d["rpeaks"], breaths=d["breaths"], events=d["events"],
        hr_ref=d["hr_ref"], br_ref=d["br_ref"],
    )
    return f"{subject}_{scenario}"


def main() -> None:
    from .io import list_recordings
    from .split import load_split

    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--subjects", nargs="+", metavar="GDNxxxx", help="only these (test) subjects")
    args = ap.parse_args()
    test = set(load_split()["test"])
    recs = [(s, sc) for s, sc, _ in list_recordings() if s in test and (not args.subjects or s in args.subjects)]
    if not recs:
        raise SystemExit("no processed test recordings found (run the download + preprocess steps first)")
    with ProcessPoolExecutor(args.jobs) as ex:
        for name in ex.map(build, recs):
            print("replay cache:", name)


if __name__ == "__main__":
    main()
