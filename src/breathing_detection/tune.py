"""Tune the classical pipeline on the 24 training subjects (never the test set).

    python -m breathing_detection.tune [--jobs 4] [--quick]

Selection procedure (the same for every parameter group):

1. Evaluate every configuration of a small grid on every training recording,
   in streaming mode, and record each subject's MAE.
2. **Grouped CV estimate**: for each of 4 subject folds, choose the
   configuration with the lowest mean per-subject MAE on the other 3 folds and
   score it on the held-out fold. The mean of those held-out scores is an
   honest estimate of how well the *selection procedure* generalises.
3. The final configuration is the best one on all 24 training subjects.

Stages: (a) BR window/segment, (b) HR window/segment, motion threshold and
harmonic tolerance, (c) Kalman A (Q, R) for BR and HR, (d) Kalman B (mode,
process and measurement noise) on the first 300 s of each recording.
Results: ``results/tuning/*.csv`` and ``results/models/stream_config.json``.
The per-second Fourier tracks of the training set (final configuration) are
cached in ``results/cache/train_tracks.parquet`` for the ML stage.
"""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from .config import CACHE_DIR, CARD_BAND, EVAL_START_S, RESP_BAND, RESULTS_DIR
from .fourier import FourierParams, subbands
from .io import list_recordings
from .kalman import OscEKFParams, RateKFParams
from .preprocess import processed_path
from .split import grouped_folds, load_split
from .stream import CONFIG_FILE, StreamConfig, fourier_track, kalman_a, kfb_track, time_grid  # noqa: E501

TUNE_DIR = RESULTS_DIR / "tuning"


def load_processed(subject: str, scenario: str) -> dict:
    d = np.load(processed_path(subject, scenario), allow_pickle=False)
    return {k: d[k] for k in d.files} | {"fs": float(d["fs"])}


def train_recordings() -> list[tuple[str, str]]:
    train = set(load_split()["train"])
    return [(s, sc) for s, sc, _ in list_recordings() if s in train]


# ---------------------------------------------------------------------------
# workers
# ---------------------------------------------------------------------------
def _fourier_job(args):
    subject, scenario, prm_list = args
    d = load_processed(subject, scenario)
    sig = subbands(d["disp"], d["fs"])
    tg = time_grid(len(d["disp"]), d["fs"])
    out = []
    for ci, prm in prm_list:
        df = fourier_track(sig, d["fs"], prm, tg)
        df = df[df.t >= EVAL_START_S]
        t = df.t.to_numpy()
        out.append(pd.DataFrame({"cfg": ci, "subject": subject, "scenario": scenario, "t": t,
                                 "br": df.br.to_numpy(), "hr": df.hr.to_numpy(),
                                 "ref_br": d["br_ref"][t], "ref_hr": d["hr_ref"][t]}))
    return pd.concat(out)


def _kfb_job(args):
    subject, scenario, cfg_list, fourier_prm, max_s = args
    d = load_processed(subject, scenario)
    n = min(len(d["disp"]), int(max_s * d["fs"]))
    sig = subbands(d["disp"][:n], d["fs"])
    tg = time_grid(n, d["fs"])
    first = fourier_track(sig, d["fs"], fourier_prm, tg[:1]).iloc[0]
    out = []
    for ci, cfg in cfg_list:
        df = kfb_track(sig, d["fs"], cfg, tg, first.br / 60, first.hr / 60)
        df = df[df.t >= EVAL_START_S]
        t = df.t.to_numpy()
        out.append(pd.DataFrame({"cfg": ci, "subject": subject, "scenario": scenario, "t": t,
                                 "br": df.br.to_numpy(), "hr": df.hr.to_numpy(),
                                 "ref_br": d["br_ref"][t], "ref_hr": d["hr_ref"][t]}))
    return pd.concat(out)


# ---------------------------------------------------------------------------
# selection with grouped CV
# ---------------------------------------------------------------------------
def per_subject_mae(df: pd.DataFrame, rate: str) -> pd.DataFrame:
    """[cfg x subject] table of per-subject MAE."""
    e = (df[rate] - df[f"ref_{rate}"]).abs()
    return df.assign(err=e).groupby(["cfg", "subject"]).err.mean().unstack("subject")


def select_with_cv(table: pd.DataFrame, k: int = 4) -> tuple[int, float, float]:
    """Return (best_cfg_on_all, cv_mae, train_mae_of_best)."""
    subjects = list(table.columns)
    cv = []
    for fit, val in grouped_folds(subjects, k):
        best = table[fit].mean(axis=1).idxmin()
        cv.append(table.loc[best, val].mean())
    best_all = table.mean(axis=1).idxmin()
    return int(best_all), float(np.mean(cv)), float(table.loc[best_all].mean())


def _run_fourier_grid(recs, grid, jobs, rate):
    jobs_args = [(s, sc, list(enumerate(grid))) for s, sc in recs]
    with ProcessPoolExecutor(jobs) as ex:
        df = pd.concat(ex.map(_fourier_job, jobs_args), ignore_index=True)
    tab = per_subject_mae(df, rate)
    best, cv, tr = select_with_cv(tab)
    return best, cv, tr, tab, df


def _grid_table(grid, tab, cv_note, fields):
    rows = [{**{f: getattr(p, f) for f in fields}, "train_mae": tab.loc[i].mean()} for i, p in enumerate(grid)]
    out = pd.DataFrame(rows)
    out.attrs["note"] = cv_note
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="use a third of the training recordings")
    args = ap.parse_args()
    TUNE_DIR.mkdir(parents=True, exist_ok=True)
    recs = train_recordings()
    if args.quick:
        recs = recs[::3]
    print(f"Tuning on {len(recs)} training recordings from {len({s for s, _ in recs})} subjects")
    summary = {}
    base = FourierParams()

    # (a) BR: window and segment length -------------------------------------------------
    grid = [replace(base, br_win_s=w, br_seg_s=s)
            for w, s in itertools.product([30, 45, 60], [10, 15, 20, 30]) if s <= w / 1.5]
    best, cv, tr, tab, _ = _run_fourier_grid(recs, grid, args.jobs, "br")
    _grid_table(grid, tab, "", ["br_win_s", "br_seg_s"]).to_csv(TUNE_DIR / "fourier_br.csv", index=False)
    base = grid[best]
    summary["fourier_br"] = {"best": {"br_win_s": base.br_win_s, "br_seg_s": base.br_seg_s},
                             "train_mae": tr, "cv_mae": cv}
    print("BR:", summary["fourier_br"])

    # (b) HR: window/segment, then motion threshold, step detector and harmonic tolerance -------
    grid = [replace(base, hr_win_s=w, hr_seg_s=s)
            for w, s in itertools.product([10, 16, 20], [5, 6, 8, 10]) if s <= w / 1.5]
    best, cv, tr, tab, _ = _run_fourier_grid(recs, grid, args.jobs, "hr")
    _grid_table(grid, tab, "", ["hr_win_s", "hr_seg_s"]).to_csv(TUNE_DIR / "fourier_hr_window.csv", index=False)
    base = grid[best]
    summary["fourier_hr_window"] = {"best": {"hr_win_s": base.hr_win_s, "hr_seg_s": base.hr_seg_s},
                                    "train_mae": tr, "cv_mae": cv}
    print("HR window:", summary["fourier_hr_window"])

    grid = [replace(base, reject_factor=r, v_max=v, harmonic_tol_hz=h)
            for r, v, h in itertools.product([2.5, 3.0, 5.0, 1e9], [25.0, float("inf")], [0.03, 0.05, 0.08])]
    best, cv, tr, tab, _ = _run_fourier_grid(recs, grid, args.jobs, "hr")
    _grid_table(grid, tab, "", ["reject_factor", "v_max", "harmonic_tol_hz"]).to_csv(
        TUNE_DIR / "fourier_hr_rejection.csv", index=False)
    base = grid[best]
    summary["fourier_hr_rejection"] = {"best": {"reject_factor": base.reject_factor, "v_max": base.v_max,
                                                "harmonic_tol_hz": base.harmonic_tol_hz},
                                       "train_mae": tr, "cv_mae": cv}
    print("HR rejection:", summary["fourier_hr_rejection"])

    # final Fourier tracks of the training set (also cached for the ML stage) -----------
    with ProcessPoolExecutor(args.jobs) as ex:
        tracks = pd.concat(ex.map(_fourier_job_full, [(s, sc, base) for s, sc in train_recordings()]),
                           ignore_index=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tracks.to_parquet(CACHE_DIR / "train_tracks.parquet", index=False)
    tr_tracks = tracks[tracks.subject.isin({s for s, _ in recs})]

    cfg = StreamConfig(fourier=base)
    cfg.conf_ref_hr = float(tr_tracks.hr_conf.median())
    cfg.conf_ref_br = float(tr_tracks.br_conf.median())

    # (c) Kalman A ------------------------------------------------------------------------
    for rate, band in (("hr", CARD_BAND), ("br", RESP_BAND)):
        qs = [0.01, 0.05, 0.2, 1.0, 5.0] if rate == "hr" else [0.002, 0.01, 0.05, 0.2, 1.0]
        rs = [1.0, 4.0, 16.0, 64.0] if rate == "hr" else [0.25, 1.0, 4.0, 16.0]
        grid = [RateKFParams(q=q, r0=r) for q, r in itertools.product(qs, rs)]
        conf_ref = cfg.conf_ref_hr if rate == "hr" else cfg.conf_ref_br
        rows = []
        for ci, prm in enumerate(grid):
            for (s, sc), g in tr_tracks.groupby(["subject", "scenario"], sort=False):
                g = g.sort_values("t")
                z, _ = kalman_a(g[rate].to_numpy(), (g[f"{rate}_conf"] / conf_ref).to_numpy(), prm,
                                (60 * band[0], 60 * band[1]))
                m = g.t.to_numpy() >= EVAL_START_S
                rows.append(pd.DataFrame({"cfg": ci, "subject": s, rate: z[m], f"ref_{rate}": g[f"ref_{rate}"].to_numpy()[m]}))
        df = pd.concat(rows)
        tab = per_subject_mae(df, rate)
        best, cv, tr = select_with_cv(tab)
        pd.DataFrame([{"q": p.q, "r0": p.r0, "train_mae": tab.loc[i].mean()} for i, p in enumerate(grid)]).to_csv(
            TUNE_DIR / f"kalman_a_{rate}.csv", index=False)
        setattr(cfg, f"kfa_{rate}", grid[best])
        summary[f"kalman_a_{rate}"] = {"best": asdict(grid[best]), "train_mae": tr, "cv_mae": cv}
        print(f"Kalman A {rate}:", summary[f"kalman_a_{rate}"])

    # (d) Kalman B (first 300 s of each recording to bound the cost) ----------------------
    grid_b = []
    for mode, qfc, qfr, rr in itertools.product(["joint", "split"], [1e-4, 1e-3, 1e-2], [1e-5, 1e-4], [0.01, 0.1]):
        grid_b.append(replace(cfg, kfb=OscEKFParams(mode=mode, q_fc=qfc, q_fr=qfr, r_resp=rr,
                                                   r_card=rr / 20)))
    jobs_args = [(s, sc, list(enumerate(grid_b)), base, 300.0) for s, sc in recs]
    with ProcessPoolExecutor(args.jobs) as ex:
        dfb = pd.concat(ex.map(_kfb_job, jobs_args), ignore_index=True)
    rows = []
    for rate in ("hr", "br"):
        tab = per_subject_mae(dfb, rate)
        rows.append(tab.mean(axis=1).rename(f"{rate}_train_mae"))
    # select on HR + BR jointly (sum of the two per-subject MAEs)
    tab = per_subject_mae(dfb, "hr") + per_subject_mae(dfb, "br")
    best, cv, tr = select_with_cv(tab)
    tb = pd.DataFrame([asdict(g.kfb) for g in grid_b])
    tb = pd.concat([tb, *[r.reset_index(drop=True) for r in rows]], axis=1)
    tb.to_csv(TUNE_DIR / "kalman_b.csv", index=False)
    cfg.kfb = grid_b[best].kfb
    summary["kalman_b"] = {"best": asdict(cfg.kfb), "train_mae_hr_plus_br": tr, "cv_mae_hr_plus_br": cv,
                           "hr_train_mae": float(rows[0].iloc[best]), "br_train_mae": float(rows[1].iloc[best])}
    print("Kalman B:", summary["kalman_b"])

    cfg.kfa_hr_ml, cfg.kfa_br_ml = cfg.kfa_hr, cfg.kfa_br   # re-tuned in the ML stage
    cfg.to_json(CONFIG_FILE)
    (TUNE_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"wrote {CONFIG_FILE}")


def _fourier_job_full(args):
    """Final-configuration Fourier track with every column (confidences, candidates) + references."""
    subject, scenario, prm = args
    d = load_processed(subject, scenario)
    sig = subbands(d["disp"], d["fs"])
    tg = time_grid(len(d["disp"]), d["fs"])
    df = fourier_track(sig, d["fs"], prm, tg)
    t = df.t.to_numpy()
    df["ref_br"], df["ref_hr"] = d["br_ref"][t], d["hr_ref"][t]
    df["subject"], df["scenario"] = subject, scenario
    df["in_event"] = d["event_mask"][t]
    return df


if __name__ == "__main__":
    main()
