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

Stages: (a) BR window/segment, (b) HR window/segment, then motion threshold,
step detector and harmonic tolerance; (a) and (b) are repeated (coordinate
descent) until a pass changes nothing, at most 3 passes; (c) Kalman A (Q, R) for BR and HR, (d) Kalman B (mode,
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
from .fourier import V_MAX_MM_S, FourierParams, subbands
from .io import list_recordings
from .kalman import OscEKFParams, RateKFParams
from .preprocess import processed_path
from .split import grouped_folds, load_split
from .stream import CONFIG_FILE, StreamConfig, fourier_track, kalman_a, kfb_track, time_grid  # noqa: E501

TUNE_DIR = RESULTS_DIR / "tuning"
OFF_FACTOR = 1e9          # reject_factor that never fires (rejection off)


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


STATE_FILE = TUNE_DIR / "state.json"


def _save_state(summary: dict, base: FourierParams, done: list[str]) -> None:
    STATE_FILE.write_text(json.dumps({"summary": summary, "base": asdict(base), "done": done},
                                     indent=2, default=float))


def _params(d: dict) -> FourierParams:
    return FourierParams(**{**d, "harmonics": tuple(d["harmonics"])})


def _load_state() -> tuple[dict, FourierParams, list[str]]:
    st = json.loads(STATE_FILE.read_text())
    return st["summary"], _params(st["base"]), st["done"]


def _save_grid(table: pd.DataFrame, name: str, n_pass: int) -> None:
    """Write the grid table (latest pass under the plain name, every pass numbered)."""
    table.to_csv(TUNE_DIR / f"{name}.csv", index=False)
    table.to_csv(TUNE_DIR / f"{name}_pass{n_pass}.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="use a third of the training recordings")
    ap.add_argument("--resume", action="store_true", help="skip the stages recorded in results/tuning/state.json")
    args = ap.parse_args()
    TUNE_DIR.mkdir(parents=True, exist_ok=True)
    recs = train_recordings()
    if args.quick:
        recs = recs[::3]
    print(f"Tuning on {len(recs)} training recordings from {len({s for s, _ in recs})} subjects")
    summary, base, done = _load_state() if args.resume else ({}, FourierParams(), [])

    def stage(key, fn):
        """Run one stage unless a resumed state already holds it; checkpoint afterwards."""
        nonlocal base
        if key in done:
            return
        base = fn(base)
        done.append(key)
        _save_state(summary, base, done)

    def stage_br(b):
        grid = [replace(b, br_win_s=w, br_seg_s=s)
                for w, s in itertools.product([30, 45, 60, 90, 120], [10, 15, 20, 30, 45]) if s <= w / 1.5]
        best, cv, tr, tab, _ = _run_fourier_grid(recs, grid, args.jobs, "br")
        _save_grid(_grid_table(grid, tab, "", ["br_win_s", "br_seg_s"]), "fourier_br", n_pass)
        summary["fourier_br"] = {"best": {"br_win_s": grid[best].br_win_s, "br_seg_s": grid[best].br_seg_s},
                                 "train_mae": tr, "cv_mae": cv, "pass": n_pass}
        print("BR:", summary["fourier_br"], flush=True)
        return grid[best]

    def stage_hr_window(b):
        grid = [replace(b, hr_win_s=w, hr_seg_s=s)
                for w, s in itertools.product([10, 16, 20, 30, 45, 60], [5, 6, 8, 10, 15]) if s <= w / 1.5]
        best, cv, tr, tab, _ = _run_fourier_grid(recs, grid, args.jobs, "hr")
        _save_grid(_grid_table(grid, tab, "", ["hr_win_s", "hr_seg_s"]), "fourier_hr_window", n_pass)
        summary["fourier_hr_window"] = {"best": {"hr_win_s": grid[best].hr_win_s, "hr_seg_s": grid[best].hr_seg_s},
                                        "train_mae": tr, "cv_mae": cv, "pass": n_pass}
        print("HR window:", summary["fourier_hr_window"], flush=True)
        return grid[best]

    def stage_rejection(b):
        """Segment-rejection threshold, step detector and harmonic tolerance.

        Method 3 *is* median-Welch with segment rejection and harmonic
        rejection, so the selection is restricted to configurations where both
        are switched on; only their thresholds are tuned. The "off" rows are
        evaluated as an ablation (reported, never selected). Segment rejection
        also acts on the BR spectrum, so selection uses the sum of the
        per-subject HR and BR MAE.
        """
        rej = [(5.0, V_MAX_MM_S), (8.0, V_MAX_MM_S), (12.0, V_MAX_MM_S), (20.0, V_MAX_MM_S),
               (OFF_FACTOR, float("inf"))]                       # last pair = rejection off
        grid = [replace(b, reject_factor=r, v_max=v, harmonic_tol_hz=h)
                for (r, v), h in itertools.product(rej, [0.0, 0.01, 0.02, 0.03])]
        jobs_args = [(s, sc, list(enumerate(grid))) for s, sc in recs]
        with ProcessPoolExecutor(args.jobs) as ex:
            df = pd.concat(ex.map(_fourier_job, jobs_args), ignore_index=True)
        tab_hr, tab_br = per_subject_mae(df, "hr"), per_subject_mae(df, "br")
        allowed = [i for i, g in enumerate(grid) if g.reject_factor < OFF_FACTOR and g.harmonic_tol_hz > 0]
        best, cv, tr = select_with_cv((tab_hr + tab_br).loc[allowed])
        out = _grid_table(grid, tab_hr, "", ["reject_factor", "v_max", "harmonic_tol_hz"])
        out = out.rename(columns={"train_mae": "hr_train_mae"})
        out["br_train_mae"] = tab_br.mean(axis=1).to_numpy()
        out["selectable"] = [i in allowed for i in range(len(grid))]
        _save_grid(out, "fourier_rejection", n_pass)
        off = [i for i, g in enumerate(grid) if g.reject_factor >= OFF_FACTOR and g.harmonic_tol_hz == 0][0]
        summary["fourier_rejection"] = {
            "best": {"reject_factor": grid[best].reject_factor, "v_max": grid[best].v_max,
                     "harmonic_tol_hz": grid[best].harmonic_tol_hz},
            "train_mae_hr_plus_br": tr, "cv_mae_hr_plus_br": cv,
            "hr_train_mae": float(tab_hr.loc[best].mean()), "br_train_mae": float(tab_br.loc[best].mean()),
            "ablation_no_rejection": {"hr_train_mae": float(tab_hr.loc[off].mean()),
                                      "br_train_mae": float(tab_br.loc[off].mean())},
            "pass": n_pass}
        print("Rejection:", summary["fourier_rejection"], flush=True)
        return grid[best]

    # (a)+(b): coordinate descent over the three Fourier parameter groups,
    # repeated until a full pass changes nothing (at most 3 passes).
    for n_pass in range(1, 4):
        # configuration at the start of this pass (kept in the state for --resume)
        starts = summary.setdefault("pass_start", {})
        if str(n_pass) not in starts:
            starts[str(n_pass)] = asdict(base)
        at_start = _params(starts[str(n_pass)])
        stage(f"p{n_pass}_br", stage_br)
        stage(f"p{n_pass}_hr_window", stage_hr_window)
        stage(f"p{n_pass}_rejection", stage_rejection)
        summary["fourier_passes"] = n_pass
        if base == at_start or (n_pass == 1 and args.quick):
            break
        if n_pass == 3:
            print("pass 3 still changed the configuration; stopping at the 3-pass limit", flush=True)
        elif f"p{n_pass + 1}_br" not in done:
            print(f"pass {n_pass} changed the configuration -> another pass", flush=True)
    print("Fourier configuration:", asdict(base), flush=True)

    # final Fourier tracks of the training set (also cached for the ML stage) -----------
    cache = CACHE_DIR / "train_tracks.parquet"
    if "tracks" in done and cache.exists():
        tracks = pd.read_parquet(cache)
    else:
        with ProcessPoolExecutor(args.jobs) as ex:
            tracks = pd.concat(ex.map(_fourier_job_full, [(s, sc, base) for s, sc in train_recordings()]),
                               ignore_index=True)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tracks.to_parquet(cache, index=False)
        done.append("tracks")
        _save_state(summary, base, done)
    tr_tracks = tracks[tracks.subject.isin({s for s, _ in recs})]

    cfg = StreamConfig(fourier=base)
    cfg.conf_ref_hr = float(tr_tracks.hr_conf.median())
    cfg.conf_ref_br = float(tr_tracks.br_conf.median())

    # (c) Kalman A ------------------------------------------------------------------------
    # q (process noise) and r0 (measurement noise at reference confidence) span
    # ~3 decades each, so the selected pair is not limited by the grid.
    for rate, band in (("hr", CARD_BAND), ("br", RESP_BAND)):
        key = f"kalman_a_{rate}"
        if key in done:
            setattr(cfg, f"kfa_{rate}", RateKFParams(**summary[key]["best"]))
            continue
        if rate == "hr":
            qs, rs = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 5.0], [4.0, 16.0, 64.0, 256.0, 1024.0]
        else:
            qs, rs = [0.0002, 0.0005, 0.002, 0.01, 0.05, 0.2, 1.0], [0.25, 1.0, 4.0, 16.0, 64.0, 256.0]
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
        summary[key] = {"best": asdict(grid[best]), "train_mae": tr, "cv_mae": cv}
        print(f"Kalman A {rate}:", summary[key], flush=True)
        done.append(key)
        _save_state(summary, base, done)

    # (d) Kalman B (first 300 s of each recording to bound the cost) ----------------------
    # Two rounds: a coarse grid over both measurement modes, then a local grid
    # around the coarse optimum (its mode; q_fc x0.1..3, q_fr x0.3..3, r x0.5..2).
    # The local grid contains the coarse optimum, so it can only improve on it.
    def kfb_round(key, grid_b):
        cfgs = [(i, replace(cfg, kfb=g)) for i, g in enumerate(grid_b)]
        jobs_args = [(s, sc, cfgs, base, 300.0) for s, sc in recs]
        with ProcessPoolExecutor(args.jobs) as ex:
            dfb = pd.concat(ex.map(_kfb_job, jobs_args), ignore_index=True)
        tab_hr, tab_br = per_subject_mae(dfb, "hr"), per_subject_mae(dfb, "br")
        best, cv, tr = select_with_cv(tab_hr + tab_br)      # select on HR + BR jointly
        tb = pd.DataFrame([asdict(g) for g in grid_b])
        tb["hr_train_mae"] = tab_hr.mean(axis=1).to_numpy()
        tb["br_train_mae"] = tab_br.mean(axis=1).to_numpy()
        tb.to_csv(TUNE_DIR / f"{key}.csv", index=False)
        summary[key] = {"best": asdict(grid_b[best]), "train_mae_hr_plus_br": tr, "cv_mae_hr_plus_br": cv,
                        "hr_train_mae": float(tab_hr.loc[best].mean()),
                        "br_train_mae": float(tab_br.loc[best].mean())}
        print(f"{key}:", summary[key], flush=True)
        done.append(key)
        _save_state(summary, base, done)

    if "kalman_b" not in done:
        kfb_round("kalman_b", [OscEKFParams(mode=mode, q_fc=qfc, q_fr=qfr, r_resp=rr, r_card=rr / 20)
                               for mode, qfc, qfr, rr in itertools.product(
                                   ["joint", "split"], [1e-3, 1e-2, 1e-1], [1e-6, 1e-5, 1e-4], [0.03, 0.1, 0.3])])
    if "kalman_b_refine" not in done:
        c = OscEKFParams(**summary["kalman_b"]["best"])
        kfb_round("kalman_b_refine", [replace(c, q_fc=c.q_fc * a, q_fr=c.q_fr * b, r_resp=c.r_resp * r,
                                              r_card=c.r_resp * r / 20)
                                      for a, b, r in itertools.product([0.1, 0.3, 1.0, 3.0], [0.3, 1.0, 3.0],
                                                                       [0.5, 1.0, 2.0])])
    cfg.kfb = OscEKFParams(**summary["kalman_b_refine"]["best"])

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
