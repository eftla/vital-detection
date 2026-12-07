"""Train all ML components on the 24 training subjects (grouped-by-subject CV).

    python -m breathing_detection.ml.train [--jobs 4] [--skip-cnn | --only-cnn]

Requires ``python -m breathing_detection.tune`` first (it writes the tuned
classical configuration and caches the training-set Fourier tracks).

Steps
-----
1. Window features for every training second (``features.window_features``).
2. **Quality classifiers** (HR and BR): LightGBM; num_leaves × rounds chosen
   by 4-fold grouped CV (log-loss). Out-of-fold probabilities are kept and used
   to tune Kalman Model A's (q, r0) for R = r0 / p_clean, so the Kalman filter
   is tuned on predictions the classifier did not see in training.
3. **Harmonic picker**: LightGBM candidate scorer, grouped CV, compared with
   the rule-based pick on the same folds.
4. **CNN HR regressor**: width chosen by 3-fold grouped CV; out-of-fold
   predictions tune Kalman A for the CNN; final model trained on all 24
   training subjects. The CNN needs nothing from ``tune``, so
   ``--only-cnn`` can run while tuning is in progress (results in
   ``results/tuning/cnn_summary.json``, merged into ``stream_config.json``).

Outputs: ``results/models/{quality_hr,quality_br,harmonic}.txt``,
``results/models/cnn_hr.pt``, an updated ``stream_config.json`` and
``results/tuning/ml_summary.json``.
"""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from ..config import CACHE_DIR, CARD_BAND, EVAL_START_S, MODELS_DIR, RESP_BAND
from ..features import candidate_features, window_features
from ..fourier import subbands
from ..kalman import RateKFParams
from ..split import grouped_folds, load_split
from ..stream import CONFIG_FILE, kalman_a, load_config, time_grid
from ..tune import TUNE_DIR, load_processed, per_subject_mae, select_with_cv
from .cnn import CNNParams, CNNRegressor
from .harmonic import HarmonicPicker, candidate_labels
from .quality import QualityModel, weak_labels


# ---------------------------------------------------------------------------
def _features_job(args):
    subject, scenario, track = args
    cfg = load_config()
    d = load_processed(subject, scenario)
    sig = subbands(d["disp"], d["fs"])
    tg = track.t.to_numpy()
    f = window_features(track, sig, d["fs"], tg, cfg.fourier, d["iq_resid"])
    f.insert(0, "t", tg)
    f.insert(0, "scenario", scenario)
    f.insert(0, "subject", subject)
    return f


def _cnn_recs_job(args):
    subject, scenario, step = args
    d = load_processed(subject, scenario)
    sig = subbands(d["disp"], d["fs"])
    t = time_grid(len(d["disp"]), d["fs"])
    hr = d["hr_ref"][t].astype(float)
    return {"subject": subject, "scenario": scenario, "band": sig["band"].astype(np.float32),
            "card": sig["card"].astype(np.float32), "fs": d["fs"], "t_all": t.astype(float), "hr_all": hr,
            "t": t[::step][np.isfinite(hr[::step])].astype(float), "hr": hr[::step][np.isfinite(hr[::step])]}


def _save_kfa_grid(grid, tab, name):
    pd.DataFrame([{"q": p.q, "r0": p.r0, "train_mae": tab.loc[i].mean()} for i, p in enumerate(grid)]).to_csv(
        TUNE_DIR / f"{name}.csv", index=False)


def _kfa_table(df, rate, p_col, grid, band):
    rows = []
    for ci, prm in enumerate(grid):
        for (s, sc), g in df.groupby(["subject", "scenario"], sort=False):
            g = g.sort_values("t")
            z, _ = kalman_a(g[rate].to_numpy(), g[p_col].to_numpy(), prm, (60 * band[0], 60 * band[1]))
            m = g.t.to_numpy() >= EVAL_START_S
            rows.append(pd.DataFrame({"cfg": ci, "subject": s, rate: z[m], f"ref_{rate}": g[f"ref_{rate}"].to_numpy()[m]}))
    return per_subject_mae(pd.concat(rows), rate)


# LightGBM capacity grid (num_leaves x boosting rounds), shared by both models
LGB_GRID = list(itertools.product([3, 7, 15, 31], [30, 100, 300]))


# ---------------------------------------------------------------------------
def train_quality(feats: pd.DataFrame, tracks: pd.DataFrame, folds, summary: dict, cfg) -> None:
    grid = LGB_GRID
    for rate, band in (("hr", CARD_BAND), ("br", RESP_BAND)):
        y = weak_labels(tracks, rate)
        ok = np.isfinite(y)
        X, yy, subj = feats[ok], y[ok], tracks.subject.to_numpy()[ok]
        scores = []
        for leaves, rounds in grid:
            ll = []
            for fit, val in folds:
                tr_m, va_m = np.isin(subj, fit), np.isin(subj, val)
                m = QualityModel().fit(X[tr_m], yy[tr_m], rounds, num_leaves=leaves)
                ll.append(log_loss(yy[va_m], np.clip(m.predict_proba(X[va_m]), 1e-6, 1 - 1e-6)))
            scores.append(np.mean(ll))
        leaves, rounds = grid[int(np.argmin(scores))]
        # out-of-fold probabilities with the chosen hyper-parameters (for every second, also
        # those without a reference, so Kalman A sees an uninterrupted series)
        oof = np.full(len(tracks), np.nan)
        subj_all = tracks.subject.to_numpy()
        for fit, val in folds:
            tr_m = np.isin(subj, fit)
            m = QualityModel().fit(X[tr_m], yy[tr_m], rounds, num_leaves=leaves)
            va_all = np.isin(subj_all, val)
            oof[va_all] = m.predict_proba(feats[va_all])
        auc = roc_auc_score(yy, oof[ok])
        auc_rule = roc_auc_score(yy, tracks[f"{rate}_conf"].to_numpy()[ok])
        final = QualityModel().fit(X, yy, rounds, num_leaves=leaves)
        final.save(MODELS_DIR / f"quality_{rate}.txt")
        tracks[f"p_{rate}"] = oof
        # tune Kalman A for R = r0 / p
        # same ~3-decade span as the classical Kalman A grid in tune.py
        if rate == "hr":
            qs, rs = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 5.0], [1.0, 4.0, 16.0, 64.0, 256.0]
        else:
            qs, rs = [0.0002, 0.0005, 0.002, 0.01, 0.05, 0.2, 1.0], [0.06, 0.25, 1.0, 4.0, 16.0, 64.0]
        kgrid = [RateKFParams(q=q, r0=r) for q, r in itertools.product(qs, rs)]
        tab = _kfa_table(tracks, rate, f"p_{rate}", kgrid, band)
        best, cv, trm = select_with_cv(tab)
        _save_kfa_grid(kgrid, tab, f"kalman_ml_r_{rate}")
        setattr(cfg, f"kfa_{rate}_ml", kgrid[best])
        # hand-designed R for comparison on the same seconds
        tracks[f"w_{rate}"] = tracks[f"{rate}_conf"] / getattr(cfg, f"conf_ref_{rate}")
        tab_rule = _kfa_table(tracks, rate, f"w_{rate}", [getattr(cfg, f"kfa_{rate}")], band)
        summary[f"quality_{rate}"] = {
            "num_leaves": leaves, "rounds": rounds, "cv_logloss": float(min(scores)),
            "label_clean_rate": float(yy.mean()), "oof_auc": float(auc), "peak_ratio_auc": float(auc_rule),
            "kalman_ml_R": asdict(kgrid[best]), "kalman_ml_R_train_mae": trm, "kalman_ml_R_cv_mae": cv,
            "kalman_peakratio_R_train_mae": float(tab_rule.loc[0].mean()),
        }
        print(f"quality {rate}:", summary[f"quality_{rate}"], flush=True)


def train_harmonic(tracks: pd.DataFrame, folds, summary: dict) -> None:
    parts = []
    for (s, sc), g in tracks.groupby(["subject", "scenario"], sort=False):
        g = g.sort_values("t").reset_index(drop=True)
        c = candidate_features(g)
        c["y"] = candidate_labels(c, g.set_index("t").ref_hr)
        c["subject"], c["scenario"] = s, sc
        c["ref_hr"] = g.set_index("t").ref_hr.reindex(c.t.to_numpy()).to_numpy()
        c["rule_hr"] = g.set_index("t").hr.reindex(c.t.to_numpy()).to_numpy()
        parts.append(c)
    cands = pd.concat(parts, ignore_index=True)
    train_rows = np.isfinite(cands.y.to_numpy())
    grid = LGB_GRID

    def pick_mae(model, sub):
        res = []
        for (s, sc), c in sub.groupby(["subject", "scenario"], sort=False):
            k = int(c.cand.max()) + 1
            sc_ = model.score(c).reshape(k, -1)
            f = c.f.to_numpy().reshape(k, -1)
            pick = f[np.argmax(sc_, axis=0), np.arange(f.shape[1])]
            ref = c.ref_hr.to_numpy().reshape(k, -1)[0]
            rule = c.rule_hr.to_numpy().reshape(k, -1)[0]
            t = c.t.to_numpy().reshape(k, -1)[0]
            m = np.isfinite(ref) & (t >= EVAL_START_S)
            res.append((s, np.abs(pick[m] - ref[m]), np.abs(rule[m] - ref[m])))
        df = pd.DataFrame([(s, a.mean(), b.mean()) for s, a, b in res], columns=["subject", "ml", "rule"])
        return df.groupby("subject").mean()

    scores = []
    for leaves, rounds in grid:
        per = []
        for fit, val in folds:
            tr_m = train_rows & cands.subject.isin(fit).to_numpy()
            m = HarmonicPicker().fit(cands[tr_m], cands.y.to_numpy()[tr_m], rounds, num_leaves=leaves)
            per.append(pick_mae(m, cands[cands.subject.isin(val)]))
        per = pd.concat(per)
        scores.append((per.ml.mean(), per.rule.mean()))
    bi = int(np.argmin([s[0] for s in scores]))
    leaves, rounds = grid[bi]
    final = HarmonicPicker().fit(cands[train_rows], cands.y.to_numpy()[train_rows], rounds, num_leaves=leaves)
    final.save(MODELS_DIR / "harmonic.txt")
    summary["harmonic"] = {"num_leaves": leaves, "rounds": rounds, "cv_mae_ml_pick": float(scores[bi][0]),
                           "cv_mae_rule_pick": float(scores[bi][1])}
    print("harmonic:", summary["harmonic"], flush=True)


def train_cnn(recs: list[dict], folds3, summary: dict, epochs_cv: int = 6) -> None:
    widths = [16, 32]
    cv_scores = {}
    oof = {}
    for w in widths:
        maes = []
        for fi, (fit, val) in enumerate(folds3):
            tr = [r for r in recs if r["subject"] in fit]
            va = [r for r in recs if r["subject"] in val]
            m = CNNRegressor(prm=CNNParams(width=w, epochs=epochs_cv))
            print(f"  CNN width {w}, fold {fi + 1}/{len(folds3)}", flush=True)
            m.fit(tr, seed=fi, verbose=False)
            for r in va:
                p = m.predict_windows(r["band"], r["card"], r["fs"], r["t_all"])
                oof[(w, r["subject"], r["scenario"])] = p
                maes.append((r["subject"], np.nanmean(np.abs(p - r["hr_all"])[r["t_all"] >= EVAL_START_S])))
        per_subj = pd.DataFrame(maes, columns=["s", "mae"]).groupby("s").mae.mean()
        cv_scores[w] = float(per_subj.mean())
        print(f"  CNN width {w}: CV MAE {cv_scores[w]:.2f}", flush=True)
    w = min(cv_scores, key=cv_scores.get)
    # tune Kalman A on the out-of-fold CNN predictions (constant R)
    rows = []
    for r in recs:
        rows.append(pd.DataFrame({"subject": r["subject"], "scenario": r["scenario"], "t": r["t_all"],
                                  "hr": oof[(w, r["subject"], r["scenario"])], "ref_hr": r["hr_all"], "one": 1.0}))
    df = pd.concat(rows, ignore_index=True)
    kgrid = [RateKFParams(q=q, r0=r0) for q, r0 in itertools.product([0.01, 0.05, 0.2, 1.0, 5.0, 20.0, 100.0, 300.0, 1000.0],
                                                                         [1.0, 4.0, 16.0, 64.0, 256.0])]
    tab = _kfa_table(df, "hr", "one", kgrid, CARD_BAND)
    best, kcv, ktr = select_with_cv(tab)
    _save_kfa_grid(kgrid, tab, "kalman_cnn")
    df.to_parquet(CACHE_DIR / "cnn_oof.parquet", index=False)   # out-of-fold CNN predictions
    print(f"  final CNN (width {w}) on all training subjects", flush=True)
    final = CNNRegressor(prm=CNNParams(width=w))
    final.fit(recs, seed=0)
    final.save(MODELS_DIR / "cnn_hr.pt")
    summary["cnn"] = {"width": w, "cv_mae_by_width": cv_scores, "epochs_cv": epochs_cv,
                      "epochs_final": final.prm.epochs, "kalman_cnn": asdict(kgrid[best]),
                      "kalman_cnn_cv_mae": kcv, "kalman_cnn_train_mae": ktr}
    print("cnn:", summary["cnn"], flush=True)


CNN_SUMMARY = TUNE_DIR / "cnn_summary.json"


def merge_cnn_config() -> bool:
    """Copy the CNN's Kalman A parameters into stream_config.json (if both exist).

    The CNN does not depend on the tuned classical configuration, so it can be
    trained while ``tune`` is still running; its results live in their own
    file until this merge."""
    if not (CNN_SUMMARY.exists() and CONFIG_FILE.exists()):
        return False
    cfg = load_config()
    cfg.kfa_hr_cnn = RateKFParams(**json.loads(CNN_SUMMARY.read_text())["kalman_cnn"])
    cfg.to_json(CONFIG_FILE)
    return True


def run_cnn(jobs: int) -> None:
    """CNN only: needs the processed training recordings, nothing from ``tune``."""
    train = load_split()["train"]
    from ..tune import train_recordings

    with ProcessPoolExecutor(jobs) as ex:
        recs = list(ex.map(_cnn_recs_job, [(s, sc, 2) for s, sc in train_recordings()]))
    assert {r["subject"] for r in recs} <= set(train), "test subjects in the CNN training set!"
    summary: dict = {}
    train_cnn(recs, grouped_folds(train, 3), summary)
    CNN_SUMMARY.write_text(json.dumps(summary["cnn"], indent=2, default=float))
    if merge_cnn_config():
        print(f"merged the CNN Kalman parameters into {CONFIG_FILE}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--skip-cnn", action="store_true", help="quality + harmonic models only")
    ap.add_argument("--only-cnn", action="store_true",
                    help="CNN only (does not need tune; can run in parallel with it)")
    args = ap.parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if args.only_cnn:
        run_cnn(args.jobs)
        return

    cfg = load_config()
    train = load_split()["train"]
    tracks = pd.read_parquet(CACHE_DIR / "train_tracks.parquet")
    assert set(tracks.subject) <= set(train), "test subjects in the training cache!"
    tracks = tracks.sort_values(["subject", "scenario", "t"]).reset_index(drop=True)
    folds = grouped_folds(train, 4)
    summary_path = TUNE_DIR / "ml_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    print("features ...", flush=True)
    groups = [(s, sc, g.reset_index(drop=True)) for (s, sc), g in tracks.groupby(["subject", "scenario"], sort=False)]
    with ProcessPoolExecutor(args.jobs) as ex:
        feats = pd.concat(ex.map(_features_job, groups), ignore_index=True)
    assert (feats.t.to_numpy() == tracks.t.to_numpy()).all()
    feats = feats.drop(columns=["subject", "scenario", "t"])

    train_quality(feats, tracks, folds, summary, cfg)
    train_harmonic(tracks, folds, summary)
    cfg.to_json(CONFIG_FILE)
    summary_path.write_text(json.dumps(summary, indent=2, default=float))

    if not args.skip_cnn:
        print("CNN ...", flush=True)
        run_cnn(args.jobs)
    elif merge_cnn_config():
        print("merged the existing CNN results")
    print(f"models in {MODELS_DIR}")


if __name__ == "__main__":
    main()
