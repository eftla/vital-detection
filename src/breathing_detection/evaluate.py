"""Metrics, Bland-Altman analysis and the final test-set evaluation.

    python -m breathing_detection.evaluate          # run all methods on the 6 test subjects
    python -m breathing_detection.evaluate --report-only   # metrics + figures from estimates.parquet

Outputs: results/estimates.parquet, results/metrics.csv (overall / subject /
scenario / subject×scenario), results/comparison.csv (subject-level bootstrap
comparison with median-Welch) and results/figures/bland_altman_{hr,br}.png.

Metrics (same for every method, computed per subject, per scenario and overall):

* MAE and RMSE (per minute),
* % of seconds within ±2 bpm (HR) / ±1 brpm (BR),
* Bland-Altman bias and 95 % limits of agreement (bias ± 1.96·SD of the differences).

Seconds where the reference is undefined (ECG gap, breath-hold) are excluded
for that rate. Estimates are produced in *streaming* (causal) mode.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .config import FIG_DIR, RESULTS_DIR

TOL = {"hr": 2.0, "br": 1.0}


def rate_metrics(est: np.ndarray, ref: np.ndarray, tol: float) -> dict:
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    m = np.isfinite(ref) & np.isfinite(est)
    if not m.any():
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "within": np.nan, "bias": np.nan, "loa": np.nan}
    d = est[m] - ref[m]
    return {
        "n": int(m.sum()),
        "mae": float(np.mean(np.abs(d))),
        "rmse": float(np.sqrt(np.mean(d**2))),
        "within": float(100 * np.mean(np.abs(d) <= tol)),
        "bias": float(np.mean(d)),
        "loa": float(1.96 * np.std(d)),
    }


def summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Metrics for HR and BR grouped by `by` (e.g. ['method', 'subject'])."""
    rows = []
    for key, g in df.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        for rate in ("hr", "br"):
            for k, v in rate_metrics(g[rate], g[f"ref_{rate}"], TOL[rate]).items():
                row[f"{rate}_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def subject_mean_mae(df: pd.DataFrame, rate: str) -> float:
    """Mean over subjects of the per-subject MAE (every subject weighs the same)."""
    per = df.groupby("subject").apply(
        lambda g: np.nanmean(np.abs(g[rate] - g[f"ref_{rate}"])), include_groups=False)
    return float(per.mean())


def compare_to_baseline(est: pd.DataFrame, methods: list[str], baseline: str, n_boot: int = 5000,
                        seed: int = 0) -> pd.DataFrame:
    """Subject-level comparison of every method with `baseline`.

    For each rate: the mean over subjects of the per-subject MAE, its
    difference from the baseline (negative = better), a 95 % bootstrap CI of
    that difference (subjects resampled with replacement, so the uncertainty
    reflects the small number of test subjects), and the number of subjects
    on which the method beats the baseline.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for rate in ("hr", "br"):
        err = est.assign(e=(est[rate] - est[f"ref_{rate}"]).abs())
        per = err.groupby(["method", "subject"]).e.mean().unstack("subject")   # [method x subject]
        subjects = per.columns.to_numpy()
        idx = rng.integers(0, len(subjects), size=(n_boot, len(subjects)))
        for m in methods:
            d = (per.loc[m] - per.loc[baseline]).to_numpy()
            boot = d[idx].mean(axis=1)
            rows.append({"rate": rate, "method": m, "subject_mean_mae": float(per.loc[m].mean()),
                         "diff_vs_baseline": float(d.mean()),
                         "ci_low": float(np.percentile(boot, 2.5)), "ci_high": float(np.percentile(boot, 97.5)),
                         "subjects_better": int((d < 0).sum()), "n_subjects": len(d)})
    out = pd.DataFrame(rows)
    out.insert(2, "baseline", baseline)
    return out


# ---------------------------------------------------------------------------
# Bland-Altman
# ---------------------------------------------------------------------------
def bland_altman_ax(ax, est, ref, title: str, unit: str):
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    m = np.isfinite(est) & np.isfinite(ref)
    mean, diff = (est[m] + ref[m]) / 2, est[m] - ref[m]
    bias, sd = diff.mean(), diff.std()
    ax.scatter(mean, diff, s=2, alpha=0.15, color="#2a6fbb", rasterized=True)
    for y, ls in ((bias, "-"), (bias + 1.96 * sd, "--"), (bias - 1.96 * sd, "--")):
        ax.axhline(y, color="#c0392b", ls=ls, lw=1)
    ax.set_title(f"{title}\nbias {bias:+.2f}, LoA ±{1.96 * sd:.2f} {unit}", fontsize=9)
    ax.set_xlabel(f"mean of radar and reference ({unit})", fontsize=8)
    ax.set_ylabel(f"radar − reference ({unit})", fontsize=8)
    lim = max(5, np.percentile(np.abs(diff), 99.5)) if diff.size else 5
    ax.set_ylim(-lim, lim)


def bland_altman_figure(df: pd.DataFrame, methods: list[str], rate: str, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(methods)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.4 * rows), squeeze=False)
    unit = "bpm" if rate == "hr" else "brpm"
    for ax, m in zip(axes.ravel(), methods):
        g = df[df.method == m]
        bland_altman_ax(ax, g[rate], g[f"ref_{rate}"], m, unit)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(f"Bland-Altman, {rate.upper()}, test set (streaming mode)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Test-set evaluation
# ---------------------------------------------------------------------------
def _eval_recording(args):
    subject, scenario = args
    from .ml import load_ml_models
    from .stream import ABLATIONS, METHODS, load_config, run_recording
    from .tune import load_processed

    d = load_processed(subject, scenario)
    cfg = load_config()
    df = run_recording(d["disp"], d["fs"], cfg, METHODS + ABLATIONS, ml=load_ml_models(), iq_resid=d["iq_resid"])
    t = df.t.to_numpy()
    df["ref_hr"] = d["hr_ref"][t]
    df["ref_br"] = d["br_ref"][t]
    df["subject"], df["scenario"] = subject, scenario
    df["in_event"] = d["event_mask"][t]
    return df


def main() -> None:
    from .io import list_recordings
    from .split import load_split
    from .stream import ABLATIONS, METHODS

    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--report-only", action="store_true",
                    help="recompute metrics/figures from results/estimates.parquet")
    args = ap.parse_args()
    test = set(load_split()["test"])
    recs = [(s, sc) for s, sc, _ in list_recordings() if s in test]
    print(f"Evaluating {len(METHODS)} methods on {len(recs)} test recordings (streaming mode)")
    if args.report_only:
        est = pd.read_parquet(RESULTS_DIR / "estimates.parquet")
    else:
        with ProcessPoolExecutor(args.jobs) as ex:
            parts = list(ex.map(_eval_recording, recs))
        est = pd.concat(parts, ignore_index=True)
        cols = ["subject", "scenario", "t", "method", "br", "hr", "br_conf", "hr_conf", "ref_br", "ref_hr",
                "reject_frac", "motion_frac", "in_event"]
        est = est[[c for c in cols if c in est]]
        RESULTS_DIR.mkdir(exist_ok=True)
        est.to_parquet(RESULTS_DIR / "estimates.parquet", index=False)
    assert set(est.subject) <= test, "non-test subject in the evaluation!"
    report(est)


def report(est: pd.DataFrame) -> None:
    """metrics.csv, comparison.csv and the Bland-Altman figures from the estimates."""
    from .stream import ABLATIONS, METHODS

    overall = summarize(est.assign(scope="all"), ["method", "scope"]).rename(columns={"scope": "group"})
    overall.insert(1, "level", "overall")
    by_subj = summarize(est, ["method", "subject"]).rename(columns={"subject": "group"})
    by_subj.insert(1, "level", "subject")
    by_scen = summarize(est, ["method", "scenario"]).rename(columns={"scenario": "group"})
    by_scen.insert(1, "level", "scenario")
    by_both = summarize(est.assign(group=est.subject + "/" + est.scenario), ["method", "group"])
    by_both.insert(1, "level", "subject/scenario")
    metrics = pd.concat([overall, by_subj, by_scen, by_both], ignore_index=True)
    order = {m: i for i, m in enumerate(METHODS + ABLATIONS)}
    metrics = metrics.sort_values(["level", "group", "method"], key=lambda s: s.map(order) if s.name == "method" else s)
    metrics.to_csv(RESULTS_DIR / "metrics.csv", index=False, float_format="%.4f")

    present = [m for m in METHODS + ABLATIONS if m in set(est.method)]
    comp = compare_to_baseline(est, present, "median_welch")
    comp.to_csv(RESULTS_DIR / "comparison.csv", index=False, float_format="%.4f")

    for rate in ("hr", "br"):
        bland_altman_figure(est, [m for m in METHODS if m in present], rate, FIG_DIR / f"bland_altman_{rate}.png")
    pd.set_option("display.width", 200)
    print(overall.set_index("method").loc[present][["hr_mae", "hr_rmse", "hr_within", "br_mae", "br_rmse",
                                                     "br_within"]].round(2))
    print(comp.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
