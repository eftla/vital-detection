"""Command line interface: run methods on one recording and plot estimates vs. reference.

    python -m breathing_detection.run --subject GDN0003 --scenario Resting --method median_welch+kfA
    python -m breathing_detection.run --subject GDN0005 --scenario Valsalva --method raw_fft median_welch kfB

The pipeline runs live on the preprocessed recording (streaming/causal mode by
default; ``--mode offline`` uses zero-phase filters for comparison). The figure
is saved to ``results/figures/run_<subject>_<scenario>.png`` (``--show`` also
opens a window) and per-method MAE/RMSE are printed.
"""

from __future__ import annotations

import argparse

import numpy as np

from .config import FIG_DIR, SCENARIOS
from .evaluate import TOL, rate_metrics
from .stream import METHODS, load_config, run_recording


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", required=True, help="e.g. GDN0003")
    ap.add_argument("--scenario", required=True, choices=SCENARIOS)
    ap.add_argument("--method", nargs="+", default=["median_welch+kfA"], choices=METHODS)
    ap.add_argument("--mode", choices=["streaming", "offline"], default="streaming")
    ap.add_argument("--out", default=None, help="output image path")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args(argv)

    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .ml import load_ml_models
    from .split import load_split
    from .tune import load_processed

    if args.subject in load_split()["test"]:
        print(f"note: {args.subject} is a test subject (results are shown, nothing is tuned on them)")
    d = load_processed(args.subject, args.scenario)
    ml = load_ml_models() if any(m in METHODS[5:] for m in args.method) else None
    df = run_recording(d["disp"], d["fs"], load_config(), args.method, ml=ml,
                       causal=args.mode == "streaming", iq_resid=d["iq_resid"])
    missing = set(args.method) - set(df.method)
    if missing:
        print(f"skipped (model not trained yet): {sorted(missing)}")

    t_ref = np.arange(len(d["hr_ref"]))
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, rate, unit in ((axes[0], "hr", "beats/min"), (axes[1], "br", "breaths/min")):
        ax.plot(t_ref, d[f"{rate}_ref"], color="k", lw=2, label="reference")
        for s, e in d["events"]:
            ax.axvspan(s, e, color="orange", alpha=0.15)
        for m, g in df.groupby("method", sort=False):
            ax.plot(g.t, g[rate], lw=1, label=m)
            r = rate_metrics(g[rate].to_numpy(), d[f"{rate}_ref"][g.t.to_numpy()], TOL[rate])
            print(f"{rate.upper()} {m:26s} MAE {r['mae']:6.2f}  RMSE {r['rmse']:6.2f}  within±{TOL[rate]:.0f}: {r['within']:5.1f} %")
        ax.set_ylabel(f"{rate.upper()} ({unit})")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8, ncol=2)
    axes[1].set_xlabel("time (s)  [orange: intervention markers]")
    fig.suptitle(f"{args.subject} {args.scenario} ({args.mode} mode)")
    fig.tight_layout()
    out = args.out or FIG_DIR / f"run_{args.subject}_{args.scenario}.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
