"""Live-replay dashboard for the test-set recordings.

    streamlit run app/dashboard.py        (or: make dashboard)

Why Streamlit: it is pure Python (no callback wiring, no HTML/JS), and
``st.fragment(run_every=...)`` re-runs only the live panel on a timer, which
is all a replay needs. Dash would give finer control over partial updates at
the cost of much more code.

Everything shown at playback time t was computed in streaming (causal) mode:
the per-second estimates come from results/estimates.parquet, the waveforms
from the causal replay cache, and the spectrum is recomputed from the trailing
window ending at t. Tracks and errors are drawn only up to t.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from breathing_detection.config import CARD_BAND, EVAL_START_S, FIG_DIR, RESP_BAND, RESULTS_DIR  # noqa: E402
from breathing_detection.fourier import estimate_window, jump_flags  # noqa: E402
from breathing_detection.replay import replay_path  # noqa: E402
from breathing_detection.stream import ABLATIONS, METHODS, load_config  # noqa: E402

st.set_page_config(page_title="vital-detection · radar HR/BR replay", layout="wide")

LABELS = {
    "raw_fft": "Raw FFT", "mean_welch": "Mean-Welch", "median_welch": "Median-Welch + rejection",
    "median_welch+kfA": "Median-Welch + KF-A", "kfB": "Kalman B (EKF)", "median_welch+kfA_mlR": "Median-Welch + KF-A (ML R)",
    "median_welch+mlharm+kfA": "ML harmonic pick + KF-A", "cnn": "CNN", "cnn+kfA": "CNN + Kalman A",
}
ABL_LABELS = {"abl_median_welch_norej": "Median-Welch, no rejection",
              "abl_median_welch_norej+kfA": "Median-Welch, no rejection + Kalman A"}
COLORS = dict(zip(METHODS, ["#9e9e9e", "#b39ddb", "#1f77b4", "#0b3d91", "#2ca02c", "#17becf",
                            "#ff7f0e", "#d62728", "#8c564b"]))
WINDOW_S = 30          # scrolling signal window
TICK_S = 1.0           # live panel refresh period (wall-clock seconds)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
@st.cache_data
def load_estimates() -> pd.DataFrame:
    return pd.read_parquet(RESULTS_DIR / "estimates.parquet")


@st.cache_data
def load_metrics() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "metrics.csv")


@st.cache_resource
def load_replay(subject: str, scenario: str) -> dict:
    d = np.load(replay_path(subject, scenario))
    return {k: d[k] for k in d.files}


@st.cache_resource
def stream_config():
    return load_config()


def err_color(e: float) -> str:
    if not np.isfinite(e):
        return "#777777"
    return "#2e7d32" if e < 2 else ("#f9a825" if e < 5 else "#c62828")


# ---------------------------------------------------------------------------
# missing results -> instructions
# ---------------------------------------------------------------------------
if not (RESULTS_DIR / "estimates.parquet").exists():
    st.error("results/estimates.parquet not found. Run `make evaluate` (after `make data train`).")
    st.stop()

est = load_estimates()
recs = est[["subject", "scenario"]].drop_duplicates().sort_values(["subject", "scenario"])
# only recordings whose waveforms are available locally (the replay cache is
# built from the dataset, which is never committed; `make demo` builds one subject)
recs = recs[[replay_path(s, sc).exists() for s, sc in zip(recs.subject, recs.scenario)]]
if recs.empty:
    st.error("No replay cache found. Run `make demo` (one test subject, ~2 GB download) "
             "or `make data` followed by `make replay`.")
    st.stop()

# ---------------------------------------------------------------------------
# sidebar: selection + playback
# ---------------------------------------------------------------------------
st.sidebar.title("Radar HR / BR replay")
st.sidebar.caption("Test subjects only · streaming (causal) estimates")
subject = st.sidebar.selectbox("Test subject", sorted(recs.subject.unique()))
scenario = st.sidebar.selectbox("Scenario", recs[recs.subject == subject].scenario.tolist())
available = [m for m in METHODS if m in set(est.method)]
methods = st.sidebar.multiselect("Methods", available, format_func=LABELS.get,
                                 default=[m for m in ("median_welch", "median_welch+kfA", "kfB", "cnn+kfA")
                                          if m in available])
st.sidebar.markdown("**Signal overlays**")
show_resp = st.sidebar.checkbox("respiration band (0.1–0.7 Hz)", True)
show_card = st.sidebar.checkbox("cardiac band (0.8–3 Hz, ×10)", True)
show_kfb = st.sidebar.checkbox("Kalman B reconstruction", False)

key = f"{subject}/{scenario}"
ss = st.session_state
if ss.get("rec") != key:                           # new recording -> rewind
    ss.rec, ss.tpos, ss.playing = key, float(EVAL_START_S), False

rec_est = est[(est.subject == subject) & (est.scenario == scenario)]
t_min, t_max = int(rec_est.t.min()), int(rec_est.t.max())

st.sidebar.markdown("**Playback**")
c1, c2 = st.sidebar.columns(2)
if c1.button("▶ Play" if not ss.playing else "⏸ Pause", width="stretch"):
    ss.playing = not ss.playing
    if ss.playing and ss.tpos >= t_max:
        ss.tpos = float(t_min)
    st.rerun()
if c2.button("⏮ Restart", width="stretch"):
    ss.tpos, ss.playing = float(t_min), False
    st.rerun()
speed = st.sidebar.radio("Speed", [1, 5, 20], horizontal=True, format_func=lambda v: f"{v}×")
st.sidebar.caption("Pause to seek with the time slider.")

tab_live, tab_static = st.tabs(["Live replay", "Test-set results"])


# ---------------------------------------------------------------------------
# live panel
# ---------------------------------------------------------------------------
def signal_figure(rp: dict, t: float, flags: pd.DataFrame) -> go.Figure:
    fs = float(rp["fs"])
    lo = max(0.0, t - WINDOW_S)
    i0, i1 = int(lo * fs), int(t * fs) + 1
    tt = np.arange(i0, i1) / fs
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06,
                        subplot_titles=("Radar chest displacement (0.1–3 Hz)", "Reference: ECG and thoracic impedance"))
    fig.add_trace(go.Scattergl(mode="lines", x=tt, y=rp["band"][i0:i1], name="displacement", line=dict(color="#333", width=1.2)), 1, 1)
    if show_resp:
        fig.add_trace(go.Scattergl(mode="lines", x=tt, y=rp["resp"][i0:i1], name="resp band", line=dict(color="#1f77b4", width=1)), 1, 1)
    if show_card:
        fig.add_trace(go.Scattergl(mode="lines", x=tt, y=10 * rp["card"][i0:i1], name="cardiac ×10",
                                   line=dict(color="#d62728", width=1)), 1, 1)
    if show_kfb:
        fk = float(rp["fs_kfb"])
        k0, k1 = int(lo * fk), int(t * fk) + 1
        tk = np.arange(k0, k1) / fk
        fig.add_trace(go.Scattergl(mode="lines", x=tk, y=rp["kfb_resp"][k0:k1], name="KF-B resp",
                                   line=dict(color="#2ca02c", width=1, dash="dot")), 1, 1)
        fig.add_trace(go.Scattergl(mode="lines", x=tk, y=10 * rp["kfb_card"][k0:k1], name="KF-B card ×10",
                                   line=dict(color="#ff7f0e", width=1, dash="dot")), 1, 1)
    # motion flags (causal detector) as shaded spans
    m = rp["motion"][i0:i1]
    if m.any():
        d = np.diff(np.r_[0, m.astype(int), 0])
        for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            fig.add_vrect(x0=tt[s], x1=tt[min(e, len(tt) - 1)], fillcolor="#ff9800", opacity=0.25, line_width=0,
                          row=1, col=1)
    # reference panel
    fe, fz = float(rp["fs_ecg"]), float(rp["fs_z0"])
    e0, e1 = int(lo * fe), int(t * fe) + 1
    z0, z1 = int(lo * fz), int(t * fz) + 1
    ecg = rp["ecg"][e0:e1]
    z = rp["z0"][z0:z1]
    if len(ecg):
        fig.add_trace(go.Scattergl(mode="lines", x=np.arange(e0, e1) / fe, y=(ecg - np.median(ecg)) / (np.ptp(ecg) + 1e-9),
                                   name="ECG", line=dict(color="#c2185b", width=1)), 2, 1)
    if len(z):
        fig.add_trace(go.Scattergl(mode="lines", x=np.arange(z0, z1) / fz, y=(z - z.mean()) / (np.ptp(z) + 1e-9) - 1.0,
                                   name="Z0 (impedance)", line=dict(color="#00897b", width=1)), 2, 1)
    fig.update_yaxes(title_text="mm", row=1, col=1)
    fig.update_yaxes(showticklabels=False, row=2, col=1)
    fig.update_xaxes(range=[lo, max(t, lo + WINDOW_S)], row=2, col=1)
    fig.update_xaxes(title_text="time (s)   [orange: motion flagged]", row=2, col=1)
    fig.update_layout(height=470, margin=dict(l=40, r=10, t=30, b=40),
                      legend=dict(orientation="h", yanchor="top", y=-0.16, x=0))
    return fig


def spectrum_figure(rp: dict, t: float) -> go.Figure:
    cfg = stream_config()
    fp = cfg.fourier
    fs = float(rp["fs"])
    e = int(np.floor(t * fs + 1e-9)) + 1
    s = max(0, e - int(max(fp.br_win_s, fp.ref_span_s) * fs))
    jump = jump_flags(rp["disp"][s:e], fs, fp.v_max) if np.isfinite(fp.v_max) else None
    w = estimate_window(rp["resp"][s:e].astype(float), rp["card"][s:e].astype(float), fs, fp,
                        keep_spectra=True, jump=jump)
    fig = go.Figure()
    for spec, band, name, col in ((w.spec_br, RESP_BAND, "BR spectrum (median-Welch)", "#1f77b4"),
                                  (w.spec_hr, CARD_BAND, "HR spectrum (median-Welch)", "#d62728")):
        m = (spec.f >= 0.05) & (spec.f <= 3.3)
        p = spec.p[m]
        sel = (spec.f[m] >= band[0]) & (spec.f[m] <= band[1])
        p = p / (p[sel].max() + 1e-30)
        fig.add_trace(go.Scatter(x=60 * spec.f[m], y=p, name=name, line=dict(color=col)))
    fig.add_vrect(x0=60 * RESP_BAND[0], x1=60 * RESP_BAND[1], fillcolor="#1f77b4", opacity=0.08, line_width=0)
    fig.add_vrect(x0=60 * CARD_BAND[0], x1=60 * CARD_BAND[1], fillcolor="#d62728", opacity=0.08, line_width=0)
    br = w.br if np.isfinite(w.br) else w.br_all
    hr = w.hr if np.isfinite(w.hr) else w.hr_all
    for h in fp.harmonics:
        fig.add_vline(x=h * br, line=dict(color="#888", dash="dot", width=1))
    cand = [c for c in w.hr_cands if c not in w.hr_rejected]
    if cand:
        fig.add_trace(go.Scatter(x=[60 * c[0] for c in cand], y=[1.02] * len(cand), mode="markers",
                                 marker=dict(symbol="circle-open", size=9, color="#d62728"), name="HR candidates"))
    if w.hr_rejected:
        fig.add_trace(go.Scatter(x=[60 * c[0] for c in w.hr_rejected], y=[1.02] * len(w.hr_rejected), mode="markers",
                                 marker=dict(symbol="x", size=11, color="#555"), name="rejected (k×BR harmonic)"))
    fig.add_trace(go.Scatter(x=[br, hr], y=[1.1, 1.1], mode="markers+text", text=[f"BR {br:.1f}", f"HR {hr:.1f}"],
                             textposition="top center", marker=dict(symbol="triangle-down", size=12, color="#000"),
                             name="chosen peaks"))
    fig.update_layout(height=330, margin=dict(l=40, r=10, t=40, b=30), title="Current spectrum (trailing window)",
                      xaxis_title="per minute (dotted: 2× and 3× BR)", yaxis=dict(range=[0, 1.3], title="norm. power"),
                      legend=dict(orientation="h", y=-0.3), xaxis=dict(range=[0, 200]))
    return fig


def tracks_figure(rec_est: pd.DataFrame, rp: dict, t: float, methods: list[str]) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Heart rate (beats/min)", "Breathing rate (breaths/min)"))
    tr = np.arange(len(rp["hr_ref"]))
    upto = tr <= t
    fig.add_trace(go.Scattergl(mode="lines", x=tr[upto], y=rp["hr_ref"][upto], name="reference", line=dict(color="black", width=2.5)), 1, 1)
    fig.add_trace(go.Scattergl(mode="lines", x=tr[upto], y=rp["br_ref"][upto], name="reference", showlegend=False,
                               line=dict(color="black", width=2.5)), 2, 1)
    for m in methods:
        g = rec_est[(rec_est.method == m) & (rec_est.t <= t)]
        fig.add_trace(go.Scattergl(mode="lines", x=g.t, y=g.hr, name=LABELS[m], line=dict(color=COLORS[m], width=1.3)), 1, 1)
        fig.add_trace(go.Scattergl(mode="lines", x=g.t, y=g.br, name=LABELS[m], showlegend=False,
                                   line=dict(color=COLORS[m], width=1.3)), 2, 1)
    # seconds containing samples flagged by the causal motion/step detector
    fs = float(rp["fs"])
    n_sec = int(min(t, len(rp["motion"]) / fs))
    per_sec = rp["motion"][: int(n_sec * fs)].reshape(n_sec, -1).any(axis=1) if n_sec else np.zeros(0, bool)
    bad = np.flatnonzero(per_sec)
    if bad.size:
        starts = bad[np.r_[True, np.diff(bad) > 1]]
        ends = bad[np.r_[np.diff(bad) > 1, True]]
        for s0, e0 in zip(starts, ends):
            fig.add_vrect(x0=s0, x1=e0 + 1, fillcolor="#ff9800", opacity=0.18, line_width=0)
    for s0, e0 in rp["events"]:
        if s0 <= t:
            fig.add_vrect(x0=s0, x1=min(e0, t), fillcolor="#7e57c2", opacity=0.12, line_width=0)
    fig.add_vline(x=t, line=dict(color="#000", width=1.5))
    fig.update_xaxes(range=[0, len(tr)], title_text="time (s)   [orange: motion flagged, purple: intervention]",
                     row=2, col=1)
    fig.update_layout(height=500, margin=dict(l=40, r=10, t=30, b=40),
                      legend=dict(orientation="h", yanchor="top", y=-0.13, x=0))
    return fig


def error_figure(rec_est: pd.DataFrame, t: float, methods: list[str]) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("|HR error| (bpm)", "|BR error| (brpm)"))
    for m in methods:
        g = rec_est[(rec_est.method == m) & (rec_est.t <= t)]
        fig.add_trace(go.Scattergl(mode="lines", x=g.t, y=(g.hr - g.ref_hr).abs(), name=LABELS[m],
                                   line=dict(color=COLORS[m], width=1)), 1, 1)
        fig.add_trace(go.Scattergl(mode="lines", x=g.t, y=(g.br - g.ref_br).abs(), name=LABELS[m], showlegend=False,
                                   line=dict(color=COLORS[m], width=1)), 1, 2)
    fig.update_yaxes(rangemode="tozero")
    fig.update_layout(height=300, margin=dict(l=40, r=10, t=40, b=30),
                      legend=dict(orientation="h", yanchor="top", y=-0.2, x=0))
    return fig


def readouts(rec_est: pd.DataFrame, t: float, methods: list[str]):
    now = rec_est[rec_est.t == int(t)]
    if now.empty:
        return
    ref_hr, ref_br = now.ref_hr.iloc[0], now.ref_br.iloc[0]
    cols = st.columns(len(methods) + 1)

    def card(col, title, hr, br, ehr, ebr):
        def val(v, e, unit):
            vs = "—" if not np.isfinite(v) else f"{v:.0f}"
            return (f"<div style='font-size:30px;font-weight:700;color:{err_color(e)}'>{vs}"
                    f"<span style='font-size:13px;color:#555'> {unit}</span></div>")
        col.markdown(
            f"<div style='border:1px solid #ddd;border-radius:8px;padding:6px 10px'>"
            f"<div style='font-size:13px;font-weight:600'>{title}</div>"
            f"{val(hr, ehr, 'bpm')}{val(br, ebr, 'brpm')}</div>", unsafe_allow_html=True)

    card(cols[0], "Reference (ECG / Z0)", ref_hr, ref_br, 0.0 if np.isfinite(ref_hr) else np.nan,
         0.0 if np.isfinite(ref_br) else np.nan)
    for col, m in zip(cols[1:], methods):
        r = now[now.method == m]
        if r.empty:
            continue
        hr, br = r.hr.iloc[0], r.br.iloc[0]
        card(col, LABELS[m], hr, br, abs(hr - ref_hr), abs(br - ref_br))


def running_table(rec_est: pd.DataFrame, t: float, methods: list[str]) -> pd.DataFrame:
    rows = []
    for m in methods:
        g = rec_est[(rec_est.method == m) & (rec_est.t <= t)]
        dh, db = (g.hr - g.ref_hr).dropna(), (g.br - g.ref_br).dropna()
        rows.append({"method": LABELS[m],
                     "HR MAE": dh.abs().mean(), "HR RMSE": np.sqrt((dh**2).mean()),
                     "BR MAE": db.abs().mean(), "BR RMSE": np.sqrt((db**2).mean()), "seconds": len(g)})
    return pd.DataFrame(rows).set_index("method").round(2)


with tab_live:
    @st.fragment(run_every=TICK_S if ss.playing else None)
    def live():
        if ss.playing:
            ss.tpos = min(ss.tpos + speed * TICK_S, float(t_max))
            if ss.tpos >= t_max:
                ss.playing = False
        seek = st.slider("Playback time (s)", t_min, t_max, int(ss.tpos), disabled=ss.playing)
        if not ss.playing and seek != int(ss.tpos):
            ss.tpos = float(seek)
        t = ss.tpos
        rp = load_replay(subject, scenario)
        st.markdown(f"**{subject} · {scenario}** — t = {t:.0f} s / {t_max} s "
                    f"{'▶ playing ' + str(speed) + '×' if ss.playing else '⏸ paused'} "
                    "· readouts: green < 2, amber < 5, red ≥ 5 per min from the reference")
        if not methods:
            st.info("Select at least one method in the sidebar.")
            return
        readouts(rec_est, t, methods)
        a, b = st.columns([3, 2])
        a.plotly_chart(signal_figure(rp, t, rec_est), width="stretch", key="sig")
        b.plotly_chart(spectrum_figure(rp, t), width="stretch", key="spec")
        st.plotly_chart(tracks_figure(rec_est, rp, t, methods), width="stretch", key="tracks")
        c, d = st.columns([2, 3])
        c.markdown("**Running error on this recording (up to t)**")
        c.dataframe(running_table(rec_est, t, methods), width="stretch")
        d.plotly_chart(error_figure(rec_est, t, methods), width="stretch", key="err")

    live()

# ---------------------------------------------------------------------------
# static results tab
# ---------------------------------------------------------------------------
with tab_static:
    met = load_metrics()
    st.subheader("Whole test set (6 subjects, streaming mode)")
    ov = met[met.level == "overall"].set_index("method").loc[[m for m in METHODS if m in set(met.method)]]
    ov.index = [LABELS[m] for m in ov.index]
    st.dataframe(ov[["hr_mae", "hr_rmse", "hr_within", "hr_bias", "hr_loa", "br_mae", "br_rmse", "br_within",
                     "br_bias", "br_loa"]].round(2), width="stretch")
    st.caption("MAE/RMSE/bias/LoA in per-minute units; 'within' = % of seconds within ±2 bpm (HR) / ±1 brpm (BR).")
    abl = met[(met.level == "overall") & met.method.isin(ABLATIONS)].set_index("method")
    if not abl.empty:
        st.markdown("**Ablation: median-Welch with every rejection switched off** (not one of the 9 methods)")
        abl.index = [ABL_LABELS[m] for m in abl.index]
        st.dataframe(abl[["hr_mae", "hr_rmse", "hr_within", "br_mae", "br_rmse", "br_within"]].round(2),
                     width="stretch")
    rate = st.radio("Rate", ["hr", "br"], horizontal=True, format_func=str.upper)
    for level, title in (("scenario", "MAE by scenario"), ("subject", "MAE by test subject")):
        tab = met[met.level == level].pivot(index="method", columns="group", values=f"{rate}_mae")
        tab = tab.loc[[m for m in METHODS if m in tab.index]]
        tab.index = [LABELS[m] for m in tab.index]
        st.markdown(f"**{title} ({rate.upper()})**")
        st.dataframe(tab.round(2), width="stretch")
    for r in ("hr", "br"):
        p = FIG_DIR / f"bland_altman_{r}.png"
        if p.exists():
            st.image(str(p), caption=f"Bland-Altman ({r.upper()}), all test seconds")
