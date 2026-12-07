"""End-to-end HR regressor: a small 1D CNN on 16 s of displacement.

Input: the trailing 16 s window (decimated to 25 Hz -> 400 samples) of two
causally filtered channels, the 0.1–3 Hz displacement and the cardiac band,
each z-scored per window (so the network sees shape, not absolute amplitude).
Output: HR in beats/min (trained on (HR - 70) / 15 with a Huber loss).

Augmentation (training only):
* amplitude scaling and additive noise (before z-scoring, so the noise level
  relative to the signal varies),
* random polarity flip (the sign of the displacement is arbitrary),
* time-stretch by s ∈ [0.85, 1.15]: s·400 source samples are resampled to
  400, which multiplies every frequency, and the label, by s.

~26 k parameters at width 16, ~99 k at width 32; trains on a laptop CPU in minutes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

WIN_S = 16.0
FS_CNN = 25.0
N_IN = int(WIN_S * FS_CNN)
HR_MEAN, HR_SCALE = 70.0, 15.0


@dataclass
class CNNParams:
    width: int = 16
    lr: float = 2e-3
    epochs: int = 12
    batch: int = 128
    weight_decay: float = 1e-4
    dropout: float = 0.2


class HRNet(nn.Module):
    def __init__(self, width: int = 16, dropout: float = 0.2):
        super().__init__()

        def block(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))

        w = width
        self.features = nn.Sequential(block(2, w, 9), block(w, w, 9), block(w, 2 * w, 7),
                                      block(2 * w, 2 * w, 7), block(2 * w, 4 * w, 5))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * w, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):                  # x: [batch, 2, 400]
        h = self.features(x).mean(dim=-1)  # global average pooling over time
        return self.head(h).squeeze(-1)


def _zscore(w: np.ndarray) -> np.ndarray:
    w = w - w.mean(axis=-1, keepdims=True)
    return w / (w.std(axis=-1, keepdims=True) + 1e-8)


def extract_windows(band: np.ndarray, card: np.ndarray, fs: float, t_ends: np.ndarray,
                    stretch: np.ndarray | None = None) -> np.ndarray:
    """[n, 2, N_IN] windows ending at each t (only samples <= t), resampled to 25 Hz.

    With `stretch` s, the window spans WIN_S·s seconds of signal (time-stretch augmentation).
    """
    s = np.ones(len(t_ends)) if stretch is None else stretch
    out = np.empty((len(t_ends), 2, N_IN), np.float32)
    grid = np.arange(N_IN) / FS_CNN            # 0 .. 16 s
    for k, (t, sk) in enumerate(zip(t_ends, s)):
        tt = t - WIN_S * sk + grid * sk        # source times, last one == t - 1/25·s
        tt = tt + (t - tt[-1])                  # end exactly at t
        # never interpolate beyond the last sample at or before t (strict causality)
        idx = np.minimum(tt * fs, np.floor(t * fs + 1e-9))
        lo = np.clip(np.floor(idx).astype(int), 0, len(band) - 2)
        frac = np.clip(idx - lo, 0, 1)
        frac[idx >= len(band) - 1] = 1.0
        out[k, 0] = band[lo] * (1 - frac) + band[lo + 1] * frac
        out[k, 1] = card[lo] * (1 - frac) + card[lo + 1] * frac
    return out


class CNNRegressor:
    def __init__(self, net: HRNet | None = None, prm: CNNParams | None = None):
        self.prm = prm or CNNParams()
        self.net = net or HRNet(self.prm.width, self.prm.dropout)

    # ------------------------------------------------------------------ training
    def fit(self, recs: list[dict], seed: int = 0, val: list[dict] | None = None, verbose: bool = True):
        """recs: [{'band', 'card', 'fs', 't': times, 'hr': labels}] (training subjects)."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.prm.lr, weight_decay=self.prm.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.prm.lr, epochs=self.prm.epochs,
                                                    steps_per_epoch=max(1, sum(len(r["t"]) for r in recs) // self.prm.batch))
        loss_fn = nn.HuberLoss(delta=0.5)
        history = []
        for ep in range(self.prm.epochs):
            X, y = self._augmented_epoch(recs, rng)
            perm = rng.permutation(len(y))
            self.net.train()
            tot = 0.0
            nb = len(y) // self.prm.batch
            for b in range(nb):
                ix = perm[b * self.prm.batch:(b + 1) * self.prm.batch]
                xb = torch.from_numpy(X[ix])
                yb = torch.from_numpy(((y[ix] - HR_MEAN) / HR_SCALE).astype(np.float32))
                opt.zero_grad()
                loss = loss_fn(self.net(xb), yb)
                loss.backward()
                opt.step()
                if sched.last_epoch < sched.total_steps - 1:
                    sched.step()
                tot += loss.item()
            msg = f"epoch {ep + 1}/{self.prm.epochs} loss {tot / max(nb, 1):.4f}"
            if val:
                mae = np.mean([np.nanmean(np.abs(self.predict_windows(v["band"], v["card"], v["fs"], v["t"]) - v["hr"]))
                               for v in val])
                msg += f"  val MAE {mae:.2f}"
                history.append(mae)
            if verbose:
                print("   ", msg, flush=True)
        return history

    def _augmented_epoch(self, recs, rng):
        Xs, ys = [], []
        for r in recs:
            n = len(r["t"])
            s = rng.uniform(0.85, 1.15, n)
            ok = r["t"] - WIN_S * s >= 0
            X = extract_windows(r["band"], r["card"], r["fs"], r["t"][ok], s[ok])
            X *= rng.uniform(0.5, 2.0, (len(X), 1, 1)).astype(np.float32)
            X += rng.normal(0, 1, X.shape).astype(np.float32) * rng.uniform(0, 0.3, (len(X), 1, 1)).astype(np.float32) \
                * X.std(axis=-1, keepdims=True)
            X *= rng.choice([-1.0, 1.0], (len(X), 1, 1)).astype(np.float32)
            Xs.append(_zscore(X).astype(np.float32))
            ys.append(r["hr"][ok] * s[ok])       # compressing s·16 s into 16 s multiplies HR by s
        return np.concatenate(Xs), np.concatenate(ys)

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def predict_windows(self, band, card, fs, t_ends) -> np.ndarray:
        self.net.eval()
        X = _zscore(extract_windows(band, card, fs, np.asarray(t_ends, float))).astype(np.float32)
        out = []
        for b in range(0, len(X), 512):
            out.append(self.net(torch.from_numpy(X[b:b + 512])).numpy())
        return np.concatenate(out) * HR_SCALE + HR_MEAN if out else np.array([])

    def predict_stream(self, sig: dict, fs: float, t_grid: np.ndarray) -> np.ndarray:
        """HR for every t of the grid from the causal sub-band signals (windows end at t)."""
        return self.predict_windows(sig["band"], sig["card"], fs, t_grid)

    # ------------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"prm": asdict(self.prm), "state": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path: Path) -> "CNNRegressor":
        ck = torch.load(path, map_location="cpu", weights_only=True)
        prm = CNNParams(**ck["prm"])
        m = cls(HRNet(prm.width, prm.dropout), prm)
        m.net.load_state_dict(ck["state"])
        m.net.eval()
        return m
