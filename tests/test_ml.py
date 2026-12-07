"""ML components: train tiny models on simulated data, then check that all nine
methods run and that the ML methods are causal too."""

import numpy as np
import pandas as pd
import pytest

from breathing_detection.features import candidate_features, window_features
from breathing_detection.fourier import subbands
from breathing_detection.ml.cnn import CNNParams, CNNRegressor
from breathing_detection.ml.harmonic import HarmonicPicker, candidate_labels
from breathing_detection.ml.quality import QualityModel, weak_labels
from breathing_detection.stream import METHODS, MLModels, fourier_track, run_recording, time_grid
from conftest import FS, sim_disp


@pytest.fixture(scope="module")
def tiny_models(cfg):
    tracks, feats, cands, recs = [], [], [], []
    for seed, (br, hr) in enumerate([(12, 60), (16, 75), (20, 90)]):
        disp, r = sim_disp(duration=90, br=float(br), hr=float(hr), seed=seed,
                           motion_bursts=[(50, 2.0, 8.0)], resp_harmonics={3: 0.2})
        sig = subbands(disp, FS)
        tg = time_grid(len(disp), FS)
        tr = fourier_track(sig, FS, cfg.fourier, tg)
        tr["ref_hr"], tr["ref_br"] = r.hr[tr.t], r.br[tr.t]
        tracks.append(tr)
        feats.append(window_features(tr, sig, FS, tg, cfg.fourier))
        c = candidate_features(tr)
        c["y"] = candidate_labels(c, tr.set_index("t").ref_hr)
        cands.append(c)
        recs.append({"band": sig["band"], "card": sig["card"], "fs": FS, "t": tg[::2].astype(float),
                     "hr": r.hr[tg[::2]].astype(float)})
    tracks, feats, cands = pd.concat(tracks), pd.concat(feats), pd.concat(cands)
    yq = weak_labels(tracks, "hr")
    yq[::7] = 1 - yq[::7]                       # make sure both classes exist
    q_hr = QualityModel().fit(feats, yq, 10, min_data_in_leaf=5)
    q_br = QualityModel().fit(feats, yq, 10, min_data_in_leaf=5)
    ok = np.isfinite(cands.y.to_numpy())
    harm = HarmonicPicker().fit(cands[ok], cands.y.to_numpy()[ok], 10, min_data_in_leaf=5)
    cnn = CNNRegressor(prm=CNNParams(width=4, epochs=1, batch=32))
    cnn.fit(recs, verbose=False)
    return MLModels(quality_hr=q_hr, quality_br=q_br, harmonic=harm, cnn=cnn)


def test_all_nine_methods_run(cfg, tiny_models):
    disp, _ = sim_disp(duration=70, seed=11)
    df = run_recording(disp, FS, cfg, METHODS, ml=tiny_models)
    assert sorted(df.method.unique()) == sorted(METHODS)
    assert np.isfinite(df[["br", "hr"]].to_numpy()).all()


def test_ml_methods_are_causal(cfg, tiny_models):
    disp, _ = sim_disp(duration=90, seed=12)
    t_cut = 60
    alt = disp.copy()
    k = int(t_cut * FS) + 1
    alt[k:] = np.random.default_rng(2).normal(0, 5, len(alt) - k)
    a = run_recording(disp, FS, cfg, METHODS, ml=tiny_models)
    b = run_recording(alt, FS, cfg, METHODS, ml=tiny_models)
    for m in METHODS:
        x = a[(a.method == m) & (a.t <= t_cut)][["br", "hr"]].to_numpy()
        y = b[(b.method == m) & (b.t <= t_cut)][["br", "hr"]].to_numpy()
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-9, err_msg=m)
