"""Load the MATLAB (.mat, v5) recordings of the Schellenberger et al. dataset.

Each file ``data/raw/mat/GDNxxxx/GDNxxxx_<n>_<Scenario>.mat`` holds one
scenario of one subject (see docs/data.md for the full field list):

========================  =========  ==========================================
field                     rate (Hz)  meaning
========================  =========  ==========================================
radar_i, radar_q          2000       raw six-port radar I and Q channels
tfm_ecg1, tfm_ecg2        2000       two ECG leads (Task Force Monitor)
tfm_z0                    100        thoracic impedance Z0 (ohm) -> respiration
tfm_icg                   1000       impedance cardiogram
tfm_bp                    200        continuous blood pressure (mmHg)
tfm_intervention          2000       marker channel (~3 V idle, 0 V = marker)
tfm_param / _time         per beat   TFM beat-to-beat parameters (HR, RRI, BR...)
measurement_info          -          [date, scenario, subject id]
========================  =========  ==========================================
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.io as sio

from .config import MAT_DIR, SCENARIOS

_FNAME = re.compile(r"(GDN\d{4})_(\d)_(\w+)\.mat$")


@dataclass
class Recording:
    """One scenario of one subject, with the raw signals we use."""

    subject: str
    scenario: str
    fs_radar: float
    radar_i: np.ndarray
    radar_q: np.ndarray
    fs_ecg: float
    ecg1: np.ndarray
    ecg2: np.ndarray
    fs_z0: float
    z0: np.ndarray
    fs_intervention: float
    intervention: np.ndarray
    tfm_hr: np.ndarray | None = None        # TFM beat-to-beat HR (bpm), cross-check only
    tfm_hr_time: np.ndarray | None = None   # seconds
    events: list[tuple[float, float]] = field(default_factory=list)  # (start_s, end_s)

    @property
    def duration(self) -> float:
        return len(self.radar_i) / self.fs_radar


def list_recordings(mat_dir: Path = MAT_DIR) -> list[tuple[str, str, Path]]:
    """Return [(subject, scenario, path)] for every .mat file, sorted.

    The subject id is taken from the *folder* name, not from ``measurement_info``,
    because two files carry irregular ids there ("GND0006", "GDN0025_no02").
    """
    out = []
    for p in sorted(Path(mat_dir).glob("GDN*/GDN*_*_*.mat")):
        m = _FNAME.search(p.name)
        if m and m.group(3) in SCENARIOS:
            out.append((p.parent.name, m.group(3), p))
    return out


def recording_path(subject: str, scenario: str, mat_dir: Path = MAT_DIR) -> Path:
    for s, sc, p in list_recordings(mat_dir):
        if s == subject and sc == scenario:
            return p
    raise FileNotFoundError(f"No recording for {subject} / {scenario} in {mat_dir}")


def parse_events(marker: np.ndarray, fs: float, scenario: str) -> list[tuple[float, float]]:
    """Turn the intervention marker channel into (start, end) intervals in seconds.

    The channel idles at ~3 V and drops to ~0 V while the operator presses the
    marker button. Observed conventions (docs/data.md):

    * Apnea: the button is *held* for the whole breath-hold -> each low period
      is one apnea interval.
    * Valsalva: short pulses mark start and end of each of the 3 manoeuvres ->
      pulses are paired (1st-2nd, 3rd-4th, 5th-6th).
    * TiltUp / TiltDown: a pulse pair brackets the table movement.
    """
    x = np.nan_to_num(np.asarray(marker, float), nan=3.0)
    step = max(1, int(fs // 10))                    # look at it at 10 Hz
    low = x[::step] < 1.5
    d = np.diff(np.r_[0, low.astype(np.int8), 0])
    starts = np.flatnonzero(d == 1) * step / fs
    ends = np.flatnonzero(d == -1) * step / fs
    if scenario == "Apnea":
        return [(float(s), float(e)) for s, e in zip(starts, ends) if e - s > 3.0]
    pulses = starts.tolist()
    return [(float(pulses[i]), float(pulses[i + 1])) for i in range(0, len(pulses) - 1, 2)]


def load_recording(subject: str, scenario: str, mat_dir: Path = MAT_DIR) -> Recording:
    """Load one recording into a :class:`Recording`."""
    path = recording_path(subject, scenario, mat_dir)
    m = sio.loadmat(path, squeeze_me=True)

    tfm_hr = tfm_t = None
    param = m.get("tfm_param")
    if param is not None and getattr(param, "dtype", None) is not None and param.dtype.names:
        tfm_hr = np.asarray(param["HR"].item(), float)
        tfm_t = np.asarray(m["tfm_param_time"], float)

    rec = Recording(
        subject=subject,
        scenario=scenario,
        fs_radar=float(m["fs_radar"]),
        radar_i=np.asarray(m["radar_i"], float),
        radar_q=np.asarray(m["radar_q"], float),
        fs_ecg=float(m["fs_ecg"]),
        ecg1=np.asarray(m["tfm_ecg1"], float),
        ecg2=np.asarray(m["tfm_ecg2"], float),
        fs_z0=float(m["fs_z0"]),
        z0=np.asarray(m["tfm_z0"], float),
        fs_intervention=float(m["fs_intervention"]),
        intervention=np.asarray(m["tfm_intervention"], float),
        tfm_hr=tfm_hr,
        tfm_hr_time=tfm_t,
    )
    rec.events = parse_events(rec.intervention, rec.fs_intervention, scenario)
    return rec
