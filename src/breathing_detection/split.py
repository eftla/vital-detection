"""Subject-wise 80/20 train/test split (24 train / 6 test subjects).

The split is made once with a fixed seed and saved to ``data/split.json``.
Everything that is tuned or trained (filter cut-offs, window lengths, Kalman
Q/R, ML hyper-parameters, model weights) only ever sees the training subjects;
the six test subjects are used once, for the final comparison and the dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import SPLIT_FILE

SEED = 42
N_TEST = 6


def make_split(subjects: list[str], n_test: int = N_TEST, seed: int = SEED) -> dict:
    subjects = sorted(set(subjects))
    rng = np.random.default_rng(seed)
    test = sorted(rng.choice(subjects, size=n_test, replace=False).tolist())
    train = [s for s in subjects if s not in test]
    return {"seed": seed, "train": train, "test": test}


def save_split(split: dict, path: Path = SPLIT_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2) + "\n")


def load_split(path: Path = SPLIT_FILE) -> dict:
    split = json.loads(Path(path).read_text())
    assert not set(split["train"]) & set(split["test"]), "train/test overlap!"
    return split


def grouped_folds(subjects: list[str], k: int = 4, seed: int = SEED) -> list[tuple[list[str], list[str]]]:
    """k folds of (fit_subjects, val_subjects) for grouped-by-subject CV inside the training set."""
    subjects = sorted(subjects)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(subjects))
    folds = [sorted(subjects[i] for i in order[j::k]) for j in range(k)]
    return [([s for s in subjects if s not in f], f) for f in folds]


if __name__ == "__main__":
    from .io import list_recordings

    subs = sorted({s for s, _, _ in list_recordings()})
    assert len(subs) == 30, f"expected 30 subjects, found {len(subs)}"
    sp = make_split(subs)
    save_split(sp)
    print(json.dumps(sp, indent=2))
