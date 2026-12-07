"""Split integrity: 24 train / 6 test subjects, no overlap, reproducible."""

from breathing_detection.split import load_split, make_split, grouped_folds


def test_saved_split_has_no_overlap():
    sp = load_split()
    assert len(sp["train"]) == 24 and len(sp["test"]) == 6
    assert not set(sp["train"]) & set(sp["test"])
    assert len(set(sp["train"]) | set(sp["test"])) == 30


def test_split_is_reproducible():
    subs = [f"GDN{i:04d}" for i in range(1, 31)]
    sp = load_split()
    assert make_split(subs, seed=sp["seed"]) == sp


def test_grouped_folds_partition_training_subjects():
    train = load_split()["train"]
    folds = grouped_folds(train, k=4)
    vals = [s for _, v in folds for s in v]
    assert sorted(vals) == sorted(train)          # each subject validated exactly once
    for fit, val in folds:
        assert not set(fit) & set(val)
