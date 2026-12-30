"""Offline unit tests for prepare_tweeteval_splits (Benchmark 2 data prep).

Runnable directly (`PYTHONPATH=src python scripts/test_tweeteval_prep.py`) or with pytest.
Uses an in-memory mock dataset — zero internet access and never touches data/.
"""

import pandas as pd

from quorum.data_prep import prepare_tweeteval_splits


class _MockSplit:
    def __init__(self, df):
        self._df = df

    def __len__(self):
        return len(self._df)

    def to_pandas(self):
        return self._df.copy()


def _make_mock_loader():
    train_rows = []
    for lbl in [0, 1, 2]:
        for i in range(10):
            train_rows.append({"text": f"train tweet class {lbl} item {i}", "label": lbl})
    # Add whitespace-only, internal duplicate, and cross-split overlapping rows.
    train_rows.append({"text": "   ", "label": 1})
    train_rows.append({"text": "train tweet class 0 item 0", "label": 0})
    train_rows.append({"text": "shared overlapping tweet", "label": 2})

    test_rows = [
        {"text": f"test tweet class {lbl} item {i}", "label": lbl}
        for lbl in [0, 1, 2]
        for i in range(5)
    ]
    test_rows.append({"text": "shared overlapping tweet", "label": 2})
    test_rows.append({"text": "test tweet class 1 item 0", "label": 1})
    test_rows.append({"text": "", "label": 0})

    def loader():
        return {
            "train": _MockSplit(pd.DataFrame(train_rows)),
            "test": _MockSplit(pd.DataFrame(test_rows)),
        }

    return loader


def test_prepare_tweeteval_dedupe_and_antileakage():
    loader = _make_mock_loader()

    # Full-size mode: 30 clean train (empty/dup/overlap removed), 16 clean test.
    pool_full, test_full = prepare_tweeteval_splits(pool_size=None, test_size=None, seed=42, dataset_loader=loader)
    assert list(pool_full.columns) == ["item_id", "sentence", "label"]
    assert list(test_full.columns) == ["item_id", "sentence", "label"]
    assert len(pool_full) == 30
    assert len(test_full) == 16
    assert "shared overlapping tweet" not in set(pool_full["sentence"])
    assert "shared overlapping tweet" in set(test_full["sentence"])
    assert set(pool_full["item_id"]).isdisjoint(set(test_full["item_id"]))
    assert set(pool_full["label"].unique()) == {0, 1, 2}
    assert set(test_full["label"].unique()) == {0, 1, 2}
    assert pool_full["item_id"].is_unique
    assert test_full["item_id"].is_unique


def test_prepare_tweeteval_stratified_subsampling():
    loader = _make_mock_loader()

    pool, test = prepare_tweeteval_splits(pool_size=15, test_size=9, seed=42, dataset_loader=loader)
    assert len(pool) == 15
    assert len(test) == 9
    assert pool["label"].value_counts().to_dict() == {0: 5, 1: 5, 2: 5}
    assert set(pool["item_id"]).isdisjoint(set(test["item_id"]))


if __name__ == "__main__":
    tests = [
        test_prepare_tweeteval_dedupe_and_antileakage,
        test_prepare_tweeteval_stratified_subsampling,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
