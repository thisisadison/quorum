"""Unit tests for quorum.filtering (Step 7 adaptive filtering & anti-leakage).

Runnable directly (`PYTHONPATH=src python scripts/test_filtering.py`) or with pytest.
Uses only synthetic data and a temporary directory; never touches data/.
"""

import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from quorum.filtering import (
    TIER1_SPLITS,
    TIER2_SPLITS,
    build_training_splits,
    compute_soft_weights,
    load_pool_with_signals,
    select_threshold_cv,
    validate_split,
)


def _make_synthetic_pool(n_per_class=20):
    rows = []
    for i in range(n_per_class):
        rows.append({
            "item_id": f"neg_{i}",
            "sentence": f"loss widened debt slump downturn drop decline quarter {i}",
            "label": 0,
            "majority_label": "negative",
            "llm_label_qwen": "negative",
            "disagreement": 0.0 if i % 3 != 0 else 1 / 3,
            "quorum_score": -1.5 + 0.15 * i,
            "quorum_2sig": -1.2 + 0.12 * i,
        })
        rows.append({
            "item_id": f"neu_{i}",
            "sentence": f"company announced annual meeting board schedule report {i}",
            "label": 1,
            "majority_label": "neutral",
            "llm_label_qwen": "neutral",
            "disagreement": 0.0 if i % 3 != 0 else 1 / 3,
            "quorum_score": -1.4 + 0.15 * i,
            "quorum_2sig": -1.1 + 0.12 * i,
        })
        rows.append({
            "item_id": f"pos_{i}",
            "sentence": f"profit surged revenue climbed record growth strong gain {i}",
            "label": 2,
            "majority_label": "positive",
            "llm_label_qwen": "positive",
            "disagreement": 0.0 if i % 3 != 0 else 1 / 3,
            "quorum_score": -1.3 + 0.15 * i,
            "quorum_2sig": -1.0 + 0.12 * i,
        })
    df = pd.DataFrame(rows)
    df["quorum_reliability"] = 1.0 - df["quorum_score"].rank(pct=True)
    return df


def test_load_pool_antileakage():
    full = _make_synthetic_pool(n_per_class=5)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        sig_path = tmp_dir / "signals.csv"
        pool_path = tmp_dir / "pool.csv"

        sig_cols = [
            "item_id", "majority_label", "llm_label_qwen",
            "disagreement", "quorum_score", "quorum_2sig", "quorum_reliability",
        ]
        full[sig_cols].to_csv(sig_path, index=False)
        full[["item_id", "sentence", "label"]].to_csv(pool_path, index=False)

        no_lbl = load_pool_with_signals(sig_path, pool_path, include_human_label=False)
        assert "sentence" in no_lbl.columns
        assert "label" not in no_lbl.columns
        assert "human_label" not in no_lbl.columns
        assert "human_label_int" not in no_lbl.columns
        assert len(no_lbl) == len(full)

        with_lbl = load_pool_with_signals(sig_path, pool_path, include_human_label=True)
        assert "human_label_int" in with_lbl.columns
        assert set(with_lbl["human_label_int"].unique()) == {0, 1, 2}


def test_select_threshold_cv():
    full = _make_synthetic_pool(n_per_class=20)
    clean_df = full.drop(columns=["label"])

    # Anti-leakage guard: reject any ground-truth label column.
    for bad_col in ["label", "human_label", "human_label_int"]:
        bad = clean_df.copy()
        bad[bad_col] = full["label"]
        try:
            select_threshold_cv(bad, grid=[0.6, 0.8, 1.0], n_splits=5, seed=42)
            raise AssertionError(f"Expected ValueError when '{bad_col}' is present")
        except ValueError:
            pass

    # Invalid val_mode rejected.
    try:
        select_threshold_cv(clean_df, grid=[0.6, 1.0], val_mode="invalid")
        raise AssertionError("Expected ValueError for invalid val_mode")
    except ValueError:
        pass

    grid = [0.60, 0.80, 1.00]
    for mode in ["consensus", "all"]:
        best_ret, summary = select_threshold_cv(
            clean_df, grid=grid, n_splits=5, seed=42, val_mode=mode
        )
        assert best_ret in grid
        assert len(summary) == len(grid)
        assert np.isfinite(summary["cv_f1_consensus_mean"]).all()
        assert np.isfinite(summary["cv_f1_all_mean"]).all()
        # Confirm training size reflects t * (4/5 * N), never filtering the val fold.
        expected_100 = 48.0  # 4/5 of 60
        row_100 = summary.loc[summary["retention"] == 1.00, "n_train_avg"].iloc[0]
        assert math.isclose(row_100, expected_100, abs_tol=1e-6)


def test_soft_weights():
    toy = pd.DataFrame({
        "quorum_score": [-2.0, 0.0, 1.0, 3.0],
        "quorum_reliability": [0.9, 0.6, 0.3, 0.1],
    })

    w_sig = compute_soft_weights(toy, method="sigmoid")
    assert (w_sig > 0.0).all() and (w_sig < 1.0).all()
    assert math.isclose(w_sig[1], 0.5, abs_tol=1e-9)
    assert np.all(np.diff(w_sig) < 0.0)  # strictly decreasing with quorum_score

    w_sq = compute_soft_weights(toy, method="reliability_sq")
    assert np.allclose(w_sq, np.array([0.81, 0.36, 0.09, 0.01]))
    assert (w_sq >= 0.0).all() and (w_sq <= 1.0).all()

    try:
        compute_soft_weights(toy, method="unknown")
        raise AssertionError("Expected ValueError for unknown method")
    except ValueError:
        pass


def test_build_and_validate_splits():
    full = _make_synthetic_pool(n_per_class=20)
    clean_df = full.drop(columns=["label"])
    human_df = full[["item_id", "sentence", "label"]].copy()
    test_ids = {"test_only_1", "test_only_2"}

    # Anti-leakage guard on build_training_splits.
    try:
        build_training_splits(full, cv_retention=0.80, human_df=human_df)
        raise AssertionError("Expected ValueError when df has 'label'")
    except ValueError:
        pass

    splits = build_training_splits(clean_df, cv_retention=0.80, human_df=human_df, seed=42)
    expected_names = TIER1_SPLITS + TIER2_SPLITS
    assert list(splits.keys()) == expected_names

    n_total = len(clean_df)
    n_agree = int((clean_df["disagreement"] == 0).sum())
    expected_counts = {
        "unfiltered_majority": n_total,
        "agreement_only": n_agree,
        "quorum_adaptive": n_agree,
        "quorum_cv": round(0.80 * n_total),
        "quorum_weighted_sigmoid": n_total,
        "human_upper_bound": n_total,
        "qwen_only": n_total,
        "random_adaptive": n_agree,
        "quorum_2sig_adaptive": n_agree,
        "quorum_60": round(0.60 * n_total),
        "quorum_80": round(0.80 * n_total),
        "quorum_weighted_sq": n_total,
    }

    for name, sdf in splits.items():
        assert len(sdf) == expected_counts[name], f"{name}: got {len(sdf)}, expected {expected_counts[name]}"
        validate_split(sdf, test_item_ids=test_ids)

    # Leakage detection must raise AssertionError.
    leaked_ids = {splits["agreement_only"]["item_id"].iloc[0]}
    try:
        validate_split(splits["agreement_only"], test_item_ids=leaked_ids)
        raise AssertionError("Expected AssertionError on leaked test item_id")
    except AssertionError:
        pass


if __name__ == "__main__":
    tests = [
        test_load_pool_antileakage,
        test_select_threshold_cv,
        test_soft_weights,
        test_build_and_validate_splits,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
