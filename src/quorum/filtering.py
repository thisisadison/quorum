"""Step 7: Dataset-adaptive filtering, zero-label CV thresholding, and soft weighting.

Every exported training split shares one uniform schema:
    item_id, sentence, label, weight
where label is encoded as {0: negative, 1: neutral, 2: positive} and weight is 1.0
for hard-filtered/baseline splits or a continuous reliability weight in (0, 1] for
threshold-free soft weighting.

Anti-leakage rules:
  - Human labels are rejected inside select_threshold_cv and build_training_splits
    (only passed separately via human_df to build the human_upper_bound reference).
  - Cross-validation splits the pool into K stratified folds BEFORE any filtering,
    and NEVER filters validation folds.
  - validate_split enforces zero item_id overlap with the held-out test set.
"""

from collections import OrderedDict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

LABEL_TO_INT = {"negative": 0, "neutral": 1, "positive": 2}
INT_TO_LABEL = {0: "negative", 1: "neutral", 2: "positive"}
DEFAULT_CV_GRID = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]
EXPORT_COLS = ["item_id", "sentence", "label", "weight"]

TIER1_SPLITS = [
    "unfiltered_majority",
    "agreement_only",
    "quorum_adaptive",
    "quorum_cv",
    "quorum_weighted_sigmoid",
    "human_upper_bound",
]
TIER2_SPLITS = [
    "qwen_only",
    "random_adaptive",
    "quorum_2sig_adaptive",
    "quorum_60",
    "quorum_80",
    "quorum_weighted_sq",
]

_FORBIDDEN_LABEL_COLS = {"label", "human_label", "human_label_int"}


def _reject_ground_truth_cols(df, context):
    forbidden = _FORBIDDEN_LABEL_COLS & set(df.columns)
    if forbidden:
        raise ValueError(
            f"Ground-truth label columns not allowed in {context}: {sorted(forbidden)}"
        )


def load_pool_with_signals(signals_path, pool_path, include_human_label=False):
    """Join signals.csv with pool.csv sentences on item_id.

    When include_human_label is False (the default for all Quorum logic), only
    item_id and sentence are read from pool_path so human labels are never loaded.
    """
    signals = pd.read_csv(signals_path)
    if include_human_label:
        pool = pd.read_csv(pool_path, usecols=["item_id", "sentence", "label"])
        pool = pool.rename(columns={"label": "human_label_int"})
    else:
        pool = pd.read_csv(pool_path, usecols=["item_id", "sentence"])

    merged = signals.merge(pool, on="item_id", how="inner")
    if len(merged) != len(signals):
        raise ValueError(
            f"Row count mismatch after merging signals and pool: {len(signals)} -> {len(merged)}"
        )
    if merged["sentence"].isna().any():
        raise ValueError("Missing sentences for some item_id values after merge")

    if not include_human_label:
        assert "label" not in merged.columns and "human_label" not in merged.columns, (
            "Ground-truth label column leaked into pool signals DataFrame"
        )
    return merged


def select_threshold_cv(
    df,
    score_col="quorum_score",
    grid=DEFAULT_CV_GRID,
    n_splits=5,
    seed=42,
    val_mode="consensus",
):
    """Select a dataset-adaptive retention rate via zero-label stratified K-fold CV.

    Splits df into K folds BEFORE filtering. Inside each fold, only the training
    portion is filtered to its top t% lowest score_col rows; the validation fold is
    never filtered. Evaluates Macro-F1 using a balanced TF-IDF + LogisticRegression
    proxy classifier trained strictly on majority_label.

    val_mode:
      - "consensus": score on all-agree validation rows (disagreement == 0), falling
                     back to all validation rows if a fold has no consensus rows.
      - "all":       score on all validation rows against majority_label.
    """
    _reject_ground_truth_cols(df, "select_threshold_cv")
    if val_mode not in {"consensus", "all"}:
        raise ValueError(f"Unknown val_mode '{val_mode}'; expected 'consensus' or 'all'")

    y_maj = df["majority_label"].map(LABEL_TO_INT).to_numpy()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(df, y_maj))

    rows = []
    for t in grid:
        cons_scores = []
        all_scores = []
        n_train_kept = []

        for tr_idx, va_idx in folds:
            tr = df.iloc[tr_idx]
            va = df.iloc[va_idx]
            y_va = y_maj[va_idx]

            n_keep = max(1, round(t * len(tr)))
            tr_kept = tr.nsmallest(n_keep, score_col)
            y_tr_kept = tr_kept["majority_label"].map(LABEL_TO_INT).to_numpy()
            n_train_kept.append(len(tr_kept))

            clf = make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), max_features=15000),
                LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced"),
            )
            clf.fit(tr_kept["sentence"], y_tr_kept)
            preds = clf.predict(va["sentence"])

            f1_all = f1_score(y_va, preds, average="macro")
            all_scores.append(f1_all)

            if "disagreement" in va.columns and (va["disagreement"] == 0).any():
                ag_mask = (va["disagreement"] == 0).to_numpy()
                f1_cons = f1_score(y_va[ag_mask], preds[ag_mask], average="macro")
            else:
                f1_cons = f1_all
            cons_scores.append(f1_cons)

        rows.append({
            "retention": float(t),
            "n_train_avg": float(np.mean(n_train_kept)),
            "cv_f1_consensus_mean": float(np.mean(cons_scores)),
            "cv_f1_consensus_std": float(np.std(cons_scores)),
            "cv_f1_all_mean": float(np.mean(all_scores)),
            "cv_f1_all_std": float(np.std(all_scores)),
        })

    summary_df = pd.DataFrame(rows)
    target_col = "cv_f1_consensus_mean" if val_mode == "consensus" else "cv_f1_all_mean"
    best_idx = summary_df[target_col].idxmax()
    best_retention = float(summary_df.loc[best_idx, "retention"])
    return best_retention, summary_df


def compute_soft_weights(df, method="sigmoid"):
    """Compute per-sample reliability weights (higher = more reliable) with zero tuning.

    method:
      - "sigmoid":        sigmoid(-quorum_score) in (0, 1)
      - "reliability_sq": quorum_reliability ** 2 in [0, 1]
    """
    if method == "sigmoid":
        scores = np.clip(df["quorum_score"].to_numpy(dtype=float), -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(scores))
    if method == "reliability_sq":
        rel = np.clip(df["quorum_reliability"].to_numpy(dtype=float), 0.0, 1.0)
        return rel ** 2
    raise ValueError(f"Unknown soft weight method '{method}'")


def _format_split(sub, label_col, weights=1.0, map_labels=True):
    out = pd.DataFrame({
        "item_id": sub["item_id"].to_numpy(),
        "sentence": sub["sentence"].to_numpy(),
    })
    if map_labels:
        out["label"] = sub[label_col].map(LABEL_TO_INT).astype(int).to_numpy()
    else:
        out["label"] = sub[label_col].astype(int).to_numpy()

    if np.isscalar(weights):
        out["weight"] = np.full(len(out), float(weights), dtype=float)
    else:
        out["weight"] = np.asarray(weights, dtype=float)

    return out[EXPORT_COLS].reset_index(drop=True)


def build_training_splits(df, cv_retention, human_df=None, seed=42):
    """Build Tier 1 and Tier 2 training splits using the uniform EXPORT_COLS schema.

    Raises ValueError if df contains any ground-truth label columns.
    human_df (optional) is used strictly to build the human_upper_bound reference split.
    """
    _reject_ground_truth_cols(df, "build_training_splits")

    n_total = len(df)
    n_agree = int((df["disagreement"] == 0).sum())
    n_cv = max(1, round(cv_retention * n_total))
    n_60 = max(1, round(0.60 * n_total))
    n_80 = max(1, round(0.80 * n_total))

    splits = OrderedDict()

    # Tier 1 — Core 6
    splits["unfiltered_majority"] = _format_split(df, "majority_label", weights=1.0)
    splits["agreement_only"] = _format_split(
        df[df["disagreement"] == 0], "majority_label", weights=1.0
    )
    splits["quorum_adaptive"] = _format_split(
        df.nsmallest(n_agree, "quorum_score"), "majority_label", weights=1.0
    )
    splits["quorum_cv"] = _format_split(
        df.nsmallest(n_cv, "quorum_score"), "majority_label", weights=1.0
    )
    splits["quorum_weighted_sigmoid"] = _format_split(
        df, "majority_label", weights=compute_soft_weights(df, method="sigmoid")
    )
    if human_df is not None:
        splits["human_upper_bound"] = _format_split(
            human_df, "label", weights=1.0, map_labels=False
        )

    # Tier 2 — Ablations & Extra Baselines
    splits["qwen_only"] = _format_split(df, "llm_label_qwen", weights=1.0)
    splits["random_adaptive"] = _format_split(
        df.sample(n=n_agree, random_state=seed), "majority_label", weights=1.0
    )
    splits["quorum_2sig_adaptive"] = _format_split(
        df.nsmallest(n_agree, "quorum_2sig"), "majority_label", weights=1.0
    )
    splits["quorum_60"] = _format_split(
        df.nsmallest(n_60, "quorum_score"), "majority_label", weights=1.0
    )
    splits["quorum_80"] = _format_split(
        df.nsmallest(n_80, "quorum_score"), "majority_label", weights=1.0
    )
    splits["quorum_weighted_sq"] = _format_split(
        df, "majority_label", weights=compute_soft_weights(df, method="reliability_sq")
    )

    return splits


def validate_split(split_df, test_item_ids=None):
    """Verify schema, label integrity, valid weights, and zero test-set leakage."""
    assert list(split_df.columns) == EXPORT_COLS, (
        f"Expected columns {EXPORT_COLS}, got {list(split_df.columns)}"
    )
    assert len(split_df) > 0, "Split is empty"
    assert not split_df.isna().any().any(), f"NaNs found:\n{split_df.isna().sum()}"
    assert split_df["item_id"].is_unique, "Duplicate item_id values found in split"
    assert pd.api.types.is_integer_dtype(split_df["label"]), (
        f"label column must be integer dtype, got {split_df['label'].dtype}"
    )
    assert set(split_df["label"].unique()).issubset({0, 1, 2}), (
        f"Unexpected label values: {sorted(split_df['label'].unique())}"
    )

    weights = split_df["weight"].to_numpy(dtype=float)
    assert np.isfinite(weights).all(), "Non-finite weights found in split"
    assert (weights >= 0.0).all(), "Negative weights found in split"
    assert weights.sum() > 0.0, "Weights must sum to a positive value"

    if test_item_ids is not None:
        overlap = set(split_df["item_id"]) & set(test_item_ids)
        assert not overlap, (
            f"Test-set leakage detected: {len(overlap)} overlapping item_id(s)"
        )


def summarize_splits(splits, total_pool_size):
    """Build a compact summary table covering tier, size, weights, and class mix."""
    tier1_set = set(TIER1_SPLITS)
    rows = []
    for name, sdf in splits.items():
        dist = sdf["label"].value_counts(normalize=True)
        tier = "tier1" if name in tier1_set else "tier2"
        rows.append({
            "split": name,
            "tier": tier,
            "n": len(sdf),
            "share": round(len(sdf) / total_pool_size, 4),
            "weight_min": round(float(sdf["weight"].min()), 4),
            "weight_mean": round(float(sdf["weight"].mean()), 4),
            "weight_max": round(float(sdf["weight"].max()), 4),
            "neg_share": round(float(dist.get(0, 0.0)), 3),
            "neu_share": round(float(dist.get(1, 0.0)), 3),
            "pos_share": round(float(dist.get(2, 0.0)), 3),
        })
    return pd.DataFrame(rows)
