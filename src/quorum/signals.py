"""Per-item signals: how much to trust each LLM label, seen from three viewpoints.

  signal             viewpoint                   question it answers
  -----------------  --------------------------  --------------------------------------------
  log_entropy_mean   within each labeller        how torn was each LLM (scale-normalised)?
  jsd / log_jsd      between the labellers       do the LLMs' probability distributions diverge?
  oof_el2n           downstream learner (corpus) does the LLM label contradict the rest of the pool?

Legacy / baseline / negative-result columns retained in the table:
  - disagreement:          hard 3-level vote disagreement (defines agreement-only baseline)
  - entropy_mean:          raw unscaled entropy mean (kept for ablation comparison)
  - perplexity_rank_mean:  within-model percentile rank of prompt-conditioned perplexity
                           (dropped from the Quorum score; AUROC ~0.527, reported as negative result)

Every Quorum signal is computed with zero human labels. Anti-leakage guards ensure
ground-truth label columns are never passed into signal construction or OOF scoring.
"""

import json
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

LABELS = ["negative", "neutral", "positive"]   # same order as the columns in the labels CSV
EPS = 1e-12


def _zscore(series):
    """Standardise a numeric pandas Series; return zeros if constant to avoid NaNs."""
    std = series.std()
    if std == 0 or np.isnan(std):
        return pd.Series(np.zeros(len(series), dtype=float), index=series.index)
    return (series - series.mean()) / std


# ---------------------------------------------------------------------------
# within each labeller
# ---------------------------------------------------------------------------

def entropy(probs):
    """how spread out one LLM's probabilities are across the 3 labels.

    calculation: for each label, probability x ln(probability), add the 3 up, flip the sign.
      0.98 / 0.01 / 0.01 -> 0.112  (sure)
      0.05 / 0.90 / 0.05 -> 0.394  (fairly sure)
      0.33 / 0.33 / 0.33 -> 1.099  (completely unsure, the maximum for 3 labels)

    why it matters: a label the model was torn about is more likely to be wrong.
    it also tells a confident consensus apart from a hesitant one, which
    agreement alone cannot do."""
    probs = np.clip(np.asarray(probs, dtype=float), 1e-12, 1)   # avoid log(0)
    return float(-np.sum(probs * np.log(probs)))


def add_entropy(results):
    """add an entropy column to one model's labels CSV (same maths as entropy(), all rows at once)"""
    probs = np.clip(results[LABELS].to_numpy(dtype=float), 1e-12, 1)
    results = results.copy()
    results["entropy"] = -np.sum(probs * np.log(probs), axis=1)
    return results


def perplexity(token_logprobs):
    """how surprised one LLM was by the sentence text itself (not by its label).

    calculation: average the log-probabilities of the sentence's tokens, flip the sign, take e to that power.
      -0.5, -2.0, -1.0, -0.1 -> average -0.9 -> e^0.9 = 2.46  (ordinary wording)
      -3.0, -5.0, -4.0, -2.0 -> average -3.5 -> e^3.5 = 33.1  (unusual wording)

    why it matters: entropy looks at the label choice, perplexity looks at the
    input. a model is more likely to misread text it finds strange (jargon,
    unusual phrasing), even when it sounds confident about the label.

    note: only compare perplexity within one model. each LLM splits text into
    tokens differently, so values from different models are not on the same scale."""
    logprobs = np.asarray(token_logprobs, dtype=float)
    return float(np.exp(-logprobs.mean()))


def add_perplexity(results):
    """add a perplexity column; token_logprobs is stored as text in the CSV, so decode it first"""
    results = results.copy()
    results["perplexity"] = [perplexity(json.loads(text)) for text in results["token_logprobs"]]
    return results


# ---------------------------------------------------------------------------
# between the labellers
# ---------------------------------------------------------------------------

def combine_models(paths):
    """join each model's labels CSV into one table, one row per sentence.
    paths: {"gemma": "labels_gemma-2-9b-it.csv", ...}"""
    combined = None
    for name, path in paths.items():
        df = pd.read_csv(path)[["item_id", "llm_label", *LABELS]]
        df = df.rename(columns={col: f"{col}_{name}" for col in ["llm_label", *LABELS]})
        combined = df if combined is None else combined.merge(df, on="item_id")
    return combined


def add_disagreement(combined, model_names):
    """add the majority label and the share of models that voted against it.

    calculation: 1 - (votes for the most common label / number of models)
      pos, pos, pos -> 0.00
      neu, neu, pos -> 0.33
      neg, neu, pos -> 0.67  (no majority: take the label with the highest average probability)

    why it matters: when independent labellers disagree, at least one of them is
    wrong, so this is the strongest single warning sign. but agreement does not
    mean correct: the LLMs can share the same mistake, which is why the
    within-labeller signals are needed as well.

    majority_label is also the label the pipeline puts forward for each sentence."""
    combined = combined.copy()
    majorities, disagreements = [], []
    for _, row in combined.iterrows():
        votes = [row[f"llm_label_{m}"] for m in model_names]
        label, count = Counter(votes).most_common(1)[0]
        if count == 1:   # all different
            label = max(LABELS, key=lambda l: sum(row[f"{l}_{m}"] for m in model_names))
        majorities.append(label)
        disagreements.append(1 - count / len(votes))
    combined["majority_label"] = majorities
    combined["disagreement"] = disagreements
    return combined


def add_log_entropy(combined, model_names):
    """Scale-normalise per-model entropy so sharp and soft models contribute equally.

    Adds:
      - log_entropy_{m}: log10(clip(entropy_{m}, EPS)) for each model
      - log_entropy_mean: mean of log_entropy_{m} across models
      - entropy_rank_mean: mean of within-model percentile ranks of entropy
    """
    combined = combined.copy()
    log_cols = []
    rank_cols = []
    for m in model_names:
        log_col = f"log_entropy_{m}"
        combined[log_col] = np.log10(np.clip(combined[f"entropy_{m}"].to_numpy(dtype=float), EPS, None))
        log_cols.append(log_col)
        rank_cols.append(combined[f"entropy_{m}"].rank(pct=True))

    combined["log_entropy_mean"] = combined[log_cols].mean(axis=1)
    combined["entropy_rank_mean"] = pd.concat(rank_cols, axis=1).mean(axis=1)
    return combined


def add_jsd(combined, model_names):
    """Compute soft disagreement between models via Jensen-Shannon divergence (JSD).

    Satisfies the uncertainty decomposition:
      ens_entropy (total) = entropy_mean (within-model) + jsd (between-model)

    Adds:
      - ens_entropy: entropy of the mean probability vector across models
      - jsd:         ens_entropy - entropy_mean (clipped at 0 for float rounding)
      - log_jsd:     log10(clip(jsd, EPS))
    """
    combined = combined.copy()
    probs = [combined[[f"{label}_{m}" for label in LABELS]].to_numpy(dtype=float) for m in model_names]
    p_bar = np.mean(probs, axis=0)
    p_bar_clip = np.clip(p_bar, EPS, 1.0)
    combined["ens_entropy"] = -np.sum(p_bar_clip * np.log(p_bar_clip), axis=1)
    combined["jsd"] = np.clip(combined["ens_entropy"] - combined["entropy_mean"], 0.0, None)
    combined["log_jsd"] = np.log10(np.clip(combined["jsd"].to_numpy(dtype=float), EPS, None))
    return combined


# ---------------------------------------------------------------------------
# downstream learner view (corpus consistency, zero human labels)
# ---------------------------------------------------------------------------

def add_oof_el2n(combined, sentences_df, n_splits=5, seed=42, balanced=False, C=1.0):
    """Compute out-of-fold EL2N using a TF-IDF + LogisticRegression classifier
    trained strictly on LLM majority_label (zero human labels).

    Defaults to balanced=False and C=1.0 because EL2N relies on calibrated
    posterior probabilities P(y|x); class_weight="balanced" warps class priors
    away from the empirical distribution.

    Anti-leakage guard: rejects DataFrames containing ground-truth label columns.
    """
    forbidden = {"label", "human_label"} & set(sentences_df.columns)
    if forbidden:
        raise ValueError(f"Ground-truth label columns not allowed in add_oof_el2n: {sorted(forbidden)}")

    required = {"item_id", "sentence"}
    missing = required - set(sentences_df.columns)
    if missing:
        raise ValueError(f"sentences_df missing required columns: {sorted(missing)}")

    merged = combined.merge(sentences_df[["item_id", "sentence"]], on="item_id", how="left")
    if len(merged) != len(combined):
        raise ValueError(f"Row count changed after merging sentences: {len(combined)} -> {len(merged)}")
    if merged["sentence"].isna().any():
        raise ValueError("Missing sentences for some item_id values in add_oof_el2n")

    class_weight = "balanced" if balanced else None
    clf = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=15000),
        LogisticRegression(max_iter=1000, C=C, class_weight=class_weight),
    )
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = cross_val_predict(
        clf,
        merged["sentence"],
        merged["majority_label"],
        cv=cv,
        method="predict_proba",
    )

    classes = sorted(merged["majority_label"].unique())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_idx = merged["majority_label"].map(cls_to_idx).to_numpy()
    onehot = np.eye(len(classes))[y_idx]

    result = combined.copy()
    result["oof_el2n"] = np.linalg.norm(oof_probs - onehot, axis=1)
    return result


# ---------------------------------------------------------------------------
# combined unsupervised Quorum score
# ---------------------------------------------------------------------------

def add_quorum_score(combined):
    """Combine signals into a zero-label suspicion score (lower = more reliable).

    Adds:
      - quorum_2sig:        mean z-score of log_entropy_mean and log_jsd
      - quorum_score:       mean z-score of all 3 views if oof_el2n is present,
                            otherwise equal to quorum_2sig
      - quorum_reliability: 1 - percentile rank of quorum_score (higher = more reliable)
    """
    combined = combined.copy()
    z_log_ent = _zscore(combined["log_entropy_mean"])
    z_log_jsd = _zscore(combined["log_jsd"])
    combined["quorum_2sig"] = (z_log_ent + z_log_jsd) / 2.0

    if "oof_el2n" in combined.columns:
        z_el2n = _zscore(combined["oof_el2n"])
        combined["quorum_score"] = (z_log_ent + z_log_jsd + z_el2n) / 3.0
    else:
        combined["quorum_score"] = combined["quorum_2sig"]

    combined["quorum_reliability"] = 1.0 - combined["quorum_score"].rank(pct=True)
    return combined


def build_signal_table(paths, pool_path=None, oof_balanced=False):
    """One row per sentence with every signal for every model.

    paths: {"gemma": "labels_gemma-2-9b-it.csv", ...}
    pool_path: optional path to pool CSV (reads strictly item_id and sentence;
               never loads human labels). When provided, computes oof_el2n and
               the 3-view quorum_score.
    oof_balanced: whether to use class_weight="balanced" for OOF EL2N
                  (default False for calibrated posterior probabilities).
    """
    names = list(paths)
    combined = add_disagreement(combine_models(paths), names)

    for name, path in paths.items():
        one = add_perplexity(add_entropy(pd.read_csv(path)))[["item_id", "entropy", "perplexity"]]
        one = one.rename(columns={"entropy": f"entropy_{name}", "perplexity": f"perplexity_{name}"})
        combined = combined.merge(one, on="item_id")

    # Legacy summary columns retained for ablation and negative-result reporting.
    combined["entropy_mean"] = combined[[f"entropy_{m}" for m in names]].mean(axis=1)
    ranks = [combined[f"perplexity_{m}"].rank(pct=True) for m in names]
    combined["perplexity_rank_mean"] = pd.concat(ranks, axis=1).mean(axis=1)

    combined = add_log_entropy(combined, names)
    combined = add_jsd(combined, names)

    if pool_path is not None:
        sentences_df = pd.read_csv(pool_path, usecols=["item_id", "sentence"])
        combined = add_oof_el2n(combined, sentences_df, balanced=oof_balanced)

    combined = add_quorum_score(combined)

    assert "label" not in combined.columns and "human_label" not in combined.columns, (
        "Ground-truth label column leaked into signal table"
    )
    return combined