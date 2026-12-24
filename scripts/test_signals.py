"""Unit tests for quorum.signals (3-view unsupervised API).

Runnable directly (`PYTHONPATH=src python scripts/test_signals.py`) or with pytest.
Uses only synthetic data and a temporary directory; never touches data/.
"""

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from quorum.signals import (
    add_disagreement,
    add_jsd,
    add_log_entropy,
    add_oof_el2n,
    build_signal_table,
    entropy,
    perplexity,
)


def test_entropy():
    assert math.isclose(entropy([0.98, 0.01, 0.01]), 0.112, abs_tol=1e-3)
    assert math.isclose(entropy([0.05, 0.90, 0.05]), 0.394, abs_tol=1e-3)
    assert math.isclose(entropy([1 / 3, 1 / 3, 1 / 3]), math.log(3), rel_tol=1e-6)

    deg = entropy([1.0, 0.0, 0.0])
    assert math.isfinite(deg)
    assert math.isclose(deg, 0.0, abs_tol=1e-9)


def test_perplexity():
    assert math.isclose(perplexity([-0.5, -2.0, -1.0, -0.1]), math.exp(0.9), rel_tol=1e-6)
    assert math.isclose(perplexity([-3.0, -5.0, -4.0, -2.0]), math.exp(3.5), rel_tol=1e-6)


def test_disagreement():
    models = ["gemma", "llama", "qwen"]
    toy = pd.DataFrame({
        "item_id": ["A", "B", "C"],
        "llm_label_gemma": ["positive", "neutral", "negative"],
        "llm_label_llama": ["positive", "neutral", "neutral"],
        "llm_label_qwen":  ["positive", "positive", "positive"],
    })
    for label in ["negative", "neutral", "positive"]:
        for m in models:
            toy[f"{label}_{m}"] = 0.5 if label == "neutral" else 0.25

    out = add_disagreement(toy, models).set_index("item_id")
    assert out.loc["A", "majority_label"] == "positive"
    assert math.isclose(out.loc["A", "disagreement"], 0.0, abs_tol=1e-9)

    assert out.loc["B", "majority_label"] == "neutral"
    assert math.isclose(out.loc["B", "disagreement"], 1 / 3, rel_tol=1e-6)

    # 3-way split breaks tie by highest average probability ("neutral" = 0.5)
    assert out.loc["C", "majority_label"] == "neutral"
    assert math.isclose(out.loc["C", "disagreement"], 2 / 3, rel_tol=1e-6)


def test_log_entropy():
    # "sharp" has entropy ~4 orders of magnitude smaller than "flat".
    # On r1 vs r0, sharp jumps up sharply while flat dips slightly, so raw entropy_mean
    # moves DOWN even though log_entropy_mean moves UP.
    toy = pd.DataFrame({
        "item_id": ["r0", "r1", "r2"],
        "entropy_sharp": [1e-7, 1e-3, 1e-5],
        "entropy_mid":   [1e-2, 1e-2, 1e-2],
        "entropy_flat":  [0.50, 0.45, 0.47],
    })
    toy["entropy_mean"] = toy[["entropy_sharp", "entropy_mid", "entropy_flat"]].mean(axis=1)

    out = add_log_entropy(toy, ["sharp", "mid", "flat"]).set_index("item_id")
    for col in ["log_entropy_sharp", "log_entropy_mid", "log_entropy_flat", "log_entropy_mean", "entropy_rank_mean"]:
        assert col in out.columns

    assert out.loc["r0", "entropy_mean"] > out.loc["r1", "entropy_mean"]
    assert out.loc["r1", "log_entropy_mean"] > out.loc["r0", "log_entropy_mean"]
    assert math.isclose(out.loc["r1", "entropy_rank_mean"], out.loc["r0", "entropy_rank_mean"], abs_tol=1e-9)


def test_jsd():
    models = ["m1", "m2"]
    toy = pd.DataFrame([
        # identical confident predictions -> jsd ≈ 0, low ens_entropy
        {
            "item_id": "conf_agree",
            "negative_m1": 0.01, "neutral_m1": 0.98, "positive_m1": 0.01,
            "negative_m2": 0.01, "neutral_m2": 0.98, "positive_m2": 0.01,
        },
        # identical uncertain predictions -> jsd ≈ 0, ens_entropy ≈ ln(3)
        {
            "item_id": "unc_agree",
            "negative_m1": 1 / 3, "neutral_m1": 1 / 3, "positive_m1": 1 / 3,
            "negative_m2": 1 / 3, "neutral_m2": 1 / 3, "positive_m2": 1 / 3,
        },
        # opposing confident predictions -> high jsd
        {
            "item_id": "opp_conf",
            "negative_m1": 0.98, "neutral_m1": 0.01, "positive_m1": 0.01,
            "negative_m2": 0.01, "neutral_m2": 0.01, "positive_m2": 0.98,
        },
    ])
    toy["entropy_mean"] = np.mean([
        [entropy(row[[f"{l}_{m}" for l in ["negative", "neutral", "positive"]]]) for _, row in toy.iterrows()]
        for m in models
    ], axis=0)

    out = add_jsd(toy, models).set_index("item_id")
    assert (out["jsd"] >= 0.0).all()
    assert np.isfinite(out["log_jsd"]).all()

    assert math.isclose(out.loc["conf_agree", "jsd"], 0.0, abs_tol=1e-9)
    assert out.loc["conf_agree", "ens_entropy"] < 0.2

    assert math.isclose(out.loc["unc_agree", "jsd"], 0.0, abs_tol=1e-9)
    assert math.isclose(out.loc["unc_agree", "ens_entropy"], math.log(3), rel_tol=1e-6)

    assert out.loc["opp_conf", "jsd"] > 0.5


def _make_synthetic_corpus():
    pos_texts = [
        f"profit surged strongly revenue climbed record growth quarter {i}" for i in range(10)
    ]
    neg_texts = [
        f"loss widened sharply debt fell bankrupt slump downturn {i}" for i in range(10)
    ]
    neu_texts = [
        f"company announced annual meeting board schedule report date {i}" for i in range(10)
    ]
    rows = []
    for i, text in enumerate(pos_texts):
        rows.append({"item_id": f"p{i}", "sentence": text, "majority_label": "positive", "true_label": 2})
    for i, text in enumerate(neg_texts):
        rows.append({"item_id": f"n{i}", "sentence": text, "majority_label": "negative", "true_label": 0})
    for i, text in enumerate(neu_texts):
        rows.append({"item_id": f"u{i}", "sentence": text, "majority_label": "neutral", "true_label": 1})
    return pd.DataFrame(rows)


def test_oof_el2n_and_antileakage():
    corpus = _make_synthetic_corpus()
    # Deliberately flip one sentence's LLM majority label so it contradicts the rest of the pool.
    flipped_id = "p0"
    corpus.loc[corpus["item_id"] == flipped_id, "majority_label"] = "negative"

    combined = corpus[["item_id", "majority_label"]].copy()

    # Anti-leakage guard: reject ground-truth label columns.
    for bad_col in ["label", "human_label"]:
        bad_df = corpus[["item_id", "sentence"]].copy()
        bad_df[bad_col] = corpus["true_label"]
        try:
            add_oof_el2n(combined, bad_df, n_splits=5, seed=42)
            raise AssertionError(f"Expected ValueError when '{bad_col}' column is present")
        except ValueError:
            pass

    # Required column check: reject missing 'sentence'.
    try:
        add_oof_el2n(combined, corpus[["item_id"]], n_splits=5, seed=42)
        raise AssertionError("Expected ValueError when 'sentence' column is missing")
    except ValueError:
        pass

    out = add_oof_el2n(combined, corpus[["item_id", "sentence"]], n_splits=5, seed=42).set_index("item_id")
    assert np.isfinite(out["oof_el2n"]).all()
    assert (out["oof_el2n"] >= 0.0).all()
    assert (out["oof_el2n"] <= math.sqrt(2) + 1e-6).all()

    clean_median = out.drop(index=flipped_id)["oof_el2n"].median()
    assert out.loc[flipped_id, "oof_el2n"] > clean_median


def test_build_signal_table():
    corpus = _make_synthetic_corpus()
    dummy_lp = json.dumps([-1.0, -1.5, -0.5])

    def make_model_df(sharpness):
        rows = []
        for _, r in corpus.iterrows():
            lbl = r["majority_label"]
            other = sharpness
            probs = {
                "negative": 1.0 - 2 * other if lbl == "negative" else other,
                "neutral":  1.0 - 2 * other if lbl == "neutral" else other,
                "positive": 1.0 - 2 * other if lbl == "positive" else other,
            }
            rows.append({
                "item_id": r["item_id"],
                "llm_label": lbl,
                **probs,
                "token_logprobs": dummy_lp,
            })
        return pd.DataFrame(rows)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        paths = {
            "gemma": tmp_dir / "labels_gemma.csv",
            "llama": tmp_dir / "labels_llama.csv",
            "qwen":  tmp_dir / "labels_qwen.csv",
        }
        make_model_df(1e-2).to_csv(paths["gemma"], index=False)
        make_model_df(5e-2).to_csv(paths["llama"], index=False)
        make_model_df(1e-6).to_csv(paths["qwen"], index=False)

        pool_csv = tmp_dir / "pool.csv"
        pool_df = corpus[["item_id", "sentence"]].copy()
        pool_df["label"] = corpus["true_label"]   # present in pool.csv, must NOT leak
        pool_df.to_csv(pool_csv, index=False)

        # Without pool_path: 2-signal mode
        t2 = build_signal_table(paths)
        assert "oof_el2n" not in t2.columns
        assert np.allclose(t2["quorum_score"], t2["quorum_2sig"])
        assert not t2.isna().any().any()
        assert "label" not in t2.columns and "human_label" not in t2.columns

        # With pool_path: full 3-view mode, still zero ground-truth leakage
        t3 = build_signal_table(paths, pool_path=pool_csv)
        expected_cols = {
            "majority_label", "disagreement",
            "entropy_gemma", "entropy_llama", "entropy_qwen",
            "perplexity_gemma", "perplexity_llama", "perplexity_qwen",
            "entropy_mean", "perplexity_rank_mean",
            "log_entropy_gemma", "log_entropy_llama", "log_entropy_qwen",
            "log_entropy_mean", "entropy_rank_mean",
            "ens_entropy", "jsd", "log_jsd",
            "oof_el2n", "quorum_2sig", "quorum_score", "quorum_reliability",
        }
        assert expected_cols.issubset(t3.columns)
        assert not t3.isna().any().any()
        assert "label" not in t3.columns and "human_label" not in t3.columns
        assert (t3["quorum_reliability"] >= 0.0).all()
        assert (t3["quorum_reliability"] < 1.0).all()


if __name__ == "__main__":
    tests = [
        test_entropy,
        test_perplexity,
        test_disagreement,
        test_log_entropy,
        test_jsd,
        test_oof_el2n_and_antileakage,
        test_build_signal_table,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
