"""Offline CPU unit tests for quorum.bert_eval (Step 8).

Runnable directly (`PYTHONPATH=src python scripts/test_bert.py`) or with pytest.
Uses a tiny in-memory BertConfig and stub tokenizer — zero HuggingFace downloads
and never touches data/.
"""

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import BertConfig, BertForSequenceClassification

from quorum.bert_eval import summarize_runs, train_and_evaluate, weighted_cross_entropy


class _StubTokenizer:
    """Deterministic whitespace-hash tokenizer for offline unit tests."""

    pad_token_id = 0

    def __call__(self, texts, truncation=True, max_length=128, padding=False):
        input_ids = []
        attention_mask = []
        for text in texts:
            toks = [1 + (abs(hash(w)) % 60) for w in text.split()]
            if truncation:
                toks = toks[:max_length]
            if not toks:
                toks = [1]
            input_ids.append(toks)
            attention_mask.append([1] * len(toks))
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def _tiny_bert_factory():
    cfg = BertConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        num_labels=3,
    )
    return BertForSequenceClassification(cfg)


def test_weighted_cross_entropy():
    torch.manual_seed(0)
    logits = torch.randn(4, 3)
    labels = torch.tensor([0, 1, 2, 1], dtype=torch.long)

    # Uniform weights match standard cross-entropy exactly.
    ones = torch.ones(4)
    loss_w = weighted_cross_entropy(logits, labels, ones)
    loss_std = F.cross_entropy(logits, labels)
    assert math.isclose(loss_w.item(), loss_std.item(), rel_tol=1e-6)

    # Scaling all weights by a positive constant keeps normalized loss invariant.
    w = torch.tensor([0.2, 0.5, 0.8, 0.4])
    loss_base = weighted_cross_entropy(logits, labels, w)
    loss_half = weighted_cross_entropy(logits, labels, 0.5 * w)
    loss_triple = weighted_cross_entropy(logits, labels, 3.0 * w)
    assert math.isclose(loss_base.item(), loss_half.item(), rel_tol=1e-6)
    assert math.isclose(loss_base.item(), loss_triple.item(), rel_tol=1e-6)

    # Zero weight on row 0 ignores row 0 completely.
    w_zero = torch.tensor([0.0, 1.0, 1.0, 1.0])
    loss_drop0 = weighted_cross_entropy(logits, labels, w_zero)
    loss_slice = F.cross_entropy(logits[1:], labels[1:])
    assert math.isclose(loss_drop0.item(), loss_slice.item(), rel_tol=1e-6)


def test_train_and_evaluate_and_antileakage():
    train_rows = []
    for i in range(18):
        lbl = i % 3
        word = ["loss", "report", "profit"][lbl]
        train_rows.append({
            "item_id": f"tr_{i}",
            "sentence": f"company {word} update {i}",
            "label": lbl,
            "weight": 0.2 + 0.04 * i,
        })
    train_df = pd.DataFrame(train_rows)

    test_df = pd.DataFrame([
        {"item_id": f"te_{i}", "sentence": f"market {['loss', 'report', 'profit'][i % 3]} {i}", "label": i % 3}
        for i in range(6)
    ])

    tok = _StubTokenizer()

    # Anti-leakage check must fail if any item_id overlaps between train and test.
    leaked_test = test_df.copy()
    leaked_test.loc[0, "item_id"] = "tr_0"
    try:
        train_and_evaluate(
            train_df,
            leaked_test,
            seed=42,
            epochs=1,
            batch_size=6,
            device="cpu",
            tokenizer=tok,
            model_factory=_tiny_bert_factory,
        )
        raise AssertionError("Expected AssertionError on train/test item_id overlap")
    except AssertionError as e:
        assert "leakage" in str(e).lower()

    metrics1, preds1 = train_and_evaluate(
        train_df,
        test_df,
        seed=42,
        epochs=1,
        batch_size=6,
        device="cpu",
        tokenizer=tok,
        model_factory=_tiny_bert_factory,
    )
    expected_keys = {
        "macro_f1", "accuracy", "cohen_kappa",
        "f1_negative", "f1_neutral", "f1_positive", "minutes",
    }
    assert expected_keys.issubset(metrics1.keys())
    for k in expected_keys:
        assert math.isfinite(metrics1[k]), f"Non-finite metric: {k}={metrics1[k]}"

    assert list(preds1.columns) == [
        "item_id", "true_label", "pred_label",
        "prob_negative", "prob_neutral", "prob_positive",
    ]
    assert len(preds1) == len(test_df)
    prob_sums = preds1[["prob_negative", "prob_neutral", "prob_positive"]].sum(axis=1).to_numpy()
    assert np.allclose(prob_sums, 1.0, atol=1e-5)

    # Reproducibility check with the same seed.
    metrics2, preds2 = train_and_evaluate(
        train_df,
        test_df,
        seed=42,
        epochs=1,
        batch_size=6,
        device="cpu",
        tokenizer=tok,
        model_factory=_tiny_bert_factory,
    )
    assert math.isclose(metrics1["macro_f1"], metrics2["macro_f1"], rel_tol=1e-6)
    assert np.array_equal(preds1["pred_label"].to_numpy(), preds2["pred_label"].to_numpy())


def test_summarize_runs():
    runs_df = pd.DataFrame([
        {
            "split": "quorum_adaptive", "tier": "core", "seed": 42, "n_train": 2932,
            "macro_f1": 0.80, "accuracy": 0.82, "cohen_kappa": 0.70,
            "f1_negative": 0.78, "f1_neutral": 0.85, "f1_positive": 0.77,
        },
        {
            "split": "quorum_adaptive", "tier": "core", "seed": 43, "n_train": 2932,
            "macro_f1": 0.84, "accuracy": 0.86, "cohen_kappa": 0.76,
            "f1_negative": 0.82, "f1_neutral": 0.87, "f1_positive": 0.83,
        },
        {
            "split": "qwen_only", "tier": "ablations", "seed": 42, "n_train": 4112,
            "macro_f1": 0.79, "accuracy": 0.81, "cohen_kappa": 0.68,
            "f1_negative": 0.75, "f1_neutral": 0.84, "f1_positive": 0.78,
        },
        {
            "split": "agreement_only", "tier": "core", "seed": 42, "n_train": 2932,
            "macro_f1": 0.78, "accuracy": 0.80, "cohen_kappa": 0.66,
            "f1_negative": 0.74, "f1_neutral": 0.83, "f1_positive": 0.77,
        },
    ])

    summary = summarize_runs(runs_df)
    assert list(summary["split"]) == ["agreement_only", "quorum_adaptive", "qwen_only"]

    qa = summary.set_index("split").loc["quorum_adaptive"]
    assert qa["n_seeds"] == 2
    assert math.isclose(qa["macro_f1_mean"], 0.82, abs_tol=1e-9)
    assert math.isclose(qa["macro_f1_std"], math.sqrt(0.0008), abs_tol=1e-9)
    assert math.isclose(qa["cohen_kappa_mean"], 0.73, abs_tol=1e-9)

    ao = summary.set_index("split").loc["agreement_only"]
    assert ao["n_seeds"] == 1
    assert math.isclose(ao["macro_f1_std"], 0.0, abs_tol=1e-9)


if __name__ == "__main__":
    tests = [
        test_weighted_cross_entropy,
        test_train_and_evaluate_and_antileakage,
        test_summarize_runs,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
