"""Step 8: Multi-seed BERT fine-tuning and evaluation with weighted cross-entropy loss.

Uses pure PyTorch rather than transformers.Trainer so the exact same code runs cleanly
across local and Kaggle transformers versions. Supports both hard-filtered splits
(weight = 1.0) and threshold-free soft-weighted splits in one unified training loop.

IMPORTANT: Defaults to `bert-base-uncased` (NOT FinBERT, which was trained on
Financial PhraseBank itself and would leak the test set).
"""

import gc
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from quorum.filtering import TIER1_SPLITS, TIER2_SPLITS

DEFAULT_MODEL = "bert-base-uncased"
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
LABELS = ["negative", "neutral", "positive"]
TIER_MAP = {
    "core": TIER1_SPLITS,
    "ablations": TIER2_SPLITS,
    "all": TIER1_SPLITS + TIER2_SPLITS,
}

_TRAIN_REQUIRED_COLS = {"item_id", "sentence", "label", "weight"}
_TEST_REQUIRED_COLS = {"item_id", "sentence", "label"}


def set_seed(seed):
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def free_gpu():
    """Release cached GPU memory between runs."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def weighted_cross_entropy(logits, labels, weights):
    """Compute sample-weighted cross-entropy normalized by total batch weight.

    Normalizing by sum(weights) preserves identical effective loss / learning-rate
    scale across hard-filtered splits (weight=1.0) and soft-weighted splits
    (mean weight < 1.0).
    """
    per_sample = F.cross_entropy(logits, labels, reduction="none")
    denom = weights.sum().clamp_min(1e-8)
    return (per_sample * weights).sum() / denom


class SentimentDataset(Dataset):
    """Tokenized sentence dataset holding optional per-sample reliability weights."""

    def __init__(self, df, tokenizer, max_length=128, has_weights=True):
        sentences = df["sentence"].astype(str).tolist()
        encoded = tokenizer(
            sentences,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.input_ids = encoded["input_ids"]
        self.attention_mask = encoded["attention_mask"]
        self.labels = df["label"].astype(int).tolist()
        if has_weights:
            self.weights = df["weight"].astype(float).tolist()
        else:
            self.weights = [1.0] * len(self.labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "label": self.labels[idx],
            "weight": self.weights[idx],
        }


def make_collate_fn(pad_token_id):
    """Dynamically pad each batch to the longest sequence in that batch."""
    if pad_token_id is None:
        pad_token_id = 0

    def collate(batch):
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids = []
        attention_mask = []
        labels = []
        weights = []
        for item in batch:
            pad_len = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_token_id] * pad_len)
            attention_mask.append(item["attention_mask"] + [0] * pad_len)
            labels.append(item["label"])
            weights.append(item["weight"])

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "weights": torch.tensor(weights, dtype=torch.float32),
        }

    return collate


def compute_metrics(y_true, y_pred):
    """Compute overall and per-class evaluation metrics."""
    per_class_f1 = f1_score(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "f1_negative": float(per_class_f1[0]),
        "f1_neutral": float(per_class_f1[1]),
        "f1_positive": float(per_class_f1[2]),
    }


def train_and_evaluate(
    train_df,
    test_df,
    model_name=DEFAULT_MODEL,
    seed=42,
    epochs=4,
    batch_size=32,
    lr=2e-5,
    weight_decay=0.01,
    warmup_ratio=0.1,
    max_length=128,
    device=None,
    tokenizer=None,
    model_factory=None,
):
    """Train one classifier on train_df and evaluate once on the untouched test_df.

    Returns (metrics_dict, preds_df).
    """
    missing_train = _TRAIN_REQUIRED_COLS - set(train_df.columns)
    if missing_train:
        raise ValueError(f"train_df missing required columns: {sorted(missing_train)}")
    missing_test = _TEST_REQUIRED_COLS - set(test_df.columns)
    if missing_test:
        raise ValueError(f"test_df missing required columns: {sorted(missing_test)}")

    overlap = set(train_df["item_id"]) & set(test_df["item_id"])
    assert not overlap, (
        f"Train/test leakage detected: {len(overlap)} overlapping item_id(s)"
    )

    set_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = str(device).startswith("cuda")

    model = None
    optimizer = None
    scheduler = None
    start = time.time()

    try:
        tok = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(model_name)
        pad_id = getattr(tok, "pad_token_id", 0)
        collate_fn = make_collate_fn(pad_id)

        train_ds = SentimentDataset(train_df, tok, max_length=max_length, has_weights=True)
        test_ds = SentimentDataset(test_df, tok, max_length=max_length, has_weights=False)

        gen = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            generator=gen,
            collate_fn=collate_fn,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size * 2,
            shuffle=False,
            collate_fn=collate_fn,
        )

        if model_factory is not None:
            model = model_factory()
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, num_labels=len(LABELS)
            )
        model.to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        total_steps = max(1, len(train_loader) * epochs)
        warmup_steps = int(total_steps * warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        # Training loop — test_df is never touched here.
        model.train()
        for _ in range(epochs):
            for batch in train_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                weights = batch["weights"].to(device)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = weighted_cross_entropy(outputs.logits, labels, weights)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

        # Single final evaluation pass on untouched test_df.
        model.eval()
        all_probs = []
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    probs = torch.softmax(outputs.logits.float(), dim=-1)
                all_probs.append(probs.cpu().numpy())

        probs_np = np.concatenate(all_probs, axis=0)
        y_true = test_df["label"].astype(int).to_numpy()
        y_pred = np.argmax(probs_np, axis=1)

        metrics = compute_metrics(y_true, y_pred)
        metrics["minutes"] = float((time.time() - start) / 60.0)

        preds_df = pd.DataFrame({
            "item_id": test_df["item_id"].to_numpy(),
            "true_label": y_true,
            "pred_label": y_pred,
            "prob_negative": probs_np[:, 0],
            "prob_neutral": probs_np[:, 1],
            "prob_positive": probs_np[:, 2],
        })
        return metrics, preds_df
    finally:
        del model, optimizer, scheduler
        free_gpu()


def summarize_runs(runs_df):
    """Aggregate per-seed metrics into a mean ± std summary table in canonical order."""
    canonical = TIER1_SPLITS + TIER2_SPLITS
    order_map = {name: i for i, name in enumerate(canonical)}

    rows = []
    for split_name, grp in runs_df.groupby("split", sort=False):
        n_seeds = len(grp)
        ddof = 1 if n_seeds > 1 else 0
        tier = grp["tier"].iloc[0] if "tier" in grp.columns else (
            "core" if split_name in TIER1_SPLITS else (
                "ablations" if split_name in TIER2_SPLITS else "custom"
            )
        )
        rows.append({
            "split": split_name,
            "tier": tier,
            "n_seeds": int(n_seeds),
            "n_train": int(grp["n_train"].iloc[0]) if "n_train" in grp.columns else 0,
            "macro_f1_mean": float(grp["macro_f1"].mean()),
            "macro_f1_std": float(grp["macro_f1"].std(ddof=ddof)),
            "accuracy_mean": float(grp["accuracy"].mean()),
            "accuracy_std": float(grp["accuracy"].std(ddof=ddof)),
            "cohen_kappa_mean": float(grp["cohen_kappa"].mean()),
            "cohen_kappa_std": float(grp["cohen_kappa"].std(ddof=ddof)),
            "f1_negative_mean": float(grp["f1_negative"].mean()),
            "f1_neutral_mean": float(grp["f1_neutral"].mean()),
            "f1_positive_mean": float(grp["f1_positive"].mean()),
        })

    summary = pd.DataFrame(rows)
    summary["_order"] = summary["split"].map(lambda s: order_map.get(s, len(canonical)))
    summary = summary.sort_values(["_order", "split"]).drop(columns=["_order"]).reset_index(drop=True)
    return summary
