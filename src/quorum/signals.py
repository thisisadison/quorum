"""Per-item signals from the LLM labels: how unsure or surprised each model was."""

import numpy as np

LABELS = ["negative", "neutral", "positive"]   

def entropy(probs):
    """how spread out the 3 label probabilities are.
    low (near 0) = the model is sure, high (up to 1.099) = the model is unsure"""
    probs = np.clip(np.asarray(probs, dtype=float), 1e-12, 1)   # avoid log(0)
    return float(-np.sum(probs * np.log(probs)))


def add_entropy(results):
    """add an entropy column to one model's labels CSV (one row per sentence)"""
    probs = np.clip(results[LABELS].to_numpy(dtype=float), 1e-12, 1)
    results = results.copy()
    results["entropy"] = -np.sum(probs * np.log(probs), axis=1)   # one value per row
    return results