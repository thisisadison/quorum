"""Per-item signals: how much to trust each LLM label, seen from different angles.


  signal        viewpoint                question it answers                  blind spot
  ------------  -----------------------  -----------------------------------  ---------------------------------
  disagreement  between the labellers    did the LLMs give the same label?    mistakes the LLMs all share
  entropy       within each labeller     how torn was the LLM between labels? LLMs can be confidently wrong
  perplexity    within each labeller     how unusual was the sentence text?   ordinary text can still be mislabelled


  - agreement + low entropy   = confident consensus, most likely correct
  - agreement + high entropy  = hesitant consensus, may be a shared guess (agreement alone misses this)
  - agreement + high perplexity on unusual text = the LLMs may share the same misunderstanding
  - disagreement              = a warning sign on its own, whatever the confidence

  
missing: all three signals come from the same LLMs, so if every
LLM is confidently wrong in the same way, nothing here catches it. a learner's
view (EL2N, from a classifier trained on the LLM labels) would add a fourth,
independent angle. it is an optional extension because it needs a training run.

every signal comes from the single labelling pass, so no extra model runs and
no human labels are needed.
"""

import json
from collections import Counter

import numpy as np
import pandas as pd

LABELS = ["negative", "neutral", "positive"]   # same order as the columns in the labels CSV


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


def build_signal_table(paths):
    """one row per sentence with every signal for every model.
    paths: {"gemma": "labels_gemma-2-9b-it.csv", ...}"""
    names = list(paths)
    combined = add_disagreement(combine_models(paths), names)

    for name, path in paths.items():
        one = add_perplexity(add_entropy(pd.read_csv(path)))[["item_id", "entropy", "perplexity"]]
        one = one.rename(columns={"entropy": f"entropy_{name}", "perplexity": f"perplexity_{name}"})
        combined = combined.merge(one, on="item_id")

    # one summary value per signal across the models, so later steps have a single column to use.
    # perplexity scales differ between models, so it is averaged as a percentile rank within each model
    combined["entropy_mean"] = combined[[f"entropy_{m}" for m in names]].mean(axis=1)
    ranks = [combined[f"perplexity_{m}"].rank(pct=True) for m in names]
    combined["perplexity_rank_mean"] = pd.concat(ranks, axis=1).mean(axis=1)
    return combined