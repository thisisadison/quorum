from quorum.signals import entropy

print()
print(f"---Entropy Signal Test Scores---")
print(f"Entropy Test 1: {entropy([0.98, 0.01, 0.01])}")   # ~0.112
print(f"Entropy Test 2: {entropy([0.05, 0.90, 0.05])}")   # ~0.394
print(f"Entropy Test 3: {entropy([1/3, 1/3, 1/3])}")   # ~1.099
print()

from quorum.signals import perplexity

print(f"---Perplexity Signal Test Scores---")
print(f"Perplexity Test 1: {perplexity([-0.5, -2.0, -1.0, -0.1])}")    # ~2.46
print(f"Perplexity Test 2: {perplexity([-3.0, -5.0, -4.0, -2.0])}")    # ~33.1
print()

import pandas as pd
from quorum.signals import add_disagreement

models = ["gemma", "llama", "qwen"]
toy = pd.DataFrame({
    "item_id": ["A", "B", "C"],
    "llm_label_gemma": ["positive", "neutral", "negative"],
    "llm_label_llama": ["positive", "neutral", "neutral"],
    "llm_label_qwen":  ["positive", "positive", "positive"],
})
for l in ["negative", "neutral", "positive"]:          
    for m in models:
        toy[f"{l}_{m}"] = 0.5 if l == "neutral" else 0.25
print(f"--Disagreement Signal Test Scores--")
print(add_disagreement(toy, models)[["item_id", "majority_label", "disagreement"]])
print()