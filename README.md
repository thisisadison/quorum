<p align="center">
  <img src="assets/quorum_banner.gif" alt="Quorum" width="640">
</p>

# Quorum

A scoring framework for evaluating the quality of LLM-generated sentiment labels on financial text.

Large language models can label data quickly and cheaply, but their labels are not guaranteed to be correct. This project uses LLMs to label financial news sentences and develops a framework that scores how reliable each label is. The framework is validated against expert human annotations from the Financial PhraseBank.


## Dataset

[Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) (Malo et al., 2014): English sentences from financial news, labelled negative / neutral / positive by annotators with finance backgrounds.

- **Subset:** 50% annotator agreement, 4,846 sentences. Restricting to full agreement would discard 53% of the data and keep only the least ambiguous sentences.
- **Classes:** neutral 59.4%, positive 28.1%, negative 12.5%.
- **Preparation:** duplicate sentences are removed, each sentence gets a stable hashed ID, and the data is split 85/15 into a labelling pool and a test set, stratified by label (seed 42).

The data is downloaded from Hugging Face at runtime and is not stored in this repository. Alternative datasets that were considered and rejected are documented in `notebooks/dataset_selection.ipynb`.

## LLM labelling

Each pool sentence is labelled by three open-weight LLMs from different developers, so that their agreement is not driven by shared training:

| Model | Developer |
|---|---|
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | Alibaba |
| [Gemma-2-9B-it](https://huggingface.co/google/gemma-2-9b-it) | Google |
| [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | Meta |

- **Prompt:** every model receives the same prompt (`configs/prompts/prompt_v1.txt`), which asks for a single word: negative, neutral or positive.
- **Probabilities, not text:** the model reads the prompt once, and the probability of each label is taken from the first token of its answer. All written forms of a label (e.g. `positive`, `Positive`) are summed, since models differ in which form they prefer. The three probabilities are rescaled to sum to 1, and the highest is the model's label.
- **Checks:** a run stops if two labels share a token, if any probability is NaN, or if more than 1% of sentences put less than 90% of the probability on the three labels.
- **Pilot:** the method was tested on 100 pool sentences before the full run (`notebooks/llm_pilot.ipynb`). Mistral-7B-Instruct-v0.3 was tested and replaced, as its accuracy was below always predicting neutral and its confidence was the same whether right or wrong. Granite-3.3-8B-Instruct was dropped, as its answers often start with a tag, so the label cannot be read from the first token.
- **Full pool run (4,112 sentences):** all three models completed with 0% low-label-mass flags (~13–15 min per model on Kaggle T4 x2). Raw model outputs are stored in `labels_<model>.csv` and human-label evaluation summaries in separate `eval_<model>.csv` files.

| Model | Accuracy | Macro-F1 | Conf. when right | Conf. when wrong |
|---|---|---|---|---|
| Qwen3-8B | 82.2% | 0.818 | 98.7% | 94.5% |
| Llama-3.1-8B-Instruct | 79.6% | 0.774 | 92.9% | 80.4% |
| Gemma-2-9B-it | 76.8% | 0.778 | 97.2% | 92.0% |

## Reliability scoring (3-view unsupervised signals)

Quorum scores every pool sentence with **zero human labels** by combining three complementary viewpoints (each standardised with z-scores across the pool; lower `quorum_score` = more reliable, higher `quorum_reliability` = more reliable):

1. **Within-LLM uncertainty — `log_entropy_mean`:** mean of `log10(entropy)` across the three LLMs. Log-scaling corrects a ~14,000x entropy scale gap between sharp models (`Qwen` median `9.1e-6`) and softer models (`Llama` median `1.3e-1`).
2. **Between-LLM disagreement — `jsd` / `log_jsd`:** Jensen-Shannon divergence ($H(\bar{p}) - \frac{1}{3}\sum H(p_m)$) measures continuous probability disagreement across models, replacing coarse 3-level hard voting.
3. **Downstream learner consistency — `oof_el2n`:** 5-fold out-of-fold EL2N from a balanced `TF-IDF + LogisticRegression` classifier trained strictly on the LLM `majority_label` (anti-leakage guards reject ground-truth label columns). Flags sentences whose LLM label contradicts patterns across the rest of the pool, catching shared confident LLM mistakes.

Hard `disagreement` is retained to construct the **agreement-only baseline** (`disagreement == 0`, 2,932 / 4,112 sentences = 71.3%). Prompt-conditioned **perplexity** is retained for reporting as a negative result (AUROC `0.527`, near chance) and excluded from the Quorum score.

| Score (matched @ 71.3% / 2,932 rows) | AUROC (all) | AUROC (agreed) | Acc | Macro-F1 | Wrong labels kept |
|---|---|---|---|---|---|
| Agreement-only (`disagreement == 0`) | 0.678 | 0.500 | 89.70% | 0.8918 | 302 |
| Quorum 2-signal (`log_entropy_mean + log_jsd`) | 0.800 | 0.805 | 91.17% | 0.9092 | 259 |
| **Quorum 3-view (`+ oof_el2n`)** | **0.834** | **0.836** | **92.50%** | **0.9228** | **220** |

## Repository structure

```
quorum/
├── configs/
│   └── prompts/
│       └── prompt_v1.txt        # LLM labelling prompt
├── data/                        # created locally, not in the repository
│   ├── processed/               # pool.csv and test.csv
│   ├── pilot/                   # LLM pilot results, one CSV per model
│   ├── labels/                  # full-pool LLM outputs (labels_*.csv, eval_*.csv, labelling_summary.csv)
│   └── signals/                 # signals.csv (3-view Quorum signals & baseline columns)
├── notebooks/
│   ├── dataset_selection.ipynb  # candidate datasets and selection rationale
│   ├── fyp_eda.ipynb            # exploratory data analysis of Financial PhraseBank
│   ├── llm_pilot.ipynb          # LLM labelling pilot (runs on Kaggle GPU)
│   ├── llm_pilot_analysis.ipynb # agreement between the LLMs on the pilot
│   ├── kaggle_labelling.ipynb   # full-pool Kaggle GPU launcher
│   └── signal_analysis.ipynb    # signal AUROC, ablation, and matched-budget analysis
├── scripts/
│   ├── run_prepare_data.py      # creates the pool/test split
│   ├── run_labelling.py         # runs full-pool labelling across the 3 LLMs
│   ├── run_signals.py           # computes signals.csv with zero human labels
│   └── test_signals.py          # unit tests for signals and anti-leakage guards
├── src/
│   └── quorum/
│       ├── data_prep.py         # loading, deduplication and pool/test split
│       ├── labelling.py         # first-token probability extraction & sanity checks
│       ├── evaluation.py        # human-label evaluation helpers (kept separate from scoring)
│       └── signals.py           # entropy, JSD, OOF EL2N, and Quorum score
└── requirements.txt
```

## Setup

Requires Python 3.12.

1. Clone the repository
   ```bash
   git clone https://github.com/thisisadison/quorum
   cd quorum
   ```

2. Create and activate a virtual environment
   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   ```

3. Install dependencies
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

NLTK stopwords are downloaded automatically when the EDA notebook runs.

## Usage

**Notebooks:** open `notebooks/dataset_selection.ipynb` or `notebooks/fyp_eda.ipynb` in Jupyter or VS Code, select the `venv` kernel, and run all cells.

**Data preparation:** imports takala financial phrase bank, create custom hash id, remove duplicates, perform pool/test split, convert pandas df into csv.
```bash
PYTHONPATH=src python scripts/run_prepare_data.py
```

**LLM labelling (pilot & full pool):** `notebooks/llm_pilot.ipynb` and `notebooks/kaggle_labelling.ipynb` need a GPU and run on Kaggle (GPU T4 x2).
1. Upload `data/processed/pool.csv` as a private Kaggle dataset and add it to the notebook.
2. Accept the model terms for Gemma and Llama on Hugging Face, create a read token, and add it in Kaggle under Add-ons → Secrets as `HF_TOKEN`.
3. Set the accelerator to GPU T4 x2 and run all cells (full pool uses `scripts/run_labelling.py`). Download the CSVs from `/kaggle/working/` into `data/pilot/` or `data/labels/`.

**Signal computation & unit tests:**
```bash
PYTHONPATH=src python scripts/test_signals.py
PYTHONPATH=src python scripts/run_signals.py
```

**Analysis notebooks:** open `notebooks/llm_pilot_analysis.ipynb` for pilot agreement, or `notebooks/signal_analysis.ipynb` for signal AUROC, ablation, and matched-budget filtering comparisons.

## References

Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). Good debt or bad debt: Detecting semantic orientations in economic texts. *Journal of the Association for Information Science and Technology*, 65(4), 782–796.
