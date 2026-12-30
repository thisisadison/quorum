import hashlib
import pandas as pd

from datasets import load_dataset
from sklearn.model_selection import train_test_split

LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}

def load_fpb_data(config_name):
    print("Loading Financial PhraseBank...")
    ds = load_dataset("takala/financial_phrasebank", config_name, trust_remote_code=True)
    df = ds['train'].to_pandas()
    print(df.head())
    print(f"\n Unique Labels: {df["label"].unique()}")
    return df

def make_item_id(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

# 85/15 train/test split
# stratified by label to ensure similar distribution of labels
def split_pool_test(df, test_size, seed):
    print("\nSplitting into pool and test...")
    pool, test = train_test_split(
        df,
        test_size=test_size,
        stratify=df["label"],
        random_state=seed,
    )
    assert len(pool) + len(test) == len(df)
    assert set(pool["item_id"]).isdisjoint(set(test["item_id"])), "Pool and Test leakage"
    return pool, test

def prepare_splits(test_size, seed):
    df = load_fpb_data("sentences_50agree")
    before = len(df)
    df = df.drop_duplicates(subset="sentence", keep="first")
    n = before - len(df)
    print(f"\nRemoved {n} duplicates") 
    df["item_id"] = df["sentence"].apply(make_item_id) 
    df = df[["item_id", "sentence", "label"]]

    pool, test = split_pool_test(df, test_size=test_size, seed=seed)

    return pool, test


def prepare_tweeteval_splits(pool_size=5000, test_size=None, seed=42, dataset_loader=None):
    """Load cardiffnlp/tweet_eval (sentiment), deduplicate, remove cross-split overlap,
    and return (pool, test) with exact columns ['item_id', 'sentence', 'label'].

    Labels match Financial PhraseBank: {0: negative, 1: neutral, 2: positive}.
    When test_size is None, keeps the full official deduplicated test split (~12,284 rows).
    """
    if dataset_loader is not None:
        ds = dataset_loader()
    else:
        print("Loading TweetEval (sentiment)...")
        ds = load_dataset("cardiffnlp/tweet_eval", "sentiment")

    def _clean(df_in):
        df_out = df_in.rename(columns={"text": "sentence"}).copy()
        df_out["sentence"] = df_out["sentence"].astype(str).str.strip()
        df_out = df_out[df_out["sentence"].str.len() > 0]
        df_out = df_out.drop_duplicates(subset="sentence", keep="first")
        return df_out

    train_before = len(ds["train"])
    test_before = len(ds["test"])
    train_df = _clean(ds["train"].to_pandas())
    test_df = _clean(ds["test"].to_pandas())
    print(f"Removed {train_before - len(train_df)} empty/duplicate train rows")
    print(f"Removed {test_before - len(test_df)} empty/duplicate test rows")

    # Strict anti-leakage: remove any train row whose sentence appears in test.
    test_sentences = set(test_df["sentence"])
    overlap_mask = train_df["sentence"].isin(test_sentences)
    n_overlap = int(overlap_mask.sum())
    if n_overlap > 0:
        train_df = train_df[~overlap_mask]
    print(f"Removed {n_overlap} train rows overlapping with test set")

    train_df["item_id"] = train_df["sentence"].apply(make_item_id)
    test_df["item_id"] = test_df["sentence"].apply(make_item_id)
    train_df = train_df[["item_id", "sentence", "label"]].copy()
    test_df = test_df[["item_id", "sentence", "label"]].copy()
    train_df["label"] = train_df["label"].astype(int)
    test_df["label"] = test_df["label"].astype(int)

    if pool_size is not None and pool_size < len(train_df):
        pool, _ = train_test_split(
            train_df,
            train_size=pool_size,
            stratify=train_df["label"],
            random_state=seed,
        )
    else:
        pool = train_df

    if test_size is not None and test_size < len(test_df):
        test, _ = train_test_split(
            test_df,
            train_size=test_size,
            stratify=test_df["label"],
            random_state=seed,
        )
    else:
        test = test_df

    pool = pool.reset_index(drop=True)
    test = test.reset_index(drop=True)

    assert set(pool["item_id"]).isdisjoint(set(test["item_id"])), "Pool and Test leakage"
    assert set(pool["label"].unique()).issubset({0, 1, 2}), "Unexpected pool labels"
    assert set(test["label"].unique()).issubset({0, 1, 2}), "Unexpected test labels"
    return pool, test