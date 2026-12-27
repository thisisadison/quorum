"""Step 7 runner: select adaptive CV threshold and export all 12 training splits."""

import argparse
from pathlib import Path

import pandas as pd

from quorum.filtering import (
    build_training_splits,
    load_pool_with_signals,
    select_threshold_cv,
    summarize_splits,
    validate_split,
)

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--signals", type=Path, default=ROOT / "data/signals/signals.csv")
    parser.add_argument("--pool", type=Path, default=ROOT / "data/processed/pool.csv")
    parser.add_argument("--test", type=Path, default=ROOT / "data/processed/test.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/filtered")
    parser.add_argument("--val-mode", choices=["consensus", "all"], default="consensus")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Load strictly item_id + sentence (zero human labels inside Quorum logic).
    df = load_pool_with_signals(args.signals, args.pool, include_human_label=False)

    best_ret, cv_df = select_threshold_cv(
        df,
        n_splits=args.n_splits,
        seed=args.seed,
        val_mode=args.val_mode,
    )

    # Human labels loaded strictly for the human_upper_bound reference CSV.
    human_df = pd.read_csv(args.pool, usecols=["item_id", "sentence", "label"])
    # Test IDs loaded strictly to assert zero leakage in every exported split.
    test_ids = set(pd.read_csv(args.test, usecols=["item_id"])["item_id"])

    splits = build_training_splits(
        df,
        cv_retention=best_ret,
        human_df=human_df,
        seed=args.seed,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, split_df in splits.items():
        validate_split(split_df, test_item_ids=test_ids)
        split_df.to_csv(args.out_dir / f"{name}.csv", index=False)

    cv_path = args.out_dir / "cv_threshold_summary.csv"
    cv_df.to_csv(cv_path, index=False)

    summary_df = summarize_splits(splits, len(df))
    summary_path = args.out_dir / "splits_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print(f"=== Zero-label {args.n_splits}-fold CV threshold sweep (val_mode='{args.val_mode}') ===")
    print(cv_df.to_string(index=False))
    print(f"\nSelected cv_retention: {best_ret:.2f} (saved {cv_path})")

    print(f"\n=== Exported {len(splits)} splits to {args.out_dir} (0 NaNs, 0 test leakage) ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved {summary_path}")


if __name__ == "__main__":
    main()
