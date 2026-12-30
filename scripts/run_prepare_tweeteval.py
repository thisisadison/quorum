"""Prepare Benchmark 2 (cardiffnlp/tweet_eval, sentiment) pool and test splits."""

import argparse
from pathlib import Path

from quorum.data_prep import prepare_tweeteval_splits

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-size", type=int, default=5000)
    parser.add_argument(
        "--test-size",
        type=int,
        default=None,
        help="Optional stratified test cap (default: full official ~12,284-row test split)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/tweeteval/processed")
    args = parser.parse_args()

    pool, test = prepare_tweeteval_splits(
        pool_size=args.pool_size,
        test_size=args.test_size,
        seed=args.seed,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pool_path = args.out_dir / "pool.csv"
    test_path = args.out_dir / "test.csv"
    pool.to_csv(pool_path, index=False)
    test.to_csv(test_path, index=False)

    print(f"\nPool: {len(pool)} rows -> {pool_path}")
    print(pool["label"].value_counts(normalize=True).sort_index().round(3).to_string())

    print(f"\nTest: {len(test)} rows -> {test_path}")
    print(test["label"].value_counts(normalize=True).sort_index().round(3).to_string())


if __name__ == "__main__":
    main()
