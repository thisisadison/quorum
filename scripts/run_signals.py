"""Compute every signal for every pool sentence and save one table."""

import argparse
from pathlib import Path

from quorum.signals import build_signal_table

ROOT = Path(__file__).resolve().parents[1]
LABEL_DIR = ROOT / "data/labels"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels-dir", type=Path, default=LABEL_DIR)
    parser.add_argument("--pool", type=Path, default=ROOT / "data/processed/pool.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "data/signals/signals.csv")
    args = parser.parse_args()

    table = build_signal_table(
        {
            "gemma": args.labels_dir / "labels_gemma-2-9b-it.csv",
            "llama": args.labels_dir / "labels_Llama-3.1-8B-Instruct.csv",
            "qwen":  args.labels_dir / "labels_Qwen3-8B.csv",
        },
        pool_path=args.pool,
    )

    assert not table.isna().any().any(), f"NaNs found in signal table:\n{table.isna().sum()}"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)

    print(f"{len(table)} sentences saved to {args.out} (0 NaNs)")
    print(f"Columns ({len(table.columns)}): {list(table.columns)}")
    print(table[["item_id", "majority_label", "disagreement", "log_entropy_mean", "jsd", "oof_el2n", "quorum_score", "quorum_reliability"]].head())


if __name__ == "__main__":
    main()
