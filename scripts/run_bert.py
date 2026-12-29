"""Step 8 runner: multi-seed bert-base-uncased training & evaluation with checkpointing.

Runs on GPU (recommended via notebooks/kaggle_bert.ipynb):
    PYTHONPATH=src python -u scripts/run_bert.py \
        --filtered-dir /kaggle/input/<your-filtered-dataset> \
        --test /kaggle/input/datasets/thisisbeancurd/quorum-pool-test-ds/test.csv \
        --out-dir /kaggle/working/results \
        --tier core
"""

import argparse
from pathlib import Path

import pandas as pd

from quorum.bert_eval import (
    DEFAULT_MODEL,
    DEFAULT_SEEDS,
    TIER1_SPLITS,
    TIER2_SPLITS,
    TIER_MAP,
    summarize_runs,
    train_and_evaluate,
)

ROOT = Path(__file__).resolve().parents[1]


def _split_tier(name):
    if name in TIER1_SPLITS:
        return "core"
    if name in TIER2_SPLITS:
        return "ablations"
    return "custom"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--filtered-dir", type=Path, default=ROOT / "data/filtered")
    parser.add_argument("--test", type=Path, default=ROOT / "data/processed/test.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/results")
    parser.add_argument("--tier", choices=["core", "ablations", "all"], default="core")
    parser.add_argument("--splits", nargs="+", default=None, help="Explicit split names (overrides --tier)")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    splits = args.splits if args.splits is not None else TIER_MAP[args.tier]
    missing_files = [
        str(args.filtered_dir / f"{name}.csv")
        for name in splits
        if not (args.filtered_dir / f"{name}.csv").exists()
    ]
    if missing_files:
        raise FileNotFoundError(f"Missing filtered split CSV(s): {missing_files}")

    test_df = pd.read_csv(args.test, usecols=["item_id", "sentence", "label"])
    out_dir = args.out_dir
    preds_dir = out_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    runs_path = out_dir / "runs.csv"
    summary_path = out_dir / "summary.csv"

    if runs_path.exists():
        rows = pd.read_csv(runs_path).to_dict("records")
        done = {(r["split"], int(r["seed"])) for r in rows}
        print(f"Resuming: {len(rows)} completed run(s) loaded from {runs_path}")
    else:
        rows = []
        done = set()

    total = len(splits) * len(args.seeds)
    print(
        f"Model: {args.model_name} | Splits ({len(splits)}): {splits} | "
        f"Seeds: {args.seeds} | Test rows: {len(test_df)}"
    )

    idx = 0
    for split_name in splits:
        train_path = args.filtered_dir / f"{split_name}.csv"
        train_df = pd.read_csv(train_path)
        tier = _split_tier(split_name)

        for seed in args.seeds:
            idx += 1
            if (split_name, int(seed)) in done:
                print(f"[{idx}/{total}] {split_name} seed={seed}: skipping (already done)")
                continue

            metrics, preds_df = train_and_evaluate(
                train_df,
                test_df,
                model_name=args.model_name,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                max_length=args.max_length,
            )

            preds_df.to_csv(preds_dir / f"{split_name}_seed{seed}.csv", index=False)

            row = {
                "split": split_name,
                "tier": tier,
                "seed": int(seed),
                "model_name": args.model_name,
                "n_train": len(train_df),
                "epochs": args.epochs,
                "lr": args.lr,
                "batch_size": args.batch_size,
                **metrics,
            }
            rows.append(row)
            done.add((split_name, int(seed)))

            # Checkpoint after every single (split, seed) run.
            runs_df = pd.DataFrame(rows)
            runs_df.to_csv(runs_path, index=False)
            summary_df = summarize_runs(runs_df)
            summary_df.to_csv(summary_path, index=False)

            print(
                f"[{idx}/{total}] {split_name} seed={seed}: "
                f"Macro-F1={metrics['macro_f1']:.4f} "
                f"Acc={metrics['accuracy']:.4f} "
                f"Kappa={metrics['cohen_kappa']:.4f} "
                f"({metrics['minutes']:.2f} min)"
            )

    if rows:
        final_summary = summarize_runs(pd.DataFrame(rows))
        final_summary.to_csv(summary_path, index=False)
        print(f"\n=== Summary ({summary_path}) ===")
        print(final_summary.to_string(index=False))


if __name__ == "__main__":
    main()
