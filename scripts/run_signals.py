"""Compute every signal for every pool sentence and save one table."""

from pathlib import Path

from quorum.signals import build_signal_table

ROOT = Path(__file__).resolve().parents[1]
LABEL_DIR = ROOT / "data/labels"


def main():
    table = build_signal_table(
        {
            "gemma": LABEL_DIR / "labels_gemma-2-9b-it.csv",
            "llama": LABEL_DIR / "labels_Llama-3.1-8B-Instruct.csv",
            "qwen":  LABEL_DIR / "labels_Qwen3-8B.csv",
        },
        pool_path=ROOT / "data/processed/pool.csv",
    )

    assert not table.isna().any().any(), f"NaNs found in signal table:\n{table.isna().sum()}"

    out_path = ROOT / "data/signals/signals.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False)

    print(f"{len(table)} sentences saved to {out_path} (0 NaNs)")
    print(f"Columns ({len(table.columns)}): {list(table.columns)}")
    print(table[["item_id", "majority_label", "disagreement", "log_entropy_mean", "jsd", "oof_el2n", "quorum_score", "quorum_reliability"]].head())


if __name__ == "__main__":
    main()