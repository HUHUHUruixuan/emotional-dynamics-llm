from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from emotional_dynamics_llm.data import (
    compute_va_dataset_stats,
    daily_dialog_records_to_samples,
    go_emotions_records_to_samples,
    load_huggingface_dataset,
    write_split_samples,
)


def _dataset_to_records(split_data):
    return [dict(item) for item in split_data]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 7 VA 1.0 emotion JSONL datasets.")
    parser.add_argument("--dataset", choices=["go_emotions", "daily_dialog"], default="go_emotions")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "processed" / "va_1.0")
    parser.add_argument("--context-window", type=int, default=1)
    args = parser.parse_args()

    if args.dataset == "go_emotions":
        hf_dataset = load_huggingface_dataset("go_emotions")
        split_to_samples = {
            split: go_emotions_records_to_samples(_dataset_to_records(rows), split=split)
            for split, rows in hf_dataset.items()
            if split in {"train", "validation", "test"}
        }
        prefix = "go_emotions"
    else:
        hf_dataset = load_huggingface_dataset("daily_dialog")
        split_to_samples = {
            split: daily_dialog_records_to_samples(
                _dataset_to_records(rows),
                split=split,
                context_window=args.context_window,
            )
            for split, rows in hf_dataset.items()
            if split in {"train", "validation", "test"}
        }
        prefix = "daily_dialog"

    counts = write_split_samples(split_to_samples, args.output_dir, prefix=prefix)
    print(f"dataset,{args.dataset}")
    for split, samples in split_to_samples.items():
        stats = compute_va_dataset_stats(list(samples))
        print(f"split,{split},count,{counts[split]},v_mean,{stats.valence_mean},a_mean,{stats.arousal_mean}")
        print(f"regions,{split},{stats.region_counts}")


if __name__ == "__main__":
    main()
