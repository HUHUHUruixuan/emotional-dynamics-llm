from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from emotional_dynamics_llm.data import VADatasetSample, read_va_samples
from emotional_dynamics_llm.training import train_phase8_real_encoder


def build_demo_samples() -> list[VADatasetSample]:
    return [
        VADatasetSample("demo_joy", "demo", "train", "I feel happy and excited today.", ("joy",), 0.90, 0.60),
        VADatasetSample("demo_calm", "demo", "train", "I feel calm and peaceful.", ("relief",), 0.55, -0.20),
        VADatasetSample("demo_anger", "demo", "train", "I am angry and frustrated.", ("anger",), -0.80, 0.80),
        VADatasetSample("demo_sad", "demo", "train", "I feel sad and disappointed.", ("sadness",), -0.80, -0.40),
        VADatasetSample("demo_neutral", "demo", "train", "Nothing special happened today.", ("neutral",), 0.00, 0.00),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 8 trainable RealEmotionEncoder demo.")
    parser.add_argument("--jsonl", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    samples = read_va_samples(args.jsonl) if args.jsonl is not None else build_demo_samples()
    result = train_phase8_real_encoder(
        samples=samples,
        steps=args.steps,
        batch_size=args.batch_size,
        hidden_size=args.hidden_size,
        lr=args.lr,
        seed=args.seed,
        device=device,
    )
    probes = [
        "I am happy and excited.",
        "I am angry and worried.",
        "I feel quiet and calm.",
    ]
    predictions = result.model.predict(probes, tokenizer=result.tokenizer, device=device)

    print(f"device,{device}")
    if device == "cuda":
        print(f"gpu,{torch.cuda.get_device_name(0)}")
    print(f"samples,{len(samples)}")
    print(f"steps,{args.steps}")
    print(f"total_params,{result.parameter_counts['total']}")
    print(f"trainable_params,{result.parameter_counts['trainable']}")
    print(f"initial_loss,{result.losses[0]:.6f}")
    print(f"final_loss,{result.losses[-1]:.6f}")
    for text, prediction in zip(probes, predictions):
        print(f"prediction,{prediction[0]:.4f},{prediction[1]:.4f},{text}")


if __name__ == "__main__":
    main()
