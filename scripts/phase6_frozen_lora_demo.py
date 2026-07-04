from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from emotional_dynamics_llm.training import train_phase6_frozen_lora_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 frozen-base dynamic-LoRA Transformer demo.")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    model, tokenizer, losses, summary = train_phase6_frozen_lora_model(
        steps=args.steps,
        lr=args.lr,
        seed=args.seed,
        device=device,
    )
    prompt = "用户：今天发生了一件事。 助手："
    prompt_ids = tokenizer.encode(prompt, add_bos=True)
    emotions = [
        ("positive_high", torch.tensor([[0.85, 0.75]], dtype=torch.float32)),
        ("negative_high", torch.tensor([[-0.80, 0.75]], dtype=torch.float32)),
        ("negative_low", torch.tensor([[-0.75, -0.70]], dtype=torch.float32)),
        ("positive_low", torch.tensor([[0.75, -0.65]], dtype=torch.float32)),
    ]

    print(f"device,{device}")
    if device == "cuda":
        print(f"gpu,{torch.cuda.get_device_name(0)}")
    print(f"steps,{args.steps}")
    print(f"total_params,{summary.total_params}")
    print(f"trainable_params,{summary.trainable_params}")
    print(f"initial_loss,{losses[0]:.6f}")
    print(f"final_loss,{losses[-1]:.6f}")
    for name, emotion in emotions:
        ids = model.generate(
            prompt_ids=prompt_ids,
            emotion=emotion.to(device),
            eos_id=tokenizer.eos_id,
            max_new_tokens=40,
            temperature=args.temperature,
        )
        print(f"{name},{tokenizer.decode(ids)}")


if __name__ == "__main__":
    main()
