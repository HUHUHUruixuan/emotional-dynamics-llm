from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from emotional_dynamics_llm.adapters import DEFAULT_TINY_LLAMA_MODEL, forward_hf_with_emotion
from emotional_dynamics_llm.training import make_hf_synthetic_emotion_batch, train_phase10_hf_dynamic_lora


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HF Dynamic LoRA hypernetworks on synthetic VA token batches.")
    parser.add_argument("--model-name", default=DEFAULT_TINY_LLAMA_MODEL)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "outputs" / "phase10_hf_lora" / "adapter.pt")
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    result = train_phase10_hf_dynamic_lora(
        model_name=args.model_name,
        steps=args.steps,
        lr=args.lr,
        rank=args.rank,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        seed=args.seed,
        device=device,
        local_files_only=not args.online,
        checkpoint_path=args.checkpoint,
    )
    vocab_size = int(getattr(result.model.config, "vocab_size"))
    probe = make_hf_synthetic_emotion_batch(vocab_size, batch_size=4, seq_len=args.seq_len, device=device)
    logits = forward_hf_with_emotion(result.model, probe.emotion, input_ids=probe.input_ids).logits.detach()
    diff_norm = float((logits[0] - logits[1]).norm().cpu())

    print(f"device,{device}")
    if device == "cuda":
        print(f"gpu,{torch.cuda.get_device_name(0)}")
    print(f"model_name,{args.model_name}")
    print(f"replaced_count,{len(result.injection_report.replaced_modules)}")
    print(f"trainable_params,{result.trainable_summary.trainable_params}")
    print(f"initial_loss,{result.losses[0]:.6f}")
    print(f"final_loss,{result.losses[-1]:.6f}")
    print(f"probe_diff_norm,{diff_norm:.6f}")
    print(f"checkpoint,{result.checkpoint_path}")


if __name__ == "__main__":
    main()
