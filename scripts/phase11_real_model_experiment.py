from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from emotional_dynamics_llm.adapters import (
    forward_hf_with_emotion,
    load_hf_causal_lm_with_dynamic_lora,
    save_dynamic_lora_checkpoint,
)
from emotional_dynamics_llm.training import freeze_except_lora_hypernetworks, trainable_parameters

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B"
FALLBACK_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

SAMPLES = [
    ("用户：今天我完成了目标。\n助手：太好了，这真的令人振奋。", (0.85, 0.75)),
    ("用户：我现在很生气，也很焦虑。\n助手：我理解你现在很紧绷，我们先慢慢把事情拆开。", (-0.80, 0.75)),
    ("用户：我感觉很失落。\n助手：这听起来不容易，你可以先让自己缓一缓。", (-0.75, -0.70)),
    ("用户：今天很安静。\n助手：这听起来像一个平和的时刻。", (0.75, -0.65)),
]


def _resolve_dtype(name: str):
    if name == "auto":
        return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError("dtype must be auto, bf16, fp16, or fp32.")


def _encode_sample(tokenizer, text: str, max_length: int, device: torch.device):
    batch = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    labels = input_ids.clone()
    return input_ids, attention_mask, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 11 real HF model Dynamic LoRA smoke training.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--fallback-model", default=FALLBACK_MODEL)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-fallback", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "outputs" / "phase11_real_model" / "adapter.pt")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "reports" / "phase11_real_model_experiment.json")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    dtype = _resolve_dtype(args.dtype)

    load_error = None
    model_name = args.model_name
    try:
        loaded = load_hf_causal_lm_with_dynamic_lora(
            model_name=model_name,
            rank=args.rank,
            hidden_dim=args.hidden_dim,
            local_files_only=False,
            load_tokenizer=True,
        )
    except Exception as exc:
        if args.no_fallback:
            raise
        load_error = repr(exc)
        model_name = args.fallback_model
        loaded = load_hf_causal_lm_with_dynamic_lora(
            model_name=model_name,
            rank=args.rank,
            hidden_dim=args.hidden_dim,
            local_files_only=False,
            load_tokenizer=True,
        )

    model = loaded.model.to(device=device, dtype=dtype)
    tokenizer = loaded.tokenizer
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    summary = freeze_except_lora_hypernetworks(model)
    optimizer = torch.optim.AdamW(trainable_parameters(model), lr=args.lr, weight_decay=0.0)
    losses: list[float] = []
    grad_counts: list[int] = []

    model.train()
    for step in range(args.steps):
        text, emotion_pair = SAMPLES[step % len(SAMPLES)]
        input_ids, attention_mask, labels = _encode_sample(tokenizer, text, args.max_length, device)
        emotion = torch.tensor([emotion_pair], dtype=torch.float32, device=device)
        forward_kwargs = {"input_ids": input_ids, "labels": labels}
        if attention_mask is not None:
            forward_kwargs["attention_mask"] = attention_mask
        output = forward_hf_with_emotion(model, emotion, **forward_kwargs)
        loss = output.loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad and parameter.grad is not None]
        torch.nn.utils.clip_grad_norm_(trainable_parameters(model), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        grad_counts.append(len(grad_names))

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model_name": model_name,
        "requested_model_name": args.model_name,
        "load_error": load_error,
        "rank": args.rank,
        "hidden_dim": args.hidden_dim,
        "steps": args.steps,
        "max_length": args.max_length,
        "dtype": str(dtype),
        "device": str(device),
        "replaced_modules": list(loaded.injection_report.replaced_modules),
        "trainable_params": summary.trainable_params,
    }
    save_dynamic_lora_checkpoint(model, args.checkpoint, metadata=metadata)

    report = {
        **metadata,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "losses": losses,
        "grad_counts": grad_counts,
        "all_trainable_hypernetwork": all("hypernetwork" in name for name in summary.trainable_names),
        "checkpoint": str(args.checkpoint),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    print(f"device,{device}")
    if device.type == "cuda":
        print(f"gpu,{torch.cuda.get_device_name(0)}")
    print(f"model_name,{model_name}")
    if load_error is not None:
        print(f"fallback_from,{args.model_name}")
    print(f"dtype,{dtype}")
    print(f"replaced_count,{len(loaded.injection_report.replaced_modules)}")
    print(f"trainable_params,{summary.trainable_params}")
    print(f"initial_loss,{losses[0]:.6f}")
    print(f"final_loss,{losses[-1]:.6f}")
    print(f"grad_count_last,{grad_counts[-1]}")
    print(f"all_trainable_hypernetwork,{all('hypernetwork' in name for name in summary.trainable_names)}")
    print(f"checkpoint,{args.checkpoint}")
    print(f"report,{args.report}")


if __name__ == "__main__":
    main()
