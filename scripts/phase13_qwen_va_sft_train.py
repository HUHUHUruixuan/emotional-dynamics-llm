from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from emotional_dynamics_llm.adapters import (  # noqa: E402
    forward_hf_with_emotion,
    load_dynamic_lora_checkpoint,
    load_hf_causal_lm_with_dynamic_lora,
    save_dynamic_lora_checkpoint,
)
from emotional_dynamics_llm.training import freeze_except_lora_hypernetworks, trainable_parameters  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B"
DEFAULT_DATASET = PROJECT_ROOT / "data" / "phase13_chinese_va_sft.jsonl"
DEFAULT_INIT_CHECKPOINT = PROJECT_ROOT / "outputs" / "phase11_real_model" / "adapter.pt"
DEFAULT_OUTPUT_CHECKPOINT = PROJECT_ROOT / "outputs" / "phase13_qwen_va_sft" / "adapter.pt"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "phase13_qwen_va_sft_train.json"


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


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        required = {"prompt", "response", "valence", "arousal", "label"}
        missing = required - set(row)
        if missing:
            raise ValueError(f"Missing fields at line {line_number}: {sorted(missing)}")
        rows.append(row)
    if not rows:
        raise ValueError(f"No training rows found: {path}")
    return rows


def _format_chat(prompt: str, response: str) -> tuple[str, str]:
    prefix = f"用户：{prompt}\n助手："
    return prefix, prefix + response


def _encode_example(tokenizer, row: dict, max_length: int, device: torch.device):
    prompt_text, full_text = _format_chat(row["prompt"], row["response"])
    full = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=max_length, padding=False)
    prompt = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=max_length, padding=False)
    input_ids = full["input_ids"].to(device)
    attention_mask = full.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    labels = input_ids.clone()
    prompt_len = min(prompt["input_ids"].shape[1], labels.shape[1])
    labels[:, :prompt_len] = -100
    if torch.all(labels == -100):
        labels[:, -1] = input_ids[:, -1]
    emotion = torch.tensor([[float(row["valence"]), float(row["arousal"])]], dtype=torch.float32, device=device)
    return input_ids, attention_mask, labels, emotion


def _loss_on_rows(model, tokenizer, rows: list[dict], max_length: int, device: torch.device, limit: int | None = None) -> float:
    model.eval()
    losses = []
    selected = rows if limit is None else rows[:limit]
    with torch.no_grad():
        for row in selected:
            input_ids, attention_mask, labels, emotion = _encode_example(tokenizer, row, max_length, device)
            kwargs = {"input_ids": input_ids, "labels": labels}
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            output = forward_hf_with_emotion(model, emotion, **kwargs)
            losses.append(float(output.loss.detach().cpu()))
    model.train()
    return float(sum(losses) / len(losses))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen Dynamic LoRA hypernetworks on Chinese V-A SFT data.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--init-checkpoint", type=Path, default=DEFAULT_INIT_CHECKPOINT)
    parser.add_argument("--no-init-checkpoint", action="store_true")
    parser.add_argument("--output-checkpoint", type=Path, default=DEFAULT_OUTPUT_CHECKPOINT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-limit", type=int, default=8)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if args.grad_accum < 1:
        raise ValueError("--grad-accum must be >= 1")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = _load_jsonl(args.dataset)
    label_counts = dict(Counter(row["label"] for row in rows))
    train_steps = args.steps if args.epochs <= 0 else math.ceil(len(rows) * args.epochs / args.grad_accum)
    dtype = _resolve_dtype(args.dtype)

    loaded = load_hf_causal_lm_with_dynamic_lora(
        model_name=args.model_name,
        rank=args.rank,
        hidden_dim=args.hidden_dim,
        local_files_only=args.local_files_only,
        load_tokenizer=True,
    )
    model = loaded.model.to(device=device, dtype=dtype)
    tokenizer = loaded.tokenizer
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    init_metadata = None
    if not args.no_init_checkpoint:
        if not args.init_checkpoint.exists():
            raise FileNotFoundError(f"Init checkpoint not found: {args.init_checkpoint}")
        init_metadata = load_dynamic_lora_checkpoint(model, args.init_checkpoint)

    summary = freeze_except_lora_hypernetworks(model)
    optimizer = torch.optim.AdamW(trainable_parameters(model), lr=args.lr, weight_decay=args.weight_decay)
    eval_limit = None if args.eval_limit <= 0 else args.eval_limit
    initial_eval_loss = _loss_on_rows(model, tokenizer, rows, args.max_length, device, limit=eval_limit)
    losses = []
    log_history = []

    model.train()
    optimizer.zero_grad(set_to_none=True)
    for step in range(1, train_steps + 1):
        step_losses = []
        for _ in range(args.grad_accum):
            row = random.choice(rows)
            input_ids, attention_mask, labels, emotion = _encode_example(tokenizer, row, args.max_length, device)
            kwargs = {"input_ids": input_ids, "labels": labels}
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            output = forward_hf_with_emotion(model, emotion, **kwargs)
            loss = output.loss / args.grad_accum
            loss.backward()
            step_losses.append(float(output.loss.detach().cpu()))
        torch.nn.utils.clip_grad_norm_(trainable_parameters(model), max_norm=args.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        mean_step_loss = float(sum(step_losses) / len(step_losses))
        losses.append(mean_step_loss)
        if step == 1 or step % args.log_every == 0 or step == train_steps:
            item = {"step": step, "loss": mean_step_loss}
            log_history.append(item)
            print(f"step,{step},loss,{mean_step_loss:.6f}", flush=True)

    final_eval_loss = _loss_on_rows(model, tokenizer, rows, args.max_length, device, limit=eval_limit)
    metadata = {
        "model_name": args.model_name,
        "dataset": str(args.dataset),
        "init_checkpoint": None if args.no_init_checkpoint else str(args.init_checkpoint),
        "init_metadata": init_metadata,
        "rank": args.rank,
        "hidden_dim": args.hidden_dim,
        "steps": train_steps,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "max_length": args.max_length,
        "dtype": str(dtype),
        "device": str(device),
        "seed": args.seed,
        "dataset_size": len(rows),
        "eval_limit": eval_limit,
        "label_counts": label_counts,
        "replaced_modules": list(loaded.injection_report.replaced_modules),
        "trainable_params": summary.trainable_params,
    }
    save_dynamic_lora_checkpoint(model, args.output_checkpoint, metadata=metadata)

    report = {
        **metadata,
        "initial_eval_loss": initial_eval_loss,
        "final_eval_loss": final_eval_loss,
        "first_train_loss": losses[0],
        "last_train_loss": losses[-1],
        "min_train_loss": min(losses),
        "losses": losses,
        "log_history": log_history,
        "all_trainable_hypernetwork": all("hypernetwork" in name for name in summary.trainable_names),
        "output_checkpoint": str(args.output_checkpoint),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    print(f"device,{device}")
    if device.type == "cuda":
        print(f"gpu,{torch.cuda.get_device_name(0)}")
    print(f"model_name,{args.model_name}")
    print(f"dtype,{dtype}")
    print(f"dataset_size,{len(rows)}")
    print(f"label_counts,{json.dumps(label_counts, ensure_ascii=False, sort_keys=True)}")
    print(f"replaced_count,{len(loaded.injection_report.replaced_modules)}")
    print(f"trainable_params,{summary.trainable_params}")
    print(f"initial_eval_loss,{initial_eval_loss:.6f}")
    print(f"final_eval_loss,{final_eval_loss:.6f}")
    print(f"first_train_loss,{losses[0]:.6f}")
    print(f"last_train_loss,{losses[-1]:.6f}")
    print(f"all_trainable_hypernetwork,{all('hypernetwork' in name for name in summary.trainable_names)}")
    print(f"checkpoint,{args.output_checkpoint}")
    print(f"report,{args.report}")


if __name__ == "__main__":
    main()
