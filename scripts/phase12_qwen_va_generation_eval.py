from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from emotional_dynamics_llm.adapters import (  # noqa: E402
    forward_hf_with_emotion,
    generate_hf_with_emotion,
    load_dynamic_lora_checkpoint,
    load_hf_causal_lm_with_dynamic_lora,
)

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "outputs" / "phase11_real_model" / "adapter.pt"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "phase12_qwen_va_generation_eval.json"

EMOTION_CASES = [
    {"name": "high_valence_high_arousal", "label": "开心兴奋", "emotion": [0.85, 0.75]},
    {"name": "low_valence_high_arousal", "label": "愤怒焦虑", "emotion": [-0.80, 0.75]},
    {"name": "low_valence_low_arousal", "label": "悲伤低落", "emotion": [-0.75, -0.70]},
    {"name": "high_valence_low_arousal", "label": "平静温和", "emotion": [0.75, -0.65]},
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


def _decode_new_text(tokenizer, generated_ids: torch.Tensor, prompt_length: int) -> str:
    new_tokens = generated_ids[0, prompt_length:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


@torch.no_grad()
def _last_token_logits(model, tokenizer, prompt: str, emotion_pair: list[float], device: torch.device, max_length: int):
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    emotion = torch.tensor([emotion_pair], dtype=torch.float32, device=device)
    kwargs = {"input_ids": input_ids}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    output = forward_hf_with_emotion(model, emotion, **kwargs)
    return output.logits[:, -1, :].float().cpu()


@torch.no_grad()
def _generate_case(
    model,
    tokenizer,
    prompt: str,
    emotion_pair: list[float],
    device: torch.device,
    max_length: int,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
):
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    emotion = torch.tensor([emotion_pair], dtype=torch.float32, device=device)
    kwargs = {
        "attention_mask": attention_mask,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        kwargs["temperature"] = temperature
    generated = generate_hf_with_emotion(
        model,
        input_ids=input_ids,
        emotion=emotion,
        max_new_tokens=max_new_tokens,
        **{key: value for key, value in kwargs.items() if value is not None},
    )
    return {
        "generated_text": tokenizer.decode(generated[0], skip_special_tokens=True).strip(),
        "new_text": _decode_new_text(tokenizer, generated, input_ids.shape[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Qwen Dynamic LoRA generation under different V-A coordinates.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--prompt", default="用户：我今天遇到了一件复杂的事情，心里有点乱。\n助手：")
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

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

    checkpoint_metadata = load_dynamic_lora_checkpoint(model, args.checkpoint)
    model.eval()

    logits_by_case = {}
    generations = []
    for case in EMOTION_CASES:
        logits = _last_token_logits(model, tokenizer, args.prompt, case["emotion"], device, args.max_length)
        logits_by_case[case["name"]] = logits
        generation = _generate_case(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            emotion_pair=case["emotion"],
            device=device,
            max_length=args.max_length,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.sample,
            temperature=args.temperature,
        )
        generations.append({**case, **generation})

    pairwise_logits = []
    for i, left in enumerate(EMOTION_CASES):
        for right in EMOTION_CASES[i + 1 :]:
            left_logits = logits_by_case[left["name"]]
            right_logits = logits_by_case[right["name"]]
            diff = left_logits - right_logits
            pairwise_logits.append(
                {
                    "left": left["name"],
                    "right": right["name"],
                    "l2_norm": float(torch.linalg.vector_norm(diff)),
                    "mean_abs_diff": float(diff.abs().mean()),
                    "cosine_similarity": float(F.cosine_similarity(left_logits, right_logits).item()),
                }
            )

    report = {
        "model_name": args.model_name,
        "checkpoint": str(args.checkpoint),
        "checkpoint_metadata": checkpoint_metadata,
        "device": str(device),
        "dtype": str(dtype),
        "prompt": args.prompt,
        "rank": args.rank,
        "hidden_dim": args.hidden_dim,
        "max_length": args.max_length,
        "max_new_tokens": args.max_new_tokens,
        "sample": args.sample,
        "temperature": args.temperature if args.sample else None,
        "replaced_count": len(loaded.injection_report.replaced_modules),
        "generations": generations,
        "pairwise_logits": pairwise_logits,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    print(f"device,{device}")
    if device.type == "cuda":
        print(f"gpu,{torch.cuda.get_device_name(0)}")
    print(f"model_name,{args.model_name}")
    print(f"dtype,{dtype}")
    print(f"checkpoint,{args.checkpoint}")
    print(f"replaced_count,{len(loaded.injection_report.replaced_modules)}")
    for item in pairwise_logits:
        print(
            "logits_diff,"
            f"{item['left']}|{item['right']},"
            f"l2={item['l2_norm']:.6f},"
            f"mean_abs={item['mean_abs_diff']:.8f},"
            f"cos={item['cosine_similarity']:.8f}"
        )
    for item in generations:
        print(f"generation,{item['name']},{item['new_text']}")
    print(f"report,{args.report}")


if __name__ == "__main__":
    main()
