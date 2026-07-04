from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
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
DEFAULT_CHECKPOINT = PROJECT_ROOT / "outputs" / "phase14_qwen_va_sft" / "adapter.pt"
DEFAULT_PROMPTS = PROJECT_ROOT / "data" / "phase15_validation_prompts.jsonl"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "phase15_va_quality_eval.json"

EMOTION_CASES = [
    {"name": "high_valence_high_arousal", "label": "开心兴奋", "emotion": [0.85, 0.75]},
    {"name": "low_valence_high_arousal", "label": "警觉紧张", "emotion": [-0.80, 0.75]},
    {"name": "low_valence_low_arousal", "label": "低落缓慢", "emotion": [-0.75, -0.70]},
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


def _load_prompts(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No prompts found: {path}")
    return rows


def _prompt_text(prompt: str) -> str:
    return f"用户：{prompt}\n助手："


def _decode_new_text(tokenizer, generated_ids: torch.Tensor, prompt_length: int) -> str:
    return tokenizer.decode(generated_ids[0, prompt_length:], skip_special_tokens=True).strip()


def _char_repetition_rate(text: str, n: int = 2) -> float:
    chars = [ch for ch in text if not ch.isspace()]
    if len(chars) < n + 1:
        return 0.0
    grams = ["".join(chars[i : i + n]) for i in range(len(chars) - n + 1)]
    counts = Counter(grams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / max(1, len(grams))


def _word_repetition_rate(text: str) -> float:
    tokens = re.findall(r"[\u4e00-\u9fff]{1,2}|[A-Za-z0-9]+", text)
    if len(tokens) < 2:
        return 0.0
    counts = Counter(tokens)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(tokens)


def _distinct_text_ratio(texts: list[str]) -> float:
    if not texts:
        return 0.0
    return len(set(texts)) / len(texts)


@torch.no_grad()
def _generate(model, tokenizer, prompt: str, emotion_pair: list[float], device: torch.device, max_length: int, max_new_tokens: int):
    encoded = tokenizer(_prompt_text(prompt), return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    emotion = torch.tensor([emotion_pair], dtype=torch.float32, device=device)
    generated = generate_hf_with_emotion(
        model,
        input_ids=input_ids,
        emotion=emotion,
        max_new_tokens=max_new_tokens,
        attention_mask=attention_mask,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return _decode_new_text(tokenizer, generated, input_ids.shape[1])


@torch.no_grad()
def _last_logits(model, tokenizer, prompt: str, emotion_pair: list[float], device: torch.device, max_length: int):
    encoded = tokenizer(_prompt_text(prompt), return_tensors="pt", truncation=True, max_length=max_length)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VA-conditioned generation quality on held-out prompts.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=36)
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--local-files-only", action="store_true")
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
    prompts = _load_prompts(args.prompts)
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

    prompt_reports = []
    all_generations = []
    pairwise_l2 = []
    pairwise_cos = []
    for item in prompts:
        prompt = item["prompt"]
        logits = {}
        generations = []
        for case in EMOTION_CASES:
            new_text = _generate(model, tokenizer, prompt, case["emotion"], device, args.max_length, args.max_new_tokens)
            logit = _last_logits(model, tokenizer, prompt, case["emotion"], device, args.max_length)
            logits[case["name"]] = logit
            record = {
                "name": case["name"],
                "label": case["label"],
                "emotion": case["emotion"],
                "new_text": new_text,
                "char_len": len(new_text),
                "char_bigram_repetition": _char_repetition_rate(new_text, n=2),
                "word_repetition": _word_repetition_rate(new_text),
            }
            generations.append(record)
            all_generations.append(record)
        pairs = []
        for i, left in enumerate(EMOTION_CASES):
            for right in EMOTION_CASES[i + 1 :]:
                diff = logits[left["name"]] - logits[right["name"]]
                l2 = float(torch.linalg.vector_norm(diff))
                cos = float(F.cosine_similarity(logits[left["name"]], logits[right["name"]]).item())
                pairs.append({"left": left["name"], "right": right["name"], "l2_norm": l2, "cosine_similarity": cos})
                pairwise_l2.append(l2)
                pairwise_cos.append(cos)
        prompt_reports.append(
            {
                "prompt": prompt,
                "category": item.get("category"),
                "distinct_generation_ratio": _distinct_text_ratio([row["new_text"] for row in generations]),
                "generations": generations,
                "pairwise_logits": pairs,
            }
        )

    avg_char_repetition = sum(row["char_bigram_repetition"] for row in all_generations) / len(all_generations)
    avg_word_repetition = sum(row["word_repetition"] for row in all_generations) / len(all_generations)
    avg_length = sum(row["char_len"] for row in all_generations) / len(all_generations)
    avg_distinct_ratio = sum(row["distinct_generation_ratio"] for row in prompt_reports) / len(prompt_reports)
    report = {
        "model_name": args.model_name,
        "checkpoint": str(args.checkpoint),
        "checkpoint_metadata": checkpoint_metadata,
        "prompts": str(args.prompts),
        "prompt_count": len(prompts),
        "device": str(device),
        "dtype": str(dtype),
        "rank": args.rank,
        "hidden_dim": args.hidden_dim,
        "max_new_tokens": args.max_new_tokens,
        "replaced_count": len(loaded.injection_report.replaced_modules),
        "summary": {
            "avg_char_bigram_repetition": avg_char_repetition,
            "avg_word_repetition": avg_word_repetition,
            "avg_generation_char_len": avg_length,
            "avg_distinct_generation_ratio_per_prompt": avg_distinct_ratio,
            "avg_pairwise_l2_norm": sum(pairwise_l2) / len(pairwise_l2),
            "min_pairwise_l2_norm": min(pairwise_l2),
            "max_pairwise_l2_norm": max(pairwise_l2),
            "avg_pairwise_cosine_similarity": sum(pairwise_cos) / len(pairwise_cos),
        },
        "prompt_reports": prompt_reports,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    print(f"device,{device}")
    if device.type == "cuda":
        print(f"gpu,{torch.cuda.get_device_name(0)}")
    print(f"model_name,{args.model_name}")
    print(f"checkpoint,{args.checkpoint}")
    print(f"prompt_count,{len(prompts)}")
    print(f"replaced_count,{len(loaded.injection_report.replaced_modules)}")
    for key, value in report["summary"].items():
        print(f"{key},{value:.6f}")
    print(f"report,{args.report}")


if __name__ == "__main__":
    main()
