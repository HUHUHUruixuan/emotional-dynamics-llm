from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from emotional_dynamics_llm.adapters.dynamic_lora_injection import DynamicLoRAInjectionReport, inject_dynamic_lora
from emotional_dynamics_llm.adapters.emotion_context import dynamic_lora_emotion

DEFAULT_TINY_LLAMA_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@dataclass(frozen=True)
class HuggingFaceDynamicLoRAResult:
    model: nn.Module
    tokenizer: object | None
    injection_report: DynamicLoRAInjectionReport


def load_hf_causal_lm_with_dynamic_lora(
    model_name: str = DEFAULT_TINY_LLAMA_MODEL,
    rank: int = 4,
    hidden_dim: int | None = None,
    target_modules: tuple[str, ...] = ("q_proj", "v_proj"),
    local_files_only: bool = True,
    load_tokenizer: bool = True,
) -> HuggingFaceDynamicLoRAResult:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install the optional 'transformers' package to use HuggingFace integration.") from exc

    model = AutoModelForCausalLM.from_pretrained(model_name, local_files_only=local_files_only)
    tokenizer = None
    if load_tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    report = inject_dynamic_lora(
        model,
        target_modules=target_modules,
        rank=rank,
        hidden_dim=hidden_dim,
        use_context=True,
    )
    return HuggingFaceDynamicLoRAResult(model=model, tokenizer=tokenizer, injection_report=report)


def forward_hf_with_emotion(model: nn.Module, emotion: Tensor, **forward_kwargs):
    with dynamic_lora_emotion(emotion):
        return model(**forward_kwargs)


@torch.no_grad()
def generate_hf_with_emotion(
    model: nn.Module,
    input_ids: Tensor,
    emotion: Tensor,
    max_new_tokens: int = 16,
    **generate_kwargs,
) -> Tensor:
    with dynamic_lora_emotion(emotion):
        return model.generate(input_ids=input_ids, max_new_tokens=max_new_tokens, **generate_kwargs)
