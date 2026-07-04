from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from emotional_dynamics_llm.adapters import (
    DEFAULT_TINY_LLAMA_MODEL,
    DynamicLoRAInjectionReport,
    forward_hf_with_emotion,
    load_hf_causal_lm_with_dynamic_lora,
)
from emotional_dynamics_llm.adapters.checkpoint import save_dynamic_lora_checkpoint, save_dynamic_lora_metadata
from emotional_dynamics_llm.training.freeze import (
    TrainableParameterSummary,
    freeze_except_lora_hypernetworks,
    trainable_parameters,
)


@dataclass(frozen=True)
class HFDynamicLoRATrainingResult:
    model: nn.Module
    losses: list[float]
    injection_report: DynamicLoRAInjectionReport
    trainable_summary: TrainableParameterSummary
    checkpoint_path: Path | None


@dataclass(frozen=True)
class HFSyntheticEmotionBatch:
    input_ids: Tensor
    labels: Tensor
    emotion: Tensor


def make_hf_synthetic_emotion_batch(
    vocab_size: int,
    batch_size: int = 8,
    seq_len: int = 16,
    device: torch.device | str = "cpu",
) -> HFSyntheticEmotionBatch:
    if vocab_size <= 8:
        raise ValueError("vocab_size must be greater than 8.")
    if batch_size % 4 != 0:
        raise ValueError("batch_size must be divisible by 4.")
    device = torch.device(device)
    emotions = torch.tensor(
        [[0.85, 0.75], [-0.80, 0.75], [-0.75, -0.70], [0.75, -0.65]],
        dtype=torch.float32,
        device=device,
    ).repeat(batch_size // 4, 1)
    base = torch.arange(seq_len + 1, dtype=torch.long, device=device).unsqueeze(0).repeat(batch_size, 1)
    offsets = torch.arange(batch_size, dtype=torch.long, device=device).unsqueeze(1) * 7
    emotion_offsets = torch.tensor([3, 11, 19, 27], dtype=torch.long, device=device).repeat(batch_size // 4).unsqueeze(1)
    ids = (base + offsets + emotion_offsets) % vocab_size
    input_ids = ids[:, :-1].contiguous()
    labels = ids[:, 1:].contiguous()
    return HFSyntheticEmotionBatch(input_ids=input_ids, labels=labels, emotion=emotions)


def train_phase10_hf_dynamic_lora(
    model_name: str = DEFAULT_TINY_LLAMA_MODEL,
    steps: int = 20,
    lr: float = 1e-3,
    rank: int = 2,
    hidden_dim: int | None = 16,
    batch_size: int = 8,
    seq_len: int = 16,
    seed: int = 42,
    device: torch.device | str = "cpu",
    local_files_only: bool = True,
    checkpoint_path: Path | str | None = None,
) -> HFDynamicLoRATrainingResult:
    if steps <= 0:
        raise ValueError("steps must be positive.")
    torch.manual_seed(seed)
    device = torch.device(device)
    loaded = load_hf_causal_lm_with_dynamic_lora(
        model_name=model_name,
        rank=rank,
        hidden_dim=hidden_dim,
        local_files_only=local_files_only,
        load_tokenizer=False,
    )
    model = loaded.model.to(device)
    trainable_summary = freeze_except_lora_hypernetworks(model)
    optimizer = torch.optim.AdamW(trainable_parameters(model), lr=lr, weight_decay=1e-4)
    vocab_size = int(getattr(model.config, "vocab_size"))
    losses: list[float] = []

    for step in range(steps):
        batch = make_hf_synthetic_emotion_batch(
            vocab_size=vocab_size,
            batch_size=batch_size,
            seq_len=seq_len,
            device=device,
        )
        shift = step % max(1, vocab_size - 1)
        input_ids = (batch.input_ids + shift) % vocab_size
        labels = (batch.labels + shift) % vocab_size
        output = forward_hf_with_emotion(model, batch.emotion, input_ids=input_ids, labels=labels)
        loss = output.loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_parameters(model), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    saved_path = Path(checkpoint_path) if checkpoint_path is not None else None
    if saved_path is not None:
        metadata = {
            "model_name": model_name,
            "rank": rank,
            "hidden_dim": hidden_dim,
            "target_modules": list(loaded.injection_report.replaced_modules),
            "steps": steps,
            "trainable_params": trainable_summary.trainable_params,
        }
        save_dynamic_lora_checkpoint(model, saved_path, metadata=metadata)
        save_dynamic_lora_metadata(metadata, saved_path.with_suffix(".metadata.json"))

    return HFDynamicLoRATrainingResult(
        model=model,
        losses=losses,
        injection_report=loaded.injection_report,
        trainable_summary=trainable_summary,
        checkpoint_path=saved_path,
    )
