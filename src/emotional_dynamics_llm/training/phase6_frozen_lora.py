from __future__ import annotations

import torch

from emotional_dynamics_llm.text import (
    CharTokenizer,
    EmotionTransformerCharLM,
    build_phase4_samples,
    collate_emotion_text_batch,
)
from emotional_dynamics_llm.training.freeze import (
    TrainableParameterSummary,
    freeze_except_lora_hypernetworks,
    trainable_parameters,
)


def train_phase6_frozen_lora_model(
    steps: int = 80,
    lr: float = 5e-4,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[EmotionTransformerCharLM, CharTokenizer, list[float], TrainableParameterSummary]:
    if steps <= 0:
        raise ValueError("steps must be positive.")
    torch.manual_seed(seed)
    device = torch.device(device)
    samples = build_phase4_samples()
    texts = [f"用户：{sample.user_text} 助手：{sample.target_text}" for sample in samples]
    tokenizer = CharTokenizer(texts)
    batch = collate_emotion_text_batch(samples, tokenizer, max_length=96, device=device)

    model = EmotionTransformerCharLM(
        vocab_size=tokenizer.vocab_size,
        block_size=batch.input_ids.shape[1],
        n_layer=2,
        n_head=2,
        n_embd=64,
        rank=4,
        pad_id=tokenizer.pad_id,
    ).to(device)
    summary = freeze_except_lora_hypernetworks(model)
    optimizer = torch.optim.AdamW(trainable_parameters(model), lr=lr, weight_decay=1e-4)
    losses: list[float] = []

    for _ in range(steps):
        loss = model.loss(batch.input_ids, batch.target_ids, batch.emotion)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_parameters(model), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    return model, tokenizer, losses, summary
