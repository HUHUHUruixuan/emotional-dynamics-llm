from __future__ import annotations

import torch

from emotional_dynamics_llm.text import (
    CharTokenizer,
    EmotionTransformerCharLM,
    build_phase4_samples,
    collate_emotion_text_batch,
)


def train_phase5_transformer_model(
    steps: int = 80,
    lr: float = 2e-3,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[EmotionTransformerCharLM, CharTokenizer, list[float]]:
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    losses: list[float] = []

    for _ in range(steps):
        loss = model.loss(batch.input_ids, batch.target_ids, batch.emotion)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    return model, tokenizer, losses
