from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from emotional_dynamics_llm.lora import TorchDynamicLoRALinear


@dataclass(frozen=True)
class ToyStyleBatch:
    x: Tensor
    emotion: Tensor
    target: Tensor


def make_toy_batch(
    batch_size: int,
    input_dim: int,
    output_dim: int,
    device: torch.device | str = "cpu",
) -> ToyStyleBatch:
    if batch_size <= 0 or input_dim <= 0 or output_dim <= 0:
        raise ValueError("batch_size, input_dim and output_dim must be positive.")
    device = torch.device(device)
    x = torch.randn(batch_size, input_dim, device=device)
    emotion = torch.empty(batch_size, 2, device=device).uniform_(-1.0, 1.0)

    base_signal = x[:, :output_dim]
    if input_dim < output_dim:
        pad = torch.zeros(batch_size, output_dim - input_dim, device=device)
        base_signal = torch.cat([x, pad], dim=-1)

    valence = emotion[:, 0:1]
    arousal = emotion[:, 1:2]
    style_features = torch.cat(
        [
            valence,
            arousal,
            valence * arousal,
            valence.square(),
            arousal.square(),
            torch.sin(torch.pi * valence),
            torch.cos(torch.pi * arousal),
            valence - arousal,
        ],
        dim=-1,
    )
    if output_dim <= style_features.shape[1]:
        style_signal = style_features[:, :output_dim]
    else:
        repeats = (output_dim + style_features.shape[1] - 1) // style_features.shape[1]
        style_signal = style_features.repeat(1, repeats)[:, :output_dim]

    target = 0.2 * base_signal + style_signal
    return ToyStyleBatch(x=x, emotion=emotion, target=target)


def train_toy_style_model(
    steps: int = 100,
    batch_size: int = 64,
    input_dim: int = 8,
    output_dim: int = 8,
    rank: int = 4,
    hidden_dim: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[TorchDynamicLoRALinear, list[float]]:
    if steps <= 0:
        raise ValueError("steps must be positive.")
    torch.manual_seed(seed)
    device = torch.device(device)
    model = TorchDynamicLoRALinear(
        input_dim=input_dim,
        output_dim=output_dim,
        rank=rank,
        hidden_dim=hidden_dim,
        lora_alpha=rank,
    ).to(device)
    optimizer = torch.optim.AdamW(model.hypernetwork.parameters(), lr=lr, weight_decay=1e-4)
    losses: list[float] = []

    for _ in range(steps):
        batch = make_toy_batch(batch_size, input_dim, output_dim, device=device)
        pred = model(batch.x, batch.emotion)
        loss = F.mse_loss(pred, batch.target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.hypernetwork.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    return model, losses
