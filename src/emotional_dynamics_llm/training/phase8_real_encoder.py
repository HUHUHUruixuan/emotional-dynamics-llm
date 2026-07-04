from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from emotional_dynamics_llm.data import VADatasetSample, read_va_samples
from emotional_dynamics_llm.encoder.real_encoder import RealEmotionEncoder, SimpleTextTokenizer, count_parameters


@dataclass(frozen=True)
class EmotionEncoderTrainingResult:
    model: RealEmotionEncoder
    tokenizer: SimpleTextTokenizer
    losses: list[float]
    parameter_counts: dict[str, int]


class VAEmotionDataset(Dataset):
    def __init__(self, samples: Sequence[VADatasetSample]) -> None:
        if not samples:
            raise ValueError("samples must not be empty.")
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[str, tuple[float, float]]:
        sample = self.samples[index]
        text = sample.text if not sample.context else "\n".join((*sample.context, sample.text))
        return text, (sample.valence, sample.arousal)


def _collate_va_batch(items: list[tuple[str, tuple[float, float]]], tokenizer: SimpleTextTokenizer, device: torch.device):
    texts = [item[0] for item in items]
    targets = torch.tensor([item[1] for item in items], dtype=torch.float32, device=device)
    batch = tokenizer.encode_batch(texts, device=device)
    return batch, targets


def train_phase8_real_encoder(
    samples: Sequence[VADatasetSample] | None = None,
    jsonl_path: Path | str | None = None,
    steps: int = 80,
    batch_size: int = 8,
    lr: float = 1e-3,
    hidden_size: int = 64,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> EmotionEncoderTrainingResult:
    if steps <= 0:
        raise ValueError("steps must be positive.")
    if samples is None:
        if jsonl_path is None:
            raise ValueError("samples or jsonl_path is required.")
        samples = read_va_samples(jsonl_path)
    samples = list(samples)
    torch.manual_seed(seed)
    device = torch.device(device)
    texts = [sample.text if not sample.context else "\n".join((*sample.context, sample.text)) for sample in samples]
    tokenizer = SimpleTextTokenizer(texts)
    dataset = VAEmotionDataset(samples)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda items: _collate_va_batch(items, tokenizer, device),
    )
    iterator = iter(loader)
    model = RealEmotionEncoder.from_simple_tokenizer(tokenizer, hidden_size=hidden_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    losses: list[float] = []

    for _ in range(steps):
        try:
            batch, targets = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch, targets = next(iterator)
        prediction: Tensor = model(batch.input_ids, batch.attention_mask)
        loss = torch.nn.functional.mse_loss(prediction, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

    return EmotionEncoderTrainingResult(
        model=model,
        tokenizer=tokenizer,
        losses=losses,
        parameter_counts=count_parameters(model),
    )
