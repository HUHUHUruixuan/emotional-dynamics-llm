from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from emotional_dynamics_llm.types import EmotionVector


@dataclass(frozen=True)
class EmotionEncodingBatch:
    input_ids: Tensor
    attention_mask: Tensor


class SimpleTextTokenizer:
    def __init__(self, texts: Sequence[str] | None = None, max_length: int = 64) -> None:
        self.max_length = max_length
        self.pad_id = 0
        self.unk_id = 1
        self.token_to_id: dict[str, int] = {"<pad>": self.pad_id, "<unk>": self.unk_id}
        if texts is not None:
            self.fit(texts)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def fit(self, texts: Sequence[str]) -> None:
        for text in texts:
            for token in self._tokens(text):
                if token not in self.token_to_id:
                    self.token_to_id[token] = len(self.token_to_id)

    def encode_batch(self, texts: Sequence[str], device: torch.device | str = "cpu") -> EmotionEncodingBatch:
        if not texts:
            raise ValueError("texts must not be empty.")
        device = torch.device(device)
        rows: list[list[int]] = []
        masks: list[list[int]] = []
        for text in texts:
            ids = [self.token_to_id.get(token, self.unk_id) for token in self._tokens(text)[: self.max_length]]
            if not ids:
                ids = [self.unk_id]
            mask = [1] * len(ids)
            pad = self.max_length - len(ids)
            rows.append(ids + [self.pad_id] * pad)
            masks.append(mask + [0] * pad)
        return EmotionEncodingBatch(
            input_ids=torch.tensor(rows, dtype=torch.long, device=device),
            attention_mask=torch.tensor(masks, dtype=torch.float32, device=device),
        )

    @staticmethod
    def _tokens(text: str) -> list[str]:
        lowered = text.lower().strip()
        tokens: list[str] = []
        current = []
        for char in lowered:
            if char.isalnum():
                current.append(char)
            else:
                if current:
                    tokens.append("".join(current))
                    current.clear()
                if "\u4e00" <= char <= "\u9fff":
                    tokens.append(char)
        if current:
            tokens.append("".join(current))
        return tokens


class SimpleTextBackbone(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.proj = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.Tanh())

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        embedded = self.embedding(input_ids)
        mask = attention_mask.unsqueeze(-1)
        pooled = (embedded * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.proj(pooled)


class HuggingFaceTextBackbone(nn.Module):
    def __init__(self, model_name: str, local_files_only: bool = True, freeze_backbone: bool = True) -> None:
        super().__init__()
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install the optional 'transformers' package to use HuggingFaceTextBackbone.") from exc
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        self.model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
        self.hidden_size = int(self.model.config.hidden_size)
        if freeze_backbone:
            for parameter in self.model.parameters():
                parameter.requires_grad = False

    def tokenize(self, texts: Sequence[str], max_length: int, device: torch.device | str) -> EmotionEncodingBatch:
        batch = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return EmotionEncodingBatch(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device=device, dtype=torch.float32),
        )

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask.long())
        hidden = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


class RealEmotionEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int | None = None,
        hidden_size: int = 64,
        backend: str = "simple",
        model_name: str = "distilbert-base-uncased",
        local_files_only: bool = True,
        freeze_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.max_length = 64
        if backend == "simple":
            if vocab_size is None:
                raise ValueError("vocab_size is required for simple backend.")
            self.backbone = SimpleTextBackbone(vocab_size=vocab_size, hidden_size=hidden_size)
            backbone_hidden_size = hidden_size
        elif backend == "hf":
            self.backbone = HuggingFaceTextBackbone(
                model_name=model_name,
                local_files_only=local_files_only,
                freeze_backbone=freeze_backbone,
            )
            backbone_hidden_size = self.backbone.hidden_size
        else:
            raise ValueError("backend must be 'simple' or 'hf'.")
        self.regression_head = nn.Linear(backbone_hidden_size, 2)

    @classmethod
    def from_simple_tokenizer(cls, tokenizer: SimpleTextTokenizer, hidden_size: int = 64) -> "RealEmotionEncoder":
        return cls(vocab_size=tokenizer.vocab_size, hidden_size=hidden_size, backend="simple")

    @classmethod
    def from_huggingface(
        cls,
        model_name: str = "distilbert-base-uncased",
        local_files_only: bool = True,
        freeze_backbone: bool = True,
    ) -> "RealEmotionEncoder":
        return cls(
            backend="hf",
            model_name=model_name,
            local_files_only=local_files_only,
            freeze_backbone=freeze_backbone,
        )

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        features = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return torch.tanh(self.regression_head(features))

    @torch.no_grad()
    def predict(self, texts: Sequence[str], tokenizer: SimpleTextTokenizer | None = None, device: torch.device | str = "cpu") -> np.ndarray:
        self.eval()
        device = torch.device(device)
        self.to(device)
        if self.backend == "simple":
            if tokenizer is None:
                raise ValueError("tokenizer is required for simple backend prediction.")
            batch = tokenizer.encode_batch(texts, device=device)
        else:
            batch = self.backbone.tokenize(texts, max_length=self.max_length, device=device)
        output = self(batch.input_ids, batch.attention_mask)
        return output.detach().cpu().numpy().astype(np.float32)

    def encode(self, text: str, tokenizer: SimpleTextTokenizer | None = None, device: torch.device | str = "cpu") -> EmotionVector:
        prediction = self.predict([text], tokenizer=tokenizer, device=device)[0]
        return EmotionVector(valence=float(prediction[0]), arousal=float(prediction[1]))


def trainable_parameter_names(model: nn.Module) -> tuple[str, ...]:
    return tuple(name for name, parameter in model.named_parameters() if parameter.requires_grad)


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = 0
    trainable = 0
    for parameter in model.parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
    return {"total": total, "trainable": trainable}
