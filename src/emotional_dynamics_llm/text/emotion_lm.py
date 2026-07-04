from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from emotional_dynamics_llm.lora import TorchDynamicLoRALinear


class EmotionConditionedCharLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 48,
        emotion_dim: int = 16,
        hidden_dim: int = 64,
        rank: int = 4,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.emotion_dim = emotion_dim
        self.hidden_dim = hidden_dim
        self.pad_id = pad_id

        self.token_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.emotion_projection = nn.Sequential(
            nn.Linear(2, emotion_dim),
            nn.Tanh(),
        )
        self.gru = nn.GRU(
            input_size=embedding_dim + emotion_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )
        self.output_layer = TorchDynamicLoRALinear(
            input_dim=hidden_dim,
            output_dim=vocab_size,
            rank=rank,
            hidden_dim=hidden_dim,
            lora_alpha=rank,
        )

    def forward(self, input_ids: Tensor, emotion: Tensor) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, seq_len].")
        if emotion.shape != (input_ids.shape[0], 2):
            raise ValueError("emotion must have shape [batch, 2].")

        token_emb = self.token_embedding(input_ids)
        emotion_emb = self.emotion_projection(torch.clamp(emotion, -1.0, 1.0))
        emotion_seq = emotion_emb.unsqueeze(1).expand(-1, input_ids.shape[1], -1)
        hidden, _ = self.gru(torch.cat([token_emb, emotion_seq], dim=-1))

        flat_hidden = hidden.reshape(-1, self.hidden_dim)
        flat_emotion = emotion.unsqueeze(1).expand(-1, input_ids.shape[1], -1).reshape(-1, 2)
        flat_logits = self.output_layer(flat_hidden, flat_emotion)
        return flat_logits.reshape(input_ids.shape[0], input_ids.shape[1], self.vocab_size)

    def loss(self, input_ids: Tensor, target_ids: Tensor, emotion: Tensor) -> Tensor:
        logits = self(input_ids, emotion)
        return F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            target_ids.reshape(-1),
            ignore_index=self.pad_id,
        )

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list[int],
        emotion: Tensor,
        eos_id: int,
        max_new_tokens: int = 48,
        temperature: float = 0.8,
    ) -> list[int]:
        self.eval()
        if emotion.shape != (1, 2):
            raise ValueError("emotion must have shape [1, 2] for generation.")
        ids = list(prompt_ids)
        device = next(self.parameters()).device
        emotion = emotion.to(device=device, dtype=torch.float32)

        for _ in range(max_new_tokens):
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            logits = self(input_ids, emotion)[0, -1]
            if temperature <= 0.0:
                next_id = int(torch.argmax(logits).item())
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())
            ids.append(next_id)
            if next_id == eos_id:
                break
        return ids
