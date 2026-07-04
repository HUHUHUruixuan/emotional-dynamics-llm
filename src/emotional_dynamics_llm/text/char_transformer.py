from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from emotional_dynamics_llm.lora import TorchDynamicLoRALinear


class DynamicCausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, rank: int) -> None:
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head.")
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.q_proj = TorchDynamicLoRALinear(n_embd, n_embd, rank=rank, hidden_dim=n_embd, lora_alpha=rank)
        self.k_proj = nn.Linear(n_embd, n_embd)
        self.v_proj = TorchDynamicLoRALinear(n_embd, n_embd, rank=rank, hidden_dim=n_embd, lora_alpha=rank)
        self.o_proj = nn.Linear(n_embd, n_embd)
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool)).view(1, 1, block_size, block_size)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: Tensor, emotion: Tensor) -> Tensor:
        batch, seq_len, _ = x.shape
        flat_x = x.reshape(batch * seq_len, self.n_embd)
        flat_emotion = emotion.unsqueeze(1).expand(batch, seq_len, 2).reshape(batch * seq_len, 2)
        q = self.q_proj(flat_x, flat_emotion).reshape(batch, seq_len, self.n_embd)
        k = self.k_proj(x)
        v = self.v_proj(flat_x, flat_emotion).reshape(batch, seq_len, self.n_embd)

        q = q.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = self.causal_mask[:, :, :seq_len, :seq_len]
        att = att.masked_fill(~mask, torch.finfo(att.dtype).min)
        att = torch.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, self.n_embd)
        return self.o_proj(y)


class TransformerBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, rank: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = DynamicCausalSelfAttention(n_embd, n_head, block_size, rank)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, emotion: Tensor) -> Tensor:
        x = x + self.attn(self.ln_1(x), emotion)
        x = x + self.mlp(self.ln_2(x))
        return x


class EmotionTransformerCharLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int = 96,
        n_layer: int = 2,
        n_head: int = 2,
        n_embd: int = 64,
        rank: int = 4,
        pad_id: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_embd = n_embd
        self.pad_id = pad_id
        self.token_embedding = nn.Embedding(vocab_size, n_embd, padding_idx=pad_id)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.emotion_projection = nn.Sequential(nn.Linear(2, n_embd), nn.Tanh())
        self.blocks = nn.ModuleList(
            [TransformerBlock(n_embd, n_head, block_size, rank, dropout=dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = TorchDynamicLoRALinear(n_embd, vocab_size, rank=rank, hidden_dim=n_embd, lora_alpha=rank)

    def forward(self, input_ids: Tensor, emotion: Tensor) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, seq_len].")
        if emotion.shape != (input_ids.shape[0], 2):
            raise ValueError("emotion must have shape [batch, 2].")
        batch, seq_len = input_ids.shape
        if seq_len > self.block_size:
            raise ValueError("sequence length exceeds block_size.")

        positions = torch.arange(seq_len, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions).unsqueeze(0)
        x = x + self.emotion_projection(torch.clamp(emotion, -1.0, 1.0)).unsqueeze(1)
        for block in self.blocks:
            x = block(x, emotion)
        x = self.ln_f(x)

        flat_x = x.reshape(batch * seq_len, self.n_embd)
        flat_emotion = emotion.unsqueeze(1).expand(batch, seq_len, 2).reshape(batch * seq_len, 2)
        logits = self.lm_head(flat_x, flat_emotion)
        return logits.reshape(batch, seq_len, self.vocab_size)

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
        temperature: float = 0.0,
    ) -> list[int]:
        self.eval()
        if emotion.shape != (1, 2):
            raise ValueError("emotion must have shape [1, 2] for generation.")
        ids = list(prompt_ids)
        device = next(self.parameters()).device
        emotion = emotion.to(device=device, dtype=torch.float32)
        for _ in range(max_new_tokens):
            context = ids[-self.block_size :]
            input_ids = torch.tensor([context], dtype=torch.long, device=device)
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
