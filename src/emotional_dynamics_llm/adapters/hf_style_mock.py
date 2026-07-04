from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class HFStyleCausalLMOutput:
    logits: Tensor


class HFStyleSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads.")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden_states: Tensor, emotion: Tensor | None = None) -> Tensor:
        batch, seq_len, _ = hidden_states.shape
        q = _project(self.q_proj, hidden_states, emotion)
        k = self.k_proj(hidden_states)
        v = _project(self.v_proj, hidden_states, emotion)
        q = q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=hidden_states.device)).view(1, 1, seq_len, seq_len)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)
        output = attn @ v
        output = output.transpose(1, 2).contiguous().view(batch, seq_len, self.hidden_size)
        return self.o_proj(output)


class HFStyleMLP(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, 4 * hidden_size)
        self.down_proj = nn.Linear(4 * hidden_size, hidden_size)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.down_proj(F.gelu(self.gate_proj(hidden_states)))


class HFStyleDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.self_attn = HFStyleSelfAttention(hidden_size, num_heads)
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.mlp = HFStyleMLP(hidden_size)

    def forward(self, hidden_states: Tensor, emotion: Tensor | None = None) -> Tensor:
        hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states), emotion)
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class HFStyleInnerModel(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int, num_heads: int, max_position_embeddings: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.embed_positions = nn.Embedding(max_position_embeddings, hidden_size)
        self.layers = nn.ModuleList([HFStyleDecoderLayer(hidden_size, num_heads) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids: Tensor, emotion: Tensor | None = None) -> Tensor:
        batch, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device)
        hidden_states = self.embed_tokens(input_ids) + self.embed_positions(positions).unsqueeze(0)
        for layer in self.layers:
            hidden_states = layer(hidden_states, emotion)
        return self.norm(hidden_states)


class HFStyleMockCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 32,
        num_layers: int = 2,
        num_heads: int = 4,
        max_position_embeddings: int = 64,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.model = HFStyleInnerModel(vocab_size, hidden_size, num_layers, num_heads, max_position_embeddings)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: Tensor, emotion: Tensor | None = None) -> HFStyleCausalLMOutput:
        hidden_states = self.model(input_ids, emotion)
        return HFStyleCausalLMOutput(logits=self.lm_head(hidden_states))

    def loss(self, input_ids: Tensor, target_ids: Tensor, emotion: Tensor | None = None) -> Tensor:
        logits = self(input_ids, emotion).logits
        return F.cross_entropy(logits.reshape(-1, self.vocab_size), target_ids.reshape(-1))


def _project(module: nn.Module, hidden_states: Tensor, emotion: Tensor | None) -> Tensor:
    if emotion is None:
        return module(hidden_states)
    try:
        return module(hidden_states, emotion)
    except TypeError:
        return module(hidden_states)
