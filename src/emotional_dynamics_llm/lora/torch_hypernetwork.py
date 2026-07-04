from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class TorchLoRAWeights:
    A: Tensor
    B: Tensor


class TorchHypernetworkLoRA(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        rank: int,
        hidden_dim: int = 32,
        output_scale: float = 1e-2,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or output_dim <= 0 or rank <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim, output_dim, rank and hidden_dim must be positive.")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.rank = rank
        self.hidden_dim = hidden_dim
        self.output_scale = float(output_scale)
        self.total_params = rank * input_dim + output_dim * rank

        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, self.total_params),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        final = self.net[-1]
        if isinstance(final, nn.Linear):
            nn.init.normal_(final.weight, mean=0.0, std=self.output_scale)
            nn.init.zeros_(final.bias)

    def forward(self, emotion: Tensor) -> TorchLoRAWeights:
        if emotion.shape[-1] != 2:
            raise ValueError("emotion last dimension must be 2.")
        original_shape = emotion.shape[:-1]
        flat_emotion = torch.clamp(emotion, -1.0, 1.0).reshape(-1, 2)
        params = self.net(flat_emotion)

        split = self.rank * self.input_dim
        A = params[:, :split].reshape(*original_shape, self.rank, self.input_dim)
        B = params[:, split:].reshape(*original_shape, self.output_dim, self.rank)
        return TorchLoRAWeights(A=A, B=B)


class TorchDynamicLoRALinear(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        rank: int,
        hidden_dim: int = 32,
        lora_alpha: float = 1.0,
        base_weight: Tensor | None = None,
        base_bias: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.rank = rank
        self.lora_alpha = float(lora_alpha)
        self.hypernetwork = TorchHypernetworkLoRA(input_dim, output_dim, rank, hidden_dim)

        if base_weight is None:
            base_weight = torch.empty(output_dim, input_dim)
            nn.init.xavier_uniform_(base_weight)
        if base_weight.shape != (output_dim, input_dim):
            raise ValueError("base_weight must have shape [output_dim, input_dim].")
        self.base_weight = nn.Parameter(base_weight.detach().clone().float(), requires_grad=False)

        if base_bias is None:
            self.base_bias = None
        else:
            if base_bias.shape != (output_dim,):
                raise ValueError("base_bias must have shape [output_dim].")
            self.base_bias = nn.Parameter(base_bias.detach().clone().float(), requires_grad=False)

    def forward(self, x: Tensor, emotion: Tensor) -> Tensor:
        if x.ndim not in {2, 3}:
            raise ValueError("x must have shape [batch, input_dim] or [batch, seq_len, input_dim].")
        if emotion.ndim != 2:
            raise ValueError("emotion must have shape [batch, 2].")
        if x.shape[0] != emotion.shape[0]:
            raise ValueError("x and emotion batch sizes must match.")
        if x.shape[-1] != self.input_dim:
            raise ValueError("x last dimension must equal input_dim.")

        was_2d = x.ndim == 2
        if was_2d:
            x_for_lora = x.unsqueeze(1)
        else:
            x_for_lora = x

        weights = self.hypernetwork(emotion.to(dtype=x.dtype, device=x.device))
        scale = self.lora_alpha / float(self.rank)
        base_out = torch.nn.functional.linear(
            x,
            self.base_weight.to(dtype=x.dtype, device=x.device),
            None if self.base_bias is None else self.base_bias.to(dtype=x.dtype, device=x.device),
        )
        down = torch.matmul(x_for_lora, weights.A.transpose(1, 2))
        lora_out = torch.matmul(down, weights.B.transpose(1, 2))
        if was_2d:
            lora_out = lora_out.squeeze(1)
        return base_out + scale * lora_out
