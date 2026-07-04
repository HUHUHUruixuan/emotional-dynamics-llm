from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from emotional_dynamics_llm.types import EmotionVector, FloatArray


@dataclass(frozen=True)
class LoRAWeights:
    A: FloatArray
    B: FloatArray


class MockHypernetworkLoRA:
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        rank: int,
        hidden_dim: int = 16,
        seed: int | None = None,
        output_scale: float = 0.01,
    ) -> None:
        if input_dim <= 0 or output_dim <= 0 or rank <= 0 or hidden_dim <= 0:
            raise ValueError("input_dim, output_dim, rank and hidden_dim must be positive.")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.rank = rank
        self.hidden_dim = hidden_dim
        self.output_scale = float(output_scale)
        self.rng = np.random.default_rng(seed)

        total_output = rank * input_dim + output_dim * rank
        self.w1 = self._init_weight(2, hidden_dim)
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.w2 = self._init_weight(hidden_dim, total_output) * self.output_scale
        self.b2 = np.zeros(total_output, dtype=np.float64)

    def generate(self, emotion: EmotionVector | FloatArray) -> LoRAWeights:
        emotion_array = self._as_emotion_array(emotion)
        hidden = np.tanh(emotion_array @ self.w1 + self.b1)
        flat = hidden @ self.w2 + self.b2

        split = self.rank * self.input_dim
        A = flat[:split].reshape(self.rank, self.input_dim)
        B = flat[split:].reshape(self.output_dim, self.rank)
        return LoRAWeights(A=A, B=B)

    def _init_weight(self, fan_in: int, fan_out: int) -> FloatArray:
        scale = 1.0 / np.sqrt(float(fan_in))
        return self.rng.normal(0.0, scale, size=(fan_in, fan_out)).astype(np.float64)

    @staticmethod
    def _as_emotion_array(emotion: EmotionVector | FloatArray) -> FloatArray:
        if isinstance(emotion, EmotionVector):
            emotion_array = emotion.as_array()
        else:
            emotion_array = np.asarray(emotion, dtype=np.float64)
        if emotion_array.shape != (2,):
            raise ValueError("emotion must be a 2D [valence, arousal] array.")
        return np.clip(emotion_array, -1.0, 1.0)


class DynamicLoRALinear:
    def __init__(
        self,
        base_weight: FloatArray,
        hypernetwork: MockHypernetworkLoRA,
        bias: FloatArray | None = None,
        lora_alpha: float = 1.0,
    ) -> None:
        self.base_weight = np.asarray(base_weight, dtype=np.float64)
        if self.base_weight.ndim != 2:
            raise ValueError("base_weight must have shape [output_dim, input_dim].")
        self.output_dim, self.input_dim = self.base_weight.shape
        if hypernetwork.input_dim != self.input_dim or hypernetwork.output_dim != self.output_dim:
            raise ValueError("hypernetwork dimensions must match base_weight.")
        self.hypernetwork = hypernetwork
        self.bias = None if bias is None else np.asarray(bias, dtype=np.float64)
        if self.bias is not None and self.bias.shape != (self.output_dim,):
            raise ValueError("bias must have shape [output_dim].")
        self.lora_alpha = float(lora_alpha)

    def effective_weight(self, emotion: EmotionVector | FloatArray) -> FloatArray:
        weights = self.hypernetwork.generate(emotion)
        scale = self.lora_alpha / float(self.hypernetwork.rank)
        return self.base_weight + scale * (weights.B @ weights.A)

    def forward(self, x: FloatArray, emotion: EmotionVector | FloatArray) -> FloatArray:
        x = np.asarray(x, dtype=np.float64)
        if x.shape[-1] != self.input_dim:
            raise ValueError("x last dimension must equal input_dim.")
        output = x @ self.effective_weight(emotion).T
        if self.bias is not None:
            output = output + self.bias
        return output
