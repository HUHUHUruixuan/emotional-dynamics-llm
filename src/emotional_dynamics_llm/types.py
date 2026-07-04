from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class EmotionVector:
    valence: float
    arousal: float

    def as_array(self) -> FloatArray:
        return np.array([self.valence, self.arousal], dtype=np.float64)

    @classmethod
    def from_array(cls, values: FloatArray) -> "EmotionVector":
        if values.shape != (2,):
            raise ValueError("EmotionVector requires a 2D [valence, arousal] array.")
        return cls(valence=float(values[0]), arousal=float(values[1]))


@dataclass(frozen=True)
class DynamicsConfig:
    alpha: float = 0.4
    beta: float = 0.2
    decay: float = 0.1
    rho: float = 0.85
    sigma_base: float = 0.03
    gamma: float = 0.8
    clip_epsilon: float = 1e-6
    seed: int | None = None

    def validate(self) -> None:
        if not 0.0 <= self.decay <= 1.0:
            raise ValueError("decay must be in [0, 1].")
        if not -1.0 < self.rho < 1.0:
            raise ValueError("rho must be in (-1, 1).")
        if self.sigma_base < 0.0:
            raise ValueError("sigma_base must be non-negative.")
        if not 0.0 < self.clip_epsilon < 1.0:
            raise ValueError("clip_epsilon must be in (0, 1).")


@dataclass
class DynamicsState:
    emotion: EmotionVector
    latent_state: FloatArray
    noise_state: FloatArray
    step: int = 0


@dataclass(frozen=True)
class DynamicsStepResult:
    previous_emotion: EmotionVector
    next_emotion: EmotionVector
    latent_state: FloatArray
    noise: FloatArray
    force: FloatArray
    sigma: float
    step: int
