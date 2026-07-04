from __future__ import annotations

import math

import numpy as np

from emotional_dynamics_llm.types import FloatArray


class AR1Noise:
    def __init__(self, rho: float, rng: np.random.Generator):
        if not -1.0 < rho < 1.0:
            raise ValueError("rho must be in (-1, 1).")
        self.rho = rho
        self.rng = rng

    def next(self, previous: FloatArray) -> FloatArray:
        innovation = self.rng.normal(0.0, 1.0, size=previous.shape)
        scale = math.sqrt(1.0 - self.rho**2)
        return self.rho * previous + scale * innovation
