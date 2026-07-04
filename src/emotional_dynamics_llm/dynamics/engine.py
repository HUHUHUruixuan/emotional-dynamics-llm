from __future__ import annotations

import numpy as np

from emotional_dynamics_llm.dynamics.noise import AR1Noise
from emotional_dynamics_llm.types import (
    DynamicsConfig,
    DynamicsState,
    DynamicsStepResult,
    EmotionVector,
    FloatArray,
)


class EmotionDynamicsEngine:
    def __init__(self, config: DynamicsConfig | None = None):
        self.config = config or DynamicsConfig()
        self.config.validate()
        self.rng = np.random.default_rng(self.config.seed)
        self.noise = AR1Noise(self.config.rho, self.rng)

    def initial_state(self, emotion: EmotionVector) -> DynamicsState:
        emotion_array = self._clip_emotion(emotion.as_array())
        latent_state = np.arctanh(emotion_array)
        noise_state = np.zeros(2, dtype=np.float64)
        return DynamicsState(
            emotion=EmotionVector.from_array(emotion_array),
            latent_state=latent_state,
            noise_state=noise_state,
            step=0,
        )

    def step(
        self,
        state: DynamicsState,
        external_force: FloatArray,
        reflection_force: FloatArray,
    ) -> DynamicsStepResult:
        external_force = self._as_force(external_force, "external_force")
        reflection_force = self._as_force(reflection_force, "reflection_force")

        previous_emotion_array = self._clip_emotion(state.emotion.as_array())
        old_latent = np.arctanh(previous_emotion_array)
        next_noise = self.noise.next(state.noise_state)
        sigma = self._sigma(previous_emotion_array[1])
        force = self.config.alpha * external_force + self.config.beta * reflection_force

        next_latent = (
            old_latent * (1.0 - self.config.decay)
            + force
            + sigma * next_noise
        )
        next_emotion_array = np.tanh(next_latent)
        next_emotion = EmotionVector.from_array(next_emotion_array)

        state.emotion = next_emotion
        state.latent_state = next_latent
        state.noise_state = next_noise
        state.step += 1

        return DynamicsStepResult(
            previous_emotion=EmotionVector.from_array(previous_emotion_array),
            next_emotion=next_emotion,
            latent_state=next_latent.copy(),
            noise=next_noise.copy(),
            force=force.copy(),
            sigma=sigma,
            step=state.step,
        )

    def _sigma(self, arousal: float) -> float:
        return self.config.sigma_base * (1.0 + self.config.gamma * max(0.0, arousal))

    def _clip_emotion(self, emotion: FloatArray) -> FloatArray:
        return np.clip(
            emotion.astype(np.float64),
            -1.0 + self.config.clip_epsilon,
            1.0 - self.config.clip_epsilon,
        )

    @staticmethod
    def _as_force(force: FloatArray, name: str) -> FloatArray:
        force = np.asarray(force, dtype=np.float64)
        if force.shape != (2,):
            raise ValueError(f"{name} must be a 2D [valence, arousal] array.")
        return force
