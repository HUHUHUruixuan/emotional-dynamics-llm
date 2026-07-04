from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from emotional_dynamics_llm.dynamics import EmotionDynamicsEngine
from emotional_dynamics_llm.encoder import RuleEmotionEncoder
from emotional_dynamics_llm.lora import DynamicLoRALinear
from emotional_dynamics_llm.types import DynamicsState, EmotionVector, FloatArray


@dataclass(frozen=True)
class Phase2StepResult:
    input_emotion: EmotionVector
    dynamic_emotion: EmotionVector
    output: FloatArray
    state_step: int


class Phase2Orchestrator:
    def __init__(
        self,
        encoder: RuleEmotionEncoder,
        dynamics: EmotionDynamicsEngine,
        lora_layer: DynamicLoRALinear,
        state: DynamicsState,
    ) -> None:
        self.encoder = encoder
        self.dynamics = dynamics
        self.lora_layer = lora_layer
        self.state = state

    def step(
        self,
        text: str,
        features: FloatArray,
        reflection_force: FloatArray | None = None,
    ) -> Phase2StepResult:
        input_emotion = self.encoder.encode(text)
        external_force = input_emotion.as_array()
        if reflection_force is None:
            reflection_force = np.zeros(2, dtype=np.float64)

        dynamics_result = self.dynamics.step(
            self.state,
            external_force=external_force,
            reflection_force=reflection_force,
        )
        output = self.lora_layer.forward(features, dynamics_result.next_emotion)
        return Phase2StepResult(
            input_emotion=input_emotion,
            dynamic_emotion=dynamics_result.next_emotion,
            output=output,
            state_step=dynamics_result.step,
        )
