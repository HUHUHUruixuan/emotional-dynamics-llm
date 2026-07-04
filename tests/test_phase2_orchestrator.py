import numpy as np

from emotional_dynamics_llm.dynamics import EmotionDynamicsEngine
from emotional_dynamics_llm.encoder import RuleEmotionEncoder
from emotional_dynamics_llm.lora import DynamicLoRALinear, MockHypernetworkLoRA
from emotional_dynamics_llm.runtime import Phase2Orchestrator
from emotional_dynamics_llm.types import DynamicsConfig, EmotionVector


def test_phase2_orchestrator_runs_text_to_dynamic_lora_loop():
    encoder = RuleEmotionEncoder()
    dynamics = EmotionDynamicsEngine(DynamicsConfig(seed=42, sigma_base=0.0))
    state = dynamics.initial_state(EmotionVector(0.0, 0.0))
    hyper = MockHypernetworkLoRA(input_dim=4, output_dim=3, rank=2, seed=42)
    layer = DynamicLoRALinear(np.ones((3, 4), dtype=np.float64), hyper)
    orchestrator = Phase2Orchestrator(encoder, dynamics, layer, state)

    result = orchestrator.step("I feel happy and hopeful!", np.ones(4, dtype=np.float64))

    assert result.input_emotion.valence > 0.0
    assert result.dynamic_emotion.valence > 0.0
    assert result.output.shape == (3,)
    assert result.state_step == 1
