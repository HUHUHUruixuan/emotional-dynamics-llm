from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from emotional_dynamics_llm.dynamics import EmotionDynamicsEngine
from emotional_dynamics_llm.encoder import RuleEmotionEncoder
from emotional_dynamics_llm.lora import DynamicLoRALinear, MockHypernetworkLoRA
from emotional_dynamics_llm.runtime import Phase2Orchestrator
from emotional_dynamics_llm.types import DynamicsConfig, EmotionVector


def main() -> None:
    rng = np.random.default_rng(42)
    input_dim = 4
    output_dim = 3
    rank = 2

    encoder = RuleEmotionEncoder()
    dynamics = EmotionDynamicsEngine(DynamicsConfig(seed=42))
    state = dynamics.initial_state(EmotionVector(0.0, 0.0))
    hypernetwork = MockHypernetworkLoRA(
        input_dim=input_dim,
        output_dim=output_dim,
        rank=rank,
        seed=42,
    )
    base_weight = rng.normal(0.0, 0.2, size=(output_dim, input_dim))
    bias = np.zeros(output_dim, dtype=np.float64)
    lora_layer = DynamicLoRALinear(base_weight, hypernetwork, bias=bias, lora_alpha=rank)
    orchestrator = Phase2Orchestrator(encoder, dynamics, lora_layer, state)

    texts = [
        "I feel happy and hopeful!",
        "我有点焦虑，感觉马上要崩溃了！",
        "慢慢来，我现在比较平静。",
    ]
    features = np.array([0.3, -0.2, 0.5, 0.1], dtype=np.float64)

    print("step,input_v,input_a,dynamic_v,dynamic_a,output")
    for text in texts:
        result = orchestrator.step(text, features)
        output = " ".join(f"{value:.6f}" for value in result.output)
        print(
            f"{result.state_step},"
            f"{result.input_emotion.valence:.6f},"
            f"{result.input_emotion.arousal:.6f},"
            f"{result.dynamic_emotion.valence:.6f},"
            f"{result.dynamic_emotion.arousal:.6f},"
            f"{output}"
        )


if __name__ == "__main__":
    main()
