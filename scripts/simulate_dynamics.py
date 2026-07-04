from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from emotional_dynamics_llm.dynamics import EmotionDynamicsEngine
from emotional_dynamics_llm.types import DynamicsConfig, EmotionVector


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate valence-arousal dynamics.")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    engine = EmotionDynamicsEngine(DynamicsConfig(seed=args.seed))
    state = engine.initial_state(EmotionVector(valence=0.2, arousal=0.4))
    external_force = np.array([0.1, 0.05], dtype=np.float64)
    reflection_force = np.array([-0.02, -0.01], dtype=np.float64)

    print("step,valence,arousal,sigma")
    for _ in range(args.steps):
        result = engine.step(state, external_force, reflection_force)
        print(
            f"{result.step},"
            f"{result.next_emotion.valence:.6f},"
            f"{result.next_emotion.arousal:.6f},"
            f"{result.sigma:.6f}"
        )


if __name__ == "__main__":
    main()
