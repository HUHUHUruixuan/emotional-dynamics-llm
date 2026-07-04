from __future__ import annotations

from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from emotional_dynamics_llm.training import train_toy_style_model


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, losses = train_toy_style_model(
        steps=50,
        batch_size=64,
        input_dim=8,
        output_dim=8,
        rank=4,
        hidden_dim=32,
        lr=1e-3,
        seed=42,
        device=device,
    )

    x = torch.ones(3, 8, device=device)
    emotion = torch.tensor(
        [[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]],
        dtype=torch.float32,
        device=device,
    )
    with torch.no_grad():
        output = model(x, emotion).cpu()

    print(f"device,{device}")
    print(f"initial_loss,{losses[0]:.6f}")
    print(f"final_loss,{losses[-1]:.6f}")
    print("emotion,output")
    for emo, row in zip(emotion.cpu(), output):
        values = " ".join(f"{value:.6f}" for value in row.tolist())
        print(f"{emo.tolist()},{values}")


if __name__ == "__main__":
    main()
