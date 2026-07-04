import numpy as np
import pytest

from emotional_dynamics_llm.lora import DynamicLoRALinear, MockHypernetworkLoRA
from emotional_dynamics_llm.types import EmotionVector


def test_hypernetwork_generates_expected_shapes():
    hyper = MockHypernetworkLoRA(input_dim=4, output_dim=3, rank=2, seed=42)

    weights = hyper.generate(EmotionVector(0.2, 0.5))

    assert weights.A.shape == (2, 4)
    assert weights.B.shape == (3, 2)


def test_hypernetwork_is_reproducible_with_same_seed():
    hyper_a = MockHypernetworkLoRA(input_dim=4, output_dim=3, rank=2, seed=42)
    hyper_b = MockHypernetworkLoRA(input_dim=4, output_dim=3, rank=2, seed=42)

    weights_a = hyper_a.generate(EmotionVector(0.2, 0.5))
    weights_b = hyper_b.generate(EmotionVector(0.2, 0.5))

    assert np.allclose(weights_a.A, weights_b.A)
    assert np.allclose(weights_a.B, weights_b.B)


def test_different_emotions_change_lora_weights():
    hyper = MockHypernetworkLoRA(input_dim=4, output_dim=3, rank=2, seed=42)

    positive = hyper.generate(EmotionVector(0.8, 0.2))
    negative = hyper.generate(EmotionVector(-0.8, 0.2))

    assert not np.allclose(positive.A, negative.A)


def test_dynamic_lora_forward_matches_manual_formula():
    hyper = MockHypernetworkLoRA(input_dim=4, output_dim=3, rank=2, seed=42)
    base_weight = np.arange(12, dtype=np.float64).reshape(3, 4) / 10.0
    bias = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    layer = DynamicLoRALinear(base_weight, hyper, bias=bias, lora_alpha=2.0)
    x = np.array([0.3, -0.2, 0.5, 0.1], dtype=np.float64)
    emotion = EmotionVector(0.2, 0.5)

    weights = hyper.generate(emotion)
    effective_weight = base_weight + (2.0 / 2.0) * (weights.B @ weights.A)
    expected = x @ effective_weight.T + bias

    assert np.allclose(layer.forward(x, emotion), expected)


def test_dynamic_lora_supports_batch_input():
    hyper = MockHypernetworkLoRA(input_dim=4, output_dim=3, rank=2, seed=42)
    base_weight = np.ones((3, 4), dtype=np.float64)
    layer = DynamicLoRALinear(base_weight, hyper)
    x = np.ones((5, 4), dtype=np.float64)

    output = layer.forward(x, EmotionVector(0.0, 0.0))

    assert output.shape == (5, 3)
    assert np.all(np.isfinite(output))


def test_invalid_lora_shapes_raise_error():
    hyper = MockHypernetworkLoRA(input_dim=4, output_dim=3, rank=2, seed=42)

    with pytest.raises(ValueError):
        DynamicLoRALinear(np.ones((4,), dtype=np.float64), hyper)

    layer = DynamicLoRALinear(np.ones((3, 4), dtype=np.float64), hyper)
    with pytest.raises(ValueError):
        layer.forward(np.ones((3,), dtype=np.float64), EmotionVector(0.0, 0.0))
