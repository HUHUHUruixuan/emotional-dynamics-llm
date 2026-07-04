import numpy as np
import pytest

from emotional_dynamics_llm.dynamics import EmotionDynamicsEngine
from emotional_dynamics_llm.types import DynamicsConfig, EmotionVector

ZERO_FORCE = np.array([0.0, 0.0], dtype=np.float64)


def test_initial_state_maps_emotion_to_latent_space():
    engine = EmotionDynamicsEngine(DynamicsConfig(seed=42))
    state = engine.initial_state(EmotionVector(0.0, 0.0))

    assert state.step == 0
    assert np.allclose(state.latent_state, np.array([0.0, 0.0]))
    assert np.allclose(state.noise_state, np.array([0.0, 0.0]))


def test_step_keeps_emotion_in_valid_range():
    engine = EmotionDynamicsEngine(DynamicsConfig(seed=42))
    state = engine.initial_state(EmotionVector(0.2, 0.4))

    for _ in range(1000):
        result = engine.step(
            state,
            external_force=np.array([0.1, 0.05]),
            reflection_force=np.array([-0.02, -0.01]),
        )
        assert -1.0 <= result.next_emotion.valence <= 1.0
        assert -1.0 <= result.next_emotion.arousal <= 1.0


def test_same_seed_reproduces_trajectory():
    config = DynamicsConfig(seed=7)
    engine_a = EmotionDynamicsEngine(config)
    engine_b = EmotionDynamicsEngine(config)
    state_a = engine_a.initial_state(EmotionVector(0.2, 0.4))
    state_b = engine_b.initial_state(EmotionVector(0.2, 0.4))

    for _ in range(20):
        result_a = engine_a.step(state_a, np.array([0.1, 0.05]), ZERO_FORCE)
        result_b = engine_b.step(state_b, np.array([0.1, 0.05]), ZERO_FORCE)
        assert result_a.next_emotion == pytest.approx(result_b.next_emotion)
        assert np.allclose(result_a.noise, result_b.noise)


def test_positive_arousal_increases_sigma():
    engine = EmotionDynamicsEngine(DynamicsConfig(sigma_base=0.03, gamma=0.8))

    calm_sigma = engine._sigma(-0.5)
    high_sigma = engine._sigma(0.8)

    assert calm_sigma == pytest.approx(0.03)
    assert high_sigma > calm_sigma


def test_decay_moves_state_toward_neutral_without_force_or_noise():
    slow = EmotionDynamicsEngine(DynamicsConfig(decay=0.1, sigma_base=0.0))
    fast = EmotionDynamicsEngine(DynamicsConfig(decay=0.5, sigma_base=0.0))
    slow_state = slow.initial_state(EmotionVector(0.8, 0.6))
    fast_state = fast.initial_state(EmotionVector(0.8, 0.6))

    slow_result = slow.step(slow_state, ZERO_FORCE, ZERO_FORCE)
    fast_result = fast.step(fast_state, ZERO_FORCE, ZERO_FORCE)

    assert abs(fast_result.next_emotion.valence) < abs(slow_result.next_emotion.valence)
    assert abs(fast_result.next_emotion.arousal) < abs(slow_result.next_emotion.arousal)


def test_invalid_force_shape_raises_error():
    engine = EmotionDynamicsEngine()
    state = engine.initial_state(EmotionVector(0.0, 0.0))

    with pytest.raises(ValueError):
        engine.step(state, np.array([1.0]), ZERO_FORCE)
