import numpy as np

from emotional_dynamics_llm.dynamics.noise import AR1Noise


def test_ar1_noise_is_reproducible_with_seed():
    previous = np.array([0.0, 0.0], dtype=np.float64)
    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)

    noise_a = AR1Noise(rho=0.85, rng=rng_a).next(previous)
    noise_b = AR1Noise(rho=0.85, rng=rng_b).next(previous)

    assert np.allclose(noise_a, noise_b)


def test_ar1_noise_preserves_shape():
    previous = np.array([0.2, -0.1], dtype=np.float64)
    rng = np.random.default_rng(123)

    noise = AR1Noise(rho=0.85, rng=rng).next(previous)

    assert noise.shape == (2,)
