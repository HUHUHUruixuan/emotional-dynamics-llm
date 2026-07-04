import pytest
import torch

from emotional_dynamics_llm.lora import TorchDynamicLoRALinear, TorchHypernetworkLoRA
from emotional_dynamics_llm.training import make_toy_batch, train_toy_style_model


def test_torch_hypernetwork_lora_shapes():
    hyper = TorchHypernetworkLoRA(input_dim=6, output_dim=4, rank=3, hidden_dim=8)
    emotion = torch.randn(5, 2)

    weights = hyper(emotion)

    assert weights.A.shape == (5, 3, 6)
    assert weights.B.shape == (5, 4, 3)
    assert torch.isfinite(weights.A).all()
    assert torch.isfinite(weights.B).all()


def test_torch_dynamic_lora_forward_and_frozen_base():
    model = TorchDynamicLoRALinear(input_dim=6, output_dim=4, rank=3, hidden_dim=8)
    x = torch.randn(5, 6)
    emotion = torch.randn(5, 2)

    output = model(x, emotion)
    loss = output.square().mean()
    loss.backward()

    assert output.shape == (5, 4)
    assert model.base_weight.requires_grad is False
    assert model.base_weight.grad is None
    assert any(param.grad is not None for param in model.hypernetwork.parameters())


def test_torch_lora_emotion_changes_output():
    torch.manual_seed(42)
    model = TorchDynamicLoRALinear(input_dim=6, output_dim=4, rank=3, hidden_dim=8, lora_alpha=3.0)
    x = torch.ones(2, 6)
    emotion = torch.tensor([[-0.8, 0.2], [0.7, 0.9]])

    output = model(x, emotion)

    assert not torch.allclose(output[0], output[1])


def test_torch_dynamic_lora_supports_3d_sequence_input():
    model = TorchDynamicLoRALinear(input_dim=6, output_dim=4, rank=3, hidden_dim=8)
    x = torch.randn(2, 5, 6)
    emotion = torch.randn(2, 2)

    output = model(x, emotion)

    assert output.shape == (2, 5, 4)
    assert torch.isfinite(output).all()


def test_torch_dynamic_lora_3d_emotion_changes_output():
    torch.manual_seed(42)
    model = TorchDynamicLoRALinear(input_dim=6, output_dim=4, rank=3, hidden_dim=8, lora_alpha=3.0)
    x = torch.ones(2, 5, 6)
    emotion = torch.tensor([[-0.8, 0.2], [0.7, 0.9]])

    output = model(x, emotion)

    assert not torch.allclose(output[0], output[1])


def test_torch_dynamic_lora_3d_matches_tokenwise_2d_calls():
    torch.manual_seed(123)
    model = TorchDynamicLoRALinear(input_dim=6, output_dim=4, rank=3, hidden_dim=8, lora_alpha=2.0)
    x = torch.randn(2, 5, 6)
    emotion = torch.tensor([[-0.3, 0.7], [0.6, -0.2]])

    sequence_output = model(x, emotion)
    token_outputs = []
    for token_index in range(x.shape[1]):
        token_outputs.append(model(x[:, token_index, :], emotion).unsqueeze(1))
    tokenwise_output = torch.cat(token_outputs, dim=1)

    torch.testing.assert_close(sequence_output, tokenwise_output, rtol=1e-5, atol=1e-6)


def test_torch_dynamic_lora_rejects_invalid_shapes():
    model = TorchDynamicLoRALinear(input_dim=6, output_dim=4, rank=3, hidden_dim=8)

    with pytest.raises(ValueError, match="x must have shape"):
        model(torch.randn(2, 3, 4, 6), torch.randn(2, 2))
    with pytest.raises(ValueError, match="emotion must have shape"):
        model(torch.randn(2, 5, 6), torch.randn(2, 1, 2))
    with pytest.raises(ValueError, match="batch sizes"):
        model(torch.randn(2, 5, 6), torch.randn(3, 2))
    with pytest.raises(ValueError, match="last dimension"):
        model(torch.randn(2, 5, 7), torch.randn(2, 2))


def test_toy_batch_shapes():
    batch = make_toy_batch(batch_size=7, input_dim=6, output_dim=4)

    assert batch.x.shape == (7, 6)
    assert batch.emotion.shape == (7, 2)
    assert batch.target.shape == (7, 4)


def test_toy_training_smoke_keeps_loss_finite():
    _, losses = train_toy_style_model(
        steps=5,
        batch_size=8,
        input_dim=6,
        output_dim=4,
        rank=2,
        hidden_dim=8,
        lr=1e-3,
        seed=42,
    )

    assert len(losses) == 5
    assert all(torch.isfinite(torch.tensor(loss)) for loss in losses)
