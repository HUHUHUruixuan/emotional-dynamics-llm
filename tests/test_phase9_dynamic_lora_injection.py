import pytest
import torch
from torch import nn

from emotional_dynamics_llm.adapters import HFStyleMockCausalLM, inject_dynamic_lora
from emotional_dynamics_llm.lora import TorchDynamicLoRALinear
from emotional_dynamics_llm.training import freeze_except_lora_hypernetworks, trainable_parameters


def _model():
    return HFStyleMockCausalLM(vocab_size=32, hidden_size=16, num_layers=2, num_heads=4, max_position_embeddings=16)


def test_inject_dynamic_lora_replaces_hf_style_q_and_v_proj():
    model = _model()

    report = inject_dynamic_lora(model, target_modules=("q_proj", "v_proj"), rank=2, hidden_dim=8)

    assert report.replaced_modules == (
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.1.self_attn.q_proj",
        "model.layers.1.self_attn.v_proj",
    )
    for layer in model.model.layers:
        assert isinstance(layer.self_attn.q_proj, TorchDynamicLoRALinear)
        assert isinstance(layer.self_attn.v_proj, TorchDynamicLoRALinear)
        assert isinstance(layer.self_attn.k_proj, nn.Linear)
        assert isinstance(layer.self_attn.o_proj, nn.Linear)


def test_injected_model_forward_shape_and_emotion_changes_logits():
    torch.manual_seed(42)
    model = _model()
    inject_dynamic_lora(model, target_modules=("q_proj", "v_proj"), rank=2, hidden_dim=8, lora_alpha=8.0)
    input_ids = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]])
    emotion = torch.tensor([[0.8, 0.7], [-0.8, 0.7]])

    logits = model(input_ids, emotion=emotion).logits

    assert logits.shape == (2, 4, model.vocab_size)
    assert not torch.allclose(logits[0], logits[1])


def test_injected_base_weights_match_original_linear_weights():
    model = _model()
    original_q = model.model.layers[0].self_attn.q_proj
    original_weight = original_q.weight.detach().clone()
    original_bias = original_q.bias.detach().clone()

    inject_dynamic_lora(model, target_modules=("q_proj",), rank=2, hidden_dim=8)
    injected_q = model.model.layers[0].self_attn.q_proj

    torch.testing.assert_close(injected_q.base_weight, original_weight)
    torch.testing.assert_close(injected_q.base_bias, original_bias)


def test_freeze_except_lora_hypernetworks_after_injection():
    model = _model()
    inject_dynamic_lora(model, target_modules=("q_proj", "v_proj"), rank=2, hidden_dim=8)

    summary = freeze_except_lora_hypernetworks(model)

    assert summary.trainable_params > 0
    assert summary.trainable_params < summary.total_params
    assert all("hypernetwork" in name for name in summary.trainable_names)


def test_backward_updates_only_injected_hypernetworks_when_frozen():
    torch.manual_seed(123)
    model = _model()
    inject_dynamic_lora(model, target_modules=("q_proj", "v_proj"), rank=2, hidden_dim=8)
    freeze_except_lora_hypernetworks(model)
    optimizer = torch.optim.AdamW(trainable_parameters(model), lr=1e-3)
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    input_ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    target_ids = torch.tensor([[2, 3, 4, 5], [3, 2, 1, 0]])
    emotion = torch.tensor([[0.7, 0.6], [-0.7, 0.8]])

    loss = model.loss(input_ids, target_ids, emotion=emotion)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    assert torch.isfinite(loss)
    changed_trainable = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert "hypernetwork" in name
            assert param.grad is not None
            if not torch.allclose(before[name], param.detach()):
                changed_trainable += 1
        else:
            assert param.grad is None
            torch.testing.assert_close(before[name], param.detach())
    assert changed_trainable > 0


def test_inject_dynamic_lora_rejects_missing_or_non_linear_targets():
    model = _model()

    with pytest.raises(ValueError, match="No modules matched"):
        inject_dynamic_lora(model, target_modules=("missing_proj",), rank=2)
    with pytest.raises(TypeError, match="must be nn.Linear"):
        inject_dynamic_lora(model, target_modules=("self_attn",), rank=2)
