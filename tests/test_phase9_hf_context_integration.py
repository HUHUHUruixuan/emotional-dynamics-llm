import torch

from emotional_dynamics_llm.adapters import (
    ContextAwareDynamicLoRALinear,
    HFStyleMockCausalLM,
    dynamic_lora_emotion,
    forward_hf_with_emotion,
    inject_dynamic_lora,
    load_hf_causal_lm_with_dynamic_lora,
)
from emotional_dynamics_llm.lora import TorchDynamicLoRALinear


def _model():
    return HFStyleMockCausalLM(vocab_size=32, hidden_size=16, num_layers=1, num_heads=4, max_position_embeddings=16)


def test_context_aware_injection_replaces_targets_with_context_layers():
    model = _model()

    report = inject_dynamic_lora(model, target_modules=("q_proj", "v_proj"), rank=2, hidden_dim=8, use_context=True)

    assert report.replaced_modules == (
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.v_proj",
    )
    assert isinstance(model.model.layers[0].self_attn.q_proj, ContextAwareDynamicLoRALinear)
    assert isinstance(model.model.layers[0].self_attn.q_proj, TorchDynamicLoRALinear)


def test_context_aware_layer_without_context_matches_base_linear():
    torch.manual_seed(42)
    model = _model()
    input_ids = torch.tensor([[1, 2, 3, 4]])
    baseline = model(input_ids).logits.detach()

    inject_dynamic_lora(model, target_modules=("q_proj", "v_proj"), rank=2, hidden_dim=8, use_context=True)
    no_context = model(input_ids).logits.detach()

    torch.testing.assert_close(no_context, baseline)


def test_context_aware_forward_uses_emotion_without_changing_model_signature():
    torch.manual_seed(42)
    model = _model()
    inject_dynamic_lora(model, target_modules=("q_proj", "v_proj"), rank=2, hidden_dim=8, lora_alpha=8.0, use_context=True)
    input_ids = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]])
    emotion = torch.tensor([[0.8, 0.7], [-0.8, 0.7]])

    with dynamic_lora_emotion(emotion):
        logits = model(input_ids).logits

    assert logits.shape == (2, 4, model.vocab_size)
    assert not torch.allclose(logits[0], logits[1])


def test_forward_hf_with_emotion_wraps_context():
    torch.manual_seed(123)
    model = _model()
    inject_dynamic_lora(model, target_modules=("q_proj", "v_proj"), rank=2, hidden_dim=8, lora_alpha=8.0, use_context=True)
    input_ids = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]])
    emotion = torch.tensor([[0.7, 0.6], [-0.7, 0.8]])

    wrapped = forward_hf_with_emotion(model, emotion, input_ids=input_ids).logits
    with dynamic_lora_emotion(emotion):
        direct = model(input_ids).logits

    torch.testing.assert_close(wrapped, direct)


def test_load_hf_integration_failure_is_explicit_without_optional_assets():
    try:
        load_hf_causal_lm_with_dynamic_lora(local_files_only=True, load_tokenizer=False)
    except RuntimeError as exc:
        assert "transformers" in str(exc)
    except Exception as exc:
        message = str(exc)
        assert (
            "local_files_only" in message
            or "tiny-random-LlamaForCausalLM" in message
            or "cached files" in message
            or "offline mode" in message
        )
