import torch

from emotional_dynamics_llm.lora import TorchDynamicLoRALinear
from emotional_dynamics_llm.text import CharTokenizer, EmotionTransformerCharLM, build_phase4_samples, collate_emotion_text_batch
from emotional_dynamics_llm.training import (
    freeze_except_lora_hypernetworks,
    train_phase6_frozen_lora_model,
    trainable_parameters,
)


def _model_and_batch():
    samples = build_phase4_samples()
    tokenizer = CharTokenizer([f"用户：{sample.user_text} 助手：{sample.target_text}" for sample in samples])
    batch = collate_emotion_text_batch(samples[:4], tokenizer, max_length=48)
    model = EmotionTransformerCharLM(
        vocab_size=tokenizer.vocab_size,
        block_size=batch.input_ids.shape[1],
        n_layer=1,
        n_head=2,
        n_embd=32,
        rank=2,
        pad_id=tokenizer.pad_id,
    )
    return model, batch


def test_freeze_except_lora_hypernetworks_only_enables_hypernetwork_params():
    model, _ = _model_and_batch()
    summary = freeze_except_lora_hypernetworks(model)

    assert summary.trainable_params > 0
    assert summary.trainable_params < summary.total_params
    assert all("hypernetwork" in name for name in summary.trainable_names)
    for module in model.modules():
        if isinstance(module, TorchDynamicLoRALinear):
            assert module.base_weight.requires_grad is False
            if module.base_bias is not None:
                assert module.base_bias.requires_grad is False


def test_optimizer_contains_only_trainable_parameters():
    model, _ = _model_and_batch()
    freeze_except_lora_hypernetworks(model)
    optimizer = torch.optim.AdamW(trainable_parameters(model), lr=1e-3)

    optimizer_ids = {id(param) for group in optimizer.param_groups for param in group["params"]}
    trainable_ids = {id(param) for param in model.parameters() if param.requires_grad}
    frozen_ids = {id(param) for param in model.parameters() if not param.requires_grad}

    assert optimizer_ids == trainable_ids
    assert optimizer_ids.isdisjoint(frozen_ids)


def test_backward_and_step_update_only_hypernetworks():
    model, batch = _model_and_batch()
    freeze_except_lora_hypernetworks(model)
    optimizer = torch.optim.AdamW(trainable_parameters(model), lr=1e-3)
    before = {name: param.detach().clone() for name, param in model.named_parameters()}

    loss = model.loss(batch.input_ids, batch.target_ids, batch.emotion)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    assert torch.isfinite(loss)
    changed_trainable = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None
            if not torch.allclose(before[name], param.detach()):
                changed_trainable += 1
        else:
            assert param.grad is None
            torch.testing.assert_close(before[name], param.detach())
    assert changed_trainable > 0


def test_phase6_training_smoke():
    _, _, losses, summary = train_phase6_frozen_lora_model(steps=3, seed=42)

    assert len(losses) == 3
    assert summary.trainable_params > 0
    assert all(torch.isfinite(torch.tensor(loss)) for loss in losses)
