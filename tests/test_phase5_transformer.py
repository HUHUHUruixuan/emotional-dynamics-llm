import torch

from emotional_dynamics_llm.text import (
    CharTokenizer,
    EmotionTransformerCharLM,
    build_phase4_samples,
    collate_emotion_text_batch,
)
from emotional_dynamics_llm.training import train_phase5_transformer_model


def _batch():
    samples = build_phase4_samples()
    tokenizer = CharTokenizer([f"用户：{sample.user_text} 助手：{sample.target_text}" for sample in samples])
    return tokenizer, collate_emotion_text_batch(samples[:4], tokenizer, max_length=48)


def test_transformer_forward_shape_and_backward():
    tokenizer, batch = _batch()
    model = EmotionTransformerCharLM(
        vocab_size=tokenizer.vocab_size,
        block_size=batch.input_ids.shape[1],
        n_layer=1,
        n_head=2,
        n_embd=32,
        rank=2,
        pad_id=tokenizer.pad_id,
    )

    logits = model(batch.input_ids, batch.emotion)
    loss = model.loss(batch.input_ids, batch.target_ids, batch.emotion)
    loss.backward()

    assert logits.shape == (*batch.input_ids.shape, tokenizer.vocab_size)
    assert torch.isfinite(loss)
    assert any(param.grad is not None for param in model.blocks[0].attn.q_proj.hypernetwork.parameters())


def test_transformer_emotion_changes_logits():
    tokenizer, batch = _batch()
    model = EmotionTransformerCharLM(
        vocab_size=tokenizer.vocab_size,
        block_size=batch.input_ids.shape[1],
        n_layer=1,
        n_head=2,
        n_embd=32,
        rank=2,
        pad_id=tokenizer.pad_id,
    )
    input_ids = batch.input_ids[:2]
    emotion = torch.tensor([[-0.8, 0.2], [0.7, 0.9]], dtype=torch.float32)
    input_ids[1] = input_ids[0]

    logits = model(input_ids, emotion)

    assert not torch.allclose(logits[0], logits[1])


def test_transformer_causal_mask_blocks_future_tokens():
    torch.manual_seed(42)
    tokenizer, batch = _batch()
    model = EmotionTransformerCharLM(
        vocab_size=tokenizer.vocab_size,
        block_size=batch.input_ids.shape[1],
        n_layer=1,
        n_head=2,
        n_embd=32,
        rank=2,
        pad_id=tokenizer.pad_id,
    )
    model.eval()
    original = batch.input_ids[:1].clone()
    changed = original.clone()
    changed[:, 8:] = tokenizer.eos_id
    emotion = batch.emotion[:1]

    with torch.no_grad():
        original_logits = model(original, emotion)[:, :8]
        changed_logits = model(changed, emotion)[:, :8]

    torch.testing.assert_close(original_logits, changed_logits, rtol=1e-5, atol=1e-5)


def test_phase5_training_smoke():
    _, _, losses = train_phase5_transformer_model(steps=3, seed=42)

    assert len(losses) == 3
    assert all(torch.isfinite(torch.tensor(loss)) for loss in losses)
