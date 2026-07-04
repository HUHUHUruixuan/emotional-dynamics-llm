import torch

from emotional_dynamics_llm.text import (
    CharTokenizer,
    EmotionConditionedCharLM,
    build_phase4_samples,
    collate_emotion_text_batch,
)
from emotional_dynamics_llm.training import train_phase4_text_model


def test_phase4_samples_are_balanced():
    samples = build_phase4_samples()
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample.quadrant] = counts.get(sample.quadrant, 0) + 1

    assert len(samples) == 24
    assert set(counts.values()) == {6}


def test_char_tokenizer_round_trip():
    tokenizer = CharTokenizer(["用户：你好 助手：没关系"])
    text = "用户：你好"

    ids = tokenizer.encode(text, add_bos=True, add_eos=True)

    assert tokenizer.decode(ids) == text


def test_collate_emotion_text_batch_shapes():
    samples = build_phase4_samples()
    tokenizer = CharTokenizer([f"用户：{sample.user_text} 助手：{sample.target_text}" for sample in samples])

    batch = collate_emotion_text_batch(samples[:3], tokenizer)

    assert batch.input_ids.shape == batch.target_ids.shape
    assert batch.emotion.shape == (3, 2)


def test_emotion_conditioned_char_lm_forward_shapes():
    samples = build_phase4_samples()
    tokenizer = CharTokenizer([f"用户：{sample.user_text} 助手：{sample.target_text}" for sample in samples])
    batch = collate_emotion_text_batch(samples[:4], tokenizer)
    model = EmotionConditionedCharLM(vocab_size=tokenizer.vocab_size, hidden_dim=16, embedding_dim=12, emotion_dim=6, rank=2)

    logits = model(batch.input_ids, batch.emotion)
    loss = model.loss(batch.input_ids, batch.target_ids, batch.emotion)
    loss.backward()

    assert logits.shape == (*batch.input_ids.shape, tokenizer.vocab_size)
    assert torch.isfinite(loss)
    assert any(param.grad is not None for param in model.output_layer.hypernetwork.parameters())


def test_phase4_training_smoke():
    _, _, losses = train_phase4_text_model(steps=3, seed=42)

    assert len(losses) == 3
    assert all(torch.isfinite(torch.tensor(loss)) for loss in losses)
