import torch

from emotional_dynamics_llm.adapters import (
    DEFAULT_TINY_LLAMA_MODEL,
    dynamic_lora_hypernetwork_state_dict,
    load_dynamic_lora_checkpoint,
    load_hf_causal_lm_with_dynamic_lora,
)
from emotional_dynamics_llm.training import make_hf_synthetic_emotion_batch, train_phase10_hf_dynamic_lora


def test_make_hf_synthetic_emotion_batch_shapes():
    batch = make_hf_synthetic_emotion_batch(vocab_size=128, batch_size=8, seq_len=12)

    assert batch.input_ids.shape == (8, 12)
    assert batch.labels.shape == (8, 12)
    assert batch.emotion.shape == (8, 2)
    assert torch.all(batch.input_ids >= 0)
    assert torch.all(batch.input_ids < 128)


def test_phase10_training_smoke_and_checkpoint(tmp_path):
    checkpoint = tmp_path / "adapter.pt"

    result = train_phase10_hf_dynamic_lora(
        steps=2,
        batch_size=4,
        seq_len=6,
        rank=2,
        hidden_dim=8,
        local_files_only=True,
        checkpoint_path=checkpoint,
    )

    assert len(result.losses) == 2
    assert all(torch.isfinite(torch.tensor(loss)) for loss in result.losses)
    assert result.trainable_summary.trainable_params > 0
    assert all("hypernetwork" in name for name in result.trainable_summary.trainable_names)
    assert checkpoint.exists()
    assert checkpoint.with_suffix(".metadata.json").exists()
    state = dynamic_lora_hypernetwork_state_dict(result.model)
    assert state
    assert all("hypernetwork" in name for name in state)


def test_dynamic_lora_checkpoint_round_trip(tmp_path):
    checkpoint = tmp_path / "adapter.pt"
    trained = train_phase10_hf_dynamic_lora(
        steps=1,
        batch_size=4,
        seq_len=6,
        rank=2,
        hidden_dim=8,
        local_files_only=True,
        checkpoint_path=checkpoint,
    )
    loaded = load_hf_causal_lm_with_dynamic_lora(
        model_name=DEFAULT_TINY_LLAMA_MODEL,
        rank=2,
        hidden_dim=8,
        local_files_only=True,
        load_tokenizer=False,
    )

    metadata = load_dynamic_lora_checkpoint(loaded.model, checkpoint)

    assert metadata["model_name"] == DEFAULT_TINY_LLAMA_MODEL
    trained_state = dynamic_lora_hypernetwork_state_dict(trained.model)
    loaded_state = dynamic_lora_hypernetwork_state_dict(loaded.model)
    assert trained_state.keys() == loaded_state.keys()
    for name in trained_state:
        torch.testing.assert_close(trained_state[name], loaded_state[name])
