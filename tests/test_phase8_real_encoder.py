import numpy as np
import pytest
import torch

from emotional_dynamics_llm.data import VADatasetSample
from emotional_dynamics_llm.encoder import RealEmotionEncoder, SimpleTextTokenizer, trainable_parameter_names
from emotional_dynamics_llm.training import VAEmotionDataset, train_phase8_real_encoder
from emotional_dynamics_llm.types import EmotionVector


def _samples():
    return [
        VADatasetSample("joy", "unit", "train", "happy excited joy", ("joy",), 0.90, 0.60),
        VADatasetSample("calm", "unit", "train", "calm peaceful quiet", ("relief",), 0.55, -0.20),
        VADatasetSample("anger", "unit", "train", "angry urgent panic", ("anger",), -0.80, 0.80),
        VADatasetSample("sad", "unit", "train", "sad disappointed low", ("sadness",), -0.80, -0.40),
    ]


def test_simple_tokenizer_encodes_batch():
    tokenizer = SimpleTextTokenizer(["happy day", "sad night"], max_length=6)
    batch = tokenizer.encode_batch(["happy unknown"], device="cpu")

    assert batch.input_ids.shape == (1, 6)
    assert batch.attention_mask.shape == (1, 6)
    assert batch.attention_mask.sum().item() == 2


def test_real_emotion_encoder_forward_range_and_shape():
    tokenizer = SimpleTextTokenizer([sample.text for sample in _samples()])
    model = RealEmotionEncoder.from_simple_tokenizer(tokenizer, hidden_size=16)
    batch = tokenizer.encode_batch(["happy excited", "angry panic"])

    output = model(batch.input_ids, batch.attention_mask)

    assert output.shape == (2, 2)
    assert torch.all(output <= 1.0)
    assert torch.all(output >= -1.0)


def test_real_emotion_encoder_predict_and_encode():
    tokenizer = SimpleTextTokenizer([sample.text for sample in _samples()])
    model = RealEmotionEncoder.from_simple_tokenizer(tokenizer, hidden_size=16)

    predictions = model.predict(["happy excited", "sad low"], tokenizer=tokenizer)
    vector = model.encode("happy excited", tokenizer=tokenizer)

    assert predictions.shape == (2, 2)
    assert predictions.dtype == np.float32
    assert isinstance(vector, EmotionVector)
    assert -1.0 <= vector.valence <= 1.0
    assert -1.0 <= vector.arousal <= 1.0


def test_va_emotion_dataset_joins_context_with_text():
    sample = VADatasetSample(
        id="ctx",
        dataset="unit",
        split="train",
        text="target utterance",
        context=("previous utterance",),
        labels=("neutral",),
        valence=0.0,
        arousal=0.0,
    )
    dataset = VAEmotionDataset([sample])

    text, target = dataset[0]

    assert text == "previous utterance\ntarget utterance"
    assert target == (0.0, 0.0)


def test_phase8_training_smoke_reduces_loss():
    result = train_phase8_real_encoder(_samples(), steps=20, batch_size=4, hidden_size=24, seed=42)

    assert len(result.losses) == 20
    assert result.parameter_counts["trainable"] > 0
    assert result.losses[-1] < result.losses[0]


def test_huggingface_backend_missing_dependency_or_cache_is_explicit():
    try:
        model = RealEmotionEncoder.from_huggingface("distilbert-base-uncased", local_files_only=True)
    except RuntimeError as exc:
        assert "transformers" in str(exc) or "HuggingFace" in str(exc)
    except Exception as exc:
        message = str(exc)
        assert (
            "local_files_only" in message
            or "distilbert-base-uncased" in message
            or "cached files" in message
            or "offline mode" in message
        )
    else:
        names = trainable_parameter_names(model)
        assert any("regression_head" in name for name in names)
