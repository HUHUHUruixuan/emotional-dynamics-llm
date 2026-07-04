import pytest

from emotional_dynamics_llm.data import (
    DAILY_DIALOG_TO_VA,
    GO_EMOTIONS_TO_VA,
    VADatasetSample,
    compute_va_dataset_stats,
    daily_dialog_records_to_samples,
    go_emotions_records_to_samples,
    labels_to_va,
    read_va_samples,
    va_region,
    validate_jsonl_file,
    write_jsonl,
)


def test_go_emotions_mapping_covers_expected_labels():
    expected = {
        "admiration",
        "amusement",
        "anger",
        "annoyance",
        "approval",
        "caring",
        "confusion",
        "curiosity",
        "desire",
        "disappointment",
        "disapproval",
        "disgust",
        "embarrassment",
        "excitement",
        "fear",
        "gratitude",
        "grief",
        "joy",
        "love",
        "nervousness",
        "optimism",
        "pride",
        "realization",
        "relief",
        "remorse",
        "sadness",
        "surprise",
        "neutral",
    }

    assert set(GO_EMOTIONS_TO_VA) == expected
    for valence, arousal in GO_EMOTIONS_TO_VA.values():
        assert -1.0 <= valence <= 1.0
        assert -1.0 <= arousal <= 1.0


def test_daily_dialog_mapping_covers_expected_labels():
    assert set(DAILY_DIALOG_TO_VA) == {
        "no_emotion",
        "anger",
        "disgust",
        "fear",
        "happiness",
        "sadness",
        "surprise",
    }
    assert DAILY_DIALOG_TO_VA["no_emotion"] == (0.0, 0.0)


def test_labels_to_va_averages_multilabel_coordinates():
    valence, arousal = labels_to_va(("joy", "sadness"), GO_EMOTIONS_TO_VA)

    assert valence == pytest.approx(0.05)
    assert arousal == pytest.approx(0.10)


def test_va_region_separates_neutral_and_quadrants():
    assert va_region(0.0, 0.0) == "neutral"
    assert va_region(0.8, 0.7) == "Q1_positive_high_arousal"
    assert va_region(-0.8, 0.7) == "Q2_negative_high_arousal"
    assert va_region(-0.8, -0.7) == "Q3_negative_low_arousal"
    assert va_region(0.8, -0.7) == "Q4_positive_low_arousal"


def test_go_emotions_records_to_samples_handles_multilabel():
    samples = go_emotions_records_to_samples(
        [
            {"id": "a", "text": "I am excited and happy.", "labels": ["excitement", "joy"]},
            {"id": "b", "text": "   ", "labels": ["neutral"]},
        ],
        split="train",
    )

    assert len(samples) == 1
    assert samples[0].dataset == "go_emotions"
    assert samples[0].split == "train"
    assert samples[0].labels == ("excitement", "joy")
    assert samples[0].metadata["is_multilabel"] is True
    assert samples[0].valence == pytest.approx(0.875)
    assert samples[0].arousal == pytest.approx(0.725)


def test_daily_dialog_records_to_samples_preserves_context():
    samples = daily_dialog_records_to_samples(
        [
            {
                "dialog_id": "d1",
                "dialog": ["Hello.", "I am afraid.", "It will be okay."],
                "emotion": [0, 3, 4],
            }
        ],
        split="validation",
        context_window=1,
    )

    assert len(samples) == 3
    assert samples[1].text == "I am afraid."
    assert samples[1].context == ("Hello.",)
    assert samples[1].labels == ("fear",)
    assert samples[1].metadata["dialog_id"] == "d1"
    assert samples[1].metadata["utterance_index"] == 1


def test_jsonl_round_trip_and_validation(tmp_path):
    sample = VADatasetSample(
        id="sample_1",
        dataset="unit",
        split="test",
        text="I feel calm.",
        labels=("relief",),
        valence=0.55,
        arousal=-0.20,
    )
    path = tmp_path / "samples.jsonl"

    count = write_jsonl([sample], path)
    loaded = read_va_samples(path)

    assert count == 1
    assert validate_jsonl_file(path) == 1
    assert loaded == [sample]


def test_dataset_stats_counts_labels_regions_and_dataset():
    samples = go_emotions_records_to_samples(
        [
            {"text": "Great work.", "labels": ["admiration"]},
            {"text": "I am angry.", "labels": ["anger"]},
            {"text": "Nothing happened.", "labels": ["neutral"]},
        ],
        split="test",
    )

    stats = compute_va_dataset_stats(samples)

    assert stats.count == 3
    assert stats.label_counts["admiration"] == 1
    assert stats.label_counts["anger"] == 1
    assert stats.region_counts["neutral"] == 1
    assert stats.dataset_counts["go_emotions"] == 3
