from __future__ import annotations

from collections.abc import Mapping, Sequence

VA_VERSION = "va_1.0"
MAPPING_VERSION = "expert_static_v1"

GO_EMOTIONS_TO_VA: dict[str, tuple[float, float]] = {
    "admiration": (0.75, 0.35),
    "amusement": (0.80, 0.55),
    "anger": (-0.80, 0.80),
    "annoyance": (-0.55, 0.45),
    "approval": (0.60, 0.25),
    "caring": (0.65, 0.10),
    "confusion": (-0.25, 0.35),
    "curiosity": (0.25, 0.45),
    "desire": (0.45, 0.55),
    "disappointment": (-0.65, -0.20),
    "disapproval": (-0.55, 0.30),
    "disgust": (-0.75, 0.50),
    "embarrassment": (-0.45, 0.45),
    "excitement": (0.85, 0.85),
    "fear": (-0.85, 0.85),
    "gratitude": (0.80, 0.20),
    "grief": (-0.90, -0.35),
    "joy": (0.90, 0.60),
    "love": (0.90, 0.35),
    "nervousness": (-0.45, 0.75),
    "optimism": (0.70, 0.40),
    "pride": (0.70, 0.45),
    "realization": (0.10, 0.35),
    "relief": (0.55, -0.20),
    "remorse": (-0.70, -0.10),
    "sadness": (-0.80, -0.40),
    "surprise": (0.10, 0.80),
    "neutral": (0.00, 0.00),
}

DAILY_DIALOG_TO_VA: dict[str, tuple[float, float]] = {
    "no_emotion": (0.00, 0.00),
    "anger": (-0.80, 0.80),
    "disgust": (-0.75, 0.50),
    "fear": (-0.85, 0.85),
    "happiness": (0.85, 0.55),
    "sadness": (-0.80, -0.40),
    "surprise": (0.10, 0.80),
}


def labels_to_va(labels: Sequence[str], mapping: Mapping[str, tuple[float, float]]) -> tuple[float, float]:
    if not labels:
        raise ValueError("labels must not be empty.")
    values: list[tuple[float, float]] = []
    for label in labels:
        if label not in mapping:
            raise KeyError(f"Unknown emotion label: {label}")
        values.append(mapping[label])
    valence = sum(value[0] for value in values) / len(values)
    arousal = sum(value[1] for value in values) / len(values)
    return round(valence, 4), round(arousal, 4)


def validate_va(valence: float, arousal: float) -> None:
    if not -1.0 <= valence <= 1.0:
        raise ValueError(f"Valence out of range: {valence}")
    if not -1.0 <= arousal <= 1.0:
        raise ValueError(f"Arousal out of range: {arousal}")


def va_region(valence: float, arousal: float, neutral_eps: float = 0.10) -> str:
    validate_va(valence, arousal)
    if abs(valence) <= neutral_eps and abs(arousal) <= neutral_eps:
        return "neutral"
    if valence >= 0.0 and arousal >= 0.0:
        return "Q1_positive_high_arousal"
    if valence < 0.0 and arousal >= 0.0:
        return "Q2_negative_high_arousal"
    if valence < 0.0 and arousal < 0.0:
        return "Q3_negative_low_arousal"
    return "Q4_positive_low_arousal"
