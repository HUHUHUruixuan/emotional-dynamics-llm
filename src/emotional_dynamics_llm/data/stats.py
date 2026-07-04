from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from emotional_dynamics_llm.data.schema import VADatasetSample


@dataclass(frozen=True)
class VADatasetStats:
    count: int
    label_counts: dict[str, int]
    region_counts: dict[str, int]
    dataset_counts: dict[str, int]
    valence_mean: float
    arousal_mean: float


def compute_va_dataset_stats(samples: list[VADatasetSample]) -> VADatasetStats:
    if not samples:
        return VADatasetStats(
            count=0,
            label_counts={},
            region_counts={},
            dataset_counts={},
            valence_mean=0.0,
            arousal_mean=0.0,
        )
    label_counts: Counter[str] = Counter()
    region_counts: Counter[str] = Counter()
    dataset_counts: Counter[str] = Counter()
    valence_sum = 0.0
    arousal_sum = 0.0
    for sample in samples:
        label_counts.update(sample.labels)
        region_counts.update((sample.region,))
        dataset_counts.update((sample.dataset,))
        valence_sum += sample.valence
        arousal_sum += sample.arousal
    return VADatasetStats(
        count=len(samples),
        label_counts=dict(label_counts),
        region_counts=dict(region_counts),
        dataset_counts=dict(dataset_counts),
        valence_mean=round(valence_sum / len(samples), 4),
        arousal_mean=round(arousal_sum / len(samples), 4),
    )
