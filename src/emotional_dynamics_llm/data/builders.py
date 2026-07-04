from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from emotional_dynamics_llm.data.jsonl import write_jsonl
from emotional_dynamics_llm.data.mappings import DAILY_DIALOG_TO_VA, GO_EMOTIONS_TO_VA, labels_to_va
from emotional_dynamics_llm.data.schema import VADatasetSample

GO_EMOTIONS_LABELS = tuple(GO_EMOTIONS_TO_VA.keys())
DAILY_DIALOG_LABELS = tuple(DAILY_DIALOG_TO_VA.keys())
DAILY_DIALOG_ID_TO_LABEL = {
    0: "no_emotion",
    1: "anger",
    2: "disgust",
    3: "fear",
    4: "happiness",
    5: "sadness",
    6: "surprise",
}


def normalize_go_emotions_labels(raw_labels: Any) -> tuple[str, ...]:
    if raw_labels is None:
        raise ValueError("go_emotions labels missing.")
    if isinstance(raw_labels, str):
        return (raw_labels,)
    labels: list[str] = []
    for label in raw_labels:
        if isinstance(label, int):
            labels.append(GO_EMOTIONS_LABELS[label])
        else:
            labels.append(str(label))
    return tuple(labels)


def go_emotions_records_to_samples(records: Iterable[Mapping[str, Any]], split: str) -> list[VADatasetSample]:
    samples: list[VADatasetSample] = []
    for index, record in enumerate(records):
        text = str(record.get("text", "")).strip()
        if not text:
            continue
        labels = normalize_go_emotions_labels(record.get("labels", record.get("label")))
        valence, arousal = labels_to_va(labels, GO_EMOTIONS_TO_VA)
        original_id = record.get("id", record.get("idx", index))
        samples.append(
            VADatasetSample(
                id=f"go_emotions_{split}_{index:06d}",
                dataset="go_emotions",
                split=split,
                text=text,
                labels=labels,
                valence=valence,
                arousal=arousal,
                metadata={
                    "original_id": str(original_id),
                    "is_multilabel": len(labels) > 1,
                    "num_labels": len(labels),
                },
            )
        )
    return samples


def normalize_daily_dialog_label(raw_label: Any) -> str:
    if isinstance(raw_label, int):
        if raw_label not in DAILY_DIALOG_ID_TO_LABEL:
            raise ValueError(f"Unknown DailyDialog label id: {raw_label}")
        return DAILY_DIALOG_ID_TO_LABEL[raw_label]
    label = str(raw_label)
    if label in DAILY_DIALOG_TO_VA:
        return label
    raise ValueError(f"Unknown DailyDialog label: {label}")


def daily_dialog_records_to_samples(
    records: Iterable[Mapping[str, Any]],
    split: str,
    context_window: int = 1,
) -> list[VADatasetSample]:
    if context_window < 0:
        raise ValueError("context_window must be non-negative.")
    samples: list[VADatasetSample] = []
    for dialog_index, record in enumerate(records):
        dialog = list(record.get("dialog", record.get("utterances", [])))
        emotions = list(record.get("emotion", record.get("emotions", [])))
        if len(dialog) != len(emotions):
            raise ValueError("DailyDialog dialog and emotion lengths must match.")
        dialog_id = str(record.get("dialog_id", dialog_index))
        for utterance_index, utterance in enumerate(dialog):
            text = str(utterance).strip()
            if not text:
                continue
            label = normalize_daily_dialog_label(emotions[utterance_index])
            valence, arousal = labels_to_va((label,), DAILY_DIALOG_TO_VA)
            start = max(0, utterance_index - context_window)
            context = tuple(str(item).strip() for item in dialog[start:utterance_index] if str(item).strip())
            samples.append(
                VADatasetSample(
                    id=f"daily_dialog_{split}_{dialog_index:06d}_{utterance_index:03d}",
                    dataset="daily_dialog",
                    split=split,
                    text=text,
                    context=context,
                    labels=(label,),
                    valence=valence,
                    arousal=arousal,
                    task_type="contextual_text_to_va_regression",
                    metadata={
                        "dialog_id": dialog_id,
                        "utterance_index": utterance_index,
                        "context_window": context_window,
                        "is_multilabel": False,
                        "num_labels": 1,
                    },
                )
            )
    return samples


def write_split_samples(split_to_samples: Mapping[str, Sequence[VADatasetSample]], output_dir: Path | str, prefix: str) -> dict[str, int]:
    output_dir = Path(output_dir)
    counts: dict[str, int] = {}
    for split, samples in split_to_samples.items():
        counts[split] = write_jsonl(samples, output_dir / f"{prefix}.{split}.jsonl")
    return counts


def load_huggingface_dataset(name: str, config: str | None = None) -> Any:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install the optional 'datasets' package to download HuggingFace datasets.") from exc
    if config is None:
        return load_dataset(name)
    return load_dataset(name, config)
