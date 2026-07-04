from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from emotional_dynamics_llm.data.mappings import MAPPING_VERSION, VA_VERSION, validate_va, va_region


@dataclass(frozen=True)
class VADatasetSample:
    id: str
    dataset: str
    split: str
    text: str
    labels: tuple[str, ...]
    valence: float
    arousal: float
    context: tuple[str, ...] = ()
    language: str = "en"
    task_type: str = "text_to_va_regression"
    label_source: str = "original_dataset"
    va_version: str = VA_VERSION
    mapping_version: str = MAPPING_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("id must not be empty.")
        if not self.dataset:
            raise ValueError("dataset must not be empty.")
        if not self.split:
            raise ValueError("split must not be empty.")
        if not self.text.strip():
            raise ValueError("text must not be empty.")
        if not self.labels:
            raise ValueError("labels must not be empty.")
        validate_va(self.valence, self.arousal)

    @property
    def region(self) -> str:
        return va_region(self.valence, self.arousal)

    def to_json_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["context"] = list(self.context)
        data["labels"] = list(self.labels)
        data["va"] = {"v": self.valence, "a": self.arousal}
        data["va_region"] = self.region
        del data["valence"]
        del data["arousal"]
        return data

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> "VADatasetSample":
        va = data.get("va")
        if not isinstance(va, dict):
            raise ValueError("sample must contain va object.")
        return cls(
            id=str(data["id"]),
            dataset=str(data["dataset"]),
            split=str(data["split"]),
            text=str(data["text"]),
            labels=tuple(str(label) for label in data["labels"]),
            valence=float(va["v"]),
            arousal=float(va["a"]),
            context=tuple(str(item) for item in data.get("context", [])),
            language=str(data.get("language", "en")),
            task_type=str(data.get("task_type", "text_to_va_regression")),
            label_source=str(data.get("label_source", "original_dataset")),
            va_version=str(data.get("va_version", VA_VERSION)),
            mapping_version=str(data.get("mapping_version", MAPPING_VERSION)),
            metadata=dict(data.get("metadata", {})),
        )
