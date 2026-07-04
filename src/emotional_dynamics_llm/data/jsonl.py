from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from emotional_dynamics_llm.data.schema import VADatasetSample


def write_jsonl(samples: Iterable[VADatasetSample], path: Path | str) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.to_json_dict(), ensure_ascii=False, sort_keys=True))
            handle.write("\n")
            count += 1
    return count


def read_jsonl(path: Path | str) -> Iterator[dict[str, Any]]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc


def read_va_samples(path: Path | str) -> list[VADatasetSample]:
    return [VADatasetSample.from_json_dict(item) for item in read_jsonl(path)]


def validate_jsonl_file(path: Path | str) -> int:
    count = 0
    for item in read_jsonl(path):
        VADatasetSample.from_json_dict(item)
        count += 1
    return count
