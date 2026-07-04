from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from collections.abc import Iterator

from torch import Tensor

_CURRENT_EMOTION: ContextVar[Tensor | None] = ContextVar("dynamic_lora_emotion", default=None)


@contextmanager
def dynamic_lora_emotion(emotion: Tensor) -> Iterator[None]:
    if emotion.ndim != 2 or emotion.shape[-1] != 2:
        raise ValueError("emotion must have shape [batch, 2].")
    token = _CURRENT_EMOTION.set(emotion)
    try:
        yield
    finally:
        _CURRENT_EMOTION.reset(token)


def current_dynamic_lora_emotion() -> Tensor | None:
    return _CURRENT_EMOTION.get()
