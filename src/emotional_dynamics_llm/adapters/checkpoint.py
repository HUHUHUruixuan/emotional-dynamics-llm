from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from emotional_dynamics_llm.lora import TorchDynamicLoRALinear


def dynamic_lora_hypernetwork_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if "hypernetwork" in name
    }


def load_dynamic_lora_hypernetwork_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    current = dict(model.named_parameters())
    missing = [name for name in state_dict if name not in current]
    if missing:
        raise KeyError(f"Checkpoint contains unknown parameters: {missing}")
    for name, value in state_dict.items():
        if "hypernetwork" not in name:
            raise ValueError(f"Only hypernetwork parameters can be loaded, got: {name}")
        current[name].data.copy_(value.to(device=current[name].device, dtype=current[name].dtype))


def save_dynamic_lora_checkpoint(
    model: nn.Module,
    path: Path | str,
    metadata: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "metadata": metadata or {},
            "state_dict": dynamic_lora_hypernetwork_state_dict(model),
        },
        path,
    )


def load_dynamic_lora_checkpoint(model: nn.Module, path: Path | str) -> dict[str, Any]:
    checkpoint = torch.load(Path(path), map_location="cpu")
    load_dynamic_lora_hypernetwork_state_dict(model, checkpoint["state_dict"])
    return dict(checkpoint.get("metadata", {}))


def dynamic_lora_module_names(model: nn.Module) -> tuple[str, ...]:
    return tuple(name for name, module in model.named_modules() if isinstance(module, TorchDynamicLoRALinear))


def save_dynamic_lora_metadata(metadata: dict[str, Any], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
