from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from emotional_dynamics_llm.adapters.emotion_context import current_dynamic_lora_emotion
from emotional_dynamics_llm.lora import TorchDynamicLoRALinear


@dataclass(frozen=True)
class DynamicLoRAInjectionReport:
    replaced_modules: tuple[str, ...]
    total_params: int
    trainable_params: int


class ContextAwareDynamicLoRALinear(TorchDynamicLoRALinear):
    def forward(self, x: Tensor, emotion: Tensor | None = None) -> Tensor:
        if emotion is None:
            emotion = current_dynamic_lora_emotion()
        if emotion is None:
            return torch.nn.functional.linear(
                x,
                self.base_weight.to(dtype=x.dtype, device=x.device),
                None if self.base_bias is None else self.base_bias.to(dtype=x.dtype, device=x.device),
            )
        return super().forward(x, emotion.to(dtype=x.dtype, device=x.device))


def inject_dynamic_lora(
    model: nn.Module,
    target_modules: Iterable[str] = ("q_proj", "v_proj"),
    rank: int = 4,
    hidden_dim: int | None = None,
    lora_alpha: float | None = None,
    use_context: bool = False,
) -> DynamicLoRAInjectionReport:
    targets = tuple(target_modules)
    if not targets:
        raise ValueError("target_modules must not be empty.")
    replaced: list[str] = []
    for module_name, module in list(model.named_modules()):
        if not module_name:
            continue
        leaf_name = module_name.rsplit(".", 1)[-1]
        if leaf_name not in targets:
            continue
        if isinstance(module, TorchDynamicLoRALinear):
            continue
        if not isinstance(module, nn.Linear):
            raise TypeError(f"Target module {module_name} must be nn.Linear, got {type(module).__name__}.")
        parent, child_name = _parent_module(model, module_name)
        layer_cls = ContextAwareDynamicLoRALinear if use_context else TorchDynamicLoRALinear
        replacement = layer_cls(
            input_dim=module.in_features,
            output_dim=module.out_features,
            rank=rank,
            hidden_dim=hidden_dim or module.in_features,
            lora_alpha=float(lora_alpha if lora_alpha is not None else rank),
            base_weight=module.weight.detach(),
            base_bias=None if module.bias is None else module.bias.detach(),
        )
        replacement.to(device=module.weight.device, dtype=module.weight.dtype)
        setattr(parent, child_name, replacement)
        replaced.append(module_name)
    if not replaced:
        raise ValueError(f"No modules matched targets: {targets}")
    counts = _parameter_counts(model)
    return DynamicLoRAInjectionReport(
        replaced_modules=tuple(replaced),
        total_params=counts["total"],
        trainable_params=counts["trainable"],
    )


def _parent_module(model: nn.Module, module_name: str) -> tuple[nn.Module, str]:
    parts = module_name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _parameter_counts(model: nn.Module) -> dict[str, int]:
    total = 0
    trainable = 0
    for parameter in model.parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
    return {"total": total, "trainable": trainable}
