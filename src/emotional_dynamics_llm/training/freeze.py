from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from emotional_dynamics_llm.lora import TorchDynamicLoRALinear


@dataclass(frozen=True)
class TrainableParameterSummary:
    total_params: int
    trainable_params: int
    trainable_names: tuple[str, ...]


def freeze_except_lora_hypernetworks(model: nn.Module) -> TrainableParameterSummary:
    for parameter in model.parameters():
        parameter.requires_grad = False

    for module in model.modules():
        if isinstance(module, TorchDynamicLoRALinear):
            for parameter in module.hypernetwork.parameters():
                parameter.requires_grad = True

    return trainable_parameter_summary(model)


def trainable_parameter_summary(model: nn.Module) -> TrainableParameterSummary:
    total = 0
    trainable = 0
    names: list[str] = []
    for name, parameter in model.named_parameters():
        count = parameter.numel()
        total += count
        if parameter.requires_grad:
            trainable += count
            names.append(name)
    return TrainableParameterSummary(
        total_params=total,
        trainable_params=trainable,
        trainable_names=tuple(names),
    )


def trainable_parameters(model: nn.Module):
    return [parameter for parameter in model.parameters() if parameter.requires_grad]
