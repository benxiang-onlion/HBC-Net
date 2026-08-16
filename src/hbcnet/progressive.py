"""Progressive branch activation and optimizer rebuilding."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import torch
from torch import nn


@dataclass(frozen=True, slots=True)
class ProgressiveStage:
    name: str
    start_epoch: int
    end_epoch: int
    learning_rate: float
    active_branches: tuple[str, ...]

    def contains(self, epoch: int) -> bool:
        return self.start_epoch <= epoch <= self.end_epoch

    @property
    def branch_weights(self) -> dict[str, float]:
        active = set(self.active_branches)
        return {
            "foreground": float("foreground" in active),
            "group": float("group" in active),
            "leaf": float("leaf" in active),
        }


DEFAULT_PROGRESSIVE_ENV = (
    "root:10:3e-4;group:40:2e-4;inner:50:1e-4;joint:1000:5e-5"
)


def manuscript_schedule() -> tuple[ProgressiveStage, ...]:
    """Return the one-indexed TotalSegmentator-v2 schedule in the paper."""

    return (
        ProgressiveStage(
            "foreground",
            1,
            10,
            3e-4,
            ("foreground",),
        ),
        ProgressiveStage(
            "group",
            11,
            40,
            2e-4,
            ("foreground", "group"),
        ),
        ProgressiveStage(
            "leaf",
            41,
            50,
            1e-4,
            ("foreground", "group", "leaf"),
        ),
        ProgressiveStage(
            "joint",
            51,
            1000,
            5e-5,
            ("foreground", "group", "leaf"),
        ),
    )


def parse_progressive_schedule(specification: str) -> tuple[ProgressiveStage, ...]:
    """Parse cumulative stage end epochs from the trainer environment syntax."""

    aliases = {
        "root": "foreground",
        "foreground": "foreground",
        "group": "group",
        "inner": "leaf",
        "leaf": "leaf",
        "joint": "joint",
    }
    active = {
        "foreground": ("foreground",),
        "group": ("foreground", "group"),
        "leaf": ("foreground", "group", "leaf"),
        "joint": ("foreground", "group", "leaf"),
    }
    items = [item.strip() for item in specification.split(";") if item.strip()]
    if not items:
        raise ValueError("The progressive schedule cannot be empty")
    stages: list[ProgressiveStage] = []
    previous_end = 0
    seen_names: set[str] = set()
    for item in items:
        try:
            raw_name, end_epoch_text, learning_rate_text = item.split(":")
        except ValueError as error:
            raise ValueError(
                f"Invalid schedule item {item!r}; expected name:end_epoch:lr"
            ) from error
        if raw_name not in aliases:
            raise ValueError(f"Unknown progressive stage {raw_name!r}")
        name = aliases[raw_name]
        if name in seen_names:
            raise ValueError(f"Duplicate progressive stage {name!r}")
        end_epoch = int(end_epoch_text)
        learning_rate = float(learning_rate_text)
        if end_epoch <= previous_end:
            raise ValueError("Stage end epochs must be strictly increasing")
        if learning_rate <= 0:
            raise ValueError("Learning rates must be positive")
        stages.append(
            ProgressiveStage(
                name=name,
                start_epoch=previous_end + 1,
                end_epoch=end_epoch,
                learning_rate=learning_rate,
                active_branches=active[name],
            )
        )
        previous_end = end_epoch
        seen_names.add(name)
    expected_order = ["foreground", "group", "leaf", "joint"]
    if [stage.name for stage in stages] != expected_order:
        raise ValueError(
            f"Expected stage order {expected_order}; got {[stage.name for stage in stages]}"
        )
    return tuple(stages)


def schedule_from_environment(
    environment: Mapping[str, str] | None = None,
) -> tuple[ProgressiveStage, ...]:
    environment = os.environ if environment is None else environment
    enabled = environment.get("HBC_PROGRESSIVE_TRAINING", "1").strip().lower()
    if enabled not in {"1", "true", "yes", "on"}:
        raise ValueError("The paper configuration requires progressive training")
    specification = environment.get(
        "HBC_PROGRESSIVE_SCHEDULE",
        DEFAULT_PROGRESSIVE_ENV,
    )
    return parse_progressive_schedule(specification)


def stage_for_epoch(
    epoch: int,
    schedule: Sequence[ProgressiveStage] | None = None,
) -> ProgressiveStage:
    if epoch < 1:
        raise ValueError("Epochs are one-indexed")
    schedule = manuscript_schedule() if schedule is None else tuple(schedule)
    for stage in schedule:
        if stage.contains(epoch):
            return stage
    raise ValueError(f"Epoch {epoch} is outside the configured schedule")


def _set_trainable(module: nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = enabled


def apply_stage_trainability(model: nn.Module, stage: ProgressiveStage) -> None:
    """Apply the manuscript's hierarchy-aligned parameter freezing contract."""

    required_names = (
        "encoder",
        "foreground_decoder",
        "foreground_head",
        "group_modulations",
        "group_decoder",
        "group_head",
        "leaf_modulations",
        "leaf_decoder",
        "leaf_head",
    )
    missing = [name for name in required_names if not hasattr(model, name)]
    if missing:
        raise AttributeError(f"Model lacks progressive modules: {missing}")

    for name in required_names:
        _set_trainable(getattr(model, name), False)
    for name in ("encoder", "foreground_decoder", "foreground_head"):
        _set_trainable(getattr(model, name), True)
    if "group" in stage.active_branches:
        for name in ("group_modulations", "group_decoder", "group_head"):
            _set_trainable(getattr(model, name), True)
    if "leaf" in stage.active_branches:
        for name in ("leaf_modulations", "leaf_decoder", "leaf_head"):
            _set_trainable(getattr(model, name), True)


def trainable_parameters(model: nn.Module) -> Iterable[nn.Parameter]:
    return (parameter for parameter in model.parameters() if parameter.requires_grad)


def build_adamw_for_stage(
    model: nn.Module,
    stage: ProgressiveStage,
    *,
    weight_decay: float = 3e-5,
    **optimizer_kwargs: object,
) -> torch.optim.AdamW:
    """Rebuild AdamW at a stage boundary, intentionally resetting moments."""

    apply_stage_trainability(model, stage)
    parameters = list(trainable_parameters(model))
    if not parameters:
        raise ValueError(f"No trainable parameters for stage {stage.name}")
    return torch.optim.AdamW(
        parameters,
        lr=stage.learning_rate,
        weight_decay=weight_decay,
        **optimizer_kwargs,
    )


def clip_gradients(model: nn.Module, *, max_norm: float = 5.0) -> torch.Tensor:
    return torch.nn.utils.clip_grad_norm_(
        list(trainable_parameters(model)),
        max_norm=max_norm,
    )


class ProgressiveOptimizerController:
    """Small helper that rebuilds AdamW exactly when the active stage changes."""

    def __init__(
        self,
        model: nn.Module,
        *,
        schedule: Sequence[ProgressiveStage] | None = None,
        weight_decay: float = 3e-5,
        optimizer_kwargs: Mapping[str, object] | None = None,
    ) -> None:
        self.model = model
        self.schedule = tuple(schedule or manuscript_schedule())
        self.weight_decay = weight_decay
        self.optimizer_kwargs = dict(optimizer_kwargs or {})
        self.current_stage: ProgressiveStage | None = None
        self.optimizer: torch.optim.AdamW | None = None

    def set_epoch(self, epoch: int) -> tuple[ProgressiveStage, torch.optim.AdamW, bool]:
        stage = stage_for_epoch(epoch, self.schedule)
        rebuilt = self.current_stage != stage
        if rebuilt:
            self.optimizer = build_adamw_for_stage(
                self.model,
                stage,
                weight_decay=self.weight_decay,
                **self.optimizer_kwargs,
            )
            self.current_stage = stage
        if self.optimizer is None:
            raise RuntimeError("Optimizer initialization failed")
        return stage, self.optimizer, rebuilt
