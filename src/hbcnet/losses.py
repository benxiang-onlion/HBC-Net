"""Exact masked branch objectives from the manuscript."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .targets import HBCTargets


def _expanded_mask(mask: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if mask.ndim != reference.ndim:
        raise ValueError("Mask and reference must have the same number of dimensions")
    if mask.shape[0] != reference.shape[0] or mask.shape[2:] != reference.shape[2:]:
        raise ValueError("Mask batch/spatial dimensions must match the reference")
    if mask.shape[1] not in (1, reference.shape[1]):
        raise ValueError("Mask must have one channel or match the reference channels")
    return mask.expand_as(reference).to(dtype=reference.dtype)


def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    denominator_floor: float = 1e-8,
) -> torch.Tensor:
    """Elementwise BCEWithLogits followed by the manuscript's masked mean."""

    if logits.shape != targets.shape:
        raise ValueError("Logits and targets must have identical shapes")
    expanded = _expanded_mask(mask, logits)
    elementwise = F.binary_cross_entropy_with_logits(
        logits,
        targets.to(dtype=logits.dtype),
        reduction="none",
    )
    numerator = (elementwise * expanded).sum()
    denominator = expanded.sum().clamp_min(denominator_floor)
    return numerator / denominator


def masked_soft_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    smooth: float = 1e-5,
) -> torch.Tensor:
    """Per-sample/per-bit spatial Dice, then a mean over samples and bits."""

    if logits.shape != targets.shape:
        raise ValueError("Logits and targets must have identical shapes")
    expanded = _expanded_mask(mask, logits)
    probabilities = torch.sigmoid(logits)
    targets_float = targets.to(dtype=logits.dtype)
    spatial_dims = tuple(range(2, logits.ndim))
    intersection = (expanded * probabilities * targets_float).sum(dim=spatial_dims)
    probability_mass = (expanded * probabilities).sum(dim=spatial_dims)
    target_mass = (expanded * targets_float).sum(dim=spatial_dims)
    dice = (2.0 * intersection + smooth) / (
        probability_mass + target_mass + smooth
    )
    return (1.0 - dice).mean()


@dataclass(frozen=True, slots=True)
class BranchLoss:
    dice: torch.Tensor
    bce: torch.Tensor

    @property
    def total(self) -> torch.Tensor:
        return self.dice + self.bce


class HBCMultiBranchLoss(nn.Module):
    """Foreground, group, and leaf masked Dice--BCE objective.

    All bits are weighted equally.  No positive-class weight is applied.  A
    foreground-free crop produces exactly zero group and leaf loss because the
    masks are empty, the BCE numerator is zero, and the smoothed Dice is one.
    """

    def __init__(self, *, dice_smooth: float = 1e-5, bce_floor: float = 1e-8) -> None:
        super().__init__()
        self.dice_smooth = dice_smooth
        self.bce_floor = bce_floor

    def _branch(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> BranchLoss:
        return BranchLoss(
            dice=masked_soft_dice_loss(
                logits,
                target,
                mask,
                smooth=self.dice_smooth,
            ),
            bce=masked_bce_with_logits(
                logits,
                target,
                mask,
                denominator_floor=self.bce_floor,
            ),
        )

    def forward(
        self,
        logits: Mapping[str, torch.Tensor],
        targets: HBCTargets,
        *,
        branch_weights: Mapping[str, float] | None = None,
    ) -> dict[str, torch.Tensor]:
        required = {"foreground", "group", "leaf"}
        if not required.issubset(logits):
            missing = sorted(required - set(logits))
            raise KeyError(f"Missing branch logits: {missing}")
        weights = {
            "foreground": 1.0,
            "group": 1.0,
            "leaf": 1.0,
        }
        if branch_weights is not None:
            weights.update({key: float(value) for key, value in branch_weights.items()})

        foreground = self._branch(
            logits["foreground"],
            targets.foreground,
            targets.valid_mask,
        )
        group = self._branch(
            logits["group"],
            targets.group,
            targets.foreground_mask,
        )
        leaf = self._branch(
            logits["leaf"],
            targets.leaf,
            targets.foreground_mask,
        )

        total = (
            weights["foreground"] * foreground.total
            + weights["group"] * group.total
            + weights["leaf"] * leaf.total
        )
        return {
            "total": total,
            "foreground": foreground.total,
            "foreground_dice": foreground.dice,
            "foreground_bce": foreground.bce,
            "group": group.total,
            "group_dice": group.dice,
            "group_bce": group.bce,
            "leaf": leaf.total,
            "leaf_dice": leaf.dice,
            "leaf_bce": leaf.bce,
        }
