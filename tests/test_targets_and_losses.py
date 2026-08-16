from __future__ import annotations

import torch

from hbcnet.losses import HBCMultiBranchLoss, masked_bce_with_logits, masked_soft_dice_loss
from hbcnet.targets import labels_to_hbc_targets


def test_target_conversion_masks_background_and_ignore(codebook) -> None:
    labels = torch.tensor([[[[0, 5], [-1, 115]]]], dtype=torch.int64)
    targets = labels_to_hbc_targets(labels, codebook)
    assert targets.foreground.shape == (1, 1, 1, 2, 2)
    assert targets.group.shape == (1, 4, 1, 2, 2)
    assert targets.leaf.shape == (1, 4, 1, 2, 2)
    assert targets.valid_mask.sum().item() == 3
    assert targets.foreground_mask.sum().item() == 2
    assert targets.foreground[0, 0, 0, 0, 0].item() == 0
    assert targets.foreground[0, 0, 0, 0, 1].item() == 1


def test_empty_foreground_group_leaf_losses_are_exactly_zero(codebook) -> None:
    labels = torch.zeros((2, 2, 2, 2), dtype=torch.int64)
    targets = labels_to_hbc_targets(labels, codebook)
    logits = {
        "foreground": torch.randn_like(targets.foreground),
        "group": torch.randn_like(targets.group),
        "leaf": torch.randn_like(targets.leaf),
    }
    result = HBCMultiBranchLoss()(logits, targets)
    assert result["group"].item() == 0.0
    assert result["leaf"].item() == 0.0
    assert result["foreground"].item() > 0.0


def test_loss_constants_and_reductions() -> None:
    logits = torch.zeros((1, 2, 2, 2, 2))
    targets = torch.zeros_like(logits)
    mask = torch.ones((1, 1, 2, 2, 2), dtype=torch.bool)
    bce = masked_bce_with_logits(logits, targets, mask)
    assert torch.allclose(bce, torch.tensor(0.69314718), atol=1e-6)
    dice = masked_soft_dice_loss(logits, targets, mask)
    expected = 1.0 - 1e-5 / (8 * 0.5 + 1e-5)
    assert torch.allclose(dice, torch.tensor(expected), atol=1e-6)
