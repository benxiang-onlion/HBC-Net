from __future__ import annotations

from typing import Dict

import torch
from torch import nn
import torch.nn.functional as F

from nnunetv2.nets.hbc_semantic9_codebook_total_seg import HBCSemantic9CodebookTotalSeg


def _ensure_mask_shape(mask: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    if mask.dtype != torch.bool:
        mask = mask.bool()
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(1)
    return mask.expand_as(value)


def _masked_mean(value: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mask = _ensure_mask_shape(mask, value).float()
    return (value * mask).sum() / mask.sum().clamp_min(eps)


def _binary_dice_bce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = logits.float()
    target = target.float()
    if target.shape[2:] != logits.shape[2:]:
        target = F.interpolate(target, size=logits.shape[2:], mode="nearest")
    prob = torch.sigmoid(logits)
    mask_exp = _ensure_mask_shape(mask, logits).float()
    prob_m = prob * mask_exp
    target_m = target * mask_exp
    axes = tuple(range(2, logits.ndim))
    inter = (prob_m * target_m).sum(dim=axes)
    denom = prob_m.sum(dim=axes) + target_m.sum(dim=axes)
    dice = 1.0 - ((2.0 * inter + eps) / (denom + eps))
    dice_loss = dice.mean()
    bce_raw = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce_loss = _masked_mean(bce_raw, mask)
    return dice_loss + bce_loss, dice_loss, bce_loss


class HBCSemantic9TotalSegLoss(nn.Module):
    """Nine binary-map Dice+BCE loss for TotalSegmentator Sem9-144.

    The target may be raw labels [B,1,...] or a preprocessed multi-channel target
    [B,10,...], where channel 0 is raw label and channels 1..9 are precomputed
    binary supervision maps.

    Loss channels:
      bit0      root foreground/background
      bit1-4    semantic anatomical group bits
      bit5-8    within-group Gray-code inner bits
    """

    def __init__(
        self,
        codebook: HBCSemantic9CodebookTotalSeg,
        lambda_root: float = 1.0,
        lambda_group: float = 1.0,
        lambda_inner: float = 1.0,
    ):
        super().__init__()
        self.codebook = codebook
        self.lambda_root = float(lambda_root)
        self.lambda_group = float(lambda_group)
        self.lambda_inner = float(lambda_inner)
        if self.codebook.num_total_bits != 9 or self.codebook.num_group_bits != 4 or self.codebook.num_inner_bits != 4:
            raise ValueError(
                "HBCSemantic9TotalSegLoss expects Sem9-144 codebook: "
                f"total={self.codebook.num_total_bits}, group={self.codebook.num_group_bits}, inner={self.codebook.num_inner_bits}"
            )

    def forward(self, outputs: Dict[str, torch.Tensor], target: torch.Tensor) -> Dict[str, torch.Tensor]:
        device = outputs["root_logits"].device
        targets = self.codebook.targets_from_label_or_maps(target)
        bits = targets["binary_target"].to(device)
        valid_mask = targets["valid_mask"].to(device)
        fg_mask = targets["foreground_mask"].to(device)

        if bits.shape[1] != self.codebook.num_total_bits:
            raise RuntimeError(
                f"Expected {self.codebook.num_total_bits} binary target bits, got {bits.shape[1]}"
            )

        root_logits = outputs["root_logits"].float()
        root_target = bits[:, 0:1]
        root_loss, root_dice, root_bce = _binary_dice_bce_loss(root_logits, root_target, valid_mask)

        zero = root_logits.new_zeros(())
        group_loss = group_dice = group_bce = zero
        inner_loss = inner_dice = inner_bce = zero

        total = self.lambda_root * root_loss

        group_start = 1
        group_end = group_start + self.codebook.num_group_bits
        inner_start = group_end
        inner_end = inner_start + self.codebook.num_inner_bits

        if "group_logits" in outputs and self.lambda_group > 0:
            group_logits = outputs["group_logits"].float()
            group_target = bits[:, group_start:group_end]
            if group_logits.shape[1] != self.codebook.num_group_bits:
                raise RuntimeError(
                    f"group_logits must have {self.codebook.num_group_bits} channels, got {group_logits.shape[1]}"
                )
            group_loss, group_dice, group_bce = _binary_dice_bce_loss(group_logits, group_target, fg_mask)
            total = total + self.lambda_group * group_loss

        if "inner_logits" in outputs and (not outputs.get("group_only", False)) and self.lambda_inner > 0:
            inner_logits = outputs["inner_logits"].float()
            inner_target = bits[:, inner_start:inner_end]
            if inner_logits.shape[1] != self.codebook.num_inner_bits:
                raise RuntimeError(
                    f"inner_logits must have {self.codebook.num_inner_bits} channels, got {inner_logits.shape[1]}"
                )
            inner_loss, inner_dice, inner_bce = _binary_dice_bce_loss(inner_logits, inner_target, fg_mask)
            total = total + self.lambda_inner * inner_loss

        return {
            "loss": total,
            "root_loss": root_loss.detach(),
            "root_dice_loss": root_dice.detach(),
            "root_bce": root_bce.detach(),
            "group_loss": group_loss.detach(),
            "group_dice_loss": group_dice.detach(),
            "group_bce": group_bce.detach(),
            "inner_loss": inner_loss.detach(),
            "inner_dice_loss": inner_dice.detach(),
            "inner_bce": inner_bce.detach(),
        }


def bit_level_tp_fp_fn_from_outputs(
    outputs: Dict[str, torch.Tensor],
    target: torch.Tensor,
    codebook: HBCSemantic9CodebookTotalSeg,
):
    """Compute bit-level pseudo dice statistics for online validation.

    Returns arrays for 9 binary maps:
      root, group bits 0..3, inner bits 0..3
    """
    device = outputs["root_logits"].device
    targets = codebook.targets_from_label_or_maps(target)
    target_bits = targets["binary_target"].to(device).bool()
    valid = targets["valid_mask"].to(device)
    fg = targets["foreground_mask"].to(device)

    pred_bits = []
    pred_bits.append(torch.sigmoid(outputs["root_logits"].float()) > 0.5)

    if "group_logits" in outputs:
        pred_bits.append(torch.sigmoid(outputs["group_logits"].float()) > 0.5)
    else:
        pred_bits.append(torch.zeros_like(target_bits[:, 1:1 + codebook.num_group_bits]).bool())

    inner_start = 1 + codebook.num_group_bits
    inner_end = inner_start + codebook.num_inner_bits
    if "inner_logits" in outputs and not outputs.get("group_only", False):
        pred_bits.append(torch.sigmoid(outputs["inner_logits"].float()) > 0.5)
    else:
        pred_bits.append(torch.zeros_like(target_bits[:, inner_start:inner_end]).bool())

    pred = torch.cat(pred_bits, dim=1)
    if pred.shape[1] != codebook.num_total_bits:
        raise RuntimeError(f"Predicted {pred.shape[1]} bits, expected {codebook.num_total_bits}")
    if target_bits.shape[1] != codebook.num_total_bits:
        raise RuntimeError(f"Target has {target_bits.shape[1]} bits, expected {codebook.num_total_bits}")

    masks = torch.cat(
        [
            valid[:, None],
            fg[:, None].expand(-1, codebook.num_node_bits, *fg.shape[1:]),
        ],
        dim=1,
    )

    axes = (0,) + tuple(range(2, pred.ndim))
    tp = (pred & target_bits & masks).sum(dim=axes).float()
    fp = (pred & (~target_bits) & masks).sum(dim=axes).float()
    fn = ((~pred) & target_bits & masks).sum(dim=axes).float()
    return tp.detach().cpu().numpy(), fp.detach().cpu().numpy(), fn.detach().cpu().numpy()
