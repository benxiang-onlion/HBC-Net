"""Semantic-label to HBC target conversion."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .codebook import HBCCodebook


@dataclass(frozen=True, slots=True)
class HBCTargets:
    """Branch targets and masks in channel-first 3D layout."""

    foreground: torch.Tensor
    group: torch.Tensor
    leaf: torch.Tensor
    valid_mask: torch.Tensor
    foreground_mask: torch.Tensor


def labels_to_hbc_targets(
    labels: torch.Tensor,
    codebook: HBCCodebook,
    *,
    ignore_label: int = -1,
    dtype: torch.dtype = torch.float32,
) -> HBCTargets:
    """Convert ``[N,D,H,W]`` integer labels into HBC branch targets.

    A singleton semantic channel ``[N,1,D,H,W]`` is also accepted.  Ignored
    voxels are filled with zero-valued targets and excluded by ``valid_mask``.
    Group and leaf losses should use ``foreground_mask``.
    """

    if labels.ndim == 5:
        if labels.shape[1] != 1:
            raise ValueError("A 5D semantic target must have one channel")
        labels = labels[:, 0]
    if labels.ndim != 4:
        raise ValueError("Expected semantic labels with shape [N,D,H,W]")
    if labels.dtype.is_floating_point:
        raise TypeError("Semantic labels must use an integer dtype")

    valid_mask = labels.ne(ignore_label)
    invalid = valid_mask & ((labels < 0) | (labels > codebook.max_label_id))
    if torch.any(invalid):
        bad = int(labels[invalid][0].item())
        raise ValueError(f"Label {bad} is outside the codebook")

    safe_labels = labels.clone()
    safe_labels[~valid_mask] = 0
    lookup = torch.as_tensor(
        codebook.label_bits,
        dtype=dtype,
        device=labels.device,
    )
    encoded = lookup[safe_labels.long()]  # [N,D,H,W,B]
    encoded = encoded.movedim(-1, 1).contiguous()

    valid = valid_mask.unsqueeze(1)
    foreground_mask = (valid_mask & labels.gt(0)).unsqueeze(1)
    encoded = encoded * valid.to(dtype=dtype)

    group_start = 1
    leaf_start = group_start + codebook.num_group_bits
    return HBCTargets(
        foreground=encoded[:, :1],
        group=encoded[:, group_start:leaf_start],
        leaf=encoded[:, leaf_start:],
        valid_mask=valid,
        foreground_mask=foreground_mask,
    )
