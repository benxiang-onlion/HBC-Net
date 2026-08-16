"""HBC-Net decoder and hierarchy-conditioning modules."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


def resize_trilinear(tensor: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    """Resize a 3D feature/probability map with ``align_corners=False``."""

    target = tuple(int(value) for value in size)
    if tensor.shape[2:] == target:
        return tensor
    return F.interpolate(
        tensor,
        size=target,
        mode="trilinear",
        align_corners=False,
    )


class ResidualBlock3D(nn.Module):
    """Compact residual 3D block used by the reference HBC decoder.

    The exact U-Mamba encoder and nnU-Net residual block implementation used for
    a reported checkpoint must still be bound by source commit in the execution
    manifest.  This block provides a clean, testable implementation of the
    decoder contract described in the manuscript.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act1 = nn.GELU()
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.InstanceNorm3d(out_channels, affine=True)
        self.projection: nn.Module
        if in_channels == out_channels:
            self.projection = nn.Identity()
        else:
            self.projection = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.act2 = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.projection(x)
        x = self.act1(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return self.act2(x + residual)


class UpBlock3D(nn.Module):
    """Resize, project, add, and refine one decoder level."""

    def __init__(self, lower_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.lower_projection = nn.Conv3d(lower_channels, out_channels, kernel_size=1)
        self.skip_projection = nn.Conv3d(skip_channels, out_channels, kernel_size=1)
        self.refine = ResidualBlock3D(out_channels, out_channels)

    def forward(self, lower: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        lower = resize_trilinear(lower, skip.shape[2:])
        fused = self.lower_projection(lower) + self.skip_projection(skip)
        return self.refine(fused)


class BinaryHead3D(nn.Module):
    """Residual block, 3x3x3 convolution, GELU, and 1x1x1 projection."""

    def __init__(self, in_channels: int, out_bits: int) -> None:
        super().__init__()
        if out_bits <= 0:
            raise ValueError("out_bits must be positive")
        self.block = ResidualBlock3D(in_channels, in_channels)
        self.conv = nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1)
        self.act = nn.GELU()
        self.output = nn.Conv3d(in_channels, out_bits, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.act(self.conv(self.block(x))))


class GatedAffineModulation3D(nn.Module):
    """Bounded hierarchy-conditioned gated-affine modulation.

    Feature inputs are projected to the encoder channel count, concatenated with
    resized probabilities, and passed through a sigmoid gate and a tanh-bounded
    affine branch.  The output is

    ``E + scale * gate * (alpha * E + beta)``.

    No input is detached; finer losses may backpropagate through coarse
    probability conditioning paths, matching the method definition.
    """

    def __init__(
        self,
        *,
        encoder_channels: int,
        foreground_feature_channels: int,
        probability_channels: int,
        group_feature_channels: int | None = None,
        residual_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if probability_channels <= 0:
            raise ValueError("probability_channels must be positive")
        self.encoder_channels = encoder_channels
        self.probability_channels = probability_channels
        self.residual_scale = float(residual_scale)

        self.encoder_projection = nn.Conv3d(
            encoder_channels,
            encoder_channels,
            kernel_size=1,
        )
        self.foreground_projection = nn.Conv3d(
            foreground_feature_channels,
            encoder_channels,
            kernel_size=1,
        )
        if group_feature_channels is None:
            self.group_projection = None
            concatenated_channels = 2 * encoder_channels + probability_channels
        else:
            self.group_projection = nn.Conv3d(
                group_feature_channels,
                encoder_channels,
                kernel_size=1,
            )
            concatenated_channels = 3 * encoder_channels + probability_channels

        self.gate_projection = nn.Conv3d(
            concatenated_channels,
            encoder_channels,
            kernel_size=1,
        )
        self.gate_norm = nn.InstanceNorm3d(encoder_channels, affine=True)
        self.affine_projection = nn.Conv3d(
            concatenated_channels,
            2 * encoder_channels,
            kernel_size=1,
        )
        self.affine_norm = nn.InstanceNorm3d(2 * encoder_channels, affine=True)

    def forward(
        self,
        encoder_feature: torch.Tensor,
        foreground_feature: torch.Tensor,
        probabilities: torch.Tensor,
        *,
        group_feature: torch.Tensor | None = None,
    ) -> torch.Tensor:
        target_size = encoder_feature.shape[2:]
        foreground_feature = resize_trilinear(foreground_feature, target_size)
        probabilities = resize_trilinear(probabilities, target_size)
        if probabilities.shape[1] != self.probability_channels:
            raise ValueError(
                f"Expected {self.probability_channels} probability channels; "
                f"got {probabilities.shape[1]}"
            )

        conditioning = [
            self.encoder_projection(encoder_feature),
            self.foreground_projection(foreground_feature),
        ]
        if self.group_projection is not None:
            if group_feature is None:
                raise ValueError("group_feature is required by this modulation module")
            conditioning.append(
                self.group_projection(resize_trilinear(group_feature, target_size))
            )
        elif group_feature is not None:
            raise ValueError("group_feature was supplied to a group-level module")
        conditioning.append(probabilities)
        h = torch.cat(conditioning, dim=1)

        gate = torch.sigmoid(self.gate_norm(self.gate_projection(h)))
        affine = self.affine_norm(self.affine_projection(h))
        alpha_raw, beta_raw = torch.chunk(affine, chunks=2, dim=1)
        alpha = torch.tanh(alpha_raw)
        beta = torch.tanh(beta_raw)
        return encoder_feature + self.residual_scale * gate * (
            alpha * encoder_feature + beta
        )
