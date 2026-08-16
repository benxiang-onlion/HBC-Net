"""Test-only six-scale convolutional encoder.

This module is intentionally not the U-Mamba encoder used in the paper.  It is
provided solely to exercise the HBC-specific network, losses, and gradient flow
without downloading external training frameworks.
"""

from __future__ import annotations

import torch
from torch import nn


class TinySixScaleEncoder(nn.Module):
    def __init__(self, channels: tuple[int, ...] = (4, 8, 12, 16, 20, 24)) -> None:
        super().__init__()
        if len(channels) != 6:
            raise ValueError("Six channel widths are required")
        strides = (1, 2, 2, 2, 1, 1)
        layers = []
        in_channels = 1
        for out_channels, stride in zip(channels, strides, strict=True):
            layers.append(
                nn.Sequential(
                    nn.Conv3d(in_channels, out_channels, 3, stride=stride, padding=1),
                    nn.GELU(),
                )
            )
            in_channels = out_channels
        self.layers = nn.ModuleList(layers)
        self.channels = channels

    def forward(self, x: torch.Tensor):
        features = []
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        return features
