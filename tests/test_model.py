from __future__ import annotations

import torch
from torch import nn

from hbcnet.model import HBCNet3D


class TinySixScaleEncoder(nn.Module):
    def __init__(self, channels: tuple[int, ...]) -> None:
        super().__init__()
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

    def forward(self, x: torch.Tensor):
        features = []
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        return features


def test_hbcnet_forward_shapes_and_coarse_gradient_flow() -> None:
    torch.manual_seed(7)
    channels = (2, 3, 4, 5, 6, 7)
    model = HBCNet3D(
        TinySixScaleEncoder(channels),
        encoder_channels=channels,
        decoder_channels=channels,
    )
    x = torch.randn((1, 1, 16, 16, 16))
    output = model(x)
    assert output.foreground.shape == (1, 1, 16, 16, 16)
    assert output.group.shape == (1, 4, 16, 16, 16)
    assert output.leaf.shape == (1, 4, 16, 16, 16)

    output.leaf.mean().backward()
    gradient = model.foreground_head.output.weight.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient).item() > 0
