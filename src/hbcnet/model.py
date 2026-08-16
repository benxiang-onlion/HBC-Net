"""Backbone-agnostic HBC-Net reference architecture."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

import torch
from torch import nn

from .modules import (
    BinaryHead3D,
    GatedAffineModulation3D,
    ResidualBlock3D,
    UpBlock3D,
)


@runtime_checkable
class SixScaleEncoder(Protocol):
    """Protocol for the six-scale U-Mamba encoder used by HBC-Net."""

    def __call__(self, x: torch.Tensor) -> Sequence[torch.Tensor]:
        """Return ``[E0, ..., E5]`` from highest resolution to bottleneck."""


@dataclass(slots=True)
class HBCNetOutput:
    """Branch logits and optional multiscale features."""

    foreground: torch.Tensor
    group: torch.Tensor
    leaf: torch.Tensor
    foreground_features: tuple[torch.Tensor, ...] | None = None
    group_features: tuple[torch.Tensor, ...] | None = None
    leaf_features: tuple[torch.Tensor, ...] | None = None

    def as_dict(self) -> dict[str, torch.Tensor]:
        return {
            "foreground": self.foreground,
            "group": self.group,
            "leaf": self.leaf,
        }


class HierarchyDecoder3D(nn.Module):
    """Independent six-scale decoder producing a feature at every scale."""

    def __init__(
        self,
        input_channels: Sequence[int],
        output_channels: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        input_channels = tuple(int(value) for value in input_channels)
        if len(input_channels) != 6:
            raise ValueError("The paper architecture requires exactly six scales")
        if output_channels is None:
            output_channels = input_channels
        output_channels = tuple(int(value) for value in output_channels)
        if len(output_channels) != 6:
            raise ValueError("output_channels must contain six entries")
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.bottleneck = ResidualBlock3D(input_channels[-1], output_channels[-1])
        blocks: list[nn.Module] = []
        for index in range(4, -1, -1):
            blocks.append(
                UpBlock3D(
                    lower_channels=output_channels[index + 1],
                    skip_channels=input_channels[index],
                    out_channels=output_channels[index],
                )
            )
        self.up_blocks = nn.ModuleList(blocks)

    def forward(self, inputs: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        if len(inputs) != 6:
            raise ValueError("Expected six multiscale input tensors")
        features: list[torch.Tensor | None] = [None] * 6
        features[5] = self.bottleneck(inputs[5])
        for block_index, scale_index in enumerate(range(4, -1, -1)):
            lower = features[scale_index + 1]
            if lower is None:
                raise RuntimeError("Decoder feature construction failed")
            features[scale_index] = self.up_blocks[block_index](
                lower,
                inputs[scale_index],
            )
        return tuple(feature for feature in features if feature is not None)


class HBCNet3D(nn.Module):
    """Three-branch HBC-Net with a pluggable six-scale encoder.

    The reported experiments use an exact U-Mamba/nnU-Net-v2 encoder bound by
    source commit in the run manifest.  The HBC-specific decoder, modulation,
    output, and gradient-flow contracts are implemented here independently of
    that external encoder.
    """

    def __init__(
        self,
        encoder: nn.Module,
        *,
        encoder_channels: Sequence[int],
        decoder_channels: Sequence[int] | None = None,
        num_group_bits: int = 4,
        num_leaf_bits: int = 4,
        residual_scale: float = 0.1,
    ) -> None:
        super().__init__()
        encoder_channels = tuple(int(value) for value in encoder_channels)
        if len(encoder_channels) != 6:
            raise ValueError("encoder_channels must describe six scales")
        if decoder_channels is None:
            decoder_channels = encoder_channels
        decoder_channels = tuple(int(value) for value in decoder_channels)
        if len(decoder_channels) != 6:
            raise ValueError("decoder_channels must describe six scales")

        self.encoder = encoder
        self.encoder_channels = encoder_channels
        self.decoder_channels = decoder_channels
        self.num_group_bits = int(num_group_bits)
        self.num_leaf_bits = int(num_leaf_bits)

        self.foreground_decoder = HierarchyDecoder3D(
            encoder_channels,
            decoder_channels,
        )
        self.foreground_head = BinaryHead3D(decoder_channels[0], 1)

        self.group_modulations = nn.ModuleList(
            [
                GatedAffineModulation3D(
                    encoder_channels=encoder_channels[index],
                    foreground_feature_channels=decoder_channels[index],
                    probability_channels=1,
                    residual_scale=residual_scale,
                )
                for index in range(6)
            ]
        )
        self.group_decoder = HierarchyDecoder3D(
            encoder_channels,
            decoder_channels,
        )
        self.group_head = BinaryHead3D(
            decoder_channels[0],
            self.num_group_bits,
        )

        self.leaf_modulations = nn.ModuleList(
            [
                GatedAffineModulation3D(
                    encoder_channels=encoder_channels[index],
                    foreground_feature_channels=decoder_channels[index],
                    group_feature_channels=decoder_channels[index],
                    probability_channels=1 + self.num_group_bits,
                    residual_scale=residual_scale,
                )
                for index in range(6)
            ]
        )
        self.leaf_decoder = HierarchyDecoder3D(
            encoder_channels,
            decoder_channels,
        )
        self.leaf_head = BinaryHead3D(
            decoder_channels[0],
            self.num_leaf_bits,
        )

    def _encode(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        raw_features = self.encoder(x)
        if not isinstance(raw_features, Sequence):
            raise TypeError("The encoder must return a sequence of six tensors")
        features = tuple(raw_features)
        if len(features) != 6:
            raise ValueError(f"The encoder returned {len(features)} scales; expected six")
        for index, (feature, channels) in enumerate(
            zip(features, self.encoder_channels, strict=True)
        ):
            if not isinstance(feature, torch.Tensor):
                raise TypeError(f"Encoder output {index} is not a tensor")
            if feature.ndim != 5:
                raise ValueError(f"Encoder output {index} is not a 3D feature tensor")
            if feature.shape[1] != channels:
                raise ValueError(
                    f"Encoder output {index} has {feature.shape[1]} channels; "
                    f"expected {channels}"
                )
        return features

    def forward(self, x: torch.Tensor, *, return_features: bool = False) -> HBCNetOutput:
        encoder_features = self._encode(x)

        foreground_features = self.foreground_decoder(encoder_features)
        foreground_logits = self.foreground_head(foreground_features[0])
        foreground_probability = torch.sigmoid(foreground_logits)

        group_inputs = tuple(
            module(
                encoder_features[index],
                foreground_features[index],
                foreground_probability,
            )
            for index, module in enumerate(self.group_modulations)
        )
        group_features = self.group_decoder(group_inputs)
        group_logits = self.group_head(group_features[0])
        group_probability = torch.sigmoid(group_logits)

        hierarchy_probabilities = torch.cat(
            [foreground_probability, group_probability],
            dim=1,
        )
        leaf_inputs = tuple(
            module(
                encoder_features[index],
                foreground_features[index],
                hierarchy_probabilities,
                group_feature=group_features[index],
            )
            for index, module in enumerate(self.leaf_modulations)
        )
        leaf_features = self.leaf_decoder(leaf_inputs)
        leaf_logits = self.leaf_head(leaf_features[0])

        return HBCNetOutput(
            foreground=foreground_logits,
            group=group_logits,
            leaf=leaf_logits,
            foreground_features=foreground_features if return_features else None,
            group_features=group_features if return_features else None,
            leaf_features=leaf_features if return_features else None,
        )
