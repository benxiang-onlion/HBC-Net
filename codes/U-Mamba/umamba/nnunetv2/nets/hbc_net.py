from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import importlib
import math
import os

import torch
from torch import nn

from .hbc_blocks import (
    GroupAttentionModulation3D,
    LeafAttentionModulation3D,
    ResConvBlock3D,
    StrongEncoder3D,
    TopologyAwareSharedDecoder3D,
    UpBlock3D,
)
from .hbc_semantic9_codebook_total_seg import HBCSemantic9CodebookTotalSeg


class BinaryPredictionHead3D(nn.Module):
    """Binary bit prediction head.

    Important:
      This head intentionally outputs logits, not probability maps.
      Use torch.sigmoid(logits) only where probability maps are needed.
    """

    def __init__(
        self,
        in_channels: int,
        out_bits: int,
        hidden_channels: Optional[int] = None,
        norm: str = "instance",
    ):
        super().__init__()
        hidden = int(hidden_channels or in_channels)
        self.out_bits = int(out_bits)
        self.head = nn.Sequential(
            ResConvBlock3D(in_channels, hidden, norm=norm),
            nn.Conv3d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv3d(hidden, self.out_bits, kernel_size=1),
        )
        self.use_checkpointing = os.environ.get("HBC_GRAD_CHECKPOINT", "0") == "1"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpointing and self.training:
            from torch.utils.checkpoint import checkpoint

            return checkpoint(self.head, x, use_reentrant=False)
        return self.head(x)


class UMambaEncEncoderAdapter(nn.Module):
    """Adapter exposing the true U-Mamba ResidualMambaEncoder as skip features.

    Contract:
      forward(x) -> list of feature maps [E0, E1, ..., EN-1]
      out_channels -> channel count for each feature map
    """

    def __init__(
        self,
        input_size,
        input_channels: int,
        n_stages: int,
        features_per_stage,
        conv_op,
        kernel_sizes,
        strides,
        n_conv_per_stage,
        conv_bias: bool,
        norm_op,
        norm_op_kwargs: dict,
        nonlin,
        nonlin_kwargs: dict,
        stem_channels=None,
    ):
        super().__init__()
        ResidualMambaEncoder = self._import_residual_mamba_encoder()

        n_blocks_per_stage = (
            list(n_conv_per_stage)
            if not isinstance(n_conv_per_stage, int)
            else [n_conv_per_stage] * n_stages
        )
        # Match official UMambaEnc behavior: simplify deeper encoder stages.
        for s in range(math.ceil(n_stages / 2), n_stages):
            n_blocks_per_stage[s] = 1

        self.encoder = ResidualMambaEncoder(
            input_size=input_size,
            input_channels=input_channels,
            n_stages=n_stages,
            features_per_stage=features_per_stage,
            conv_op=conv_op,
            kernel_sizes=kernel_sizes,
            strides=strides,
            n_blocks_per_stage=n_blocks_per_stage,
            conv_bias=conv_bias,
            norm_op=norm_op,
            norm_op_kwargs=norm_op_kwargs,
            nonlin=nonlin,
            nonlin_kwargs=nonlin_kwargs,
            return_skips=True,
            stem_channels=stem_channels,
        )
        self.out_channels = list(self.encoder.output_channels)
        self.output_channels = self.out_channels

    @staticmethod
    def _import_residual_mamba_encoder():
        env_module = os.environ.get("HBC_UMAMBA_MODULE", "").strip()
        candidates = []
        if env_module:
            candidates.append(env_module)
        candidates.extend(
            [
                "nnunetv2.nets.UMambaEnc_3d",
                "nnunetv2.nets.UMambaEnc_3dLarge",
                "nnunetv2.nets.umamba_enc",
                "nnunetv2.nets.UMambaEnc",
            ]
        )

        errors = []
        for module_name in candidates:
            try:
                module = importlib.import_module(module_name)
                if hasattr(module, "ResidualMambaEncoder"):
                    return getattr(module, "ResidualMambaEncoder")
                errors.append(f"{module_name}: no ResidualMambaEncoder")
            except Exception as e:
                errors.append(f"{module_name}: {repr(e)}")

        raise ImportError(
            "Could not import U-Mamba ResidualMambaEncoder. Set HBC_UMAMBA_MODULE "
            "to the Python module that contains ResidualMambaEncoder. Tried:\n  "
            + "\n  ".join(errors)
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        skips = self.encoder(x)
        return list(skips)


class ForegroundDecoder3D(nn.Module):
    """Foreground decoder without embedded prediction heads.

    This decoder is intentionally head-free so the full HBC-Net contains exactly
    three primary binary-logits heads:
      foreground_head, group_head, and leaf_head.

    Inputs:
      encoder features [E0, E1, ..., E{N-1}], high to low resolution.

    Decoder path:
      E{N-1} bottom -> F{N-1}; then U-Net skip decoding to F0.

    Outputs:
      foreground_features: [F0, F1, ..., F{N-1}]
      prior_features: same list, kept as a legacy alias.
    """

    def __init__(self, encoder_channels: Sequence[int], norm: str = "instance", fusion: str = "add"):
        super().__init__()
        ch = list(encoder_channels)
        if len(ch) < 2:
            raise ValueError("ForegroundDecoder3D expects at least two encoder stages.")

        self.encoder_channels = ch
        self.decoder_channels = ch
        self.bottom_proj = ResConvBlock3D(ch[-1], ch[-1], norm=norm)
        self.up_blocks = nn.ModuleList()

        low_ch = ch[-1]
        for skip_ch in reversed(ch[:-1]):
            self.up_blocks.append(UpBlock3D(low_ch, skip_ch, skip_ch, norm=norm, fusion=fusion))
            low_ch = skip_ch

    def forward(self, features: Sequence[torch.Tensor]) -> Dict[str, object]:
        features = list(features)
        if len(features) != len(self.encoder_channels):
            raise ValueError(f"Expected {len(self.encoder_channels)} encoder features, got {len(features)}.")

        foreground_features: List[Optional[torch.Tensor]] = [None] * len(features)

        h = self.bottom_proj(features[-1])
        foreground_features[-1] = h

        for out_index, up in zip(range(len(features) - 2, -1, -1), self.up_blocks):
            h = up(h, features[out_index])
            foreground_features[out_index] = h

        fg_features = [f for f in foreground_features if f is not None]
        return {
            "foreground_features": fg_features,
            "prior_features": fg_features,
        }


class HBCNetSem9TotalSeg(nn.Module):
    """HBC-Net Sem9 TotalSegmentator network with upgraded attention modulation.

    Architecture:
      X -> shared encoder -> E0...E5

      Foreground branch:
        E5 bottom + E0...E4 skips -> foreground decoder -> F0...F5
        F0 -> foreground binary-logits head -> root_logits
        root_prob = sigmoid(root_logits)

      Group branch:
        group attention modulation uses E_i, F_i, root_prob -> R_i
        R5 bottom + R0...R4 skips -> group decoder -> G0...G5
        G0 -> 4-bit group binary-logits head -> group_logits
        group_prob = sigmoid(group_logits)

      Leaf branch:
        leaf attention modulation uses E_i, F_i, G_i, root_prob, group_prob -> Q_i
        Q5 bottom + Q0...Q4 skips -> leaf decoder -> L0...L5
        L0 -> 4-bit leaf binary-logits head -> leaf_logits
        leaf_prob = sigmoid(leaf_logits)

      Final:
        node_logits = concat(group_logits, leaf_logits)
        node_prob   = concat(group_prob, leaf_prob)

    Logits remain the primary training/decode outputs. Probability maps are
    explicitly derived by sigmoid for attention, visualization, thresholding, or
    inference-time use.
    """

    def __init__(
        self,
        in_channels: int,
        base_channels: int = 16,
        feature_channels: Optional[Sequence[int]] = None,
        shared_channels: Optional[int] = None,
        semantic_codebook: Optional[HBCSemantic9CodebookTotalSeg] = None,
        semantic_codebook_json: Optional[Union[str, Path]] = None,
        encoding_mode: Optional[str] = None,
        norm: str = "instance",
        encoder_type: Optional[str] = None,
        input_size=None,
        n_stages: Optional[int] = None,
        features_per_stage=None,
        conv_op=None,
        kernel_sizes=None,
        strides=None,
        n_conv_per_stage=None,
        conv_bias: bool = True,
        norm_op=None,
        norm_op_kwargs: Optional[dict] = None,
        nonlin=None,
        nonlin_kwargs: Optional[dict] = None,
        stem_channels=None,
        # Compatibility arguments from older HBCNet signatures:
        num_nodes: Optional[int] = None,
        root_index: int = 0,
        embed_dim: int = 32,
        max_codebook_nodes: int = 256,
        codebook=None,
        codebook_yaml: Optional[Union[str, Path]] = None,
    ):
        super().__init__()
        self.encoding_mode = (encoding_mode or os.environ.get("HBC_ENCODING_MODE", "semantic_9bit_total_seg")).lower()
        if self.encoding_mode not in {"semantic_9bit_total_seg", "semantic9", "hbc_sem9", "semantic_9bit"}:
            raise ValueError(
                "HBCNetSem9TotalSeg expects HBC_ENCODING_MODE=semantic_9bit_total_seg "
                f"or a compatible alias, got {self.encoding_mode!r}."
            )
        self.encoding_mode = "semantic_9bit_total_seg"
        self.hbc_stage = "joint"
        self.hbc_root_only = False
        self.hbc_group_only = False

        if semantic_codebook is None and semantic_codebook_json is not None:
            semantic_codebook = HBCSemantic9CodebookTotalSeg.from_json(semantic_codebook_json)
        if semantic_codebook is None:
            semantic_json = os.environ.get(
                "HBC_SEMANTIC9_CODEBOOK",
                "/code/hbcnet/codes/configs/totalseg117_semantic9_144_paper_gray_codebook.json",
            )
            semantic_codebook = HBCSemantic9CodebookTotalSeg.from_json(semantic_json)
        self.semantic_codebook = semantic_codebook

        self.num_total_bits = int(self.semantic_codebook.num_total_bits)
        self.num_node_bits = int(self.semantic_codebook.num_node_bits)
        self.num_group_bits = int(self.semantic_codebook.num_group_bits)
        self.num_inner_bits = int(self.semantic_codebook.num_inner_bits)

        if self.num_total_bits != 9 or self.num_group_bits != 4 or self.num_inner_bits != 4:
            raise ValueError(
                "HBCNetSem9TotalSeg is designed for Sem9-144: "
                f"num_total_bits={self.num_total_bits}, "
                f"group={self.num_group_bits}, inner/leaf={self.num_inner_bits}"
            )

        encoder_type = (encoder_type or os.environ.get("HBC_ENCODER_TYPE", "umamba_enc")).lower()
        if encoder_type in {"umamba_enc", "umamba", "u-mamba", "real_umamba"}:
            missing = [
                name
                for name, value in {
                    "input_size": input_size,
                    "n_stages": n_stages,
                    "features_per_stage": features_per_stage,
                    "conv_op": conv_op,
                    "kernel_sizes": kernel_sizes,
                    "strides": strides,
                    "n_conv_per_stage": n_conv_per_stage,
                    "norm_op": norm_op,
                    "nonlin": nonlin,
                }.items()
                if value is None
            ]
            if missing:
                raise ValueError(
                    "HBC_ENCODER_TYPE=umamba_enc requires nnU-Net plan parameters. "
                    f"Missing: {missing}. Make sure nnUNetTrainerHBCSem9TotalSeg.build_network_architecture "
                    "passes configuration_manager-derived U-Mamba arguments to HBCNetSem9TotalSeg."
                )

            self.encoder = UMambaEncEncoderAdapter(
                input_size=input_size,
                input_channels=in_channels,
                n_stages=int(n_stages),
                features_per_stage=features_per_stage,
                conv_op=conv_op,
                kernel_sizes=kernel_sizes,
                strides=strides,
                n_conv_per_stage=n_conv_per_stage,
                conv_bias=conv_bias,
                norm_op=norm_op,
                norm_op_kwargs=norm_op_kwargs or {"eps": 1e-5, "affine": True},
                nonlin=nonlin,
                nonlin_kwargs=nonlin_kwargs or {"inplace": True},
                stem_channels=stem_channels,
            )
        elif encoder_type in {"strong", "strongencoder", "cnn"}:
            self.encoder = StrongEncoder3D(in_channels=in_channels, base_channels=base_channels, norm=norm)
        else:
            raise ValueError(f"Unknown HBC_ENCODER_TYPE={encoder_type!r}")

        encoder_channels = list(self.encoder.out_channels)
        if feature_channels is not None:
            encoder_channels = list(feature_channels)
        self.encoder_channels = encoder_channels

        required_stages = int(os.environ.get("HBC_REQUIRED_ENCODER_STAGES", "6"))
        if required_stages > 0 and len(encoder_channels) != required_stages:
            raise ValueError(
                f"HBCNet-Sem9 expects {required_stages} encoder stages E0-E{required_stages - 1}, "
                f"but got {len(encoder_channels)} stages with channels={encoder_channels}. "
                "Set HBC_REQUIRED_ENCODER_STAGES=0 to disable this strict check."
            )

        shared_channels = int(shared_channels or encoder_channels[0])
        self.shared_channels = shared_channels

        # 1) Foreground branch: head-free decoder + explicit foreground binary-logits head.
        self.foreground_decoder = ForegroundDecoder3D(encoder_channels, norm=norm)
        # Legacy alias for code that expects a root decoder attribute.
        self.root_decoder = self.foreground_decoder
        self.foreground_head = BinaryPredictionHead3D(
            encoder_channels[0],
            out_bits=1,
            hidden_channels=encoder_channels[0],
            norm=norm,
        )

        # 2) Group branch: E_i + F_i + root_prob -> R_i -> group decoder/head.
        self.group_attention_modulation = GroupAttentionModulation3D(encoder_channels, norm=norm)
        self.group_shared_decoder = TopologyAwareSharedDecoder3D(
            encoder_channels,
            out_channels=shared_channels,
            norm=norm,
        )
        self.group_head = BinaryPredictionHead3D(
            shared_channels,
            out_bits=self.num_group_bits,
            hidden_channels=shared_channels,
            norm=norm,
        )

        # 3) Leaf branch: E_i + F_i + G_i + root_prob + group_prob -> Q_i -> leaf decoder/head.
        self.leaf_attention_modulation = LeafAttentionModulation3D(
            encoder_channels,
            group_bits=self.num_group_bits,
            group_decoder_channels=self.group_shared_decoder.decoder_channels,
            norm=norm,
        )
        self.leaf_shared_decoder = TopologyAwareSharedDecoder3D(
            encoder_channels,
            out_channels=shared_channels,
            norm=norm,
        )
        self.leaf_head = BinaryPredictionHead3D(
            shared_channels,
            out_bits=self.num_inner_bits,
            hidden_channels=shared_channels,
            norm=norm,
        )

        # Compatibility aliases for existing Sem9 trainer/loss code that still uses "inner" naming.
        self.inner_shared_decoder = self.leaf_shared_decoder
        self.inner_head = self.leaf_head

    def reconstruct_from_outputs(self, outputs: Dict[str, object], threshold: float = 0.5) -> torch.Tensor:
        """Decode semantic labels from logits using the Sem9 codebook."""
        return self.semantic_codebook.decode_logits(
            outputs["node_logits"],
            root_logits=outputs.get("root_logits", None),
            threshold=threshold,
        )

    @staticmethod
    def _prob_from_logits(logits: torch.Tensor) -> torch.Tensor:
        """Numerically explicit sigmoid conversion used for attention/probability outputs."""
        return torch.sigmoid(logits.float()).to(logits.dtype)

    def forward(self, x: torch.Tensor, return_reconstruction: bool = True, **kwargs) -> Dict[str, object]:
        # 1) Shared encoder.
        encoder_features = self.encoder(x)  # [E0, E1, ..., E5]

        if len(encoder_features) != len(self.encoder_channels):
            raise RuntimeError(
                f"Encoder returned {len(encoder_features)} features, but encoder_channels has "
                f"{len(self.encoder_channels)} entries."
            )

        # 2) Foreground decoder and foreground binary-logits head.
        foreground_out = self.foreground_decoder(encoder_features)
        foreground_features = foreground_out["foreground_features"]  # [F0, F1, ..., F5]

        root_logits = self.foreground_head(foreground_features[0])
        root_prob = self._prob_from_logits(root_logits)

        outputs: Dict[str, object] = {
            "root_logits": root_logits,
            "root_prob": root_prob,
            # No auxiliary foreground heads in the strict manuscript architecture.
            "root_aux_logits": None,
            "hbc_encoding_mode": "semantic_9bit_total_seg",
            "semantic_codebook": self.semantic_codebook,
            "semantic_stage": getattr(self, "hbc_stage", "joint"),
            "encoder_features": encoder_features,
            "foreground_features": foreground_features,
            # Legacy key kept for old training/inference code.
            "prior_features": foreground_features,
        }

        if getattr(self, "hbc_root_only", False):
            outputs["root_only"] = True
            return outputs

        # 3) Group attention modulation and group prediction.
        group_modulated_features = self.group_attention_modulation(
            encoder_features,
            foreground_features,
            root_prob,
        )  # [R0, R1, ..., R5]

        group_feature, group_decoder_features = self.group_shared_decoder(
            group_modulated_features,
            return_features=True,
        )  # group_feature == G0; group_decoder_features == [G0, ..., G5]

        group_logits = self.group_head(group_feature)
        group_prob = self._prob_from_logits(group_logits)

        outputs.update(
            {
                "group_logits": group_logits,
                "group_prob": group_prob,
                "group_feature": group_feature,
                "group_decoder_features": group_decoder_features,
                "group_modulated_features": group_modulated_features,
                # Compatibility with the previous naming convention.
                "root_modulated_features": group_modulated_features,
            }
        )

        if getattr(self, "hbc_group_only", False):
            leaf_logits = torch.zeros(
                (group_logits.shape[0], self.num_inner_bits, *group_logits.shape[2:]),
                dtype=group_logits.dtype,
                device=group_logits.device,
            )
            leaf_prob = torch.zeros_like(leaf_logits)
            node_logits = torch.cat([group_logits, leaf_logits], dim=1)
            node_prob = torch.cat([group_prob, leaf_prob], dim=1)
            outputs.update(
                {
                    "leaf_logits": leaf_logits,
                    "leaf_prob": leaf_prob,
                    "inner_logits": leaf_logits,
                    "inner_prob": leaf_prob,
                    "node_logits": node_logits,
                    "node_prob": node_prob,
                    "group_only": True,
                }
            )
            return outputs

        # 4) Leaf attention modulation and leaf prediction.
        leaf_modulated_features = self.leaf_attention_modulation(
            encoder_features,
            foreground_features,
            group_decoder_features,
            root_prob,
            group_prob,
        )  # [Q0, Q1, ..., Q5]

        leaf_feature, leaf_decoder_features = self.leaf_shared_decoder(
            leaf_modulated_features,
            return_features=True,
        )  # leaf_feature == L0; leaf_decoder_features == [L0, ..., L5]

        leaf_logits = self.leaf_head(leaf_feature)
        leaf_prob = self._prob_from_logits(leaf_logits)

        node_logits = torch.cat([group_logits, leaf_logits], dim=1)
        node_prob = torch.cat([group_prob, leaf_prob], dim=1)

        outputs.update(
            {
                "leaf_logits": leaf_logits,
                "leaf_prob": leaf_prob,
                "leaf_feature": leaf_feature,
                "leaf_decoder_features": leaf_decoder_features,
                "leaf_modulated_features": leaf_modulated_features,
                # Compatibility aliases for existing code that still uses "inner".
                "inner_logits": leaf_logits,
                "inner_prob": leaf_prob,
                "inner_feature": leaf_feature,
                "inner_decoder_features": leaf_decoder_features,
                "group_modulated_features_for_inner": leaf_modulated_features,
                "node_logits": node_logits,
                "node_prob": node_prob,
                "node_valid_mask": torch.ones(
                    (x.shape[0], self.num_node_bits),
                    dtype=torch.bool,
                    device=x.device,
                ),
            }
        )

        if return_reconstruction:
            with torch.no_grad():
                outputs["reconstructed_label"] = self.reconstruct_from_outputs(outputs)

        return outputs


# -------------------------------------------------------------------------
# Backward compatibility
# -------------------------------------------------------------------------
# Some legacy trainers import `HBCNet` from nnunetv2.nets.hbc_net or
# nnunetv2.nets.hbc_net_sem9_total_seg. Keep this alias so trainer discovery
# and older training code do not fail.
HBCNet = HBCNetSem9TotalSeg

__all__ = [
    "BinaryPredictionHead3D",
    "ForegroundDecoder3D",
    "HBCNet",
    "HBCNetSem9TotalSeg",
    "UMambaEncEncoderAdapter",
]
