from __future__ import annotations

"""M6 ablation network for HBC-Net Sem9 TotalSeg.

Ablation ID: M6 - Affine-only Attention

Design goal
-----------
Keep the affine branches in both GAM and LAM, but remove the learned gate branches.
The gate is fixed to ones_like(E_i): R/Q = E + lambda * (alpha * E + beta).

The external training/validation interface is intentionally kept compatible
with the original HBC-Sem9 trainer/loss:
    root_logits:  [B, 1, *spatial]
    group_logits: [B, 4, *spatial]
    leaf_logits:  [B, 4, *spatial]
    node_logits:  [B, 8, *spatial] = concat(group_logits, leaf_logits)
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import os

import torch
from torch import nn

from .hbc_blocks import (
    GroupAttentionModulation3D,
    Norm3D,
    StrongEncoder3D,
    TopologyAwareSharedDecoder3D,
    _resize_like,
)
from .hbc_net import BinaryPredictionHead3D, ForegroundDecoder3D, UMambaEncEncoderAdapter
from .hbc_semantic9_codebook_total_seg import HBCSemantic9CodebookTotalSeg


class GroupAffineOnlyAttentionModulation3D(nn.Module):
    """GAM affine-only ablation.

    M6 removes the trainable gate branch and fixes g_i = 1:
        R = E + lambda * (alpha * E + beta)
    """

    def __init__(self, encoder_channels: Sequence[int], norm: str = "instance", residual_scale: float = 0.1):
        super().__init__()
        self.encoder_channels = list(encoder_channels)
        self.residual_scale = float(residual_scale)

        self.encoder_projs = nn.ModuleList()
        self.foreground_projs = nn.ModuleList()
        self.affines = nn.ModuleList()

        for c in self.encoder_channels:
            in_ch = c + c + 1
            self.encoder_projs.append(nn.Conv3d(c, c, 1, bias=False))
            self.foreground_projs.append(nn.Conv3d(c, c, 1, bias=False))
            self.affines.append(
                nn.Sequential(
                    nn.Conv3d(in_ch, c * 2, 1, bias=False),
                    Norm3D(c * 2, norm),
                )
            )

    def forward(
        self,
        encoder_features: Sequence[torch.Tensor],
        foreground_features: Sequence[torch.Tensor],
        root_prob: torch.Tensor,
    ) -> List[torch.Tensor]:
        if len(encoder_features) != len(self.encoder_channels):
            raise ValueError(f"Expected {len(self.encoder_channels)} encoder features, got {len(encoder_features)}.")
        if len(foreground_features) != len(self.encoder_channels):
            raise ValueError(f"Expected {len(self.encoder_channels)} foreground features, got {len(foreground_features)}.")
        if root_prob.shape[1] != 1:
            raise ValueError(f"root_prob must have 1 channel, got shape={tuple(root_prob.shape)}.")

        out: List[torch.Tensor] = []
        for e, p, e_proj, p_proj, affine in zip(
            encoder_features,
            foreground_features,
            self.encoder_projs,
            self.foreground_projs,
            self.affines,
        ):
            e_base = e
            e_cond = e_proj(e)
            p_cond = _resize_like(p, e_cond)
            p_cond = p_proj(p_cond)
            rp = root_prob.float().to(e_cond.dtype)
            rp = _resize_like(rp, e_cond)
            h = torch.cat([e_cond, p_cond, rp], dim=1)
            alpha, beta = affine(h).chunk(2, dim=1)
            alpha = torch.tanh(alpha)
            beta = torch.tanh(beta)
            gate = torch.ones_like(e_base)
            out.append(e_base + self.residual_scale * gate * (alpha * e_base + beta))
        return out


class LeafAffineOnlyAttentionModulation3D(nn.Module):
    """LAM affine-only ablation: Q = E + lambda * (alpha * E + beta)."""

    def __init__(
        self,
        encoder_channels: Sequence[int],
        group_bits: int,
        group_decoder_channels: Optional[Sequence[int]] = None,
        norm: str = "instance",
        residual_scale: float = 0.1,
    ):
        super().__init__()
        self.encoder_channels = list(encoder_channels)
        self.group_bits = int(group_bits)
        self.group_decoder_channels = list(group_decoder_channels or encoder_channels)
        self.residual_scale = float(residual_scale)
        if len(self.group_decoder_channels) != len(self.encoder_channels):
            raise ValueError(
                "group_decoder_channels must have the same length as encoder_channels: "
                f"{len(self.group_decoder_channels)} vs {len(self.encoder_channels)}"
            )

        self.encoder_projs = nn.ModuleList()
        self.foreground_projs = nn.ModuleList()
        self.group_projs = nn.ModuleList()
        self.affines = nn.ModuleList()

        for c, gc in zip(self.encoder_channels, self.group_decoder_channels):
            in_ch = c + c + c + 1 + self.group_bits
            self.encoder_projs.append(nn.Conv3d(c, c, 1, bias=False))
            self.foreground_projs.append(nn.Conv3d(c, c, 1, bias=False))
            self.group_projs.append(nn.Conv3d(gc, c, 1, bias=False))
            self.affines.append(
                nn.Sequential(
                    nn.Conv3d(in_ch, c * 2, 1, bias=False),
                    Norm3D(c * 2, norm),
                )
            )

    def forward(
        self,
        encoder_features: Sequence[torch.Tensor],
        foreground_features: Sequence[torch.Tensor],
        group_decoder_features: Sequence[torch.Tensor],
        root_prob: torch.Tensor,
        group_prob: torch.Tensor,
    ) -> List[torch.Tensor]:
        expected = len(self.encoder_channels)
        if len(encoder_features) != expected:
            raise ValueError(f"Expected {expected} encoder features, got {len(encoder_features)}.")
        if len(foreground_features) != expected:
            raise ValueError(f"Expected {expected} foreground features, got {len(foreground_features)}.")
        if len(group_decoder_features) != expected:
            raise ValueError(f"Expected {expected} group decoder features, got {len(group_decoder_features)}.")
        if root_prob.shape[1] != 1:
            raise ValueError(f"root_prob must have 1 channel, got shape={tuple(root_prob.shape)}.")
        if group_prob.shape[1] != self.group_bits:
            raise ValueError(f"group_prob must have {self.group_bits} channels, got shape={tuple(group_prob.shape)}.")

        out: List[torch.Tensor] = []
        for e, p, gfeat, e_proj, p_proj, g_proj, affine in zip(
            encoder_features,
            foreground_features,
            group_decoder_features,
            self.encoder_projs,
            self.foreground_projs,
            self.group_projs,
            self.affines,
        ):
            e_base = e
            e_cond = e_proj(e)
            p_cond = _resize_like(p, e_cond)
            p_cond = p_proj(p_cond)
            g_cond = _resize_like(gfeat, e_cond)
            g_cond = g_proj(g_cond)
            rp = root_prob.float().to(e_cond.dtype)
            rp = _resize_like(rp, e_cond)
            gp = group_prob.float().to(e_cond.dtype)
            gp = _resize_like(gp, e_cond)
            h = torch.cat([e_cond, p_cond, g_cond, rp, gp], dim=1)
            alpha, beta = affine(h).chunk(2, dim=1)
            alpha = torch.tanh(alpha)
            beta = torch.tanh(beta)
            gate = torch.ones_like(e_base)
            out.append(e_base + self.residual_scale * gate * (alpha * e_base + beta))
        return out


class HBCNetSem9AblationM6AffineOnlyAttention(nn.Module):
    """M6: full three-branch HBC-Net with affine-only GAM and affine-only LAM."""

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
        # Compatibility arguments from older HBCNet signatures.
        num_nodes: Optional[int] = None,
        root_index: int = 0,
        embed_dim: int = 32,
        max_codebook_nodes: int = 256,
        codebook=None,
        codebook_yaml: Optional[Union[str, Path]] = None,
    ):
        super().__init__()

        self.ablation_id = "M6_affine_only_attention"
        self.encoding_mode = (encoding_mode or os.environ.get("HBC_ENCODING_MODE", "semantic_9bit_total_seg")).lower()
        if self.encoding_mode not in {"semantic_9bit_total_seg", "semantic9", "hbc_sem9", "semantic_9bit"}:
            raise ValueError(
                "HBCNetSem9AblationM6AffineOnlyAttention expects semantic_9bit_total_seg mode, "
                f"got {self.encoding_mode!r}."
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
                "M6 is designed for Sem9: expected total=9, group=4, inner/leaf=4, "
                f"got total={self.num_total_bits}, group={self.num_group_bits}, inner={self.num_inner_bits}."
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
                    f"Missing: {missing}."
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

        required_stages = 6  # hard-fixed for fair M5-M8 ablation protocol
        if len(encoder_channels) != required_stages:
            raise ValueError(
                f"M6 hard-6 ablation expects {required_stages} encoder stages, "
                f"got {len(encoder_channels)} stages with channels={encoder_channels}."
            )

        shared_channels = int(shared_channels or encoder_channels[0])
        self.shared_channels = shared_channels

        self.foreground_decoder = ForegroundDecoder3D(encoder_channels, norm=norm)
        self.root_decoder = self.foreground_decoder
        self.foreground_head = BinaryPredictionHead3D(
            encoder_channels[0],
            out_bits=1,
            hidden_channels=encoder_channels[0],
            norm=norm,
        )

        self.group_attention_modulation = GroupAffineOnlyAttentionModulation3D(encoder_channels, norm=norm)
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

        self.leaf_attention_modulation = LeafAffineOnlyAttentionModulation3D(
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

        self.inner_shared_decoder = self.leaf_shared_decoder
        self.inner_head = self.leaf_head

    @staticmethod
    def _prob_from_logits(logits: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(logits.float()).to(logits.dtype)

    def reconstruct_from_outputs(self, outputs: Dict[str, object], threshold: float = 0.5) -> torch.Tensor:
        return self.semantic_codebook.decode_logits(
            outputs["node_logits"],
            root_logits=outputs.get("root_logits", None),
            threshold=threshold,
        )

    def forward(self, x: torch.Tensor, return_reconstruction: bool = True, **kwargs) -> Dict[str, object]:
        encoder_features = self.encoder(x)
        if len(encoder_features) != len(self.encoder_channels):
            raise RuntimeError(
                f"Encoder returned {len(encoder_features)} features, expected {len(self.encoder_channels)}."
            )

        foreground_out = self.foreground_decoder(encoder_features)
        foreground_features = foreground_out["foreground_features"]
        root_logits = self.foreground_head(foreground_features[0])
        root_prob = self._prob_from_logits(root_logits)

        outputs: Dict[str, object] = {
            "ablation_id": self.ablation_id,
            "root_logits": root_logits,
            "root_prob": root_prob,
            "root_aux_logits": None,
            "hbc_encoding_mode": "semantic_9bit_total_seg",
            "semantic_codebook": self.semantic_codebook,
            "semantic_stage": getattr(self, "hbc_stage", "joint"),
            "encoder_features": encoder_features,
            "foreground_features": foreground_features,
            "prior_features": foreground_features,
        }

        if getattr(self, "hbc_root_only", False):
            outputs["root_only"] = True
            return outputs

        # Group branch.
        group_modulated_features = self.group_attention_modulation(
            encoder_features,
            foreground_features,
            root_prob,
        )

        group_feature, group_decoder_features = self.group_shared_decoder(
            group_modulated_features,
            return_features=True,
        )
        group_logits = self.group_head(group_feature)
        group_prob = self._prob_from_logits(group_logits)

        outputs.update(
            {
                "group_logits": group_logits,
                "group_prob": group_prob,
                "group_feature": group_feature,
                "group_decoder_features": group_decoder_features,
                "group_modulated_features": group_modulated_features,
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

        # Leaf branch.
        leaf_modulated_features = self.leaf_attention_modulation(
            encoder_features,
            foreground_features,
            group_decoder_features,
            root_prob,
            group_prob,
        )

        leaf_feature, leaf_decoder_features = self.leaf_shared_decoder(
            leaf_modulated_features,
            return_features=True,
        )
        leaf_logits = self.leaf_head(leaf_feature)
        leaf_prob = self._prob_from_logits(leaf_logits)

        node_logits = torch.cat([group_logits, leaf_logits], dim=1)
        node_prob = torch.cat([group_prob, leaf_prob], dim=1)

        outputs.update(
            {
                "leaf_logits": leaf_logits,
                "leaf_prob": leaf_prob,
                "inner_logits": leaf_logits,
                "inner_prob": leaf_prob,
                "leaf_feature": leaf_feature,
                "leaf_decoder_features": leaf_decoder_features,
                "inner_feature": leaf_feature,
                "inner_decoder_features": leaf_decoder_features,
                "leaf_modulated_features": leaf_modulated_features,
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


# Backward-compatible aliases.
HBCNet = HBCNetSem9AblationM6AffineOnlyAttention
HBCNetSem9TotalSeg = HBCNetSem9AblationM6AffineOnlyAttention

__all__ = [
    "HBCNetSem9AblationM6AffineOnlyAttention",
    "HBCNetSem9TotalSeg",
    "HBCNet",
]
