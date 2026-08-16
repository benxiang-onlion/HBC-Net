from __future__ import annotations

"""M1 ablation network for HBC-Net Sem9 TotalSeg.

Ablation ID: M1 - Single Decoder 9-bit

Design goal
-----------
Remove hierarchical decoding and predict all 9 semantic bits from a single
shared decoder. The external training/validation interface is intentionally kept
compatible with the original HBC-Sem9 trainer/loss:

    root_logits:  [B, 1, *spatial]
    group_logits: [B, 4, *spatial]
    leaf_logits:  [B, 4, *spatial]
    node_logits:  [B, 8, *spatial] = concat(group_logits, leaf_logits)

The 9-bit head internally predicts [root, group(4), leaf(4)] in one pass. This
allows the existing Sem9 codebook, loss, metric function and binary validation
wrapper to be reused without changing the dataset/preprocessor.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import math
import os
import importlib

import torch
from torch import nn

from .hbc_blocks import StrongEncoder3D, TopologyAwareSharedDecoder3D
from .hbc_net import BinaryPredictionHead3D, UMambaEncEncoderAdapter
from .hbc_semantic9_codebook_total_seg import HBCSemantic9CodebookTotalSeg


class HBCNetSem9AblationM1SingleDecoder(nn.Module):
    """Single-decoder 9-bit baseline for HBC-Net Sem9.

    Architecture:
        X -> shared U-Mamba/CNN encoder -> E0...E{N-1}
        E{N-1} bottom + E0...E{N-2} skips -> one decoder -> D0
        D0 -> BinaryPredictionHead3D(out_bits=9) -> sem9_logits
        sem9_logits[:, 0:1] -> root_logits
        sem9_logits[:, 1:5] -> group_logits
        sem9_logits[:, 5:9] -> leaf_logits

    This is a flat semantic-bit prediction baseline. It deliberately removes:
        - Foreground decoder branch as a separate branch
        - Group decoder branch
        - Leaf decoder branch
        - GroupAttentionModulation3D
        - LeafAttentionModulation3D

    The output dictionary mimics the full model so the original trainer/loss and
    binary validation can be reused.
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
        # Compatibility arguments from older HBCNet signatures.
        num_nodes: Optional[int] = None,
        root_index: int = 0,
        embed_dim: int = 32,
        max_codebook_nodes: int = 256,
        codebook=None,
        codebook_yaml: Optional[Union[str, Path]] = None,
    ):
        super().__init__()

        self.ablation_id = "M1_single_decoder_9bit"
        self.encoding_mode = (encoding_mode or os.environ.get("HBC_ENCODING_MODE", "semantic_9bit_total_seg")).lower()
        if self.encoding_mode not in {"semantic_9bit_total_seg", "semantic9", "hbc_sem9", "semantic_9bit"}:
            raise ValueError(
                "HBCNetSem9AblationM1SingleDecoder expects semantic_9bit_total_seg mode, "
                f"got {self.encoding_mode!r}."
            )
        self.encoding_mode = "semantic_9bit_total_seg"

        # Stage flags are set by the inherited trainer. M1 still computes all
        # logits, but the loss can use these flags/weights for root/group/joint
        # curriculum if desired.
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
                "M1 is designed for Sem9: expected total=9, group=4, inner/leaf=4, "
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

        required_stages = int(os.environ.get("HBC_REQUIRED_ENCODER_STAGES", "6"))
        if required_stages > 0 and len(encoder_channels) != required_stages:
            raise ValueError(
                f"M1 expects {required_stages} encoder stages, got {len(encoder_channels)} stages "
                f"with channels={encoder_channels}. Set HBC_REQUIRED_ENCODER_STAGES=0 to disable."
            )

        shared_channels = int(shared_channels or encoder_channels[0])
        self.shared_channels = shared_channels

        # Single decoder and single 9-bit head.
        self.single_decoder = TopologyAwareSharedDecoder3D(
            encoder_channels,
            out_channels=shared_channels,
            norm=norm,
        )
        self.single_head = BinaryPredictionHead3D(
            shared_channels,
            out_bits=self.num_total_bits,
            hidden_channels=shared_channels,
            norm=norm,
        )

        # Compatibility aliases. They intentionally point to the single path, so
        # external scripts that search for a decoder/head still find something.
        self.leaf_shared_decoder = self.single_decoder
        self.inner_shared_decoder = self.single_decoder
        self.leaf_head = self.single_head
        self.inner_head = self.single_head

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

        single_feature, single_decoder_features = self.single_decoder(
            encoder_features,
            return_features=True,
        )

        sem9_logits = self.single_head(single_feature)
        if sem9_logits.shape[1] != self.num_total_bits:
            raise RuntimeError(f"Expected 9 logits, got {tuple(sem9_logits.shape)}")

        root_logits = sem9_logits[:, 0:1]
        group_logits = sem9_logits[:, 1 : 1 + self.num_group_bits]
        leaf_logits = sem9_logits[:, 1 + self.num_group_bits : 1 + self.num_group_bits + self.num_inner_bits]

        root_prob = self._prob_from_logits(root_logits)
        group_prob = self._prob_from_logits(group_logits)
        leaf_prob = self._prob_from_logits(leaf_logits)
        node_logits = torch.cat([group_logits, leaf_logits], dim=1)
        node_prob = torch.cat([group_prob, leaf_prob], dim=1)

        outputs: Dict[str, object] = {
            "ablation_id": self.ablation_id,
            "root_logits": root_logits,
            "root_prob": root_prob,
            "group_logits": group_logits,
            "group_prob": group_prob,
            "leaf_logits": leaf_logits,
            "leaf_prob": leaf_prob,
            "inner_logits": leaf_logits,
            "inner_prob": leaf_prob,
            "node_logits": node_logits,
            "node_prob": node_prob,
            "sem9_logits": sem9_logits,
            "all_logits": sem9_logits,
            "hbc_encoding_mode": "semantic_9bit_total_seg",
            "semantic_codebook": self.semantic_codebook,
            "semantic_stage": getattr(self, "hbc_stage", "joint"),
            "encoder_features": encoder_features,
            "single_feature": single_feature,
            "single_decoder_features": single_decoder_features,
            # Compatibility keys. These are not true foreground/group/leaf
            # branches in M1, but keep external debugging code from crashing.
            "foreground_features": single_decoder_features,
            "prior_features": single_decoder_features,
            "group_feature": single_feature,
            "group_decoder_features": single_decoder_features,
            "leaf_feature": single_feature,
            "leaf_decoder_features": single_decoder_features,
            "inner_feature": single_feature,
            "inner_decoder_features": single_decoder_features,
            "root_aux_logits": None,
            "node_valid_mask": torch.ones(
                (x.shape[0], self.num_node_bits),
                dtype=torch.bool,
                device=x.device,
            ),
        }

        if getattr(self, "hbc_root_only", False):
            outputs["root_only"] = True
        if getattr(self, "hbc_group_only", False):
            outputs["group_only"] = True

        if return_reconstruction:
            with torch.no_grad():
                outputs["reconstructed_label"] = self.reconstruct_from_outputs(outputs)

        return outputs


# Backward-compatible aliases.
HBCNet = HBCNetSem9AblationM1SingleDecoder
HBCNetSem9TotalSeg = HBCNetSem9AblationM1SingleDecoder

__all__ = [
    "HBCNetSem9AblationM1SingleDecoder",
    "HBCNetSem9TotalSeg",
    "HBCNet",
]
