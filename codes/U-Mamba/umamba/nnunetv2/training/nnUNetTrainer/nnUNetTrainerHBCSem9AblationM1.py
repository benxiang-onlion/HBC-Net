from __future__ import annotations

"""nnU-Net trainer for HBC-Net Sem9 ablation M1.

M1: Single Decoder 9-bit

This trainer inherits the original Sem9 trainer and changes only:
  1) the network class built by build_network_architecture;
  2) progressive-stage parameter freezing behavior.

The dataset/preprocessor/loss/metric interfaces remain Sem9-compatible. The M1
network emits root_logits, group_logits and leaf_logits by splitting one 9-bit
head, so the original HBCSemantic9TotalSegLoss can be reused.
"""

import os

import torch
from torch import nn

from dynamic_network_architectures.building_blocks.helper import (
    convert_dim_to_conv_op,
    get_matching_instancenorm,
)

from nnunetv2.training.nnUNetTrainer.nnUNetTrainerHBCSem9 import (
    SEM9_ENCODING_ALIASES,
    _import_hbc_sem9_codebook_class,
    nnUNetTrainerHBCSem9,
)


def _parse_int_list_env(name: str, default):
    value = os.environ.get(name, "").strip()
    if not value:
        return list(default)
    value = value.replace("x", ",").replace("X", ",").replace(";", ",")
    out = [int(v.strip()) for v in value.split(",") if v.strip()]
    if not out:
        raise ValueError(f"Invalid {name}={value!r}")
    return out


def _make_fixed_six_stage_architecture_lists(configuration_manager):
    """Return local stage lists and enforce a 6-stage encoder by default.

    Some nnU-Net plans, especially for another dataset id, may contain only five
    encoder stages even when the HBC-Net paper architecture uses six scales. The
    full HBC-Net experiments used an extra anisotropic stage with stride [1,2,2],
    producing the last feature map size [8,5,5] for patch [128,160,160].

    This helper does not mutate nnU-Net's plans on disk. It only extends the
    lists passed to the network constructor.
    """
    kernel_sizes = [list(k) for k in configuration_manager.conv_kernel_sizes]
    strides = [list(s) for s in configuration_manager.pool_op_kernel_sizes]
    n_conv_per_stage = list(configuration_manager.n_conv_per_stage_encoder)

    target_stages = int(os.environ.get("HBC_REQUIRED_ENCODER_STAGES", "6"))
    if target_stages <= 0:
        target_stages = len(kernel_sizes)

    dim = len(kernel_sizes[0])
    extra_stride = _parse_int_list_env(
        "HBC_EXTRA_STAGE_STRIDE",
        [1, 2, 2] if dim == 3 else [2] * dim,
    )
    if len(extra_stride) != dim:
        raise ValueError(
            f"HBC_EXTRA_STAGE_STRIDE has dim {len(extra_stride)}, expected {dim}: {extra_stride}"
        )

    extra_kernel = _parse_int_list_env("HBC_EXTRA_STAGE_KERNEL", kernel_sizes[-1])
    if len(extra_kernel) != dim:
        raise ValueError(
            f"HBC_EXTRA_STAGE_KERNEL has dim {len(extra_kernel)}, expected {dim}: {extra_kernel}"
        )

    while len(kernel_sizes) < target_stages:
        kernel_sizes.append(list(extra_kernel))
        strides.append(list(extra_stride))
        # Keep the plans-style value. UMambaEncEncoderAdapter will simplify
        # deeper stages to one residual/Mamba block internally, matching the
        # original HBC-Net behavior.
        n_conv_per_stage.append(int(os.environ.get("HBC_EXTRA_STAGE_N_CONV", str(n_conv_per_stage[-1]))))

    num_stages = len(kernel_sizes)
    features_per_stage = [
        min(configuration_manager.UNet_base_num_features * 2 ** i, configuration_manager.unet_max_num_features)
        for i in range(num_stages)
    ]

    if num_stages != len(configuration_manager.conv_kernel_sizes):
        print(
            "HBC ablation fixed-6 override: "
            f"stages {len(configuration_manager.conv_kernel_sizes)} -> {num_stages}, "
            f"extra_stride={extra_stride}, features_per_stage={features_per_stage}, "
            f"n_conv_per_stage={n_conv_per_stage}"
        )

    return num_stages, kernel_sizes, strides, n_conv_per_stage, features_per_stage


class nnUNetTrainerHBCSem9AblationM1(nnUNetTrainerHBCSem9):
    """M1 trainer: single decoder directly predicts 9 semantic bits.

    Progressive training is kept as a loss curriculum if enabled. Because M1 has
    only one decoder/head, branch-wise freezing would be misleading and can leave
    the prediction head frozen during early stages. Therefore this subclass keeps
    all parameters trainable at every progressive stage.
    """

    @staticmethod
    def build_network_architecture(
        plans_manager,
        dataset_json,
        configuration_manager,
        num_input_channels,
        enable_deep_supervision=True,
    ):
        from nnunetv2.nets.hbc_net_ablation_m1_single_decoder import (
            HBCNetSem9AblationM1SingleDecoder,
        )

        encoding_mode = os.environ.get("HBC_ENCODING_MODE", "semantic_9bit_total_seg").lower()
        if encoding_mode not in SEM9_ENCODING_ALIASES:
            raise ValueError(
                "M1 trainer expects HBC_ENCODING_MODE=semantic_9bit_total_seg or compatible alias, "
                f"got {encoding_mode!r}."
            )

        CodebookCls = _import_hbc_sem9_codebook_class()
        semantic_json = os.environ.get(
            "HBC_SEMANTIC9_CODEBOOK",
            "/code/hbcnet/codes/configs/totalseg117_semantic9_144_paper_gray_codebook.json",
        )
        semantic_codebook = CodebookCls.from_json(semantic_json)

        (
            num_stages,
            kernel_sizes,
            strides,
            n_conv_per_stage,
            features_per_stage,
        ) = _make_fixed_six_stage_architecture_lists(configuration_manager)
        dim = len(kernel_sizes[0])
        conv_op = convert_dim_to_conv_op(dim)

        return HBCNetSem9AblationM1SingleDecoder(
            in_channels=num_input_channels,
            semantic_codebook=semantic_codebook,
            encoding_mode="semantic_9bit_total_seg",
            encoder_type=os.environ.get("HBC_ENCODER_TYPE", "umamba_enc"),
            input_size=configuration_manager.patch_size,
            n_stages=num_stages,
            features_per_stage=features_per_stage,
            conv_op=conv_op,
            kernel_sizes=kernel_sizes,
            strides=strides,
            n_conv_per_stage=n_conv_per_stage,
            conv_bias=True,
            norm_op=get_matching_instancenorm(conv_op),
            norm_op_kwargs={"eps": 1e-5, "affine": True},
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={"inplace": True},
            base_channels=int(os.environ.get("HBC_BASE_CHANNELS", "16")),
            norm=os.environ.get("HBC_NORM", "instance"),
        )

    def _set_requires_grad_for_stage(self, stage_name: str):
        """M1 has no separable root/group/leaf branches; keep all trainable.

        The progressive stage still changes loss weights and learning rate via
        the parent trainer. This isolates the M1 architectural ablation from a
        branch-freezing artifact.
        """
        trainable = 0
        for p in self.network.parameters():
            p.requires_grad = True
            trainable += p.numel()

        self.print_to_log_file(
            f"HBC-Sem9 M1 freeze stage={stage_name}: all parameters trainable; "
            f"trainable_params={trainable:,}, frozen_params=0. "
            "M1 uses progressive loss curriculum only because it has a single decoder/head.",
            also_print_to_console=True,
        )


__all__ = ["nnUNetTrainerHBCSem9AblationM1"]
