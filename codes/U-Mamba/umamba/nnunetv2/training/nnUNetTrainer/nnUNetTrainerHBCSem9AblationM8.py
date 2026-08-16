from __future__ import annotations

"""nnU-Net trainer for HBC-Net Sem9 ablation M8.

M8: LAM without G_i

This trainer inherits the original Sem9 trainer and changes only the network
class built by build_network_architecture. Dataset, loss, metric, progressive
training, checkpointing and binary validation behavior stay aligned with the
original trainer.
"""

import os

from torch import nn

from dynamic_network_architectures.building_blocks.helper import (
    convert_dim_to_conv_op,
    get_matching_instancenorm,
)

try:
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainerHBCSem9 import (
        SEM9_ENCODING_ALIASES,
        _import_hbc_sem9_codebook_class,
        nnUNetTrainerHBCSem9,
    )
except ImportError:  # compatibility with older/alternate TotalSeg trainer file names
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainerHBCSem9TotalSeg import (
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
    """Return local stage lists and enforce a 6-stage encoder.

    This follows the fixed HBC-Net Sem9 ablation protocol. If nnU-Net plans
    contain only five stages, an additional anisotropic stage with stride [1,2,2]
    is appended locally. The plans on disk are not modified.
    """
    kernel_sizes = [list(k) for k in configuration_manager.conv_kernel_sizes]
    strides = [list(s) for s in configuration_manager.pool_op_kernel_sizes]
    n_conv_per_stage = list(configuration_manager.n_conv_per_stage_encoder)

    target_stages = 6  # hard-fixed for fair HBC-Net Sem9 ablation experiments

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
        n_conv_per_stage.append(int(os.environ.get("HBC_EXTRA_STAGE_N_CONV", str(n_conv_per_stage[-1]))))

    num_stages = len(kernel_sizes)
    features_per_stage = [
        min(configuration_manager.UNet_base_num_features * 2 ** i, configuration_manager.unet_max_num_features)
        for i in range(num_stages)
    ]

    if num_stages != len(configuration_manager.conv_kernel_sizes):
        print(
            "HBC ablation HARD-6 override: "
            f"stages {len(configuration_manager.conv_kernel_sizes)} -> {num_stages}, "
            f"extra_stride={extra_stride}, features_per_stage={features_per_stage}, "
            f"n_conv_per_stage={n_conv_per_stage}"
        )

    return num_stages, kernel_sizes, strides, n_conv_per_stage, features_per_stage


class nnUNetTrainerHBCSem9AblationM8(nnUNetTrainerHBCSem9):
    """M8 trainer: full GAM with LAM that removes continuous group decoder features"""

    @staticmethod
    def build_network_architecture(
        plans_manager,
        dataset_json,
        configuration_manager,
        num_input_channels,
        enable_deep_supervision=True,
    ):
        from nnunetv2.nets.hbc_net_ablation_m8_lam_no_group_feature import (
            HBCNetSem9AblationM8LAMNoGroupFeature,
        )

        encoding_mode = os.environ.get("HBC_ENCODING_MODE", "semantic_9bit_total_seg").lower()
        if encoding_mode not in SEM9_ENCODING_ALIASES:
            raise ValueError(
                "M8 trainer expects HBC_ENCODING_MODE=semantic_9bit_total_seg or compatible alias, "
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

        return HBCNetSem9AblationM8LAMNoGroupFeature(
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


__all__ = ["nnUNetTrainerHBCSem9AblationM8"]
