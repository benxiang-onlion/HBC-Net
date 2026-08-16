from __future__ import annotations

"""Flat-Hier control for HBC-Net / TotalSegmentator117.

Scientific purpose
------------------
Keep the HBC-Net hierarchy-conditioned architecture as intact as possible:
  - same U-Mamba encoder
  - same foreground branch
  - same foreground -> group conditioning
  - same group branch and 4-bit group auxiliary output
  - same group -> fine/leaf conditioning
  - same fine/leaf decoder
  - same progressive freezing / LR schedule

Change only the fine-level output formulation:
  HBC-Full: 4 leaf bits -> HBC decoding
  Flat-Hier: 118 categorical logits -> softmax/argmax

The existing HBC preprocessor is reused. Its target can be [B,10,...], where
channel 0 is the raw 0..117 label map and channels 1..9 are HBC targets.
"""

import os
from copy import deepcopy
from pathlib import Path
from types import MethodType
from typing import Dict

import numpy as np
import torch
from torch import nn, autocast

from nnunetv2.training.nnUNetTrainer.nnUNetTrainerHBCSem9 import (
    nnUNetTrainerHBCSem9,
    _import_hbc_sem9_codebook_class,
)
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.hbc_semantic9_total_seg_loss import _binary_dice_bce_loss


NUM_TOTAL_CLASSES = 118  # background + 117 foreground structures


def _extend_stage_list(values, target_len: int, name: str, append_value=None):
    """Return a mutable stage list with exactly target_len entries."""
    if values is None:
        raise RuntimeError(f"Missing architecture field {name!r} while forcing 6 stages")
    values = deepcopy(list(values))
    if not values:
        raise RuntimeError(f"Architecture field {name!r} is empty")
    if len(values) > target_len:
        return values[:target_len]
    while len(values) < target_len:
        value = values[-1] if append_value is None else append_value
        values.append(deepcopy(value))
    return values


def _force_six_stage_runtime_configuration(configuration_manager) -> None:
    """Align Flat-Hier's six-stage runtime topology exactly with HBC-Full.

    Scientific-control requirement:
      * start from the same 5-stage nnU-Net plan as HBC-Full;
      * append exactly one sixth encoder stage E5;
      * E5 reuses the deepest kernel and channel width;
      * E5 stride is anisotropic [1, 2, 2];
      * E5 has exactly one encoder block/conv;
      * decoder bookkeeping is extended to five decoder stages.

    This mirrors nnUNetTrainerHBCSem9.build_network_architecture so that the
    only intended Flat-Hier difference is the final 4-bit -> 118-class head.
    Nothing is written back to plans.json.
    """
    if os.environ.get("HBC_FORCE_6_STAGES", "0") != "1":
        raise RuntimeError(
            "Flat-Hier requires HBC_FORCE_6_STAGES=1; six encoder stages are a hard constraint."
        )

    required = int(os.environ.get("HBC_REQUIRED_ENCODER_STAGES", "6"))
    if required != 6:
        raise RuntimeError(
            f"Flat-Hier requires exactly 6 encoder stages, got HBC_REQUIRED_ENCODER_STAGES={required}"
        )

    cfg = configuration_manager.configuration

    # ------------------------------------------------------------------
    # Legacy nnU-Net / U-Mamba plans used by this project.
    # These are the fields consumed by nnUNetTrainerHBCSem9.
    # ------------------------------------------------------------------
    required_old_keys = (
        "pool_op_kernel_sizes",
        "conv_kernel_sizes",
        "n_conv_per_stage_encoder",
        "n_conv_per_stage_decoder",
    )
    missing = [k for k in required_old_keys if k not in cfg]

    if not missing:
        old_strides = deepcopy(cfg["pool_op_kernel_sizes"])
        old_kernels = deepcopy(cfg["conv_kernel_sizes"])
        old_enc = deepcopy(cfg["n_conv_per_stage_encoder"])
        old_dec = deepcopy(cfg["n_conv_per_stage_decoder"])

        num_stages = len(old_kernels)

        if num_stages == 5:
            # ----------------------------------------------------------
            # EXACT HBC-Full 5 -> 6 stage extension:
            #
            # kernel_sizes.append(list(kernel_sizes[-1]))
            # strides.append([1, 2, 2])
            # features_per_stage.append(features_per_stage[-1])
            # n_conv_per_stage.append(1)
            # num_stages = 6
            #
            # features_per_stage is computed inside HBC-Sem9 from
            # UNet_base_num_features/unet_max_num_features. Once these
            # configuration lists have length 6, the parent builder
            # produces [32, 64, 128, 256, 320, 320], which is exactly
            # equivalent to appending features_per_stage[-1].
            # ----------------------------------------------------------
            cfg["conv_kernel_sizes"] = deepcopy(old_kernels)
            cfg["conv_kernel_sizes"].append(list(old_kernels[-1]))

            cfg["pool_op_kernel_sizes"] = deepcopy(old_strides)
            cfg["pool_op_kernel_sizes"].append([1, 2, 2])

            cfg["n_conv_per_stage_encoder"] = list(old_enc)
            cfg["n_conv_per_stage_encoder"].append(1)

            # Five decoder transitions are required for a six-stage encoder.
            # HBCNet itself is built by the HBC-Sem9 parent; this field keeps
            # nnU-Net configuration bookkeeping internally consistent.
            cfg["n_conv_per_stage_decoder"] = list(old_dec)
            if len(cfg["n_conv_per_stage_decoder"]) == 4:
                cfg["n_conv_per_stage_decoder"].append(cfg["n_conv_per_stage_decoder"][-1])

        elif num_stages == 6:
            # Idempotent/reload path: accept only the exact HBC-Full E5.
            if list(cfg["pool_op_kernel_sizes"][-1]) != [1, 2, 2]:
                raise RuntimeError(
                    "Flat-Hier received an already-6-stage configuration, but E5 stride is not "
                    f"the HBC-Full stride [1, 2, 2]: {cfg['pool_op_kernel_sizes'][-1]}"
                )
            if int(cfg["n_conv_per_stage_encoder"][-1]) != 1:
                raise RuntimeError(
                    "Flat-Hier received an already-6-stage configuration, but E5 encoder block count "
                    f"is not the HBC-Full value 1: {cfg['n_conv_per_stage_encoder'][-1]}"
                )
        else:
            raise RuntimeError(
                "HBC_FORCE_6_STAGES=1 expects the base nnU-Net plan to have 5 stages "
                f"(or an already aligned 6-stage runtime config), got {num_stages}."
            )

        final_strides = [list(x) for x in cfg["pool_op_kernel_sizes"]]
        final_kernels = [list(x) for x in cfg["conv_kernel_sizes"]]
        final_enc = list(cfg["n_conv_per_stage_encoder"])
        final_dec = list(cfg["n_conv_per_stage_decoder"])
        plan_format = "legacy U-Mamba/nnU-Net"

        # For the exact HBC-Full topology there are 4 x-downsamplings and
        # 5 y/z-downsamplings: cumulative stride [16, 32, 32].
        spatial_dims = len(final_strides[0])
        cfg["num_pool_per_axis"] = [
            sum(int(stage[d]) > 1 for stage in final_strides[1:])
            for d in range(spatial_dims)
        ]

    # ------------------------------------------------------------------
    # Compatibility path for newer architecture/arch_kwargs plans.
    # Keep the same scientific 5 -> 6 extension if such plans are used.
    # ------------------------------------------------------------------
    else:
        arch = cfg.get("architecture")
        if not (isinstance(arch, dict) and isinstance(arch.get("arch_kwargs"), dict)):
            raise RuntimeError(
                "Flat-Hier could not identify a supported nnU-Net plans format. "
                f"Missing legacy keys={missing}. Available configuration keys={sorted(cfg.keys())}"
            )

        kw = arch["arch_kwargs"]
        for key in ("kernel_sizes", "strides", "features_per_stage"):
            if key not in kw or kw[key] is None:
                raise RuntimeError(f"Missing architecture.arch_kwargs.{key} while forcing HBC-aligned 6 stages")

        old_strides = deepcopy(kw["strides"])
        num_stages = int(kw.get("n_stages", len(kw["kernel_sizes"])))

        if num_stages == 5:
            kw["kernel_sizes"] = deepcopy(list(kw["kernel_sizes"]))
            kw["kernel_sizes"].append(deepcopy(kw["kernel_sizes"][-1]))

            kw["strides"] = deepcopy(list(kw["strides"]))
            kw["strides"].append([1, 2, 2])

            kw["features_per_stage"] = deepcopy(list(kw["features_per_stage"]))
            kw["features_per_stage"].append(kw["features_per_stage"][-1])

            enc_key = None
            for candidate in ("n_conv_per_stage", "n_blocks_per_stage", "n_conv_per_stage_encoder"):
                if candidate in kw:
                    enc_key = candidate
                    break
            if enc_key is None:
                raise RuntimeError("Missing encoder per-stage block list in architecture.arch_kwargs")
            kw[enc_key] = list(kw[enc_key])
            kw[enc_key].append(1)

            for dec_key in ("n_conv_per_stage_decoder", "n_blocks_per_stage_decoder"):
                if dec_key in kw and len(kw[dec_key]) == 4:
                    kw[dec_key] = list(kw[dec_key]) + [kw[dec_key][-1]]

            kw["n_stages"] = 6

        elif num_stages == 6:
            if list(kw["strides"][-1]) != [1, 2, 2]:
                raise RuntimeError(
                    "Already-6-stage architecture does not match HBC-Full E5 stride [1, 2, 2]: "
                    f"{kw['strides'][-1]}"
                )
        else:
            raise RuntimeError(
                f"HBC-aligned Flat-Hier expects 5 or 6 stages, got n_stages={num_stages}"
            )

        final_strides = [list(x) for x in kw["strides"]]
        final_kernels = [list(x) for x in kw["kernel_sizes"]]
        final_enc = None
        for candidate in ("n_conv_per_stage", "n_blocks_per_stage", "n_conv_per_stage_encoder"):
            if candidate in kw:
                final_enc = list(kw[candidate])
                break
        final_dec = None
        for candidate in ("n_conv_per_stage_decoder", "n_blocks_per_stage_decoder"):
            if candidate in kw:
                final_dec = list(kw[candidate])
                break
        plan_format = "new architecture/arch_kwargs"

    # ------------------------------------------------------------------
    # Hard scientific-control checks.
    # ------------------------------------------------------------------
    if len(final_strides) != 6:
        raise RuntimeError(f"HBC-aligned strides must have 6 entries, got {final_strides}")
    if len(final_kernels) != 6:
        raise RuntimeError(f"HBC-aligned kernel sizes must have 6 entries, got {final_kernels}")
    if final_enc is None or len(final_enc) != 6:
        raise RuntimeError(f"HBC-aligned encoder stage list must have 6 entries, got {final_enc}")
    if list(final_strides[-1]) != [1, 2, 2]:
        raise RuntimeError(f"HBC-aligned E5 stride must be [1, 2, 2], got {final_strides[-1]}")
    if int(final_enc[-1]) != 1:
        raise RuntimeError(f"HBC-aligned E5 encoder block count must be 1, got {final_enc[-1]}")
    if final_dec is not None and len(final_dec) != 5:
        raise RuntimeError(f"Six encoder stages require 5 decoder entries, got {final_dec}")

    patch = [int(i) for i in configuration_manager.patch_size]
    cumulative = [1] * len(final_strides[0])
    for stride in final_strides:
        for d, value in enumerate(stride):
            cumulative[d] *= int(value)

    if any(p % c != 0 for p, c in zip(patch, cumulative)):
        raise RuntimeError(
            f"Patch size {patch} is incompatible with HBC-aligned six-stage strides {final_strides} "
            f"(cumulative stride={cumulative})."
        )

    deepest = [p // c for p, c in zip(patch, cumulative)]

    print("\n[Flat-Hier] HBC-Full-aligned 6-stage configuration", flush=True)
    print(f"  plans format:   {plan_format}", flush=True)
    print(f"  old strides:    {old_strides}", flush=True)
    print(f"  new strides:    {final_strides}", flush=True)
    print(f"  kernels:        {final_kernels}", flush=True)
    print(f"  encoder stages: {final_enc}", flush=True)
    print(f"  decoder stages: {final_dec}", flush=True)
    print(f"  patch:          {patch}", flush=True)
    print(f"  cumulative:     {cumulative}", flush=True)
    print(f"  deepest map:    {deepest}\n", flush=True)

def _extract_raw_class_target(target: torch.Tensor) -> torch.Tensor:
    """Return raw categorical labels as [B,1,D,H,W] long tensor.

    Supported targets:
      [B,1,...]  raw label map
      [B,10,...] channel 0 raw label + channels 1..9 HBC maps

    A 9-channel bit-only target is intentionally rejected because a categorical
    control must not reconstruct labels from predicted/ambiguous bit patterns.
    """
    if target.ndim < 4:
        raise ValueError(f"Unexpected target shape: {tuple(target.shape)}")
    if target.shape[1] == 1:
        raw = target[:, 0:1]
    elif target.shape[1] >= 10:
        raw = target[:, 0:1]
    else:
        raise RuntimeError(
            "Flat-Hier requires the raw categorical label in target channel 0. "
            f"Got target shape={tuple(target.shape)}. Expected [B,1,...] or [B,10,...]."
        )
    return raw.long()


def _replace_last_conv3d(head: nn.Module, out_channels: int) -> nn.Module:
    """Replace the last Conv3d inside a prediction head, preserving its geometry.

    This lets Flat-Hier reuse the complete HBC fine prediction head refinement
    stack and change only the final projection dimensionality (4 -> 118).
    """
    convs = [(name, mod) for name, mod in head.named_modules() if isinstance(mod, nn.Conv3d)]
    if not convs:
        raise RuntimeError(
            f"Could not find a Conv3d inside fine prediction head {head.__class__.__name__}. "
            "Upload the HBC network file and replace this helper with an explicit head definition."
        )
    target_name, old = convs[-1]
    if old.out_channels != 4:
        raise RuntimeError(
            "Safety check failed: expected the HBC fine head's last Conv3d to output 4 leaf bits, "
            f"but found out_channels={old.out_channels} at {target_name!r}."
        )

    new = nn.Conv3d(
        in_channels=old.in_channels,
        out_channels=int(out_channels),
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        dilation=old.dilation,
        groups=old.groups,
        bias=old.bias is not None,
        padding_mode=old.padding_mode,
    )
    new = new.to(device=old.weight.device, dtype=old.weight.dtype)

    # PyTorch's Conv3d constructor initializes the new categorical projection.
    # No trained HBC weights are copied into this control.
    if target_name == "":
        return new

    parent = head
    parts = target_name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new)
    return head


class FlatHierCompositeLoss(nn.Module):
    """HBC auxiliary root/group losses + categorical final segmentation loss.

    Root and group supervision exactly reuse the HBC Dice+BCE definition/masks.
    The fine-level objective is conventional nnU-Net Dice+CE over 118 classes.
    Progressive stage weights are set by the parent trainer schedule:
      root:  root=1, group=0, class=0
      group: root=1, group=1, class=0
      fine/joint: root=1, group=1, class=1
    unless environment overrides specify other lambda values.
    """

    def __init__(self, codebook, batch_dice: bool, is_ddp: bool, ignore_label: int | None = None):
        super().__init__()
        self.codebook = codebook
        self.lambda_root = 1.0
        self.lambda_group = 1.0
        self.lambda_class = 1.0

        self.class_loss = DC_and_CE_loss(
            {
                "batch_dice": bool(batch_dice),
                "smooth": 1e-5,
                "do_bg": False,
                "ddp": bool(is_ddp),
            },
            {},
            weight_ce=1,
            weight_dice=1,
            ignore_label=ignore_label,
            dice_class=MemoryEfficientSoftDiceLoss,
        )

    def forward(self, outputs: Dict[str, torch.Tensor], target: torch.Tensor) -> torch.Tensor:
        device = outputs["root_logits"].device
        targets = self.codebook.targets_from_label_or_maps(target)
        bits = targets["binary_target"].to(device)
        valid_mask = targets["valid_mask"].to(device)
        fg_mask = targets["foreground_mask"].to(device)

        root_logits = outputs["root_logits"].float()
        root_target = bits[:, 0:1]
        root_loss, _, _ = _binary_dice_bce_loss(root_logits, root_target, valid_mask)
        total = self.lambda_root * root_loss

        if self.lambda_group > 0:
            if "group_logits" not in outputs:
                raise KeyError("Flat-Hier expected group_logits when group loss is active")
            group_logits = outputs["group_logits"].float()
            group_target = bits[:, 1:5]
            if group_logits.shape[1] != 4:
                raise RuntimeError(f"Expected 4 group logits, got {tuple(group_logits.shape)}")
            group_loss, _, _ = _binary_dice_bce_loss(group_logits, group_target, fg_mask)
            total = total + self.lambda_group * group_loss

        if self.lambda_class > 0:
            class_logits = outputs.get("leaf_logits", outputs.get("inner_logits", outputs.get("class_logits", None)))
            if class_logits is None:
                raise KeyError(
                    "Flat-Hier expected the fine branch to return leaf_logits/inner_logits/class_logits"
                )
            if class_logits.shape[1] != NUM_TOTAL_CLASSES:
                raise RuntimeError(
                    f"Expected {NUM_TOTAL_CLASSES} categorical logits, got shape={tuple(class_logits.shape)}"
                )
            raw = _extract_raw_class_target(target).to(device)
            total = total + self.lambda_class * self.class_loss(class_logits.float(), raw)

        return total


def _flat_hier_reconstruct_from_outputs(net: nn.Module, outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Return categorical reconstruction for Flat-Hier.

    HBC-Full reconstructs a label map by decoding semantic bit logits. Flat-Hier
    replaces the 4-bit fine head with 118 categorical logits, so those logits
    must never be passed to the semantic-9 codebook decoder.
    """
    class_logits = outputs.get(
        "leaf_logits",
        outputs.get("inner_logits", outputs.get("class_logits", None)),
    )
    if class_logits is None:
        raise KeyError(
            "Flat-Hier reconstruction expected leaf_logits/inner_logits/class_logits"
        )
    if class_logits.ndim < 4 or class_logits.shape[1] != NUM_TOTAL_CLASSES:
        raise RuntimeError(
            f"Flat-Hier reconstruction expected {NUM_TOTAL_CLASSES} categorical logits, "
            f"got shape={tuple(class_logits.shape)}"
        )

    # Match segmentation-map convention: [B, 1, ...]. This output is only the
    # reconstructed categorical label map; training still uses the raw 118-way
    # logits in FlatHierCompositeLoss.
    return class_logits.argmax(dim=1, keepdim=True)


class FlatHierCategoricalInferenceWrapper(nn.Module):
    """Expose only the 118 categorical logits to nnU-Net sliding-window inference.

    The underlying HBC/Flat-Hier network returns a dictionary containing root,
    group and fine/class outputs. nnUNetPredictor expects a tensor whose channel
    dimension is the segmentation-head dimension. For Flat-Hier that tensor is
    the 118-way fine prediction.
    """

    def __init__(self, network: nn.Module):
        super().__init__()
        self.network = network

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.network(x)

        if torch.is_tensor(outputs):
            class_logits = outputs
        elif isinstance(outputs, dict):
            class_logits = outputs.get(
                "leaf_logits",
                outputs.get("inner_logits", outputs.get("class_logits", None)),
            )
        else:
            raise TypeError(
                "Flat-Hier inference expected network output to be a tensor or dict, "
                f"got {type(outputs).__name__}"
            )

        if class_logits is None:
            raise KeyError(
                "Flat-Hier categorical inference expected "
                "leaf_logits/inner_logits/class_logits"
            )
        if class_logits.ndim < 4 or class_logits.shape[1] != NUM_TOTAL_CLASSES:
            raise RuntimeError(
                f"Flat-Hier categorical inference expected {NUM_TOTAL_CLASSES} logits, "
                f"got shape={tuple(class_logits.shape)}"
            )

        return class_logits


class nnUNetTrainerFlatHier(nnUNetTrainerHBCSem9):
    """Hierarchy-conditioned categorical control for HBC-Net."""

    @staticmethod
    def build_network_architecture(
        plans_manager,
        dataset_json,
        configuration_manager,
        num_input_channels,
        enable_deep_supervision=True,
    ):
        codebook_path = os.environ.get("HBC_SEMANTIC9_CODEBOOK", "").strip()
        if not codebook_path:
            raise RuntimeError(
                "For Flat-Hier, HBC_SEMANTIC9_CODEBOOK must be explicitly set to the SAME binary "
                "codebook JSON used by HBC-Full. Do not rely on a stale default path."
            )
        if not Path(codebook_path).is_file():
            raise FileNotFoundError(f"HBC_SEMANTIC9_CODEBOOK not found: {codebook_path}")

        # Six encoder stages are a hard Flat-Hier constraint. Patch only the
        # in-memory ConfigurationManager before delegating to HBC-Sem9, so the
        # parent trainer and all downstream nnU-Net logic see a consistent
        # 6-stage encoder / 5-stage decoder topology.
        _force_six_stage_runtime_configuration(configuration_manager)

        # Build the exact HBC-Full network first (same encoder, decoders, modulation).
        net = nnUNetTrainerHBCSem9.build_network_architecture(
            plans_manager,
            dataset_json,
            configuration_manager,
            num_input_channels,
            enable_deep_supervision,
        )

        # Replace only the final fine/leaf projection: 4 HBC leaf bits -> 118 classes.
        if hasattr(net, "leaf_head"):
            net.leaf_head = _replace_last_conv3d(net.leaf_head, NUM_TOTAL_CLASSES)
            head_name = "leaf_head"
        elif hasattr(net, "inner_head"):
            net.inner_head = _replace_last_conv3d(net.inner_head, NUM_TOTAL_CLASSES)
            head_name = "inner_head"
        else:
            raise RuntimeError(
                "Could not find net.leaf_head or net.inner_head. "
                "The uploaded trainer implies one of these names. If your network file uses another name, "
                "change this explicit lookup rather than silently modifying another layer."
            )

        net.flat_hier = True
        net.flat_hier_num_classes = NUM_TOTAL_CLASSES
        net.flat_hier_replaced_head = head_name

        # HBC-Full's forward() always calls self.reconstruct_from_outputs(outputs).
        # That method decodes semantic bit channels and therefore cannot consume
        # Flat-Hier's 118 categorical fine logits. Override only this instance's
        # reconstruction behavior at trainer build time; the shared HBC network
        # implementation remains untouched.
        net.reconstruct_from_outputs = MethodType(_flat_hier_reconstruct_from_outputs, net)
        net.flat_hier_reconstruction = "categorical_argmax"
        return net

    def _build_loss(self):
        CodebookCls = _import_hbc_sem9_codebook_class()
        codebook_path = os.environ["HBC_SEMANTIC9_CODEBOOK"]
        codebook = CodebookCls.from_json(codebook_path)

        ignore_label = int(getattr(codebook, "ignore_label", -1))
        return FlatHierCompositeLoss(
            codebook=codebook,
            batch_dice=bool(self.configuration_manager.batch_dice),
            is_ddp=bool(self.is_ddp),
            ignore_label=ignore_label,
        )

    def _set_loss_weights_for_stage(self, stage):
        self.loss.lambda_root = float(stage.lambda_root)
        self.loss.lambda_group = float(stage.lambda_group)
        self.loss.lambda_class = float(stage.lambda_inner)
        self.print_to_log_file(
            f"Flat-Hier loss stage={stage.name}: root={self.loss.lambda_root}, "
            f"group={self.loss.lambda_group}, class={self.loss.lambda_class}",
            also_print_to_console=True,
        )

    def initialize(self):
        super().initialize()
        self._flat_hier_sanity_report()

    def _flat_hier_sanity_report(self):
        net = self.network.module if hasattr(self.network, "module") else self.network
        total = sum(p.numel() for p in net.parameters())
        trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
        self.print_to_log_file(
            "FLAT-HIER SANITY: "
            f"head={getattr(net, 'flat_hier_replaced_head', 'unknown')}, "
            f"classes={getattr(net, 'flat_hier_num_classes', 'unknown')}, "
            f"total_params={total:,}, trainable_params_at_init={trainable:,}, "
            f"patch={list(self.configuration_manager.patch_size)}, batch={self.batch_size}, "
            f"codebook={os.environ.get('HBC_SEMANTIC9_CODEBOOK')}",
            also_print_to_console=True,
        )

    def perform_actual_validation(self, save_probabilities: bool = False):
        """Full-volume 118-class categorical validation for Flat-Hier.

        This deliberately does *not* call the HBC-Sem9 parent implementation.
        HBC-Sem9 validates nine binary maps, whereas Flat-Hier's final task is a
        conventional mutually-exclusive 118-class segmentation (background +
        117 foreground structures).

        Validation pipeline:
          1. force the hierarchy network into a complete ``joint`` forward;
          2. expose only the 118-way class logits through
             :class:`FlatHierCategoricalInferenceWrapper`;
          3. run nnU-Net sliding-window inference on every validation case;
          4. export standard nnU-Net categorical predictions;
          5. evaluate the exported label maps against ``gt_segmentations`` with
             nnU-Net's standard ``compute_metrics_on_folder``.

        ``HBC_FLATHIER_VAL_ON_DEVICE=0`` is the default because accumulating a
        full 118-channel volume on GPU can consume several GiB. Patch inference
        still runs on the configured CUDA device; only sliding-window
        accumulation is moved off-device.
        """
        if os.environ.get("HBC_FLATHIER_SKIP_FULL_VALIDATION", "0") == "1":
            self.print_to_log_file(
                "Flat-Hier: skipping full 118-class validation because "
                "HBC_FLATHIER_SKIP_FULL_VALIDATION=1.",
                also_print_to_console=True,
            )
            return None

        import torch.distributed as dist
        from batchgenerators.utilities.file_and_folder_operations import join, maybe_mkdir_p
        from nnunetv2.evaluation.evaluate_predictions import compute_metrics_on_folder
        from nnunetv2.inference.export_prediction import export_prediction_from_logits
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        from nnunetv2.inference.sliding_window_prediction import compute_gaussian
        from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDataset
        from nnunetv2.utilities.helpers import empty_cache
        from nnunetv2.utilities.label_handling.label_handling import convert_labelmap_to_one_hot
        from tqdm import tqdm

        original_network = self.network
        base_network = original_network.module if hasattr(original_network, "module") else original_network

        old_stage = getattr(base_network, "hbc_stage", None)
        old_root_only = getattr(base_network, "hbc_root_only", False)
        old_group_only = getattr(base_network, "hbc_group_only", False)

        # Full categorical inference requires the complete hierarchy-conditioned
        # fine branch regardless of the progressive stage at which a checkpoint
        # was written. This does not change requires_grad or optimizer state.
        setattr(base_network, "hbc_stage", "joint")
        setattr(base_network, "hbc_root_only", False)
        setattr(base_network, "hbc_group_only", False)

        tile_step_size = float(os.environ.get("HBC_FLATHIER_VAL_TILE_STEP", "0.5"))
        perform_on_device = os.environ.get("HBC_FLATHIER_VAL_ON_DEVICE", "0") == "1"
        max_cases = int(os.environ.get("HBC_FLATHIER_VAL_MAX_CASES", "0"))

        validation_output_folder = join(self.output_folder, "validation_118class")
        maybe_mkdir_p(validation_output_folder)

        _, val_keys = self.do_split()
        if self.is_ddp:
            val_keys = val_keys[self.local_rank :: dist.get_world_size()]

        if max_cases > 0:
            val_keys = val_keys[:max_cases]
            self.print_to_log_file(
                f"Flat-Hier 118-class validation debug mode: validating first {len(val_keys)} cases on this rank",
                also_print_to_console=True,
            )

        dataset_val = nnUNetDataset(
            self.preprocessed_dataset_folder,
            val_keys,
            folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage,
            num_images_properties_loading_threshold=0,
        )

        # The wrapped network is already on the correct device. Avoid calling .to()
        # on a possible DDP wrapper after DDP initialization.
        inference_network = FlatHierCategoricalInferenceWrapper(original_network)
        inference_network.eval()
        self.network = inference_network

        predictor = nnUNetPredictor(
            tile_step_size=tile_step_size,
            use_gaussian=True,
            # Semantic TotalSegmentator labels are left/right sensitive and the
            # HBC trainer disables mirroring during training for the same reason.
            use_mirroring=False,
            perform_everything_on_device=perform_on_device,
            device=self.device,
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=False,
        )

        predictor.manual_initialization(
            self.network,
            self.plans_manager,
            self.configuration_manager,
            None,
            self.dataset_json,
            self.__class__.__name__,
            self.inference_allowed_mirroring_axes,
        )

        actual_heads = int(predictor.label_manager.num_segmentation_heads)
        if actual_heads != NUM_TOTAL_CLASSES:
            raise RuntimeError(
                "Flat-Hier full validation requires the nnU-Net label manager to expose "
                f"{NUM_TOTAL_CLASSES} segmentation heads, but got {actual_heads}. "
                "Check that dataset.json is Dataset401_TotalSegmentator117 with labels 0..117."
            )

        self.print_to_log_file(
            "Flat-Hier actual validation: 118-class categorical sliding-window inference; "
            f"cases_on_rank={len(val_keys)}, tile_step_size={tile_step_size}, "
            f"perform_everything_on_device={perform_on_device}, "
            f"save_probabilities={bool(save_probabilities)}; output={validation_output_folder}",
            also_print_to_console=True,
        )

        try:
            for case_id in tqdm(
                val_keys,
                desc="Flat-Hier 118-class validation",
                disable=(self.is_ddp and self.local_rank != 0),
            ):
                self.print_to_log_file(f"predicting {case_id}")
                data, seg, properties = dataset_val.load_case(case_id)

                if self.is_cascaded:
                    data = np.vstack(
                        (
                            data,
                            convert_labelmap_to_one_hot(
                                seg[-1],
                                self.label_manager.foreground_labels,
                                output_dtype=data.dtype,
                            ),
                        )
                    )

                if isinstance(data, np.ndarray):
                    # copy avoids PyTorch warnings about non-writable NumPy views
                    data_for_pred = torch.from_numpy(data.copy()).float()
                else:
                    data_for_pred = data.float()

                # With 118 channels, GPU-side accumulation of the complete volume
                # may OOM even though individual tiles fit. If explicitly enabled
                # and it fails, retry the case with CPU accumulation.
                with torch.no_grad():
                    try:
                        prediction = predictor.predict_sliding_window_return_logits(data_for_pred)
                    except torch.OutOfMemoryError as e:
                        if not predictor.perform_everything_on_device:
                            raise
                        self.print_to_log_file(
                            f"Flat-Hier validation GPU accumulation OOM for {case_id}: {e}. "
                            "Retrying with perform_everything_on_device=False.",
                            also_print_to_console=True,
                        )
                        empty_cache(self.device)
                        predictor.perform_everything_on_device = False
                        prediction = predictor.predict_sliding_window_return_logits(data_for_pred)

                prediction = prediction.detach().cpu().float()
                if prediction.ndim < 4 or prediction.shape[0] != NUM_TOTAL_CLASSES:
                    raise RuntimeError(
                        f"{case_id}: expected [{NUM_TOTAL_CLASSES}, ...] categorical logits from "
                        f"sliding-window inference, got shape={tuple(prediction.shape)}"
                    )

                # Standard nnU-Net export performs the resampling back to the
                # original image geometry and converts categorical logits to the
                # final label map through the dataset's normal LabelManager.
                output_filename_truncated = join(validation_output_folder, case_id)
                export_prediction_from_logits(
                    prediction,
                    properties,
                    self.configuration_manager,
                    self.plans_manager,
                    self.dataset_json,
                    output_filename_truncated,
                    save_probabilities,
                )

                del prediction, data_for_pred, data, seg
                empty_cache(self.device)

        finally:
            # Always restore the training network object and its previous stage
            # flags, even if prediction/export fails partway through validation.
            self.network = original_network
            if old_stage is not None:
                setattr(base_network, "hbc_stage", old_stage)
            setattr(base_network, "hbc_root_only", old_root_only)
            setattr(base_network, "hbc_group_only", old_group_only)
            compute_gaussian.cache_clear()
            empty_cache(self.device)

        if self.is_ddp:
            dist.barrier()

        metrics = None
        if self.local_rank == 0:
            metrics = compute_metrics_on_folder(
                join(self.preprocessed_dataset_folder_base, "gt_segmentations"),
                validation_output_folder,
                join(validation_output_folder, "summary.json"),
                self.plans_manager.image_reader_writer_class(),
                self.dataset_json["file_ending"],
                self.label_manager.foreground_regions
                if self.label_manager.has_regions
                else self.label_manager.foreground_labels,
                self.label_manager.ignore_label,
                chill=True,
            )

            mean_dice = metrics.get("foreground_mean", {}).get("Dice", float("nan"))
            self.print_to_log_file(
                "Flat-Hier 118-class validation complete",
                also_print_to_console=True,
            )
            self.print_to_log_file(
                f"Mean Validation Dice (117 foreground classes): {mean_dice}",
                also_print_to_console=True,
            )
            self.print_to_log_file(
                f"Validation summary: {join(validation_output_folder, 'summary.json')}",
                also_print_to_console=True,
            )

        return metrics

    @staticmethod
    def _confusion_counts(class_logits: torch.Tensor, raw_target: torch.Tensor):
        pred = class_logits.argmax(1)
        target = raw_target[:, 0].long()
        valid = (target >= 0) & (target < NUM_TOTAL_CLASSES)
        p = pred[valid].long()
        g = target[valid].long()
        idx = g * NUM_TOTAL_CLASSES + p
        conf = torch.bincount(idx, minlength=NUM_TOTAL_CLASSES * NUM_TOTAL_CLASSES)
        conf = conf.reshape(NUM_TOTAL_CLASSES, NUM_TOTAL_CLASSES).float()
        tp = torch.diag(conf)
        fp = conf.sum(0) - tp
        fn = conf.sum(1) - tp
        return tp[1:], fp[1:], fn[1:]  # exclude background

    def validation_step(self, batch: dict) -> dict:
        """Always compute categorical validation Dice, even during early progressive stages.

        During root/group stages the fine branch is frozen/untrained, so early categorical
        validation Dice is expected to be low. This is intentional and avoids switching the
        validation metric definition across stages.
        """
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        if isinstance(target, (list, tuple)):
            target = target[0]
        target = target.to(self.device, non_blocking=True)

        net = self.network.module if hasattr(self.network, "module") else self.network
        old_stage = getattr(net, "hbc_stage", None)
        old_root_only = getattr(net, "hbc_root_only", False)
        old_group_only = getattr(net, "hbc_group_only", False)

        # Force a complete forward for metrics without changing requires_grad/freezing.
        setattr(net, "hbc_stage", "joint")
        setattr(net, "hbc_root_only", False)
        setattr(net, "hbc_group_only", False)

        amp_enabled = (os.environ.get("HBC_USE_AMP", "0") == "1") and self.device.type == "cuda"
        try:
            with torch.no_grad():
                with autocast(device_type="cuda", enabled=amp_enabled):
                    outputs = self.network(data)
                    loss = self.loss(outputs, target)
        finally:
            if old_stage is not None:
                setattr(net, "hbc_stage", old_stage)
            setattr(net, "hbc_root_only", old_root_only)
            setattr(net, "hbc_group_only", old_group_only)

        class_logits = outputs.get("leaf_logits", outputs.get("inner_logits", outputs.get("class_logits", None)))
        if class_logits is None or class_logits.shape[1] != NUM_TOTAL_CLASSES:
            raise RuntimeError(
                f"Flat-Hier validation did not receive 118 class logits. Keys={list(outputs.keys())}"
            )
        raw = _extract_raw_class_target(target)
        tp, fp, fn = self._confusion_counts(class_logits.float(), raw)

        return {
            "loss": loss.detach().cpu().numpy(),
            "tp_hard": tp.detach().cpu().numpy(),
            "fp_hard": fp.detach().cpu().numpy(),
            "fn_hard": fn.detach().cpu().numpy(),
        }


class nnUNetTrainerFlatHierTotalSeg(nnUNetTrainerFlatHier):
    """Alias for explicit TotalSegmentator naming."""
    pass


__all__ = ["FlatHierCategoricalInferenceWrapper", "nnUNetTrainerFlatHier", "nnUNetTrainerFlatHierTotalSeg"]
