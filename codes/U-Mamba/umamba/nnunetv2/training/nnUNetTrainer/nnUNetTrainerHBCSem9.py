from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import importlib
import json
import os
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch import autocast

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


SEM9_ENCODING_ALIASES = {
    "semantic_9bit_total_seg",
    "semantic9",
    "hbc_sem9",
    "semantic_9bit",
}


def _import_hbc_sem9_network_class():
    """Import the upgraded HBC-Net Sem9 network class lazily.

    Lazy import avoids failing nnU-Net trainer discovery before the actual
    network build step if another legacy trainer in the same folder is imported.
    """
    errors = []
    for module_name in (
        "nnunetv2.nets.hbc_net",
        "nnunetv2.nets.hbc_net_sem9_total_seg",
    ):
        try:
            module = importlib.import_module(module_name)
            if hasattr(module, "HBCNetSem9TotalSeg"):
                return getattr(module, "HBCNetSem9TotalSeg")
            if hasattr(module, "HBCNet"):
                return getattr(module, "HBCNet")
            errors.append(f"{module_name}: no HBCNetSem9TotalSeg/HBCNet")
        except Exception as e:
            errors.append(f"{module_name}: {repr(e)}")
    raise ImportError(
        "Could not import HBCNetSem9TotalSeg. Tried:\n  " + "\n  ".join(errors)
    )


def _import_hbc_sem9_codebook_class():
    errors = []
    for module_name, class_name in (
        ("nnunetv2.nets.hbc_semantic9_codebook_total_seg", "HBCSemantic9CodebookTotalSeg"),
        ("nnunetv2.nets.hbc_semantic9_codebook", "HBCSemantic9Codebook"),
    ):
        try:
            module = importlib.import_module(module_name)
            if hasattr(module, class_name):
                return getattr(module, class_name)
            errors.append(f"{module_name}: no {class_name}")
        except Exception as e:
            errors.append(f"{module_name}: {repr(e)}")
    raise ImportError(
        "Could not import a Sem9 codebook class. Tried:\n  " + "\n  ".join(errors)
    )


def _import_hbc_sem9_loss_symbols():
    """Return (LossClass, metric_fn).

    The exact filename/class name may differ slightly across project versions,
    so this tries the most likely Sem9 TotalSeg names and raises a detailed
    error if none exists.
    """
    candidates = (
        ("nnunetv2.training.loss.hbc_semantic9_total_seg_loss", "HBCSemantic9TotalSegLoss"),
        ("nnunetv2.training.loss.hbc_semantic9_loss", "HBCSemantic9Loss"),
        ("nnunetv2.training.loss.hbc_semantic9_total_seg", "HBCSemantic9TotalSegLoss"),
    )
    errors = []
    for module_name, loss_class_name in candidates:
        try:
            module = importlib.import_module(module_name)
            if not hasattr(module, loss_class_name):
                errors.append(f"{module_name}: no {loss_class_name}")
                continue
            loss_cls = getattr(module, loss_class_name)
            metric_fn = getattr(module, "bit_level_tp_fp_fn_from_outputs", None)
            if metric_fn is None:
                errors.append(f"{module_name}: no bit_level_tp_fp_fn_from_outputs")
                continue
            return loss_cls, metric_fn
        except Exception as e:
            errors.append(f"{module_name}: {repr(e)}")
    raise ImportError(
        "Could not import Sem9 loss symbols. Please add/update a Sem9 loss file. "
        "Tried:\n  " + "\n  ".join(errors)
    )


class HBCNNUNetLossWrapper(nn.Module):
    def __init__(self, hbc_loss: nn.Module):
        super().__init__()
        self.hbc_loss = hbc_loss

    def forward(self, outputs, labels):
        return self.hbc_loss(outputs, labels)["loss"]


class HBCBinaryInferenceWrapper(nn.Module):
    """Return native HBC-Sem9 binary logits for sliding-window validation.

    Output channels:
      0     root bit
      1-4   group bits
      5-8   leaf/inner bits

    This wrapper does not decode to full semantic classes.
    """

    def __init__(self, network: nn.Module):
        super().__init__()
        self.network = network

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.network(x)

        if torch.is_tensor(outputs):
            return outputs

        root_logits = outputs["root_logits"]
        group_logits = outputs["group_logits"]
        leaf_logits = outputs.get("leaf_logits", outputs.get("inner_logits", None))
        if leaf_logits is None:
            raise KeyError("Network outputs must contain 'leaf_logits' or compatibility key 'inner_logits'.")

        return torch.cat([root_logits, group_logits, leaf_logits], dim=1)


@dataclass
class HBCProgressiveStage:
    name: str
    end_epoch: int
    lr: float
    lambda_root: float
    lambda_group: float
    lambda_inner: float


class HBCConstantLRScheduler:
    def __init__(self, optimizer):
        self.optimizer = optimizer

    def step(self, *args, **kwargs):
        return None

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):
        return None


class nnUNetTrainerHBCSem9(nnUNetTrainer):
    """nnU-Net trainer for HBC-Net Sem9 TotalSeg.

    Network encoding:
      root_logits:  [B, 1, D, H, W]
      group_logits: [B, 4, D, H, W]
      leaf_logits:  [B, 4, D, H, W]

    Native binary validation returns 9 logits:
      root + 4 group bits + 4 leaf/inner bits.

    This class intentionally keeps the training loop, checkpoint handling,
    progressive schedule, optimizer logic, mirroring override, and binary
    validation style aligned with the existing HBC trainer. Only the Sem8-specific
    components are upgraded to Sem9.
    """

    initial_lr = float(os.environ.get("HBC_INITIAL_LR", "1e-3"))

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        unpack_dataset: bool = True,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self._override_batch_and_patch_size()

        self.hbc_encoding_mode = os.environ.get("HBC_ENCODING_MODE", "semantic_9bit_total_seg").lower()
        if self.hbc_encoding_mode not in SEM9_ENCODING_ALIASES:
            raise ValueError(
                "This trainer expects HBC_ENCODING_MODE=semantic_9bit_total_seg "
                f"or compatible alias, got {self.hbc_encoding_mode!r}."
            )

        self.num_epochs = int(os.environ.get("HBC_NUM_EPOCHS", self.num_epochs))
        self.num_iterations_per_epoch = int(os.environ.get("HBC_NUM_ITERATIONS_PER_EPOCH", self.num_iterations_per_epoch))
        self.num_val_iterations_per_epoch = int(os.environ.get("HBC_NUM_VAL_ITERATIONS_PER_EPOCH", self.num_val_iterations_per_epoch))
        self.save_every = int(os.environ.get("HBC_SAVE_EVERY", self.save_every))

        self.enable_deep_supervision = False
        self.hbc_progressive_training = os.environ.get("HBC_PROGRESSIVE_TRAINING", "0") == "1"
        self.hbc_progressive_stages = self._build_progressive_stages()
        self.hbc_active_stage_idx: Optional[int] = None
        self.hbc_net_para_report_written = False

        self.print_to_log_file(
            f"HBC-Sem9 trainer settings: num_epochs={self.num_epochs}, "
            f"num_iterations_per_epoch={self.num_iterations_per_epoch}, "
            f"num_val_iterations_per_epoch={self.num_val_iterations_per_epoch}, save_every={self.save_every}",
            also_print_to_console=True,
        )

    def set_deep_supervision_enabled(self, enabled: bool):
        self.enable_deep_supervision = False

    @staticmethod
    def _parse_patch_size(value: str) -> list[int]:
        value = value.replace("x", ",").replace("X", ",").replace(" ", ",")
        out = [int(v.strip()) for v in value.split(",") if v.strip()]
        if not out or any(v <= 0 for v in out):
            raise ValueError(f"Invalid HBC_PATCH_SIZE={value}")
        return out

    def _override_batch_and_patch_size(self):
        cfg = self.configuration_manager.configuration
        old_batch_size = int(cfg["batch_size"])
        old_patch_size = list(map(int, cfg["patch_size"]))

        if os.environ.get("HBC_BATCH_SIZE") is not None:
            cfg["batch_size"] = int(os.environ["HBC_BATCH_SIZE"])
            self.batch_size = int(os.environ["HBC_BATCH_SIZE"])

        if os.environ.get("HBC_PATCH_SIZE") is not None:
            ps = self._parse_patch_size(os.environ["HBC_PATCH_SIZE"])
            if len(ps) != len(old_patch_size):
                raise ValueError(f"HBC_PATCH_SIZE dimension mismatch: got {ps}, expected len {len(old_patch_size)}")
            cfg["patch_size"] = ps

        self.print_to_log_file(
            f"HBC manual override: batch_size {old_batch_size} -> {cfg['batch_size']}, "
            f"patch_size {old_patch_size} -> {cfg['patch_size']}",
            also_print_to_console=True,
        )

    @staticmethod
    def build_network_architecture(
        plans_manager,
        dataset_json,
        configuration_manager,
        num_input_channels,
        enable_deep_supervision=True,
    ):
        from torch import nn
        from dynamic_network_architectures.building_blocks.helper import (
            convert_dim_to_conv_op,
            get_matching_instancenorm,
        )

        encoding_mode = os.environ.get("HBC_ENCODING_MODE", "semantic_9bit_total_seg").lower()
        if encoding_mode not in SEM9_ENCODING_ALIASES:
            raise ValueError(
                "This Sem9 trainer build function expects HBC_ENCODING_MODE=semantic_9bit_total_seg "
                f"or compatible alias, got {encoding_mode!r}."
            )

        HBCNetSem9TotalSeg = _import_hbc_sem9_network_class()
        CodebookCls = _import_hbc_sem9_codebook_class()

        semantic_json = os.environ.get(
            "HBC_SEMANTIC9_CODEBOOK",
            "/code/hbcnet/codes/configs/totalseg117_semantic9_144_paper_gray_codebook.json",
        )
        semantic_codebook = CodebookCls.from_json(semantic_json)

        num_stages = len(configuration_manager.conv_kernel_sizes)
        dim = len(configuration_manager.conv_kernel_sizes[0])
        conv_op = convert_dim_to_conv_op(dim)

        kernel_sizes = [list(k) for k in configuration_manager.conv_kernel_sizes]
        strides = [list(s) for s in configuration_manager.pool_op_kernel_sizes]

        features_per_stage = [
            min(configuration_manager.UNet_base_num_features * 2 ** i, configuration_manager.unet_max_num_features)
            for i in range(num_stages)
        ]

        n_conv_per_stage = configuration_manager.n_conv_per_stage_encoder
        if isinstance(n_conv_per_stage, int):
            n_conv_per_stage = [n_conv_per_stage] * num_stages
        else:
            n_conv_per_stage = list(n_conv_per_stage)

        # ---------------------------------------------------------------------
        # HBC-Sem9 manuscript architecture requires six encoder stages E0-E5.
        # The current nnU-Net plan may only provide five stages:
        #   E0: 128x160x160
        #   E1: 64x80x80
        #   E2: 32x40x40
        #   E3: 16x20x20
        #   E4: 8x10x10
        # We append one anisotropic stage with stride=(1,2,2), producing:
        #   E5: 8x5x5
        # ---------------------------------------------------------------------
        force_6_stages = os.environ.get("HBC_FORCE_6_STAGES", "1") == "1"

        if force_6_stages and num_stages == 5:
            kernel_sizes.append(list(kernel_sizes[-1]))
            strides.append([1, 2, 2])
            features_per_stage.append(features_per_stage[-1])
            n_conv_per_stage.append(1)
            num_stages = 6

        elif force_6_stages and num_stages != 6:
            raise ValueError(
                f"HBC_FORCE_6_STAGES=1 expects the nnU-Net plan to have 5 or 6 stages, "
                f"but got num_stages={num_stages}. "
                f"kernel_sizes={kernel_sizes}, strides={strides}"
            )

        return HBCNetSem9TotalSeg(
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

    def _build_progressive_stages(self) -> list[HBCProgressiveStage]:
        schedule = os.environ.get(
            "HBC_PROGRESSIVE_SCHEDULE",
            "root:10:1e-3;group:40:5e-4;inner:100:3e-4;joint:250:1e-4",
        )
        root_w = float(os.environ.get("HBC_LAMBDA_ROOT", "1.0"))
        group_w = float(os.environ.get("HBC_LAMBDA_GROUP", "1.0"))
        inner_w = float(os.environ.get("HBC_LAMBDA_INNER", os.environ.get("HBC_LAMBDA_LEAF", "1.0")))

        stages = []
        for item in schedule.split(";"):
            if not item.strip():
                continue

            name, end_epoch, lr = item.split(":")
            name = name.strip().lower()
            end_epoch = int(end_epoch)
            lr = float(lr)

            if name == "root":
                stages.append(HBCProgressiveStage(name, end_epoch, lr, root_w, 0.0, 0.0))
            elif name == "group":
                stages.append(HBCProgressiveStage(name, end_epoch, lr, root_w, group_w, 0.0))
            elif name in {"inner", "leaf", "joint"}:
                stages.append(HBCProgressiveStage(name, end_epoch, lr, root_w, group_w, inner_w))
            else:
                raise ValueError(f"Unknown progressive stage: {name}")

        if not stages:
            raise ValueError("HBC_PROGRESSIVE_SCHEDULE produced no stages")

        return sorted(stages, key=lambda s: s.end_epoch)

    def _get_progressive_stage_idx(self, epoch: int) -> int:
        for i, stage in enumerate(self.hbc_progressive_stages):
            if epoch < stage.end_epoch:
                return i
        return len(self.hbc_progressive_stages) - 1

    def _set_stage_flags(self, stage: str):
        if self.network is None:
            return
        stage = stage.lower()
        setattr(self.network, "hbc_stage", stage)
        setattr(self.network, "hbc_root_only", stage == "root")
        setattr(self.network, "hbc_group_only", stage == "group")

    def _set_requires_grad_for_stage(self, stage_name: str):
        stage = stage_name.lower()
        trainable = frozen = 0

        for name, p in self.network.named_parameters():
            lname = name.lower()

            is_encoder = lname.startswith("encoder.")

            is_foreground = (
                lname.startswith("foreground_decoder")
                or lname.startswith("foreground_head")
                or lname.startswith("root_decoder")
            )

            is_group_attention = lname.startswith("group_attention_modulation")
            is_group = (
                lname.startswith("group_shared_decoder")
                or lname.startswith("group_head")
            )

            is_leaf_attention = lname.startswith("leaf_attention_modulation")
            is_leaf = (
                lname.startswith("leaf_shared_decoder")
                or lname.startswith("leaf_head")
                or lname.startswith("inner_shared_decoder")
                or lname.startswith("inner_head")
            )

            if stage == "root":
                req = is_encoder or is_foreground
            elif stage == "group":
                req = is_encoder or is_foreground or is_group_attention or is_group
            elif stage in {"inner", "leaf", "joint"}:
                req = True
            else:
                req = True

            p.requires_grad = req
            trainable += p.numel() if req else 0
            frozen += 0 if req else p.numel()

        self.print_to_log_file(
            f"HBC-Sem9 freeze stage={stage}: trainable_params={trainable:,}, frozen_params={frozen:,}",
            also_print_to_console=True,
        )

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = (
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        )

        if os.environ.get("HBC_DISABLE_LR_MIRRORING", "1") == "1":
            mirror_axes = None
            self.print_to_log_file(
                "HBC: disabled mirroring augmentation for left/right-sensitive semantic labels",
                also_print_to_console=True,
            )

        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes

    def _set_loss_weights_for_stage(self, stage: HBCProgressiveStage):
        loss = self.loss.hbc_loss

        if hasattr(loss, "lambda_root"):
            loss.lambda_root = stage.lambda_root
        if hasattr(loss, "lambda_group"):
            loss.lambda_group = stage.lambda_group
        if hasattr(loss, "lambda_inner"):
            loss.lambda_inner = stage.lambda_inner
        if hasattr(loss, "lambda_leaf"):
            loss.lambda_leaf = stage.lambda_inner

        self.print_to_log_file(
            f"HBC-Sem9 loss stage={stage.name}: "
            f"root={stage.lambda_root}, group={stage.lambda_group}, inner/leaf={stage.lambda_inner}",
            also_print_to_console=True,
        )

    def _make_optimizer_for_current_trainable_params(self, lr: float):
        wd = float(os.environ.get("HBC_WEIGHT_DECAY", str(getattr(self, "weight_decay", 3e-5))))
        params = [p for p in self.network.parameters() if p.requires_grad]
        if not params:
            raise RuntimeError("No trainable parameters in current stage")
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)

    def _apply_progressive_stage(self, idx: int):
        if self.network is None or self.loss is None:
            return

        stage = self.hbc_progressive_stages[idx]
        self.print_to_log_file(
            f"Switching to HBC-Sem9 stage {idx}: name={stage.name}, end_epoch={stage.end_epoch}, lr={stage.lr}",
            also_print_to_console=True,
        )

        self._set_stage_flags(stage.name)
        self._set_requires_grad_for_stage(stage.name)
        self._set_loss_weights_for_stage(stage)

        self.optimizer = self._make_optimizer_for_current_trainable_params(stage.lr)
        self.lr_scheduler = HBCConstantLRScheduler(self.optimizer)
        self.initial_lr = stage.lr
        self.hbc_active_stage_idx = idx
        self._maybe_write_net_para_report(stage.name)

    def _maybe_update_progressive_stage(self):
        if self.network is None or self.loss is None:
            return

        if not self.hbc_progressive_training:
            self._set_stage_flags("standard")
            self._maybe_write_net_para_report("standard")
            return

        idx = self._get_progressive_stage_idx(int(getattr(self, "current_epoch", 0)))
        if self.hbc_active_stage_idx != idx:
            self._apply_progressive_stage(idx)

    def _maybe_write_net_para_report(self, stage_name: str):
        if self.hbc_net_para_report_written or self.network is None:
            return

        log_dir = Path(os.environ.get("HBC_NET_PARA_LOG_DIR", "/code/hbcnet/log/net_para"))
        log_dir.mkdir(parents=True, exist_ok=True)

        patch_size = list(map(int, self.configuration_manager.configuration["patch_size"]))
        batch_size = int(self.configuration_manager.configuration["batch_size"])
        total = sum(p.numel() for p in self.network.parameters())
        trainable = sum(p.numel() for p in self.network.parameters() if p.requires_grad)

        info = {
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "stage": stage_name,
            "encoding_mode": "semantic_9bit_total_seg",
            "batch_size": batch_size,
            "patch_size": patch_size,
            "total_params": total,
            "trainable_params": trainable,
            "frozen_params": total - trainable,
            "binary_maps": [
                "root",
                "group_b0",
                "group_b1",
                "group_b2",
                "group_b3",
                "leaf_b0",
                "leaf_b1",
                "leaf_b2",
                "leaf_b3",
            ],
        }

        base = (
            f"{info['timestamp']}_{self.__class__.__name__}_fold{self.fold}_"
            f"stage-{stage_name}_bs{batch_size}_patch{'x'.join(map(str, patch_size))}"
        )

        (log_dir / f"{base}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

        with (log_dir / f"{base}.txt").open("w", encoding="utf-8") as f:
            f.write(json.dumps(info, indent=2, ensure_ascii=False))
            f.write("\n\n===== NETWORK =====\n")
            f.write(str(self.network))
            f.write("\n\n===== PARAMETERS =====\n")
            for n, p in self.network.named_parameters():
                f.write(f"{n}: shape={tuple(p.shape)}, numel={p.numel()}, requires_grad={p.requires_grad}\n")

        self.hbc_net_para_report_written = True

        self.print_to_log_file(
            f"HBC-Sem9 net/parameter report saved: {log_dir / (base + '.txt')}",
            also_print_to_console=True,
        )
        self.print_to_log_file(
            f"HBC-Sem9 parameter summary: total_params={total:,}, "
            f"trainable_params={trainable:,}, frozen_params={total - trainable:,}",
            also_print_to_console=True,
        )

    def configure_optimizers(self):
        self.initial_lr = float(os.environ.get("HBC_INITIAL_LR", "1e-3"))
        wd = float(os.environ.get("HBC_WEIGHT_DECAY", str(getattr(self, "weight_decay", 3e-5))))

        opt = torch.optim.AdamW(self.network.parameters(), lr=self.initial_lr, weight_decay=wd)

        if self.hbc_progressive_training:
            return opt, HBCConstantLRScheduler(opt)

        try:
            from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler

            return opt, PolyLRScheduler(opt, self.initial_lr, self.num_epochs)
        except Exception:
            return opt, torch.optim.lr_scheduler.CosineAnnealingLR(
                opt,
                T_max=max(int(self.num_epochs), 1),
                eta_min=1e-6,
            )

    def load_checkpoint(self, filename_or_checkpoint):
        """Progressive-safe checkpoint loading.

        Progressive training rebuilds optimizer parameter groups at each stage.
        Therefore optimizer_state from a previous stage may not match the newly
        constructed optimizer after restart. In that case, we still restore:
          - network weights
          - current_epoch
          - logger state
          - grad scaler when compatible
        and rebuild optimizer for the current progressive stage.
        """
        if not self.was_initialized:
            self.initialize()

        if isinstance(filename_or_checkpoint, (str, Path)):
            checkpoint = torch.load(filename_or_checkpoint, map_location=self.device)
        else:
            checkpoint = filename_or_checkpoint

        if hasattr(self.network, "module"):
            network = self.network.module
        else:
            network = self.network

        state_dict = checkpoint["network_weights"]
        new_state_dict = {}
        for k, v in state_dict.items():
            key = k[7:] if k.startswith("module.") else k
            new_state_dict[key] = v
        network.load_state_dict(new_state_dict)

        self.current_epoch = int(checkpoint.get("current_epoch", 0))

        if "logging" in checkpoint:
            try:
                self.logger.load_checkpoint(checkpoint["logging"])
            except Exception as e:
                self.print_to_log_file(
                    f"HBC checkpoint warning: could not restore logger state: {e}",
                    also_print_to_console=True,
                )

        if self.hbc_progressive_training:
            idx = self._get_progressive_stage_idx(self.current_epoch)
            self._apply_progressive_stage(idx)

        if "optimizer_state" in checkpoint and checkpoint["optimizer_state"] is not None:
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer_state"])
                self.print_to_log_file(
                    "HBC checkpoint: optimizer state restored.",
                    also_print_to_console=True,
                )
            except ValueError as e:
                self.print_to_log_file(
                    "HBC checkpoint: optimizer state does not match current progressive stage. "
                    "Skipping optimizer_state and continuing with a freshly rebuilt optimizer. "
                    f"Original error: {e}",
                    also_print_to_console=True,
                )

        if self.grad_scaler is not None and "grad_scaler_state" in checkpoint and checkpoint["grad_scaler_state"] is not None:
            try:
                self.grad_scaler.load_state_dict(checkpoint["grad_scaler_state"])
            except Exception as e:
                self.print_to_log_file(
                    f"HBC checkpoint warning: could not restore grad scaler state: {e}",
                    also_print_to_console=True,
                )

        self.print_to_log_file(
            f"HBC checkpoint loaded safely. current_epoch={self.current_epoch}",
            also_print_to_console=True,
        )

    def _build_loss(self):
        CodebookCls = _import_hbc_sem9_codebook_class()
        LossCls, _ = _import_hbc_sem9_loss_symbols()

        codebook_path = os.environ.get(
            "HBC_SEMANTIC9_CODEBOOK",
            "/code/hbcnet/codes/configs/totalseg117_semantic9_144_paper_gray_codebook.json",
        )
        codebook = CodebookCls.from_json(codebook_path)

        lambda_root = float(os.environ.get("HBC_LAMBDA_ROOT", "1.0"))
        lambda_group = float(os.environ.get("HBC_LAMBDA_GROUP", "1.0"))
        lambda_inner = float(os.environ.get("HBC_LAMBDA_INNER", os.environ.get("HBC_LAMBDA_LEAF", "1.0")))

        try:
            loss = LossCls(
                codebook,
                lambda_root=lambda_root,
                lambda_group=lambda_group,
                lambda_inner=lambda_inner,
            )
        except TypeError:
            loss = LossCls(
                codebook,
                lambda_root=lambda_root,
                lambda_group=lambda_group,
                lambda_leaf=lambda_inner,
            )

        return HBCNNUNetLossWrapper(loss)

    @staticmethod
    def _assert_finite_tensor(name: str, value: torch.Tensor):
        if not torch.isfinite(value).all():
            finite = torch.isfinite(value)
            raise RuntimeError(
                f"Non-finite tensor detected in {name}: "
                f"shape={tuple(value.shape)}, finite_ratio={finite.float().mean().item():.6f}"
            )

    def train_step(self, batch: dict) -> dict:
        self._maybe_update_progressive_stage()

        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        if isinstance(target, (list, tuple)):
            target = target[0]
        target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)

        amp_enabled = (os.environ.get("HBC_USE_AMP", "0") == "1") and self.device.type == "cuda"
        with autocast(device_type="cuda", enabled=amp_enabled):
            output = self.network(data)
            loss = self.loss(output, target)

        self._assert_finite_tensor("root_logits", output["root_logits"])

        if "group_logits" in output:
            self._assert_finite_tensor("group_logits", output["group_logits"])

        if not output.get("group_only", False):
            if "leaf_logits" in output:
                self._assert_finite_tensor("leaf_logits", output["leaf_logits"])
            elif "inner_logits" in output:
                self._assert_finite_tensor("inner_logits", output["inner_logits"])

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss detected before backward: {loss.item()}")

        if amp_enabled and self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.network.parameters(),
                float(os.environ.get("HBC_GRAD_CLIP", "5.0")),
            )
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.network.parameters(),
                float(os.environ.get("HBC_GRAD_CLIP", "5.0")),
            )
            self.optimizer.step()

        return {"loss": loss.detach().cpu().numpy()}

    def validation_step(self, batch: dict) -> dict:
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        if isinstance(target, (list, tuple)):
            target = target[0]
        target = target.to(self.device, non_blocking=True)

        amp_enabled = (os.environ.get("HBC_USE_AMP", "0") == "1") and self.device.type == "cuda"

        with torch.no_grad():
            with autocast(device_type="cuda", enabled=amp_enabled):
                outputs = self.network(data)
                loss = self.loss(outputs, target)

        _, metric_fn = _import_hbc_sem9_loss_symbols()
        tp, fp, fn = metric_fn(outputs, target, self.loss.hbc_loss.codebook)

        return {
            "loss": loss.detach().cpu().numpy(),
            "tp_hard": tp,
            "fp_hard": fp,
            "fn_hard": fn,
        }

    def perform_actual_validation(self, save_probabilities: bool = False):
        """Actual validation for native HBC-Sem9 binary maps.

        This validation does NOT decode to semantic classes.

        It performs nnU-Net sliding-window inference over each validation case,
        stitches patch predictions back to the full preprocessed volume, saves
        the 9 binary maps, and computes bit-level Dice/IoU.
        """
        from tqdm import tqdm
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDataset

        original_network = self.network
        self._set_stage_flags("joint")

        codebook = self.loss.hbc_loss.codebook
        output_dir = Path(self.output_folder) / "validation_binary"
        output_dir.mkdir(parents=True, exist_ok=True)

        bit_names = [
            "root",
            "group_b0",
            "group_b1",
            "group_b2",
            "group_b3",
            "leaf_b0",
            "leaf_b1",
            "leaf_b2",
            "leaf_b3",
        ]

        _, val_keys = self.do_split()
        if getattr(self, "is_ddp", False):
            import torch.distributed as dist

            val_keys = val_keys[self.local_rank :: dist.get_world_size()]

        dataset_val = nnUNetDataset(
            self.preprocessed_dataset_folder,
            val_keys,
            folder_with_segs_from_previous_stage=self.folder_with_segs_from_previous_stage,
            num_images_properties_loading_threshold=0,
        )

        self.network = HBCBinaryInferenceWrapper(original_network).to(self.device)
        self.network.eval()

        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=False,
            perform_everything_on_device=True,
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
            None,
        )

        class _HBCBinaryLabelManager:
            num_segmentation_heads = 9

        predictor.label_manager = _HBCBinaryLabelManager()

        self.print_to_log_file(
            "HBC-Sem9 actual validation: native 9-bit binary-map sliding-window validation. "
            "No semantic-class decoding will be performed.",
            also_print_to_console=True,
        )

        total_tp = np.zeros((9,), dtype=np.float64)
        total_fp = np.zeros((9,), dtype=np.float64)
        total_fn = np.zeros((9,), dtype=np.float64)
        per_case_metrics = {}

        node_mask_mode = os.environ.get("HBC_BINARY_VAL_NODE_MASK", "foreground").lower()
        if node_mask_mode not in {"foreground", "valid"}:
            raise ValueError("HBC_BINARY_VAL_NODE_MASK must be 'foreground' or 'valid'")

        max_cases = int(os.environ.get("HBC_BINARY_VAL_MAX_CASES", "0"))
        if max_cases > 0:
            val_keys = val_keys[:max_cases]
            self.print_to_log_file(
                f"HBC binary validation debug mode: only validating first {max_cases} cases",
                also_print_to_console=True,
            )

        try:
            for case_id in tqdm(val_keys, desc="HBC-Sem9 binary validation"):
                data, seg, properties = dataset_val.load_case(case_id)

                if isinstance(data, np.ndarray):
                    data_for_pred = torch.from_numpy(data.copy()).float()
                else:
                    data_for_pred = data.float()

                with torch.no_grad():
                    try:
                        binary_logits = predictor.predict_sliding_window_return_logits(data_for_pred)
                    except RuntimeError as e:
                        self.print_to_log_file(
                            f"HBC binary validation warning: GPU sliding-window failed for {case_id}: {e}. "
                            "Retrying with perform_everything_on_device=False.",
                            also_print_to_console=True,
                        )
                        predictor.perform_everything_on_device = False
                        binary_logits = predictor.predict_sliding_window_return_logits(data_for_pred)
                        predictor.perform_everything_on_device = True

                binary_logits = binary_logits.detach().cpu().float()

                if binary_logits.shape[0] != 9:
                    raise RuntimeError(
                        f"{case_id}: expected 9 binary logits, got shape={tuple(binary_logits.shape)}"
                    )

                prob_bits = torch.sigmoid(binary_logits).numpy().astype(np.float32)
                pred_bits = (prob_bits > 0.5).astype(np.uint8)

                # Sem9 preprocessing may store raw label plus 9 binary channels.
                if seg.shape[0] >= 10:
                    raw = seg[0].astype(np.int16, copy=False)
                    target_bits = seg[1:10].astype(np.uint8, copy=False)
                else:
                    raw = seg[0].astype(np.int16, copy=False)
                    target_bits = codebook.labels_to_bits_numpy(raw[None]).astype(np.uint8, copy=False)

                if pred_bits.shape != target_bits.shape:
                    raise RuntimeError(
                        f"{case_id}: pred_bits shape {pred_bits.shape} != target_bits shape {target_bits.shape}"
                    )

                valid_mask = raw != int(getattr(codebook, "ignore_label", -1))
                foreground_mask = valid_mask & (raw != int(getattr(codebook, "background_label", 0)))

                case_tp = np.zeros((9,), dtype=np.float64)
                case_fp = np.zeros((9,), dtype=np.float64)
                case_fn = np.zeros((9,), dtype=np.float64)

                for b in range(9):
                    if b == 0:
                        mask = valid_mask
                    else:
                        mask = foreground_mask if node_mask_mode == "foreground" else valid_mask

                    p_bit = pred_bits[b].astype(bool) & mask
                    t_bit = target_bits[b].astype(bool) & mask

                    tp = np.logical_and(p_bit, t_bit).sum()
                    fp = np.logical_and(p_bit, np.logical_not(t_bit)).sum()
                    fn = np.logical_and(np.logical_not(p_bit), t_bit).sum()

                    case_tp[b] = tp
                    case_fp[b] = fp
                    case_fn[b] = fn

                    total_tp[b] += tp
                    total_fp[b] += fp
                    total_fn[b] += fn

                case_dice = {}
                case_iou = {}

                for b, name in enumerate(bit_names):
                    dice_den = 2.0 * case_tp[b] + case_fp[b] + case_fn[b]
                    iou_den = case_tp[b] + case_fp[b] + case_fn[b]

                    case_dice[name] = float(2.0 * case_tp[b] / dice_den) if dice_den > 0 else float("nan")
                    case_iou[name] = float(case_tp[b] / iou_den) if iou_den > 0 else float("nan")

                per_case_metrics[str(case_id)] = {
                    "dice": case_dice,
                    "iou": case_iou,
                    "tp": {bit_names[i]: int(case_tp[i]) for i in range(9)},
                    "fp": {bit_names[i]: int(case_fp[i]) for i in range(9)},
                    "fn": {bit_names[i]: int(case_fn[i]) for i in range(9)},
                }

                save_dict = {
                    "pred_bits": pred_bits.astype(np.uint8, copy=False),
                    "target_bits": target_bits.astype(np.uint8, copy=False),
                    "raw_label": raw.astype(np.int16, copy=False),
                }

                if save_probabilities:
                    save_dict["prob_bits"] = prob_bits.astype(np.float16)

                np.savez_compressed(output_dir / f"{case_id}.npz", **save_dict)

        finally:
            self.network = original_network

        summary_dice = {}
        summary_iou = {}

        for b, name in enumerate(bit_names):
            dice_den = 2.0 * total_tp[b] + total_fp[b] + total_fn[b]
            iou_den = total_tp[b] + total_fp[b] + total_fn[b]

            summary_dice[name] = float(2.0 * total_tp[b] / dice_den) if dice_den > 0 else float("nan")
            summary_iou[name] = float(total_tp[b] / iou_den) if iou_den > 0 else float("nan")

        summary = {
            "validation_type": "hbc_sem9_binary_maps_only",
            "note": "No semantic-class decoding was performed.",
            "node_mask_mode": node_mask_mode,
            "bit_names": bit_names,
            "dice": summary_dice,
            "iou": summary_iou,
            "tp": {bit_names[i]: int(total_tp[i]) for i in range(9)},
            "fp": {bit_names[i]: int(total_fp[i]) for i in range(9)},
            "fn": {bit_names[i]: int(total_fn[i]) for i in range(9)},
            "per_case": per_case_metrics,
        }

        with (output_dir / "summary_binary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        self.print_to_log_file(
            f"HBC binary validation done. Summary saved to: {output_dir / 'summary_binary.json'}",
            also_print_to_console=True,
        )

        self.print_to_log_file(
            "HBC-Sem9 binary Dice: " + ", ".join([f"{k}={v:.4f}" for k, v in summary_dice.items()]),
            also_print_to_console=True,
        )

        return summary


class nnUNetTrainerHBCSem9TotalSeg(nnUNetTrainerHBCSem9):
    """Alias class for the training command:
    nnUNetv2_train <dataset> 3d_fullres <fold> -tr nnUNetTrainerHBCSem9TotalSeg
    """

    pass


__all__ = [
    "HBCBinaryInferenceWrapper",
    "HBCConstantLRScheduler",
    "HBCNNUNetLossWrapper",
    "HBCProgressiveStage",
    "nnUNetTrainerHBCSem9",
    "nnUNetTrainerHBCSem9TotalSeg",
]
