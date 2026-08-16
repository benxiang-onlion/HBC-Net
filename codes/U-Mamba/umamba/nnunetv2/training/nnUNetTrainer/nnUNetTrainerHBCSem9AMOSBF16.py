from __future__ import annotations

import os

import torch
from torch import autocast

from nnunetv2.training.nnUNetTrainer.nnUNetTrainerHBCSem9AMOS import (
    nnUNetTrainerHBCSem9AMOS,
)

from nnunetv2.training.nnUNetTrainer.nnUNetTrainerHBCSem9 import (
    _import_hbc_sem9_loss_symbols,
)


class nnUNetTrainerHBCSem9AMOSBF16(nnUNetTrainerHBCSem9AMOS):
    """
    Numerically safer AMOS HBC-Sem9 trainer.

    Differences from nnUNetTrainerHBCSem9AMOS:
      - CUDA AMP explicitly uses bfloat16 instead of default float16.
      - GradScaler is not used for BF16.
      - checks input/logits/loss/gradient norm for non-finite values.
      - training forward disables semantic reconstruction because the loss
        only needs root/group/leaf logits.
    """

    def _check_bf16(self):
        if self.device.type != "cuda":
            raise RuntimeError(
                "nnUNetTrainerHBCSem9AMOSBF16 requires CUDA."
            )

        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                f"GPU does not report native BF16 support: "
                f"{torch.cuda.get_device_name(self.device)}"
            )

    def train_step(self, batch: dict) -> dict:
        self._maybe_update_progressive_stage()
        self._check_bf16()

        data = batch["data"].to(
            self.device,
            non_blocking=True,
        )

        target = batch["target"]

        if isinstance(target, (list, tuple)):
            target = target[0]

        target = target.to(
            self.device,
            non_blocking=True,
        )

        # Detect bad input before blaming the network.
        self._assert_finite_tensor(
            "input_data",
            data,
        )

        if torch.is_floating_point(target):
            self._assert_finite_tensor(
                "target",
                target,
            )

        self.optimizer.zero_grad(
            set_to_none=True,
        )

        #
        # Explicit BF16.
        #
        with autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=True,
        ):
            output = self.network(
                data,
                return_reconstruction=False,
            )

            loss = self.loss(
                output,
                target,
            )

        # Forward numerical checks.
        self._assert_finite_tensor(
            "root_logits",
            output["root_logits"],
        )

        if "group_logits" in output:
            self._assert_finite_tensor(
                "group_logits",
                output["group_logits"],
            )

        if not output.get("group_only", False):

            if "leaf_logits" in output:
                self._assert_finite_tensor(
                    "leaf_logits",
                    output["leaf_logits"],
                )

            elif "inner_logits" in output:
                self._assert_finite_tensor(
                    "inner_logits",
                    output["inner_logits"],
                )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss before backward: "
                f"{loss.item()}"
            )

        #
        # BF16 normally does not need FP16-style loss scaling.
        #
        loss.backward()

        max_norm = float(
            os.environ.get(
                "HBC_GRAD_CLIP",
                "5.0",
            )
        )

        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.network.parameters(),
            max_norm,
            error_if_nonfinite=True,
        )

        if not torch.isfinite(
            torch.as_tensor(grad_norm)
        ):
            raise RuntimeError(
                f"Non-finite gradient norm: "
                f"{grad_norm}"
            )

        self.optimizer.step()

        return {
            "loss": loss.detach().cpu().numpy()
        }

    def validation_step(self, batch: dict) -> dict:
        self._check_bf16()

        data = batch["data"].to(
            self.device,
            non_blocking=True,
        )

        target = batch["target"]

        if isinstance(target, (list, tuple)):
            target = target[0]

        target = target.to(
            self.device,
            non_blocking=True,
        )

        self._assert_finite_tensor(
            "val_input_data",
            data,
        )

        with torch.no_grad():

            with autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=True,
            ):
                outputs = self.network(
                    data,
                    return_reconstruction=False,
                )

                loss = self.loss(
                    outputs,
                    target,
                )

        self._assert_finite_tensor(
            "val_root_logits",
            outputs["root_logits"],
        )

        if "group_logits" in outputs:
            self._assert_finite_tensor(
                "val_group_logits",
                outputs["group_logits"],
            )

        if "leaf_logits" in outputs:
            self._assert_finite_tensor(
                "val_leaf_logits",
                outputs["leaf_logits"],
            )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite validation loss: "
                f"{loss.item()}"
            )

        _, metric_fn = \
            _import_hbc_sem9_loss_symbols()

        tp, fp, fn = metric_fn(
            outputs,
            target,
            self.loss.hbc_loss.codebook,
        )

        return {
            "loss": loss.detach().cpu().numpy(),
            "tp_hard": tp,
            "fp_hard": fp,
            "fn_hard": fn,
        }


__all__ = [
    "nnUNetTrainerHBCSem9AMOSBF16"
]
