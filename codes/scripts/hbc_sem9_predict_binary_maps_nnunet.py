#!/usr/bin/env python
from __future__ import annotations

"""Robust HBC-Sem9 prediction with nnU-Net preprocessing and sliding window.

This v5 serial-direct-export script fixes the practical issues observed in the HBC-Sem9/TotalSegmentator
inference pipeline:

1. External custom trainer discovery
   - Supports --nnunet_ext_trainer as either a file or directory.
   - Sets nnUNet_extTrainer and prepends the corresponding package root to sys.path.

2. Wrong Dataset401/model-folder resolution
   - Prefer --model_folder. If omitted, fall back to nnU-Net get_output_folder.

3. HBC training patch size not reflected in inference plans
   - nnU-Net prediction builds the network directly from plans.json and does not
     instantiate trainer.__init__, so HBC_PATCH_SIZE/HBC_BATCH_SIZE overrides are
     not applied automatically.
   - This script patches plans.json in memory before network construction. It does
     not modify the file on disk.

4. state_dict mismatch caused by wrapping the network
   - Do not wrap predictor.network in an outer nn.Module. U-Mamba/nnU-Net reloads
     fold parameters by calling self.network.load_state_dict(params). Wrapping adds
     a "network." prefix and breaks checkpoint keys.
   - Instead, patch the network.forward method in place.

5. nnU-Net 118-class label-manager vs HBC 9-bit output mismatch
   - First try to set predictor.label_manager.num_segmentation_heads = 9 so the
     sliding-window accumulation buffer is 9-channel.
   - If the installed nnU-Net version prevents this, fall back to padding HBC logits
     to the original number of heads only inside nnU-Net; downstream saving keeps
     only the first 9 HBC bit channels.

Default behavior is single-case serial inference: one case is preprocessed, predicted, exported, converted to HBC 9-bit NPZ, and cleared before the next case. The temporary nnU-Net segmentation NIfTI is ignored. The kept outputs are:
  output_dir/binary_npz/<case>_sem9_prob.npz
  output_dir/binary_bits_nii/<bit>/<case>_<bit>.nii.gz  optional
"""

import argparse
import copy
import gc
import inspect
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

try:
    import nibabel as nib
except Exception:  # pragma: no cover
    nib = None

from hbc_sem9_test_utils import BIT_NAMES, NUM_BITS, normalize_case_id, parse_thresholds


def normalize_ext_trainer_path(path_str: str | None) -> tuple[str | None, str | None]:
    """Return (trainer_dir, package_root) for nnUNet_extTrainer.

    The user may pass either:
      /.../nnUNetTrainer/nnUNetTrainerHBCSem9.py
      /.../nnUNetTrainer

    nnUNet_extTrainer should point to the directory containing trainer files.
    The package root is the directory containing nnunetv2/.
    """
    if not path_str:
        return None, None
    p = Path(path_str).expanduser().resolve()
    trainer_dir = p.parent if p.is_file() else p
    package_root = None
    for q in [trainer_dir, *trainer_dir.parents]:
        if (q / "nnunetv2").is_dir():
            package_root = str(q)
            break
    return str(trainer_dir), package_root


def apply_external_trainer_env(path_str: str | None) -> None:
    trainer_dir, package_root = normalize_ext_trainer_path(path_str)
    if trainer_dir:
        os.environ["nnUNet_extTrainer"] = trainer_dir
        print(f"Using nnUNet_extTrainer: {trainer_dir}", flush=True)
    if package_root:
        if package_root not in sys.path:
            sys.path.insert(0, package_root)
        old = os.environ.get("PYTHONPATH", "")
        parts = [package_root] + ([old] if old else [])
        os.environ["PYTHONPATH"] = os.pathsep.join(parts)
        print(f"Prepended PYTHONPATH with nnU-Net package root: {package_root}", flush=True)


def _sigmoid_nonlin(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits.float()).to(logits.dtype)


def _extract_hbc_logits_from_output(out) -> torch.Tensor:
    if torch.is_tensor(out):
        if out.shape[1] < NUM_BITS:
            raise RuntimeError(f"Expected tensor output with at least 9 channels, got shape={tuple(out.shape)}")
        if out.shape[1] == NUM_BITS:
            return out
        return out[:, :NUM_BITS]
    if not isinstance(out, dict):
        raise TypeError(f"HBC network must return dict or tensor, got {type(out)}")

    root = out.get("root_logits")
    group = out.get("group_logits")
    leaf = out.get("leaf_logits", out.get("inner_logits", None))
    if root is None or group is None or leaf is None:
        raise KeyError(
            "HBC output dict must contain root_logits, group_logits, and leaf_logits/inner_logits. "
            f"Available keys: {sorted(out.keys())}"
        )
    y = torch.cat([root, group, leaf], dim=1)
    if y.shape[1] != NUM_BITS:
        raise RuntimeError(f"Expected concatenated HBC logits to have 9 channels, got shape={tuple(y.shape)}")
    return y


def patch_network_forward_to_hbc_logits(
    network: nn.Module,
    target_channels: int = NUM_BITS,
    pad_value: float = -20.0,
) -> nn.Module:
    """Patch forward in place without changing state_dict keys."""
    if getattr(network, "_hbc_sem9_forward_patched", False):
        return network

    target_channels = int(target_channels)
    if target_channels < NUM_BITS:
        raise ValueError(f"target_channels must be >= {NUM_BITS}, got {target_channels}")

    original_forward = network.forward

    def _ensure_channels(y: torch.Tensor) -> torch.Tensor:
        if y.shape[1] != NUM_BITS:
            raise RuntimeError(f"Expected HBC logits with 9 channels, got shape={tuple(y.shape)}")
        if target_channels == NUM_BITS:
            return y
        pad_shape = (y.shape[0], target_channels - NUM_BITS, *y.shape[2:])
        pad = y.new_full(pad_shape, float(pad_value))
        return torch.cat([y, pad], dim=1)

    def hbc_forward(x: torch.Tensor) -> torch.Tensor:
        out = original_forward(x)
        return _ensure_channels(_extract_hbc_logits_from_output(out))

    network._hbc_sem9_original_forward = original_forward
    network.forward = hbc_forward
    network._hbc_sem9_forward_patched = True
    network._hbc_sem9_target_channels = target_channels
    return network


def parse_folds(value: str) -> tuple[int | str, ...]:
    value = str(value).strip()
    if value.lower() in {"all", "none"}:
        return (value.lower(),)
    out: list[int | str] = []
    for token in value.replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        if token.lower() == "all":
            out.append("all")
        else:
            out.append(int(token))
    if not out:
        raise ValueError("No folds parsed")
    return tuple(out)


def parse_int_list(value: str | None, default: Sequence[int] | None = None) -> list[int] | None:
    if value is None:
        return list(default) if default is not None else None
    value = str(value).strip()
    if not value:
        return list(default) if default is not None else None
    value = value.replace("x", ",").replace("X", ",").replace(";", ",").replace(" ", ",")
    out = [int(v.strip()) for v in value.split(",") if v.strip()]
    if not out or any(v <= 0 for v in out):
        raise ValueError(f"Invalid integer list: {value!r}")
    return out


def _patch_one_configuration(cfg: dict, patch_size: Sequence[int] | None, batch_size: int | None) -> bool:
    changed = False
    if patch_size is not None:
        old = cfg.get("patch_size", None)
        cfg["patch_size"] = list(map(int, patch_size))
        changed = changed or old != cfg["patch_size"]
    if batch_size is not None:
        old = cfg.get("batch_size", None)
        cfg["batch_size"] = int(batch_size)
        changed = changed or old != cfg["batch_size"]
    return changed


def patch_plans_dict_for_hbc_inference(
    plans: dict,
    configuration: str,
    patch_size: Sequence[int] | None,
    batch_size: int | None,
) -> tuple[dict, list[str]]:
    """Patch plans in memory so U-Mamba input_size matches the training run."""
    patched = copy.deepcopy(plans)
    messages: list[str] = []
    if patch_size is None and batch_size is None:
        return patched, messages

    configs = patched.get("configurations", None)
    if isinstance(configs, dict):
        if configuration in configs and isinstance(configs[configuration], dict):
            cfg = configs[configuration]
            before_ps = cfg.get("patch_size", None)
            before_bs = cfg.get("batch_size", None)
            if _patch_one_configuration(cfg, patch_size, batch_size):
                messages.append(
                    f"configurations[{configuration!r}]: patch_size {before_ps} -> {cfg.get('patch_size')}, "
                    f"batch_size {before_bs} -> {cfg.get('batch_size')}"
                )
        else:
            for name, cfg in configs.items():
                if isinstance(cfg, dict) and "patch_size" in cfg:
                    before_ps = cfg.get("patch_size", None)
                    before_bs = cfg.get("batch_size", None)
                    if _patch_one_configuration(cfg, patch_size, batch_size):
                        messages.append(
                            f"configurations[{name!r}]: patch_size {before_ps} -> {cfg.get('patch_size')}, "
                            f"batch_size {before_bs} -> {cfg.get('batch_size')}"
                        )

    plans_per_stage = patched.get("plans_per_stage", None)
    if isinstance(plans_per_stage, dict):
        for stage_name, stage_cfg in plans_per_stage.items():
            if isinstance(stage_cfg, dict) and "patch_size" in stage_cfg:
                before_ps = stage_cfg.get("patch_size", None)
                before_bs = stage_cfg.get("batch_size", None)
                if _patch_one_configuration(stage_cfg, patch_size, batch_size):
                    messages.append(
                        f"plans_per_stage[{stage_name!r}]: patch_size {before_ps} -> {stage_cfg.get('patch_size')}, "
                        f"batch_size {before_bs} -> {stage_cfg.get('batch_size')}"
                    )

    if "patch_size" in patched:
        before_ps = patched.get("patch_size", None)
        before_bs = patched.get("batch_size", None)
        if _patch_one_configuration(patched, patch_size, batch_size):
            messages.append(
                f"root plans: patch_size {before_ps} -> {patched.get('patch_size')}, "
                f"batch_size {before_bs} -> {patched.get('batch_size')}"
            )

    return patched, messages


def install_in_memory_plans_patch(
    model_folder: str | Path,
    configuration: str,
    patch_size: Sequence[int] | None,
    batch_size: int | None,
):
    """Patch nnunetv2.inference.predict_from_raw_data.load_json in memory."""
    if patch_size is None and batch_size is None:
        return None

    import nnunetv2.inference.predict_from_raw_data as pfrd

    model_folder = Path(model_folder).resolve()
    original_load_json = pfrd.load_json

    def patched_load_json(file, *args, **kwargs):
        obj = original_load_json(file, *args, **kwargs)
        try:
            path = Path(file).resolve()
        except Exception:
            return obj
        if path.name == "plans.json" and path.parent == model_folder and isinstance(obj, dict):
            patched, messages = patch_plans_dict_for_hbc_inference(obj, configuration, patch_size, batch_size)
            if messages:
                print("HBC inference in-memory plans override:", flush=True)
                for msg in messages:
                    print("  " + msg, flush=True)
            else:
                print(
                    "WARNING: HBC patch/batch size were provided, but no patch_size entry was changed in "
                    f"{path}. The network may still be built with the wrong input_size.",
                    flush=True,
                )
            return patched
        return obj

    pfrd.load_json = patched_load_json
    return original_load_json


def build_model_folder_from_args(args) -> str:
    if args.model_folder:
        p = Path(args.model_folder).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"--model_folder does not exist: {p}")
        if not (p / "dataset.json").is_file():
            raise FileNotFoundError(f"--model_folder must contain dataset.json, got: {p}")
        if not (p / "plans.json").is_file():
            raise FileNotFoundError(f"--model_folder must contain plans.json, got: {p}")
        return str(p)

    from nnunetv2.utilities.file_path_utilities import get_output_folder

    p = Path(get_output_folder(int(args.dataset_id), args.trainer, args.plans_identifier, args.configuration))
    print(f"WARNING: --model_folder not provided. nnU-Net resolved model folder to: {p}", flush=True)
    return str(p)


def _try_set_label_manager_heads(label_manager, desired: int = NUM_BITS) -> tuple[int | None, bool]:
    old = getattr(label_manager, "num_segmentation_heads", None)
    if old == desired:
        return int(old), True
    try:
        setattr(label_manager, "num_segmentation_heads", int(desired))
        new = getattr(label_manager, "num_segmentation_heads", None)
        if new == desired:
            return int(old) if old is not None else None, True
    except Exception:
        pass
    return int(old) if old is not None else None, False



class HBCLabelManagerProxy:
    """Proxy a nnU-Net LabelManager but force a 9-channel inference head count.

    Some nnU-Net versions expose num_segmentation_heads as a read-only property
    computed from the 118-class TotalSegmentator label set. Replacing the label
    manager with this lightweight proxy lets sliding-window aggregation allocate
    a 9-channel buffer instead of a 118-channel buffer while delegating all other
    behavior to the original label manager.
    """

    def __init__(self, base, num_heads: int = NUM_BITS):
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "_num_heads", int(num_heads))

    @property
    def num_segmentation_heads(self) -> int:
        return int(object.__getattribute__(self, "_num_heads"))

    @num_segmentation_heads.setter
    def num_segmentation_heads(self, value: int) -> None:
        object.__setattr__(self, "_num_heads", int(value))

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_base"), name)

    def __setattr__(self, name, value):
        if name in {"_base", "_num_heads", "num_segmentation_heads"}:
            if name == "num_segmentation_heads":
                object.__setattr__(self, "_num_heads", int(value))
            else:
                object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "_base"), name, value)


def _install_9ch_label_manager_proxy(predictor, desired: int = NUM_BITS) -> tuple[int | None, bool, str]:
    old = getattr(predictor.label_manager, "num_segmentation_heads", None)
    if old == desired:
        return int(old), True, "already_9"
    try:
        predictor.label_manager = HBCLabelManagerProxy(predictor.label_manager, desired)
        new = getattr(predictor.label_manager, "num_segmentation_heads", None)
        if new == desired:
            return int(old) if old is not None else None, True, "proxy"
    except Exception as e:
        return int(old) if old is not None else None, False, f"proxy_failed: {e}"
    return int(old) if old is not None else None, False, "proxy_failed_unknown"




class HBCExportLabelManagerProxy:
    """Proxy used inside nnU-Net export for HBC 9-channel probabilities.

    nnU-Net export_prediction_from_logits creates/receives a LabelManager from
    the 118-class dataset metadata. For HBC inference we only export 9 sigmoid
    probabilities. This proxy lets nnU-Net reuse its own resampling and cropping
    reversal code, but avoids the 118-channel assertion and avoids allocating a
    118-channel probability volume.

    The segmentation NIfTI written by nnU-Net in the temporary folder is a dummy
    zero map and is ignored. The useful output is the saved NPZ probabilities,
    which are collected immediately into binary_npz/<case>_sem9_prob.npz.
    """

    def __init__(self, base, num_heads: int = NUM_BITS):
        object.__setattr__(self, "_base", base)
        object.__setattr__(self, "_num_heads", int(num_heads))

    @property
    def num_segmentation_heads(self) -> int:
        return int(object.__getattribute__(self, "_num_heads"))

    @num_segmentation_heads.setter
    def num_segmentation_heads(self, value: int) -> None:
        object.__setattr__(self, "_num_heads", int(value))

    def apply_inference_nonlin(self, predicted_logits):
        # HBC bits are independent binary logits, not mutually-exclusive class logits.
        # Some nnU-Net export code paths pass a numpy array here after resampling,
        # but then still expect a torch Tensor later and call .cpu().numpy().
        # Therefore numpy inputs are converted back to torch tensors.
        if torch.is_tensor(predicted_logits):
            return torch.sigmoid(predicted_logits.float()).to(predicted_logits.dtype)
        arr = np.asarray(predicted_logits)
        # Numerically stable enough for logits exported from sliding-window inference.
        arr32 = np.clip(arr.astype(np.float32, copy=False), -80.0, 80.0)
        prob = 1.0 / (1.0 + np.exp(-arr32))
        return torch.from_numpy(prob.astype(np.float32, copy=False))

    def convert_probabilities_to_segmentation(self, predicted_probabilities):
        # The nnU-Net temporary segmentation is ignored by the HBC pipeline. Return
        # a valid dummy array so export_prediction can finish and save probabilities.
        if predicted_probabilities.shape[0] == NUM_BITS:
            spatial_shape = tuple(predicted_probabilities.shape[1:])
            return np.zeros(spatial_shape, dtype=np.uint8)
        return object.__getattribute__(self, "_base").convert_probabilities_to_segmentation(predicted_probabilities)

    def revert_cropping_on_probabilities(self, predicted_probabilities, bbox, original_shape):
        if predicted_probabilities.shape[0] == NUM_BITS:
            was_torch = torch.is_tensor(predicted_probabilities)
            if was_torch:
                device = predicted_probabilities.device
                dtype = predicted_probabilities.dtype
                probs_np = predicted_probabilities.detach().cpu().numpy()
            else:
                device = None
                dtype = None
                probs_np = np.asarray(predicted_probabilities)
            out_np = np.zeros((NUM_BITS, *tuple(original_shape)), dtype=probs_np.dtype)
            slicer = tuple([slice(0, NUM_BITS)] + [slice(int(b[0]), int(b[1])) for b in bbox])
            out_np[slicer] = probs_np
            if was_torch:
                return torch.from_numpy(out_np).to(device=device, dtype=dtype)
            return out_np
        return object.__getattribute__(self, "_base").revert_cropping_on_probabilities(
            predicted_probabilities, bbox, original_shape
        )

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_base"), name)

    def __setattr__(self, name, value):
        if name in {"_base", "_num_heads", "num_segmentation_heads"}:
            if name == "num_segmentation_heads":
                object.__setattr__(self, "_num_heads", int(value))
            else:
                object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "_base"), name, value)


def install_hbc_export_patch() -> bool:
    """Patch nnU-Net export so 9-channel HBC probabilities can be exported.

    Sliding-window prediction can be forced to 9 channels via predictor.label_manager,
    but nnU-Net export_prediction.py may independently construct/use a 118-class
    LabelManager from the dataset metadata. Without this patch export fails with:
        Expected 118, got 9.

    This patch is intentionally narrow: it only swaps the label_manager argument
    for calls whose predicted_logits/predicted_probabilities have 9 channels.
    """
    try:
        import nnunetv2.inference.export_prediction as export_mod
        import nnunetv2.inference.predict_from_raw_data as pfrd_mod
    except Exception as e:
        print(f"WARNING: could not import nnU-Net export modules for HBC export patch: {e}", flush=True)
        return False

    if getattr(export_mod, "_hbc_sem9_export_patch_installed", False):
        return True

    original_convert = export_mod.convert_predicted_logits_to_segmentation_with_correct_shape

    def _maybe_proxy_label_manager(args, kwargs):
        args = list(args)
        # Only patch 9-channel HBC logits/probabilities.
        first = args[0] if args else kwargs.get("predicted_logits", None)
        try:
            is_hbc = hasattr(first, "shape") and int(first.shape[0]) == NUM_BITS
        except Exception:
            is_hbc = False
        if not is_hbc:
            return tuple(args), kwargs

        # Replace any positional label manager argument.
        for i, a in enumerate(args):
            if hasattr(a, "convert_probabilities_to_segmentation") and hasattr(a, "num_segmentation_heads"):
                args[i] = HBCExportLabelManagerProxy(a, NUM_BITS)
        # Replace keyword label manager if present.
        lm = kwargs.get("label_manager", None)
        if lm is not None and hasattr(lm, "convert_probabilities_to_segmentation"):
            kwargs["label_manager"] = HBCExportLabelManagerProxy(lm, NUM_BITS)
        return tuple(args), kwargs

    def patched_convert(*args, **kwargs):
        args, kwargs = _maybe_proxy_label_manager(args, kwargs)
        return original_convert(*args, **kwargs)

    export_mod.convert_predicted_logits_to_segmentation_with_correct_shape = patched_convert
    export_mod._hbc_sem9_export_patch_installed = True

    # predict_from_raw_data.py imports export_prediction_from_logits directly in
    # many nnU-Net versions. Rebinding it here is enough when using fork-based
    # export workers and harmless otherwise.
    if hasattr(pfrd_mod, "export_prediction_from_logits"):
        # The exported function itself calls export_mod.convert_..., now patched.
        pfrd_mod.export_prediction_from_logits = export_mod.export_prediction_from_logits

    print(
        "HBC export patch installed:\n"
        "  nnU-Net export will save 9-channel sigmoid probabilities.\n"
        "  Temporary segmentation NIfTI is a dummy zero map and is ignored.",
        flush=True,
    )
    return True


def discover_nnunet_cases(input_dir: Path, case_ids_filter: str | None = None) -> list[tuple[str, list[Path]]]:
    """Group nnU-Net image files by case id.

    Works for standard imagesTs names such as case_0000.nii.gz, and also handles
    .nii files. The returned files preserve the original names so nnU-Net can
    infer modalities normally inside the per-case temporary input directory.
    """
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"input_dir not found: {input_dir}")

    requested = None
    if case_ids_filter:
        requested = {x.strip() for x in case_ids_filter.replace(";", ",").split(",") if x.strip()}

    files = sorted(input_dir.glob("*.nii.gz")) + sorted(input_dir.glob("*.nii"))
    grouped: dict[str, list[Path]] = {}
    for p in files:
        cid = normalize_case_id(p, strip_modality=True)
        if requested is not None and cid not in requested:
            continue
        grouped.setdefault(cid, []).append(p)
    cases = sorted(grouped.items(), key=lambda kv: kv[0])
    if not cases:
        if requested:
            raise RuntimeError(f"No requested cases found in {input_dir}: {sorted(requested)}")
        raise RuntimeError(f"No .nii/.nii.gz images found in {input_dir}")
    return cases


def _symlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(str(src), str(dst))
    except Exception:
        shutil.copy2(str(src), str(dst))


def _prepare_case_input(case_input_dir: Path, case_files: list[Path]) -> None:
    if case_input_dir.exists():
        shutil.rmtree(case_input_dir)
    case_input_dir.mkdir(parents=True, exist_ok=True)
    for src in case_files:
        _symlink_or_copy(src, case_input_dir / src.name)


def _call_predictor_manage_input_output_lists(
    predictor,
    case_input_dir: Path,
    case_output_dir: Path,
    overwrite: bool,
    save_probabilities: bool = True,
):
    """Call nnU-Net predictor._manage_input_and_output_lists across API variants."""
    fn = getattr(predictor, "_manage_input_and_output_lists", None)
    if fn is None:
        raise AttributeError("nnUNetPredictor has no _manage_input_and_output_lists method")

    src = str(case_input_dir)
    out = str(case_output_dir)
    patterns = [
        (src, out, None, overwrite, 0, 1, save_probabilities),
        (src, out, None, overwrite, save_probabilities, 0, 1),
        (src, out, None, overwrite, 1, 0, save_probabilities),
        (src, out, None, overwrite, save_probabilities),
        (src, out, None, overwrite),
    ]
    last_err = None
    for args in patterns:
        try:
            return fn(*args)
        except TypeError as e:
            last_err = e

    # Keyword fallback for newer/older nnU-Net signatures.
    try:
        sig = inspect.signature(fn)
        kwargs = {}
        for name in sig.parameters:
            lname = name.lower()
            if "source" in lname or "input" in lname or "list_of_lists" in lname:
                kwargs[name] = src
            elif "output" in lname:
                kwargs[name] = out
            elif "prev" in lname or "seg" in lname:
                kwargs[name] = None
            elif "overwrite" in lname:
                kwargs[name] = overwrite
            elif "part_id" in lname:
                kwargs[name] = 0
            elif "num_parts" in lname:
                kwargs[name] = 1
            elif "save_prob" in lname:
                kwargs[name] = save_probabilities
        return fn(**kwargs)
    except Exception as e:
        raise RuntimeError(
            "Could not call nnUNetPredictor._manage_input_and_output_lists. "
            f"Last positional TypeError: {last_err}; keyword error: {e}"
        ) from e


def _get_data_iterator_from_managed_lists(
    predictor,
    managed,
    num_processes_preprocessing: int = 1,
):
    """Build nnU-Net preprocessing iterator without using predict_from_files export pool."""
    if not isinstance(managed, (tuple, list)) or len(managed) < 3:
        raise RuntimeError(f"Unexpected _manage_input_and_output_lists return value: {type(managed)} {managed}")
    list_of_lists, output_filenames, seg_from_prev_stage_files = managed[:3]

    # Prefer predictor's own helper when available.
    helper = getattr(predictor, "_internal_get_data_iterator_from_lists_of_filenames", None)
    if helper is not None:
        patterns = [
            (list_of_lists, seg_from_prev_stage_files, output_filenames, num_processes_preprocessing),
            (list_of_lists, seg_from_prev_stage_files, output_filenames, num_processes_preprocessing, False),
            (list_of_lists, seg_from_prev_stage_files, output_filenames, num_processes_preprocessing, False, getattr(predictor, "verbose", False)),
        ]
        last_err = None
        for args in patterns:
            try:
                return helper(*args)
            except TypeError as e:
                last_err = e
        try:
            sig = inspect.signature(helper)
            kwargs = {}
            for name in sig.parameters:
                lname = name.lower()
                if "list" in lname and "seg" not in lname:
                    kwargs[name] = list_of_lists
                elif "seg" in lname or "prev" in lname:
                    kwargs[name] = seg_from_prev_stage_files
                elif "output" in lname or "truncated" in lname:
                    kwargs[name] = output_filenames
                elif "process" in lname:
                    kwargs[name] = num_processes_preprocessing
                elif "pin" in lname:
                    kwargs[name] = False
                elif "verbose" in lname:
                    kwargs[name] = getattr(predictor, "verbose", False)
            return helper(**kwargs)
        except Exception as e:
            print(
                "WARNING: predictor._internal_get_data_iterator_from_lists_of_filenames failed; "
                f"falling back to preprocessing_iterator_fromfiles. Last error: {last_err}; {e}",
                flush=True,
            )

    from nnunetv2.inference.data_iterators import preprocessing_iterator_fromfiles

    patterns = [
        (
            list_of_lists,
            seg_from_prev_stage_files,
            output_filenames,
            predictor.plans_manager,
            predictor.dataset_json,
            predictor.configuration_manager,
            num_processes_preprocessing,
            False,
            getattr(predictor, "verbose", False),
        ),
        (
            list_of_lists,
            seg_from_prev_stage_files,
            output_filenames,
            predictor.plans_manager,
            predictor.dataset_json,
            predictor.configuration_manager,
            num_processes_preprocessing,
        ),
    ]
    last_err = None
    for args in patterns:
        try:
            return preprocessing_iterator_fromfiles(*args)
        except TypeError as e:
            last_err = e

    try:
        sig = inspect.signature(preprocessing_iterator_fromfiles)
        kwargs = {}
        for name in sig.parameters:
            lname = name.lower()
            if "list" in lname and "seg" not in lname:
                kwargs[name] = list_of_lists
            elif "seg" in lname or "prev" in lname:
                kwargs[name] = seg_from_prev_stage_files
            elif "output" in lname or "truncated" in lname:
                kwargs[name] = output_filenames
            elif "plans" in lname:
                kwargs[name] = predictor.plans_manager
            elif "dataset" in lname:
                kwargs[name] = predictor.dataset_json
            elif "configuration" in lname:
                kwargs[name] = predictor.configuration_manager
            elif "process" in lname:
                kwargs[name] = num_processes_preprocessing
            elif "pin" in lname:
                kwargs[name] = False
            elif "verbose" in lname:
                kwargs[name] = getattr(predictor, "verbose", False)
        return preprocessing_iterator_fromfiles(**kwargs)
    except Exception as e:
        raise RuntimeError(
            "Could not create nnU-Net preprocessing iterator. "
            f"Last positional TypeError: {last_err}; keyword error: {e}"
        ) from e


def _load_preprocessed_data_tensor(data_item) -> torch.Tensor:
    if isinstance(data_item, torch.Tensor):
        return data_item.float().contiguous()
    if isinstance(data_item, np.ndarray):
        return torch.from_numpy(data_item).float().contiguous()
    if isinstance(data_item, (str, os.PathLike)):
        loaded = np.load(str(data_item))
        if isinstance(loaded, np.lib.npyio.NpzFile):
            if "data" not in loaded:
                raise KeyError(f"Preprocessed npz does not contain key 'data': {data_item}; keys={list(loaded.keys())}")
            arr = loaded["data"]
        else:
            arr = loaded
        return torch.from_numpy(arr).float().contiguous()
    raise TypeError(f"Unsupported preprocessed data type: {type(data_item)}")


def _get_data_properties(preprocessed: dict) -> dict:
    for key in ("data_properties", "properties", "data_properties_dict"):
        if key in preprocessed:
            return preprocessed[key]
    raise KeyError(f"Could not find data properties in preprocessed item. Keys={list(preprocessed.keys())}")


def _get_output_file_truncated(preprocessed: dict, fallback: Path) -> str:
    for key in ("ofile", "output_file", "output_filename_truncated", "output_filename"):
        val = preprocessed.get(key, None)
        if val is not None:
            return str(val)
    return str(fallback)


def _export_hbc_logits_direct_in_parent(
    prediction_logits: torch.Tensor,
    properties: dict,
    predictor,
    output_file_truncated: str,
    save_probabilities: bool = True,
):
    """Export HBC 9-channel logits in the parent process, not in a multiprocessing worker.

    The previous implementation used nnU-Net's export Pool. With spawn-based workers,
    monkey patches are not inherited, so export_prediction.py rebuilt a 118-class
    LabelManager and failed with Expected 118, got 9. This direct call runs in the
    current process where the HBC export patch is installed.
    """
    import nnunetv2.inference.export_prediction as export_mod

    # Ensure this process has the patch just before exporting.
    install_hbc_export_patch()

    # In most nnU-Net versions this function will use the patched convert function.
    return export_mod.export_prediction_from_logits(
        prediction_logits,
        properties,
        predictor.configuration_manager,
        predictor.plans_manager,
        predictor.dataset_json,
        output_file_truncated,
        save_probabilities,
    )


def _predict_one_case_without_export_pool(
    predictor,
    case_input_dir: Path,
    case_output_dir: Path,
    case_id: str,
    overwrite: bool,
    num_processes_preprocessing: int = 1,
) -> None:
    """Predict one case and export probabilities without nnU-Net's multiprocessing export pool."""
    managed = _call_predictor_manage_input_output_lists(
        predictor,
        case_input_dir=case_input_dir,
        case_output_dir=case_output_dir,
        overwrite=overwrite,
        save_probabilities=True,
    )
    data_iterator = _get_data_iterator_from_managed_lists(
        predictor,
        managed=managed,
        num_processes_preprocessing=num_processes_preprocessing,
    )

    produced = 0
    for preprocessed in data_iterator:
        if not isinstance(preprocessed, dict):
            raise TypeError(f"Expected preprocessing iterator item to be dict, got {type(preprocessed)}")
        data = _load_preprocessed_data_tensor(preprocessed["data"])
        properties = _get_data_properties(preprocessed)
        output_file_truncated = _get_output_file_truncated(preprocessed, case_output_dir / case_id)

        print(f"Predicting {case_id} without nnU-Net export pool:", flush=True)
        prediction = predictor.predict_logits_from_preprocessed_data(data).cpu()
        if prediction.shape[0] != NUM_BITS:
            raise RuntimeError(f"Expected 9 HBC logits before export, got shape={tuple(prediction.shape)}")
        print("sending prediction to direct in-process HBC export", flush=True)
        _export_hbc_logits_direct_in_parent(
            prediction_logits=prediction,
            properties=properties,
            predictor=predictor,
            output_file_truncated=output_file_truncated,
            save_probabilities=True,
        )
        produced += 1
        del data, prediction
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if produced < 1:
        raise RuntimeError(f"No predictions were produced for case {case_id}")
    print(f"done with {case_id}", flush=True)


def predict_cases_sequential_and_export_immediately(
    predictor,
    input_dir: Path,
    tmp_parent: Path,
    final_npz_dir: Path,
    thresholds: np.ndarray,
    save_binary_nii: bool,
    final_bits_nii_dir: Path,
    predict_kwargs: dict,
    overwrite: bool,
    keep_tmp_nnunet: bool,
    case_ids_filter: str | None = None,
) -> list[dict]:
    """Predict one case at a time and collect 9-bit outputs immediately.

    v6 change: this function no longer calls predictor.predict_from_files because
    that method always uses nnU-Net's multiprocessing export pool. Spawned export
    workers do not inherit the HBC 9-channel export patch and therefore fail with
    "Expected 118, got 9". We instead use nnU-Net preprocessing + sliding-window
    prediction, then call export_prediction_from_logits directly in this process.
    """
    tmp_parent.mkdir(parents=True, exist_ok=True)
    case_input_root = tmp_parent / "_case_inputs"
    case_output_root = tmp_parent / "_case_outputs"
    case_input_root.mkdir(parents=True, exist_ok=True)
    case_output_root.mkdir(parents=True, exist_ok=True)

    cases = discover_nnunet_cases(input_dir, case_ids_filter=case_ids_filter)
    print(f"Sequential single-case inference mode: {len(cases)} case(s).", flush=True)
    print("  preprocessing processes = 1", flush=True)
    print("  nnU-Net multiprocessing export pool = disabled", flush=True)
    print("  each case is exported in-process and collected into binary_npz immediately", flush=True)

    rows: list[dict] = []
    num_processes_preprocessing = int(predict_kwargs.get("num_processes_preprocessing", 1) or 1)
    for idx, (case_id, files) in enumerate(cases, start=1):
        print(f"\n[HBC single-case] {idx}/{len(cases)}: {case_id}", flush=True)
        case_input_dir = case_input_root / case_id
        case_output_dir = case_output_root / case_id
        _prepare_case_input(case_input_dir, files)
        if case_output_dir.exists() and overwrite:
            shutil.rmtree(case_output_dir)
        case_output_dir.mkdir(parents=True, exist_ok=True)

        _predict_one_case_without_export_pool(
            predictor=predictor,
            case_input_dir=case_input_dir,
            case_output_dir=case_output_dir,
            case_id=case_id,
            overwrite=overwrite,
            num_processes_preprocessing=num_processes_preprocessing,
        )

        case_rows = collect_and_threshold_predictions(
            tmp_pred_dir=case_output_dir,
            final_npz_dir=final_npz_dir,
            images_dir=input_dir,
            thresholds=thresholds,
            save_binary_nii=save_binary_nii,
            final_bits_nii_dir=final_bits_nii_dir,
        )
        rows.extend(case_rows)
        print(f"[HBC single-case] saved {len(case_rows)} HBC 9-bit NPZ file(s) for {case_id}", flush=True)

        if not keep_tmp_nnunet:
            shutil.rmtree(case_input_dir, ignore_errors=True)
            shutil.rmtree(case_output_dir, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

    if not keep_tmp_nnunet:
        shutil.rmtree(case_input_root, ignore_errors=True)
        shutil.rmtree(case_output_root, ignore_errors=True)
    return rows

def _find_reference_image(images_dir: Path, case_id: str) -> Path | None:
    candidates = [
        images_dir / f"{case_id}_0000.nii.gz",
        images_dir / f"{case_id}_0000.nii",
        images_dir / f"{case_id}.nii.gz",
        images_dir / f"{case_id}.nii",
    ]
    for p in candidates:
        if p.is_file():
            return p
    for p in sorted(images_dir.glob("*.nii.gz")) + sorted(images_dir.glob("*.nii")):
        if normalize_case_id(p, strip_modality=True) == case_id:
            return p
    return None


def _load_npz_prob(npz_path: Path) -> np.ndarray:
    data = np.load(npz_path)
    for key in ("probabilities", "softmax", "sem9_prob", "sem9_probs", "probs"):
        if key in data:
            arr = np.asarray(data[key])
            if arr.ndim == 5 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim != 4:
                raise ValueError(f"{npz_path}: key {key!r} must be 4D, got {arr.shape}")
            if arr.shape[0] >= NUM_BITS:
                return arr[:NUM_BITS].astype(np.float32, copy=False)
            if arr.shape[-1] >= NUM_BITS:
                return np.moveaxis(arr[..., :NUM_BITS], -1, 0).astype(np.float32, copy=False)
            raise ValueError(f"{npz_path}: key {key!r} must contain at least 9 channels, got {arr.shape}")
    raise KeyError(f"No probability key found in {npz_path}. Keys={list(data.keys())}")


def _save_nifti(arr: np.ndarray, reference_image: Path | None, out_path: Path) -> None:
    if nib is None:
        raise RuntimeError("nibabel is required for --save_binary_nii")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if reference_image is not None and reference_image.is_file():
        ref = nib.load(str(reference_image))
        affine = ref.affine
        header = ref.header.copy()
        header.set_data_dtype(arr.dtype)
        img = nib.Nifti1Image(arr, affine, header)
    else:
        img = nib.Nifti1Image(arr, np.eye(4))
    nib.save(img, str(out_path))


def collect_and_threshold_predictions(
    tmp_pred_dir: Path,
    final_npz_dir: Path,
    images_dir: Path,
    thresholds: np.ndarray,
    save_binary_nii: bool,
    final_bits_nii_dir: Path,
) -> list[dict]:
    final_npz_dir.mkdir(parents=True, exist_ok=True)
    if save_binary_nii:
        final_bits_nii_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    npz_files = sorted(tmp_pred_dir.glob("*.npz"))
    if not npz_files:
        raise RuntimeError(
            f"nnUNetPredictor did not create probability NPZ files in {tmp_pred_dir}. "
            "save_probabilities=True is required."
        )

    for src_npz in npz_files:
        case_id = normalize_case_id(src_npz)
        prob = _load_npz_prob(src_npz)
        if prob.shape[0] != NUM_BITS:
            raise RuntimeError(f"Expected 9 probability channels for {case_id}, got {prob.shape}")
        bits = (prob >= thresholds[:, None, None, None]).astype(np.uint8)
        out_npz = final_npz_dir / f"{case_id}_sem9_prob.npz"
        np.savez_compressed(
            out_npz,
            sem9_prob=prob.astype(np.float16, copy=False),
            sem9_bits=bits,
            bit_names=np.asarray(BIT_NAMES),
            thresholds=thresholds.astype(np.float32),
            source_probability_npz=str(src_npz),
        )
        if save_binary_nii:
            ref = _find_reference_image(images_dir, case_id)
            for bit_idx, bit_name in enumerate(BIT_NAMES):
                _save_nifti(
                    bits[bit_idx].astype(np.uint8),
                    ref,
                    final_bits_nii_dir / bit_name / f"{case_id}_{bit_name}.nii.gz",
                )
        rows.append(
            {
                "case_id": case_id,
                "prob_npz": str(out_npz),
                "shape": list(prob.shape),
                "min_prob": float(np.min(prob)),
                "max_prob": float(np.max(prob)),
                "mean_prob": float(np.mean(prob)),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Run nnU-Net inference for HBC-Sem9 and export 9 binary maps.")
    ap.add_argument("--input_dir", default="/code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/imagesTs")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--model_folder", default=None)
    ap.add_argument("--nnunet_ext_trainer", default=os.environ.get("nnUNet_extTrainer", "/code/hbcnet/codes/U-Mamba/umamba/nnunetv2/training/nnUNetTrainer/nnUNetTrainerHBCSem9.py"))
    ap.add_argument("--dataset_id", type=int, default=401)
    ap.add_argument("--trainer", default="nnUNetTrainerHBCSem9")
    ap.add_argument("--plans_identifier", default="nnUNetPlans")
    ap.add_argument("--configuration", default="3d_fullres")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--checkpoint_name", default="checkpoint_final.pth")
    ap.add_argument("--hbc_patch_size", default=os.environ.get("HBC_PATCH_SIZE", "128,160,160"))
    ap.add_argument("--hbc_batch_size", default=os.environ.get("HBC_BATCH_SIZE", "2"))
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu", "mps"])
    ap.add_argument("--tile_step_size", type=float, default=0.5)
    ap.add_argument("--disable_tta", action="store_true")
    ap.add_argument("--perform_everything_on_device", choices=["auto", "true", "false"], default="auto")
    ap.add_argument("--force_channel_padding", action="store_true", help="Do not install a 9-channel label-manager proxy; pad HBC output to the original head count instead.")
    ap.add_argument("--legacy_batch_predict", action="store_true", help="Use old nnU-Net multi-case batch prediction. Default is safer single-case sequential prediction.")
    ap.add_argument("--case_ids", default=None, help="Optional comma-separated case ids to predict, for example s0013,s0029.")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--thresholds", default=None)
    ap.add_argument("--save_binary_nii", action="store_true")
    ap.add_argument("--keep_tmp_nnunet", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--num_processes_preprocessing", type=int, default=1)
    ap.add_argument("--num_processes_segmentation_export", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    apply_external_trainer_env(args.nnunet_ext_trainer)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    tmp_dir = output_dir / "_tmp_nnunet_raw_bit_prediction"
    final_npz_dir = output_dir / "binary_npz"
    final_bits_nii_dir = output_dir / "binary_bits_nii"
    output_dir.mkdir(parents=True, exist_ok=True)

    if tmp_dir.exists() and args.overwrite:
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    thresholds = parse_thresholds(args.threshold, args.thresholds)
    model_folder = build_model_folder_from_args(args)
    folds = parse_folds(args.folds)
    hbc_patch_size = parse_int_list(args.hbc_patch_size, default=None)
    hbc_batch_size = int(args.hbc_batch_size) if str(args.hbc_batch_size).strip() else None

    # Must happen before nnUNetPredictor.initialize_from_trained_model_folder.
    install_in_memory_plans_patch(model_folder, args.configuration, hbc_patch_size, hbc_batch_size)

    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    torch.set_num_threads(max(1, int(os.environ.get("HBC_INFER_TORCH_THREADS", "1"))))
    torch.set_num_interop_threads(max(1, int(os.environ.get("HBC_INFER_TORCH_INTEROP_THREADS", "1"))))

    if args.perform_everything_on_device == "true":
        perform_everything = True
    elif args.perform_everything_on_device == "false":
        perform_everything = False
    else:
        perform_everything = device.type == "cuda"

    predictor = nnUNetPredictor(
        tile_step_size=float(args.tile_step_size),
        use_gaussian=True,
        use_mirroring=not args.disable_tta,
        perform_everything_on_device=perform_everything,
        device=device,
        verbose=bool(args.verbose),
        verbose_preprocessing=bool(args.verbose),
        allow_tqdm=True,
    )
    predictor.initialize_from_trained_model_folder(model_folder, use_folds=folds, checkpoint_name=args.checkpoint_name)

    old_heads = getattr(predictor.label_manager, "num_segmentation_heads", None)
    label_manager_heads_patched = False
    label_manager_patch_method = "none"
    target_channels = NUM_BITS
    if not args.force_channel_padding:
        old_heads, label_manager_heads_patched = _try_set_label_manager_heads(predictor.label_manager, NUM_BITS)
        label_manager_patch_method = "setattr" if label_manager_heads_patched else "setattr_failed"
        if not label_manager_heads_patched:
            old_heads, label_manager_heads_patched, label_manager_patch_method = _install_9ch_label_manager_proxy(predictor, NUM_BITS)

    if label_manager_heads_patched:
        print(
            "HBC inference channel mode:\n"
            f"  label_manager.num_segmentation_heads {old_heads} -> {NUM_BITS} via {label_manager_patch_method}.\n"
            "  Sliding-window accumulation uses 9 channels directly.",
            flush=True,
        )
        target_channels = NUM_BITS
    else:
        target_channels = int(old_heads or NUM_BITS)
        if target_channels != NUM_BITS:
            print(
                "HBC inference channel compatibility mode:\n"
                f"  Could not force label_manager.num_segmentation_heads to {NUM_BITS}.\n"
                f"  nnU-Net expects {target_channels} channels; HBC logits will be padded during aggregation.\n"
                "  Only the first 9 channels will be saved for HBC decode.\n"
                "  This mode uses more memory. Prefer the default proxy mode unless it breaks your nnU-Net export.",
                flush=True,
            )

    predictor.network = patch_network_forward_to_hbc_logits(
        predictor.network,
        target_channels=target_channels,
    ).to(device).eval()

    if hasattr(predictor, "label_manager") and hasattr(predictor.label_manager, "apply_inference_nonlin"):
        predictor.label_manager.apply_inference_nonlin = _sigmoid_nonlin
    else:
        raise RuntimeError("Could not patch predictor.label_manager.apply_inference_nonlin to sigmoid")

    # Critical for 9-channel serial export: export_prediction.py may use a fresh
    # 118-class LabelManager from dataset metadata, independent of predictor.label_manager.
    # Patch export so it accepts 9 HBC sigmoid probabilities and writes only 9 channels.
    install_hbc_export_patch()

    if args.legacy_batch_predict:
        predict_kwargs = dict(
            save_probabilities=True,
            overwrite=bool(args.overwrite),
            num_processes_preprocessing=int(args.num_processes_preprocessing),
            num_processes_segmentation_export=int(args.num_processes_segmentation_export),
        )
        try:
            predictor.predict_from_files(str(input_dir), str(tmp_dir), **predict_kwargs)
        except TypeError as e:
            if args.verbose:
                print(f"Falling back to compact predict_from_files signature because: {e}", flush=True)
            predictor.predict_from_files(
                str(input_dir),
                str(tmp_dir),
                save_probabilities=True,
                overwrite=bool(args.overwrite),
            )
        rows = collect_and_threshold_predictions(
            tmp_pred_dir=tmp_dir,
            final_npz_dir=final_npz_dir,
            images_dir=input_dir,
            thresholds=thresholds,
            save_binary_nii=bool(args.save_binary_nii),
            final_bits_nii_dir=final_bits_nii_dir,
        )
    else:
        # Safer default: no multi-case preprocessing/export queue. One case is
        # preprocessed, predicted, resampled/exported, collected to HBC 9-bit NPZ,
        # and then cleared before the next case starts.
        predict_kwargs = dict(
            save_probabilities=True,
            overwrite=bool(args.overwrite),
            num_processes_preprocessing=1,
            num_processes_segmentation_export=1,
        )
        rows = predict_cases_sequential_and_export_immediately(
            predictor=predictor,
            input_dir=input_dir,
            tmp_parent=tmp_dir,
            final_npz_dir=final_npz_dir,
            thresholds=thresholds,
            save_binary_nii=bool(args.save_binary_nii),
            final_bits_nii_dir=final_bits_nii_dir,
            predict_kwargs=predict_kwargs,
            overwrite=bool(args.overwrite),
            keep_tmp_nnunet=bool(args.keep_tmp_nnunet),
            case_ids_filter=args.case_ids,
        )
    with (output_dir / "predict_binary_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "script_version": "v5_serial_direct_export",
                "input_dir": str(input_dir),
                "model_folder": str(model_folder),
                "nnunet_ext_trainer": args.nnunet_ext_trainer,
                "folds": list(folds),
                "checkpoint_name": args.checkpoint_name,
                "hbc_patch_size": hbc_patch_size,
                "hbc_batch_size": hbc_batch_size,
                "old_label_manager_heads": old_heads,
                "label_manager_heads_patched_to_9": label_manager_heads_patched,
                "label_manager_patch_method": label_manager_patch_method,
                "legacy_batch_predict": bool(args.legacy_batch_predict),
                "case_ids_filter": args.case_ids,
                "network_forward_target_channels": target_channels,
                "bit_order": BIT_NAMES,
                "thresholds": thresholds.tolist(),
                "num_cases": len(rows),
                "cases": rows,
                "note": "Temporary nnU-Net .nii.gz files are argmax artifacts and should be ignored. Use binary_npz for HBC decode.",
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    if not args.keep_tmp_nnunet:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"Saved HBC-Sem9 probability NPZ files to: {final_npz_dir}", flush=True)
    if args.save_binary_nii:
        print(f"Saved thresholded bit NIfTI maps to: {final_bits_nii_dir}", flush=True)
    print(f"Manifest: {output_dir / 'predict_binary_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
