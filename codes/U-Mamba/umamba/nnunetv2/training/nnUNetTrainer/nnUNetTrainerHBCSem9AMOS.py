from __future__ import annotations

"""AMOS-CT specialization of the existing HBC-Sem9 nnU-Net trainer.

The network, loss, progressive schedule, binary validation, checkpoint
handling, and inference behavior remain in ``nnUNetTrainerHBCSem9``. This
subclass only pins the AMOS codebook and validates that Dataset218 uses the
expected contiguous labels 0..15, preventing accidental use of the
TotalSegmentator codebook through a stale environment variable.
"""

import json
import os
from pathlib import Path
from typing import Any, Iterable

import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainerHBCSem9 import (
    nnUNetTrainerHBCSem9,
)


AMOS_DATASET_ID = 218
AMOS_DATASET_NAME = "Dataset218_AMOS2022_postChallenge_task1"
AMOS_EXPECTED_LABELS = set(range(16))
AMOS_CODEBOOK_FILENAME = "amos2022_task1_semantic9_144_gray_codebook.json"


def _project_codebook_candidates() -> list[Path]:
    """Return repository-local and legacy-container codebook locations."""
    candidates: list[Path] = []
    trainer_file = Path(__file__).resolve()

    # <codes>/U-Mamba/umamba/nnunetv2/training/nnUNetTrainer/<this file>
    # parents[5] is <codes> for the uploaded project layout.
    try:
        candidates.append(trainer_file.parents[5] / "configs" / AMOS_CODEBOOK_FILENAME)
    except IndexError:
        pass

    candidates.append(Path("/code/hbcnet/codes/configs") / AMOS_CODEBOOK_FILENAME)
    return candidates


def _default_codebook_path() -> Path:
    for candidate in _project_codebook_candidates():
        if candidate.is_file():
            return candidate.resolve()
    candidates = _project_codebook_candidates()
    return candidates[0] if candidates else Path(AMOS_CODEBOOK_FILENAME)


def _flatten_label_values(values: Iterable[Any]) -> set[int]:
    result: set[int] = set()
    for value in values:
        if isinstance(value, (list, tuple, set)):
            result.update(int(v) for v in value)
        else:
            result.add(int(value))
    return result


def _validate_amos_codebook(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            "AMOS HBC-Sem9 codebook not found: "
            f"{path}. Copy configs/{AMOS_CODEBOOK_FILENAME} into the project "
            "or export HBC_SEMANTIC9_CODEBOOK with its absolute path."
        )

    cfg = json.loads(path.read_text(encoding="utf-8"))
    if int(cfg.get("num_total_bits", -1)) != 9:
        raise ValueError(f"AMOS codebook must use 9 total bits, got {cfg.get('num_total_bits')!r}: {path}")
    if int(cfg.get("num_group_bits", -1)) != 4 or int(cfg.get("num_inner_bits", -1)) != 4:
        raise ValueError(f"AMOS codebook must use 1+4+4 layout: {path}")
    if str(cfg.get("inner_encoding", "")).lower() != "gray":
        raise ValueError(f"AMOS codebook must use Gray inner encoding: {path}")

    label_codes = cfg.get("label_codes")
    if not isinstance(label_codes, dict):
        raise ValueError(f"AMOS codebook has no label_codes mapping: {path}")
    labels = {int(k) for k in label_codes}
    if labels != AMOS_EXPECTED_LABELS:
        missing = sorted(AMOS_EXPECTED_LABELS - labels)
        extra = sorted(labels - AMOS_EXPECTED_LABELS)
        raise ValueError(
            "AMOS codebook labels must be exactly 0..15. "
            f"missing={missing}, extra={extra}, path={path}"
        )

    used_codes: dict[tuple[int, int], int] = {}
    for label_s, rec in label_codes.items():
        label = int(label_s)
        if label == 0:
            continue
        pair = (int(rec["group"]), int(rec["inner"]))
        if pair in used_codes:
            raise ValueError(
                f"Duplicate AMOS semantic code {pair} for labels {used_codes[pair]} and {label}: {path}"
            )
        used_codes[pair] = label


def _ensure_amos_runtime() -> Path:
    encoding_mode = os.environ.get("HBC_ENCODING_MODE", "semantic_9bit_total_seg").lower()
    if encoding_mode not in {"semantic_9bit_total_seg", "semantic9", "hbc_sem9", "semantic_9bit"}:
        raise ValueError(
            "nnUNetTrainerHBCSem9AMOS requires HBC_ENCODING_MODE=semantic_9bit_total_seg "
            f"or a compatible alias, got {encoding_mode!r}."
        )
    os.environ["HBC_ENCODING_MODE"] = encoding_mode

    configured = os.environ.get("HBC_SEMANTIC9_CODEBOOK")
    path = Path(configured).expanduser() if configured else _default_codebook_path()
    path = path.resolve()
    _validate_amos_codebook(path)
    # Canonicalize the path for the base trainer, preprocessor, and predictor.
    os.environ["HBC_SEMANTIC9_CODEBOOK"] = str(path)
    return path


def _validate_amos_dataset_json(dataset_json: dict) -> None:
    labels_obj = dataset_json.get("labels")
    if not isinstance(labels_obj, dict):
        raise ValueError("AMOS dataset.json must contain a 'labels' mapping.")
    labels = _flatten_label_values(labels_obj.values())
    if labels != AMOS_EXPECTED_LABELS:
        missing = sorted(AMOS_EXPECTED_LABELS - labels)
        extra = sorted(labels - AMOS_EXPECTED_LABELS)
        raise ValueError(
            "Dataset218 AMOS labels must be exactly 0..15. "
            f"missing={missing}, extra={extra}. Check that the CT Task1 converter was used."
        )


class nnUNetTrainerHBCSem9AMOS(nnUNetTrainerHBCSem9):
    """HBC-Sem9 trainer pinned to AMOS2022 Task1 CT labels 0..15."""

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        unpack_dataset: bool = True,
        device: torch.device = torch.device("cuda"),
    ):
        codebook_path = _ensure_amos_runtime()
        _validate_amos_dataset_json(dataset_json)
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.print_to_log_file(
            f"AMOS-CT HBC-Sem9 codebook: {codebook_path}",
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
        _ensure_amos_runtime()
        return nnUNetTrainerHBCSem9.build_network_architecture(
            plans_manager,
            dataset_json,
            configuration_manager,
            num_input_channels,
            enable_deep_supervision,
        )

    def _build_loss(self):
        _ensure_amos_runtime()
        return super()._build_loss()


__all__ = ["nnUNetTrainerHBCSem9AMOS"]
