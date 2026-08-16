from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union
import json

import numpy as np
import torch


@dataclass(frozen=True)
class HBCSemantic9DentalCode:
    label: int
    group: int
    inner: int
    name: str


class HBCSemantic9CodebookDental:
    """Dental Sem8-as-Sem9 codebook for HBC-Net.

    This class lets the current Sem9 HBC-Net train on a dental Sem8 target
    without changing the network structure.

    Output target layout remains 1+4+4 = 9 bits:
      bit0      : root foreground/background
      bit1      : dummy group MSB, always 0 for dental Sem8 groups
      bit2-bit4 : original 3-bit dental group id, MSB-first
      bit5-bit8 : 4-bit inner/leaf id, MSB-first

    The effective dental group id is decoded from the last 3 group bits, so
    original Sem8 group ids 0..7 are preserved.
    """

    num_total_bits: int = 9
    num_node_bits: int = 8
    num_group_bits: int = 4
    num_inner_bits: int = 4
    num_effective_group_bits: int = 3
    dummy_group_bits: int = 1

    def __init__(self, cfg: Dict):
        self.cfg = dict(cfg)
        self.task_name = str(cfg.get("task_name", "Dental_HBC_Semantic9_from_Sem8"))
        self.background_label = int(cfg.get("background_label", 0))
        self.ignore_label = int(cfg.get("ignore_label", -1))

        # The input JSON may be an old Sem8 config or a converted Sem9-dental config.
        self.source_num_total_bits = int(cfg.get("source_num_total_bits", cfg.get("num_total_bits", 8)))
        self.source_num_group_bits = int(cfg.get("source_num_group_bits", cfg.get("num_effective_group_bits", 3)))
        self.source_num_inner_bits = int(cfg.get("source_num_inner_bits", cfg.get("num_inner_bits", 4)))

        # Expose Sem9-compatible properties to network/loss/trainer code.
        self.num_total_bits = 9
        self.num_node_bits = 8
        self.num_group_bits = 4
        self.num_inner_bits = 4
        self.num_effective_group_bits = 3
        self.dummy_group_bits = 1

        if self.source_num_group_bits != 3:
            raise ValueError(
                f"HBCSemantic9CodebookDental expects a dental Sem8 source with 3 group bits, "
                f"got source_num_group_bits={self.source_num_group_bits}."
            )
        if self.source_num_inner_bits != 4:
            raise ValueError(
                f"HBCSemantic9CodebookDental expects 4 inner/leaf bits, "
                f"got source_num_inner_bits={self.source_num_inner_bits}."
            )

        self.group_encoding = str(cfg.get("group_encoding", "binary")).lower()
        self.inner_encoding = str(cfg.get("inner_encoding", "binary")).lower()
        if self.group_encoding != "binary":
            raise ValueError(f"Unsupported group_encoding={self.group_encoding!r}; expected 'binary'.")
        if self.inner_encoding not in {"binary", "gray"}:
            raise ValueError(f"Unsupported inner_encoding={self.inner_encoding!r}; expected 'binary' or 'gray'.")

        self.group_names = {int(k): str(v) for k, v in cfg.get("group_names", {}).items()}
        self.group_descriptions = {int(k): str(v) for k, v in cfg.get("group_descriptions", {}).items()}

        label_codes = cfg.get("label_codes", {})
        if not label_codes:
            raise ValueError("Dental HBC codebook JSON must contain a non-empty 'label_codes' dictionary.")

        self.label_to_code: Dict[int, HBCSemantic9DentalCode] = {}
        self.group_inner_to_label: Dict[Tuple[int, int], int] = {}
        self.label_to_bits: Dict[int, List[int]] = {}

        max_group = 2 ** self.num_effective_group_bits
        max_inner = 2 ** self.num_inner_bits

        for key, item in label_codes.items():
            label = int(key)
            group = int(item["group"])
            inner = int(item["inner"])
            name = str(item.get("name", f"label_{label}"))

            if group < 0 or group >= max_group:
                raise ValueError(
                    f"Label {label} has invalid dental group={group}; expected 0..{max_group - 1}."
                )
            if inner < 0 or inner >= max_inner:
                raise ValueError(f"Label {label} has invalid inner={inner}; expected 0..{max_inner - 1}.")

            code = HBCSemantic9DentalCode(label=label, group=group, inner=inner, name=name)
            self.label_to_code[label] = code

            if label != self.background_label:
                if (group, inner) in self.group_inner_to_label:
                    other = self.group_inner_to_label[(group, inner)]
                    raise ValueError(
                        f"Duplicate dental semantic code group={group}, inner={inner}: labels {other} and {label}."
                    )
                self.group_inner_to_label[(group, inner)] = label

            self.label_to_bits[label] = self._code_to_bits(label, group, inner)

        if self.background_label not in self.label_to_bits:
            self.label_to_bits[self.background_label] = [0] * self.num_total_bits

        self.max_label = max(self.label_to_bits.keys())
        table = torch.zeros((self.max_label + 1, self.num_total_bits), dtype=torch.float32)
        for lab, bits in self.label_to_bits.items():
            if 0 <= lab <= self.max_label:
                table[lab] = torch.tensor(bits, dtype=torch.float32)
        self._label_to_bits_table_cpu = table

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "HBCSemantic9CodebookDental":
        path = Path(path)
        return cls(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_sem8_json(cls, path: Union[str, Path]) -> "HBCSemantic9CodebookDental":
        return cls.from_json(path)

    @staticmethod
    def _int_to_bits(value: int, width: int) -> List[int]:
        return [(int(value) >> i) & 1 for i in reversed(range(width))]

    @staticmethod
    def _binary_to_gray_int(value: int) -> int:
        value = int(value)
        return value ^ (value >> 1)

    @staticmethod
    def _gray_to_binary_tensor(gray: torch.Tensor) -> torch.Tensor:
        gray = gray.long()
        binary = gray.clone()
        shift = binary >> 1
        while bool(torch.any(shift != 0)):
            binary = binary ^ shift
            shift = shift >> 1
        return binary

    def _inner_to_encoded_bits(self, inner: int) -> List[int]:
        inner_code = self._binary_to_gray_int(inner) if self.inner_encoding == "gray" else int(inner)
        return self._int_to_bits(inner_code, self.num_inner_bits)

    def _code_to_bits(self, label: int, group: int, inner: int) -> List[int]:
        if int(label) == self.background_label:
            return [0] * self.num_total_bits

        group_bits_3 = self._int_to_bits(group, self.num_effective_group_bits)
        group_bits_4 = [0] + group_bits_3
        inner_bits = self._inner_to_encoded_bits(inner)
        return [1] + group_bits_4 + inner_bits

    def to_sem9_json_cfg(self) -> Dict:
        label_codes = {}
        for lab, code in sorted(self.label_to_code.items()):
            label_codes[str(int(lab))] = {
                "group": int(code.group),
                "inner": int(code.inner),
                "name": str(code.name),
            }
        return {
            "task_name": self.task_name,
            "background_label": self.background_label,
            "ignore_label": self.ignore_label,
            "num_total_bits": 9,
            "num_node_bits": 8,
            "num_group_bits": 4,
            "num_effective_group_bits": 3,
            "num_inner_bits": 4,
            "source_num_total_bits": self.source_num_total_bits,
            "source_num_group_bits": self.source_num_group_bits,
            "source_num_inner_bits": self.source_num_inner_bits,
            "group_encoding": "binary",
            "inner_encoding": self.inner_encoding,
            "sem8_as_sem9_layout": "root + dummy_group_msb + group3 + inner4",
            "group_names": {str(k): v for k, v in self.group_names.items()},
            "group_descriptions": {str(k): v for k, v in self.group_descriptions.items()},
            "label_codes": label_codes,
        }

    def write_sem9_json(self, output_json_path: Union[str, Path]) -> None:
        output_json_path = Path(output_json_path)
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(self.to_sem9_json_cfg(), indent=2, ensure_ascii=False), encoding="utf-8")

    def labels_to_bits_tensor(self, labels: torch.Tensor) -> torch.Tensor:
        if labels.ndim >= 2 and labels.shape[1] == 1:
            labels = labels[:, 0]
        labels = labels.long()
        table = self._label_to_bits_table_cpu.to(labels.device)
        safe = labels.clamp(min=0, max=self.max_label)
        bits = table[safe]
        bits = bits.permute(0, bits.ndim - 1, *range(1, bits.ndim - 1)).contiguous()
        bits = torch.where(labels[:, None].eq(self.ignore_label), torch.zeros_like(bits), bits)
        return bits.float()

    def labels_to_bits_numpy(self, seg: np.ndarray) -> np.ndarray:
        raw = seg[0] if seg.ndim >= 4 and seg.shape[0] == 1 else seg
        out = np.zeros((self.num_total_bits, *raw.shape), dtype=np.uint8)
        labels_present = np.unique(raw)
        missing = []
        for lab in labels_present:
            lab_i = int(lab)
            if lab_i == self.ignore_label or lab_i < 0:
                continue
            if lab_i not in self.label_to_bits:
                missing.append(lab_i)
                continue
            bits = self.label_to_bits[lab_i]
            mask = raw == lab_i
            for b, val in enumerate(bits):
                if val:
                    out[b, mask] = 1
        if missing:
            raise RuntimeError(f"Labels found in segmentation but missing in dental HBC codebook: {missing}")
        return out

    def targets_from_label_or_maps(self, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        if isinstance(target, (list, tuple)):
            target = target[0]
        expected_channels = 1 + self.num_total_bits
        if target.ndim >= 5 and target.shape[1] >= expected_channels:
            raw = target[:, 0].long()
            bits = target[:, 1:expected_channels].float()
        else:
            raw = target[:, 0].long() if target.ndim >= 5 and target.shape[1] == 1 else target.long()
            bits = self.labels_to_bits_tensor(raw)
        valid = raw.ne(self.ignore_label)
        fg = raw.ne(self.background_label) & valid
        group_start = 1
        group_end = 1 + self.num_group_bits
        inner_start = group_end
        inner_end = inner_start + self.num_inner_bits
        return {
            "raw_label": raw,
            "binary_target": bits,
            "root_target": bits[:, 0:1],
            "node_target": bits[:, 1:],
            "group_target_bits": bits[:, group_start:group_end],
            "inner_target_bits": bits[:, inner_start:inner_end],
            "valid_mask": valid,
            "foreground_mask": fg,
        }

    def decode_bits(self, bits: torch.Tensor, root_bits: torch.Tensor | None = None) -> torch.Tensor:
        bits = bits.long()
        if bits.shape[1] == self.num_node_bits:
            if root_bits is None:
                raise ValueError("root_bits is required when bits has node channels only.")
            root = root_bits.long()
            if root.ndim == bits.ndim and root.shape[1] == 1:
                root = root[:, 0]
            node = bits
        elif bits.shape[1] == self.num_total_bits:
            root = bits[:, 0]
            node = bits[:, 1:]
        else:
            raise ValueError(f"Expected {self.num_node_bits} or {self.num_total_bits} bit channels, got {bits.shape[1]}.")

        group_bits_4 = node[:, :self.num_group_bits]
        inner_code_bits = node[:, self.num_group_bits:]

        # Ignore the dummy group MSB and decode the original 3-bit dental group id.
        group_bits_3 = group_bits_4[:, self.dummy_group_bits:]
        group = torch.zeros_like(group_bits_3[:, 0])
        inner_code = torch.zeros_like(inner_code_bits[:, 0])
        for i in range(self.num_effective_group_bits):
            group = (group << 1) | group_bits_3[:, i]
        for i in range(self.num_inner_bits):
            inner_code = (inner_code << 1) | inner_code_bits[:, i]
        inner = self._gray_to_binary_tensor(inner_code) if self.inner_encoding == "gray" else inner_code.long()

        seg = torch.zeros_like(group, dtype=torch.long)
        for (g, inn), label in self.group_inner_to_label.items():
            seg[(root > 0) & (group == int(g)) & (inner == int(inn))] = int(label)
        return seg

    def decode_logits(self, node_logits: torch.Tensor, root_logits: torch.Tensor | None = None, threshold: float = 0.5) -> torch.Tensor:
        node_bits = (torch.sigmoid(node_logits.float()) > threshold).long()
        if root_logits is None:
            root_bits = torch.ones((node_logits.shape[0], *node_logits.shape[2:]), dtype=torch.long, device=node_logits.device)
        else:
            root_bits = (torch.sigmoid(root_logits.float()) > threshold).long()
            if root_bits.ndim == node_logits.ndim and root_bits.shape[1] == 1:
                root_bits = root_bits[:, 0]
        return self.decode_bits(node_bits, root_bits=root_bits)


def build_dental_semantic9_cfg_from_sem8_json(sem8_json_path: Union[str, Path]) -> Dict:
    codebook = HBCSemantic9CodebookDental.from_json(sem8_json_path)
    return codebook.to_sem9_json_cfg()


def write_dental_sem9_json_from_sem8_json(sem8_json_path: Union[str, Path], output_json_path: Union[str, Path]) -> None:
    cfg = build_dental_semantic9_cfg_from_sem8_json(sem8_json_path)
    output_json_path = Path(output_json_path)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def HBCSemantic9Codebook_dental(
    sem8_or_sem9_json_path: Union[str, Path] | None = None,
    output_json_path: Union[str, Path] | None = None,
) -> HBCSemantic9CodebookDental:
    if sem8_or_sem9_json_path is None:
        sem8_or_sem9_json_path = "/code/hbcnet/codes/configs/toothfairy3_semantic8_codebook.json"
    codebook = HBCSemantic9CodebookDental.from_json(sem8_or_sem9_json_path)
    if output_json_path is not None:
        codebook.write_sem9_json(output_json_path)
    return codebook


HBCSemantic9DentalCodebook = HBCSemantic9CodebookDental
HBCSemantic9CodebookDentalSem8As9 = HBCSemantic9CodebookDental

__all__ = [
    "HBCSemantic9DentalCode",
    "HBCSemantic9CodebookDental",
    "HBCSemantic9DentalCodebook",
    "HBCSemantic9CodebookDentalSem8As9",
    "HBCSemantic9Codebook_dental",
    "build_dental_semantic9_cfg_from_sem8_json",
    "write_dental_sem9_json_from_sem8_json",
]
