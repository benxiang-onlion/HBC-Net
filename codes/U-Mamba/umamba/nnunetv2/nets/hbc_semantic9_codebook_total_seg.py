from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union
import json

import numpy as np
import torch


@dataclass(frozen=True)
class HBCSemantic9Code:
    label: int
    group: int
    inner: int
    name: str


class HBCSemantic9CodebookTotalSeg:
    """TotalSegmentator-specific HBC-Sem9 1+4+4 codebook.

    Encoding layout:
      bit0       root foreground/background
      bit1-bit4 group id, ordinary 4-bit binary, MSB-first
      bit5-bit8 inner id, 4-bit Gray code, MSB-first

    The JSON stores ordinary inner ids 0..15.
    This class converts inner -> Gray(inner) only when generating binary targets.
    During decode, predicted Gray bits are converted back to ordinary inner ids.
    """

    num_total_bits: int = 9
    num_node_bits: int = 8
    num_group_bits: int = 4
    num_inner_bits: int = 4

    def __init__(self, cfg: Dict):
        self.cfg = dict(cfg)

        self.task_name = str(cfg.get("task_name", "TotalSegmentator117_HBC_Semantic9_144"))
        self.background_label = int(cfg.get("background_label", 0))
        self.ignore_label = int(cfg.get("ignore_label", -1))

        self.num_total_bits = int(cfg.get("num_total_bits", 9))
        self.num_node_bits = int(cfg.get("num_node_bits", 8))
        self.num_group_bits = int(cfg.get("num_group_bits", 4))
        self.num_inner_bits = int(cfg.get("num_inner_bits", 4))
        self.inner_encoding = str(cfg.get("inner_encoding", "gray")).lower()

        if self.num_total_bits != 1 + self.num_group_bits + self.num_inner_bits:
            raise ValueError(
                f"Invalid bit config: num_total_bits={self.num_total_bits}, "
                f"but 1 + group + inner = {1 + self.num_group_bits + self.num_inner_bits}"
            )

        if self.num_node_bits != self.num_group_bits + self.num_inner_bits:
            raise ValueError(
                f"Invalid node bits: num_node_bits={self.num_node_bits}, "
                f"group + inner = {self.num_group_bits + self.num_inner_bits}"
            )

        if self.inner_encoding not in {"gray", "binary"}:
            raise ValueError(f"Unsupported inner_encoding={self.inner_encoding}")

        self.group_names = {
            int(k): str(v)
            for k, v in cfg.get("group_names", {}).items()
        }

        label_codes = cfg.get("label_codes", {})
        self.label_to_code: Dict[int, HBCSemantic9Code] = {}
        self.group_inner_to_label: Dict[Tuple[int, int], int] = {}
        self.label_to_bits: Dict[int, List[int]] = {}

        max_group = 2 ** self.num_group_bits
        max_inner = 2 ** self.num_inner_bits

        for key, item in label_codes.items():
            label = int(key)
            group = int(item["group"])
            inner = int(item["inner"])
            name = str(item.get("name", f"label_{label}"))

            if group < 0 or group >= max_group:
                raise ValueError(
                    f"Label {label} has invalid group={group}; expected 0..{max_group - 1}"
                )
            if inner < 0 or inner >= max_inner:
                raise ValueError(
                    f"Label {label} has invalid inner={inner}; expected 0..{max_inner - 1}"
                )

            code = HBCSemantic9Code(label=label, group=group, inner=inner, name=name)
            self.label_to_code[label] = code

            if label != self.background_label:
                if (group, inner) in self.group_inner_to_label:
                    other = self.group_inner_to_label[(group, inner)]
                    raise ValueError(
                        f"Duplicate semantic code group={group}, inner={inner}: "
                        f"labels {other} and {label}"
                    )
                self.group_inner_to_label[(group, inner)] = label

            self.label_to_bits[label] = self._code_to_bits(label, group, inner)

        if self.background_label not in self.label_to_bits:
            self.label_to_bits[self.background_label] = [0] * self.num_total_bits

        self.max_label = max(self.label_to_bits.keys())

        table = torch.zeros(
            (self.max_label + 1, self.num_total_bits),
            dtype=torch.float32,
        )
        for lab, bits in self.label_to_bits.items():
            if 0 <= lab <= self.max_label:
                table[lab] = torch.tensor(bits, dtype=torch.float32)

        self._label_to_bits_table_cpu = table

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "HBCSemantic9CodebookTotalSeg":
        path = Path(path)
        return cls(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_dataset_json(cls, dataset_json_path: Union[str, Path]) -> "HBCSemantic9CodebookTotalSeg":
        cfg = build_totalseg117_semantic9_144_cfg_from_dataset_json(dataset_json_path)
        return cls(cfg)

    @staticmethod
    def _int_to_bits(value: int, width: int) -> List[int]:
        """Ordinary integer -> MSB-first binary bits."""
        return [(int(value) >> i) & 1 for i in reversed(range(width))]

    @staticmethod
    def _binary_to_gray_int(value: int) -> int:
        value = int(value)
        return value ^ (value >> 1)

    @staticmethod
    def _gray_to_binary_tensor(gray: torch.Tensor) -> torch.Tensor:
        """Vectorized Gray integer -> ordinary binary integer."""
        gray = gray.long()
        binary = gray.clone()
        shift = binary >> 1
        while bool(torch.any(shift != 0)):
            binary = binary ^ shift
            shift = shift >> 1
        return binary

    def _code_to_bits(self, label: int, group: int, inner: int) -> List[int]:
        if int(label) == self.background_label:
            return [0] * self.num_total_bits

        group_bits = self._int_to_bits(group, self.num_group_bits)

        if self.inner_encoding == "gray":
            inner_code = self._binary_to_gray_int(inner)
        else:
            inner_code = int(inner)

        inner_bits = self._int_to_bits(inner_code, self.num_inner_bits)

        return [1] + group_bits + inner_bits

    def labels_to_bits_tensor(self, labels: torch.Tensor) -> torch.Tensor:
        """Return binary maps [B, num_total_bits, ...] from labels [B,1,...] or [B,...]."""
        if labels.ndim >= 2 and labels.shape[1] == 1:
            labels = labels[:, 0]

        labels = labels.long()
        table = self._label_to_bits_table_cpu.to(labels.device)

        safe = labels.clamp(min=0, max=self.max_label)
        bits = table[safe]  # [B, ..., bits]
        bits = bits.permute(0, bits.ndim - 1, *range(1, bits.ndim - 1)).contiguous()

        bits = torch.where(
            labels[:, None].eq(self.ignore_label),
            torch.zeros_like(bits),
            bits,
        )
        return bits.float()

    def labels_to_bits_numpy(self, seg: np.ndarray) -> np.ndarray:
        """Return binary maps [num_total_bits, ...] from seg [1,...] or [...]."""
        if seg.ndim >= 4 and seg.shape[0] == 1:
            raw = seg[0]
        else:
            raw = seg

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
            raise RuntimeError(
                f"Labels found in segmentation but missing in HBC codebook: {missing}"
            )

        return out

    def targets_from_label_or_maps(self, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Accept raw labels [B,1,...] or precomputed [B, 1+num_total_bits, ...]."""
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
        """Decode thresholded bits to label map.

        bits can be [B, num_node_bits, ...] or [B, num_total_bits, ...].
        """
        bits = bits.long()

        if bits.shape[1] == self.num_node_bits:
            if root_bits is None:
                raise ValueError("root_bits is required when bits has node channels only")
            root = root_bits.long()
            if root.ndim == bits.ndim and root.shape[1] == 1:
                root = root[:, 0]
            node = bits
        elif bits.shape[1] == self.num_total_bits:
            root = bits[:, 0]
            node = bits[:, 1:]
        else:
            raise ValueError(
                f"Expected {self.num_node_bits} or {self.num_total_bits} bit channels, "
                f"got {bits.shape[1]}"
            )

        group_bits = node[:, :self.num_group_bits]
        inner_code_bits = node[:, self.num_group_bits:]

        group = torch.zeros_like(group_bits[:, 0])
        inner_code = torch.zeros_like(inner_code_bits[:, 0])

        for i in range(self.num_group_bits):
            group = (group << 1) | group_bits[:, i]

        for i in range(self.num_inner_bits):
            inner_code = (inner_code << 1) | inner_code_bits[:, i]

        if self.inner_encoding == "gray":
            inner = self._gray_to_binary_tensor(inner_code)
        else:
            inner = inner_code.long()

        seg = torch.zeros_like(group, dtype=torch.long)

        for (g, inn), label in self.group_inner_to_label.items():
            seg[(root > 0) & (group == int(g)) & (inner == int(inn))] = int(label)

        return seg

    def decode_logits(
        self,
        node_logits: torch.Tensor,
        root_logits: torch.Tensor | None = None,
        threshold: float = 0.5,
    ) -> torch.Tensor:
        node_bits = (torch.sigmoid(node_logits.float()) > threshold).long()

        if root_logits is None:
            root_bits = torch.ones(
                (node_logits.shape[0], *node_logits.shape[2:]),
                dtype=torch.long,
                device=node_logits.device,
            )
        else:
            root_bits = (torch.sigmoid(root_logits.float()) > threshold).long()
            if root_bits.ndim == node_logits.ndim and root_bits.shape[1] == 1:
                root_bits = root_bits[:, 0]

        return self.decode_bits(node_bits, root_bits=root_bits)


# ---------------------------------------------------------------------
# TotalSegmentator-specific 1+4+4 paper mapping
# ---------------------------------------------------------------------

TOTALSEG117_SEM9_144_GROUPS = {
    0: {
        "name": "abdominal_solid_organs",
        "description": "Abdominal solid organs, glands, and renal cysts",
        "classes": [
            "spleen",
            "kidney_right",
            "kidney_left",
            "gallbladder",
            "liver",
            "pancreas",
            "adrenal_gland_right",
            "adrenal_gland_left",
            "kidney_cyst_left",
            "kidney_cyst_right",
        ],
    },
    1: {
        "name": "gastrointestinal_pelvic_hollow_organs",
        "description": "Gastrointestinal and pelvic hollow organs",
        "classes": [
            "stomach",
            "small_bowel",
            "duodenum",
            "colon",
            "urinary_bladder",
            "prostate",
            "esophagus",
        ],
    },
    2: {
        "name": "lung_lobes_airway",
        "description": "Lung lobes and central airway",
        "classes": [
            "lung_upper_lobe_left",
            "lung_lower_lobe_left",
            "lung_upper_lobe_right",
            "lung_middle_lobe_right",
            "lung_lower_lobe_right",
            "trachea",
        ],
    },
    3: {
        "name": "central_cardiovascular",
        "description": "Heart and central cardiovascular structures",
        "classes": [
            "heart",
            "aorta",
            "pulmonary_vein",
            "brachiocephalic_trunk",
            "atrial_appendage_left",
            "superior_vena_cava",
            "inferior_vena_cava",
            "portal_vein_and_splenic_vein",
        ],
    },
    4: {
        "name": "paired_peripheral_vessels",
        "description": "Paired peripheral arteries and veins",
        "classes": [
            "subclavian_artery_right",
            "subclavian_artery_left",
            "common_carotid_artery_right",
            "common_carotid_artery_left",
            "brachiocephalic_vein_left",
            "brachiocephalic_vein_right",
            "iliac_artery_left",
            "iliac_artery_right",
            "iliac_vena_left",
            "iliac_vena_right",
        ],
    },
    5: {
        "name": "head_neck_cns",
        "description": "Head-neck and CNS-related structures",
        "classes": [
            "thyroid_gland",
            "brain",
            "skull",
        ],
    },
    6: {
        "name": "cervical_spine_spinal_cord",
        "description": "Cervical vertebrae and spinal cord",
        "classes": [
            "vertebrae_C1",
            "vertebrae_C2",
            "vertebrae_C3",
            "vertebrae_C4",
            "vertebrae_C5",
            "vertebrae_C6",
            "vertebrae_C7",
            "spinal_cord",
        ],
    },
    7: {
        "name": "thoracic_spine",
        "description": "Thoracic vertebrae",
        "classes": [
            "vertebrae_T1",
            "vertebrae_T2",
            "vertebrae_T3",
            "vertebrae_T4",
            "vertebrae_T5",
            "vertebrae_T6",
            "vertebrae_T7",
            "vertebrae_T8",
            "vertebrae_T9",
            "vertebrae_T10",
            "vertebrae_T11",
            "vertebrae_T12",
        ],
    },
    8: {
        "name": "lumbar_sacral_spine",
        "description": "Lumbar vertebrae, S1, and sacrum",
        "classes": [
            "vertebrae_L1",
            "vertebrae_L2",
            "vertebrae_L3",
            "vertebrae_L4",
            "vertebrae_L5",
            "vertebrae_S1",
            "sacrum",
        ],
    },
    9: {
        "name": "left_ribs",
        "description": "Left ribs",
        "classes": [
            "rib_left_1",
            "rib_left_2",
            "rib_left_3",
            "rib_left_4",
            "rib_left_5",
            "rib_left_6",
            "rib_left_7",
            "rib_left_8",
            "rib_left_9",
            "rib_left_10",
            "rib_left_11",
            "rib_left_12",
        ],
    },
    10: {
        "name": "right_ribs_anterior_cage",
        "description": "Right ribs, sternum, and costal cartilages",
        "classes": [
            "rib_right_1",
            "rib_right_2",
            "rib_right_3",
            "rib_right_4",
            "rib_right_5",
            "rib_right_6",
            "rib_right_7",
            "rib_right_8",
            "rib_right_9",
            "rib_right_10",
            "rib_right_11",
            "rib_right_12",
            "sternum",
            "costal_cartilages",
        ],
    },
    11: {
        "name": "shoulder_upper_limb_bones",
        "description": "Shoulder girdle and upper limb bones",
        "classes": [
            "humerus_left",
            "humerus_right",
            "scapula_left",
            "scapula_right",
            "clavicula_left",
            "clavicula_right",
        ],
    },
    12: {
        "name": "pelvic_lower_limb_bones",
        "description": "Pelvic and lower limb bones",
        "classes": [
            "femur_left",
            "femur_right",
            "hip_left",
            "hip_right",
        ],
    },
    13: {
        "name": "gluteal_muscles",
        "description": "Gluteal muscles",
        "classes": [
            "gluteus_maximus_left",
            "gluteus_maximus_right",
            "gluteus_medius_left",
            "gluteus_medius_right",
            "gluteus_minimus_left",
            "gluteus_minimus_right",
        ],
    },
    14: {
        "name": "deep_trunk_hip_flexor_muscles",
        "description": "Deep trunk and hip flexor muscles",
        "classes": [
            "autochthon_left",
            "autochthon_right",
            "iliopsoas_left",
            "iliopsoas_right",
        ],
    },
    15: {
        "name": "reserved",
        "description": "Reserved group",
        "classes": [],
    },
}


def build_totalseg117_semantic9_144_cfg_from_dataset_json(
    dataset_json_path: Union[str, Path],
    inner_encoding: str = "gray",
) -> Dict:
    dataset_json_path = Path(dataset_json_path)
    ds = json.loads(dataset_json_path.read_text(encoding="utf-8"))
    labels_obj = ds["labels"]

    labels: Dict[str, int] = {}
    for name, value in labels_obj.items():
        if isinstance(value, (list, tuple)):
            raise ValueError(f"Region label is not supported here: {name}: {value}")
        labels[str(name)] = int(value)

    if "background" not in labels or labels["background"] != 0:
        raise RuntimeError("dataset.json must contain background: 0")

    used = set()
    label_codes = {
        "0": {
            "group": 0,
            "inner": 0,
            "name": "background",
        }
    }

    group_names = {}
    group_descriptions = {}

    for group_id, group_info in TOTALSEG117_SEM9_144_GROUPS.items():
        group_names[str(group_id)] = group_info["name"]
        group_descriptions[str(group_id)] = group_info["description"]

        classes = group_info["classes"]
        if len(classes) > 16:
            raise RuntimeError(
                f"group {group_id}={group_info['name']} has {len(classes)} classes > 16. "
                f"Need more inner bits or split the group."
            )

        for inner_id, class_name in enumerate(classes):
            if class_name not in labels:
                raise RuntimeError(
                    f"Class '{class_name}' in group {group_id} not found in dataset.json"
                )

            label_id = int(labels[class_name])
            label_codes[str(label_id)] = {
                "group": int(group_id),
                "inner": int(inner_id),
                "name": class_name,
            }
            used.add(class_name)

    missing = sorted(set(labels.keys()) - used - {"background"})
    if missing:
        raise RuntimeError(
            "Some dataset labels were not assigned to any HBC group:\n"
            + "\n".join(missing)
        )

    return {
        "task_name": "TotalSegmentator117_HBC_Semantic9_144_PaperGroups_GrayInner",
        "background_label": 0,
        "ignore_label": -1,
        "num_total_bits": 9,
        "num_node_bits": 8,
        "num_group_bits": 4,
        "num_inner_bits": 4,
        "group_encoding": "binary",
        "inner_encoding": inner_encoding,
        "group_names": group_names,
        "group_descriptions": group_descriptions,
        "label_codes": label_codes,
    }


def HBCSemantic9Codebook_total_seg(
    dataset_json_path: Union[str, Path] | None = None,
    output_json_path: Union[str, Path] | None = None,
    inner_encoding: str = "gray",
) -> HBCSemantic9CodebookTotalSeg:
    """Build TotalSegmentator117 HBC-Sem9 1+4+4 codebook.

    This is the dataset-specific constructor. For each new dataset, create an
    analogous function that defines its own anatomical groups.
    """
    if dataset_json_path is None:
        dataset_json_path = "/code/hbcnet/data/nnUNet_raw/Dataset401_TotalSegmentator117/dataset.json"

    cfg = build_totalseg117_semantic9_144_cfg_from_dataset_json(
        dataset_json_path,
        inner_encoding=inner_encoding,
    )

    if output_json_path is not None:
        output_json_path = Path(output_json_path)
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    return HBCSemantic9CodebookTotalSeg(cfg)
