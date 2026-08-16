"""Probability thresholding and deterministic HBC semantic reconstruction."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import yaml

from .codebook import HBCCodebook

Comparator = Literal["ge", "gt"]


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    """Complete semantic-decoding identity required by the manuscript."""

    thresholds: tuple[float, ...]
    comparator: Comparator = "ge"
    invalid_strategy: str = "group_prioritized_constrained_hamming"
    same_group_preference: bool = True
    tie_break: str = "lower_label_id"
    decoded_cc: bool = True
    connectivity: int = 26
    codebook_sha256: str | None = None

    def validate(self, *, num_bits: int | None = None) -> None:
        if num_bits is not None and len(self.thresholds) != num_bits:
            raise ValueError(
                f"Expected {num_bits} thresholds; got {len(self.thresholds)}"
            )
        if not self.thresholds:
            raise ValueError("At least one threshold is required")
        if any(not 0.0 <= threshold <= 1.0 for threshold in self.thresholds):
            raise ValueError("All thresholds must lie in [0,1]")
        if self.comparator not in {"ge", "gt"}:
            raise ValueError("comparator must be 'ge' or 'gt'")
        if self.invalid_strategy != "group_prioritized_constrained_hamming":
            raise ValueError("Unsupported invalid-code strategy")
        if not self.same_group_preference:
            raise ValueError("The manuscript decoder requires same-group preference")
        if self.tie_break != "lower_label_id":
            raise ValueError("The manuscript decoder requires lower-label-ID ties")
        if self.connectivity not in {6, 18, 26}:
            raise ValueError("3D connectivity must be 6, 18, or 26")

    @classmethod
    def manuscript_totalseg117(cls, *, codebook_sha256: str | None = None) -> "DecodeConfig":
        return cls(
            thresholds=(0.5,) * 9,
            comparator="ge",
            invalid_strategy="group_prioritized_constrained_hamming",
            same_group_preference=True,
            tie_break="lower_label_id",
            decoded_cc=True,
            connectivity=26,
            codebook_sha256=codebook_sha256,
        )

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "DecodeConfig":
        decoding = payload.get("decoding", payload)
        config = cls(
            thresholds=tuple(float(value) for value in decoding["thresholds"]),
            comparator=str(decoding.get("comparator", "ge")),  # type: ignore[arg-type]
            invalid_strategy=str(
                decoding.get(
                    "invalid_strategy",
                    "group_prioritized_constrained_hamming",
                )
            ),
            same_group_preference=bool(
                decoding.get("same_group_preference", True)
            ),
            tie_break=str(decoding.get("tie_break", "lower_label_id")),
            decoded_cc=bool(decoding.get("decoded_cc", True)),
            connectivity=int(decoding.get("connectivity", 26)),
            codebook_sha256=decoding.get("codebook_sha256"),
        )
        config.validate()
        return config

    @classmethod
    def load(cls, path: str | Path) -> "DecodeConfig":
        config_path = Path(path)
        text = config_path.read_text(encoding="utf-8")
        if config_path.suffix.lower() == ".json":
            payload = json.loads(text)
        else:
            payload = yaml.safe_load(text)
        if not isinstance(payload, Mapping):
            raise ValueError("Decode configuration must be a mapping")
        return cls.from_mapping(payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def probabilities_to_bits(
    probabilities: np.ndarray,
    *,
    thresholds: Sequence[float],
    comparator: Comparator = "ge",
    channel_axis: int = 0,
) -> np.ndarray:
    """Convert probability maps to binary maps.

    The table-generating semantic decoder uses ``p >= 0.5`` (``comparator='ge'``).
    The separate training-time bit monitor uses ``p > 0.5`` and does not perform
    semantic reconstruction.
    """

    array = np.asarray(probabilities)
    array = np.moveaxis(array, channel_axis, 0)
    threshold_array = np.asarray(tuple(thresholds), dtype=array.dtype)
    if array.shape[0] != len(threshold_array):
        raise ValueError(
            f"Probability channels ({array.shape[0]}) and thresholds "
            f"({len(threshold_array)}) differ"
        )
    threshold_array = threshold_array.reshape(
        (len(threshold_array),) + (1,) * (array.ndim - 1)
    )
    if comparator == "ge":
        bits = array >= threshold_array
    elif comparator == "gt":
        bits = array > threshold_array
    else:
        raise ValueError("comparator must be 'ge' or 'gt'")
    return bits.astype(np.uint8)


def sigmoid_numpy(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits)
    result = np.empty_like(logits, dtype=np.result_type(logits.dtype, np.float32))
    positive = logits >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exp_values = np.exp(logits[~positive])
    result[~positive] = exp_values / (1.0 + exp_values)
    return result


def decode_probabilities(
    probabilities: np.ndarray,
    codebook: HBCCodebook,
    config: DecodeConfig,
    *,
    channel_axis: int = 0,
) -> np.ndarray:
    config.validate(num_bits=codebook.num_total_bits)
    if config.codebook_sha256 is not None:
        if codebook.canonical_digest != config.codebook_sha256:
            raise ValueError("Decode configuration and loaded codebook SHA-256 differ")
    bits = probabilities_to_bits(
        probabilities,
        thresholds=config.thresholds,
        comparator=config.comparator,
        channel_axis=channel_axis,
    )
    return codebook.decode_bit_array(bits, channel_axis=0)


def decode_logits(
    logits: np.ndarray,
    codebook: HBCCodebook,
    config: DecodeConfig,
    *,
    channel_axis: int = 0,
) -> np.ndarray:
    probabilities = sigmoid_numpy(np.asarray(logits))
    return decode_probabilities(
        probabilities,
        codebook,
        config,
        channel_axis=channel_axis,
    )
