"""Evaluation definitions used for the TotalSegmentator-v2 tables."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class DiceSummary:
    per_class: dict[int, float]
    overall: float
    by_category: dict[str, float]
    contributing_cases_per_class: dict[int, int]

    def to_dict(self) -> dict[str, object]:
        return {
            "per_class": {str(key): value for key, value in self.per_class.items()},
            "overall": self.overall,
            "by_category": self.by_category,
            "contributing_cases_per_class": {
                str(key): value
                for key, value in self.contributing_cases_per_class.items()
            },
        }


def dice_for_present_reference_class(
    prediction: np.ndarray,
    reference: np.ndarray,
    label_id: int,
) -> float | None:
    """Return Dice only when the class is present in the reference."""

    prediction_mask = np.asarray(prediction) == label_id
    reference_mask = np.asarray(reference) == label_id
    reference_size = int(reference_mask.sum())
    if reference_size == 0:
        return None
    prediction_size = int(prediction_mask.sum())
    intersection = int(np.logical_and(prediction_mask, reference_mask).sum())
    return 2.0 * intersection / (prediction_size + reference_size)


def aggregate_present_class_dice(
    predictions: Sequence[np.ndarray],
    references: Sequence[np.ndarray],
    *,
    class_ids: Iterable[int],
    reporting_categories: Mapping[int, str] | None = None,
) -> DiceSummary:
    """Aggregate the paper's reference-present, class-first Dice definition."""

    if len(predictions) != len(references):
        raise ValueError("Prediction and reference case counts differ")
    class_ids = tuple(int(label_id) for label_id in class_ids)
    per_case: dict[int, list[float]] = defaultdict(list)
    for prediction, reference in zip(predictions, references, strict=True):
        if np.asarray(prediction).shape != np.asarray(reference).shape:
            raise ValueError("Prediction/reference shapes differ")
        for label_id in class_ids:
            score = dice_for_present_reference_class(
                prediction,
                reference,
                label_id,
            )
            if score is not None:
                per_case[label_id].append(score)

    missing = [label_id for label_id in class_ids if not per_case[label_id]]
    if missing:
        raise ValueError(
            "No reference-present cases for labels: " + ", ".join(map(str, missing))
        )
    per_class = {
        label_id: float(np.mean(per_case[label_id])) for label_id in class_ids
    }
    overall = float(np.mean(list(per_class.values())))

    by_category: dict[str, float] = {}
    if reporting_categories is not None:
        grouped: dict[str, list[float]] = defaultdict(list)
        for label_id, score in per_class.items():
            grouped[reporting_categories.get(label_id, "Other")].append(score)
        by_category = {
            category: float(np.mean(scores))
            for category, scores in sorted(grouped.items())
        }

    return DiceSummary(
        per_class=per_class,
        overall=overall,
        by_category=by_category,
        contributing_cases_per_class={
            label_id: len(per_case[label_id]) for label_id in class_ids
        },
    )


def invalid_foreground_code_rates(
    bits: np.ndarray,
    valid_foreground_patterns: set[str],
    *,
    channel_axis: int = 0,
) -> dict[str, float]:
    """Compute pre-repair IFCR and FICR from thresholded bit maps."""

    bit_array = np.moveaxis(np.asarray(bits), channel_axis, 0)
    if bit_array.shape[0] < 2:
        raise ValueError("Expected a foreground bit and hierarchy bits")
    flat = bit_array.reshape(bit_array.shape[0], -1).T
    foreground = flat[:, 0] == 1
    patterns = ["".join(str(int(value)) for value in row) for row in flat[foreground]]
    invalid = sum(pattern not in valid_foreground_patterns for pattern in patterns)
    all_voxels = flat.shape[0]
    predicted_foreground = int(foreground.sum())
    return {
        "IFCR": invalid / all_voxels if all_voxels else 0.0,
        "FICR": invalid / predicted_foreground if predicted_foreground else 0.0,
    }
