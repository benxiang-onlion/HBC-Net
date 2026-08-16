"""Class-wise connected-component filtering after semantic reconstruction."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
from scipy import ndimage


@dataclass(frozen=True, slots=True)
class ComponentThresholdRule:
    minimum: int
    maximum: int
    fraction_of_largest: float

    def threshold(self, largest_component_size: int) -> int:
        value = max(
            self.minimum,
            min(
                self.maximum,
                self.fraction_of_largest * largest_component_size,
            ),
        )
        return int(math.floor(value))


MANUSCRIPT_COMPONENT_RULES: dict[str, ComponentThresholdRule] = {
    "Organs": ComponentThresholdRule(100, 3000, 0.001),
    "Vessels": ComponentThresholdRule(10, 300, 0.003),
    "Vertebrae": ComponentThresholdRule(20, 500, 0.003),
    "Ribs": ComponentThresholdRule(10, 200, 0.005),
    "Muscles": ComponentThresholdRule(50, 1000, 0.002),
    "Other": ComponentThresholdRule(10, 200, 0.005),
}


def load_label_categories(path: str | Path) -> tuple[dict[int, str], dict[str, str]]:
    """Load ``label_id,anatomical_label,component_category,status`` records."""

    categories: dict[int, str] = {}
    statuses: dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "label_id",
            "anatomical_label",
            "component_category",
            "verification_status",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Category CSV must contain columns {sorted(required)}")
        for row in reader:
            label_id = int(row["label_id"])
            category = row["component_category"]
            if category not in MANUSCRIPT_COMPONENT_RULES:
                raise ValueError(f"Unknown component category {category!r}")
            if label_id in categories:
                raise ValueError(f"Duplicate category record for label {label_id}")
            categories[label_id] = category
            statuses[str(label_id)] = row["verification_status"]
    return categories, statuses


def _connectivity_structure(connectivity: int) -> np.ndarray:
    mapping = {6: 1, 18: 2, 26: 3}
    try:
        rank_connectivity = mapping[connectivity]
    except KeyError as error:
        raise ValueError("Connectivity must be 6, 18, or 26") from error
    return ndimage.generate_binary_structure(3, rank_connectivity)


def filter_semantic_components(
    labels: np.ndarray,
    label_categories: Mapping[int, str],
    *,
    connectivity: int = 26,
    rules: Mapping[str, ComponentThresholdRule] | None = None,
) -> np.ndarray:
    """Apply the manuscript's deterministic class-wise component filter.

    Components below the category-specific threshold are removed.  When no
    component reaches the threshold, exactly one largest component is retained;
    ties are resolved by the smallest component index returned by SciPy.
    """

    volume = np.asarray(labels)
    if volume.ndim != 3:
        raise ValueError("Semantic component filtering expects one 3D volume")
    if not np.issubdtype(volume.dtype, np.integer):
        raise TypeError("Semantic labels must have an integer dtype")

    output = volume.copy()
    rules = MANUSCRIPT_COMPONENT_RULES if rules is None else rules
    structure = _connectivity_structure(connectivity)
    for label_id in sorted(int(value) for value in np.unique(volume) if value > 0):
        category = label_categories.get(label_id, "Other")
        if category not in rules:
            raise ValueError(f"No component rule for category {category!r}")
        mask = volume == label_id
        components, count = ndimage.label(mask, structure=structure)
        if count == 0:
            continue
        sizes = np.bincount(components.ravel(), minlength=count + 1)
        sizes[0] = 0
        largest_size = int(sizes.max())
        threshold = rules[category].threshold(largest_size)
        keep_ids = np.flatnonzero(sizes >= threshold)
        keep_ids = keep_ids[keep_ids != 0]
        if keep_ids.size == 0:
            keep_ids = np.array([int(np.argmax(sizes))], dtype=np.int64)
        keep = np.isin(components, keep_ids)
        output[mask & ~keep] = 0
    return output
