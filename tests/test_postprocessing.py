from __future__ import annotations

import numpy as np

from hbcnet.postprocessing import (
    MANUSCRIPT_COMPONENT_RULES,
    filter_semantic_components,
    load_label_categories,
)


def test_component_rules_match_supplement() -> None:
    assert MANUSCRIPT_COMPONENT_RULES["Organs"].threshold(1_000_000) == 1000
    assert MANUSCRIPT_COMPONENT_RULES["Vessels"].threshold(100_000) == 300
    assert MANUSCRIPT_COMPONENT_RULES["Ribs"].threshold(100) == 10


def test_filter_keeps_one_largest_component_when_none_meets_threshold() -> None:
    volume = np.zeros((6, 6, 6), dtype=np.int16)
    volume[0:2, 0:2, 0:2] = 1  # size 8
    volume[5, 5, 5] = 1  # size 1
    result = filter_semantic_components(volume, {1: "Organs"}, connectivity=26)
    assert int((result == 1).sum()) == 8
    assert result[5, 5, 5] == 0


def test_category_artifact_covers_every_foreground_label(repository_root) -> None:
    categories, statuses = load_label_categories(
        repository_root
        / "artifacts/postprocessing/totalseg117_component_categories.csv"
    )
    assert set(categories) == set(range(1, 118))
    assert set(statuses.values()) == {"AUTHOR_VERIFY_AGAINST_EXECUTED_DECODER"}
