from __future__ import annotations

import numpy as np

from hbcnet.metrics import aggregate_present_class_dice, dice_for_present_reference_class


def test_absent_reference_case_is_omitted() -> None:
    prediction = np.ones((2, 2), dtype=np.int16)
    reference = np.zeros((2, 2), dtype=np.int16)
    assert dice_for_present_reference_class(prediction, reference, 1) is None


def test_class_first_present_reference_aggregation() -> None:
    predictions = [
        np.array([[1, 0], [2, 0]], dtype=np.int16),
        np.array([[1, 1], [0, 0]], dtype=np.int16),
    ]
    references = [
        np.array([[1, 0], [2, 0]], dtype=np.int16),
        np.array([[1, 0], [0, 0]], dtype=np.int16),
    ]
    summary = aggregate_present_class_dice(
        predictions,
        references,
        class_ids=[1, 2],
        reporting_categories={1: "Organs", 2: "Organs"},
    )
    # class 1: mean(1, 2/3) = 5/6; class 2: 1; overall = 11/12
    assert np.isclose(summary.per_class[1], 5 / 6)
    assert np.isclose(summary.per_class[2], 1.0)
    assert np.isclose(summary.overall, 11 / 12)
