from __future__ import annotations

import numpy as np

from hbcnet.decoding import DecodeConfig, decode_probabilities, probabilities_to_bits


def test_final_and_validation_comparators_differ_at_exact_half() -> None:
    probabilities = np.array([[[[0.5]]]], dtype=np.float32)
    assert probabilities_to_bits(
        probabilities,
        thresholds=[0.5],
        comparator="ge",
    ).item() == 1
    assert probabilities_to_bits(
        probabilities,
        thresholds=[0.5],
        comparator="gt",
    ).item() == 0


def test_probability_volume_decodes_to_semantic_labels(codebook) -> None:
    # Construct two exact codewords as probabilities with a channel-first volume.
    patterns = [codebook.label_to_codeword[5].bits, codebook.label_to_codeword[115].bits]
    probabilities = np.asarray(patterns, dtype=np.float32).T.reshape(9, 1, 1, 2)
    config = DecodeConfig.manuscript_totalseg117(
        codebook_sha256=codebook.canonical_digest
    )
    decoded = decode_probabilities(probabilities, codebook, config)
    np.testing.assert_array_equal(decoded, np.array([[[5, 115]]], dtype=np.int16))


def test_zero_foreground_bit_forces_background(codebook) -> None:
    probabilities = np.ones((9, 1, 1, 1), dtype=np.float32)
    probabilities[0] = 0.0
    decoded = decode_probabilities(
        probabilities,
        codebook,
        DecodeConfig.manuscript_totalseg117(
            codebook_sha256=codebook.canonical_digest
        ),
    )
    assert decoded.item() == 0
