from __future__ import annotations

import numpy as np

from hbcnet.codebook import TOTALSEG117_CANONICAL_SHA256


def test_normative_totalseg117_codebook(codebook) -> None:
    assert codebook.canonical_digest == TOTALSEG117_CANONICAL_SHA256
    assert codebook.num_total_bits == 9
    assert codebook.num_group_bits == 4
    assert codebook.num_leaf_bits == 4
    assert len(codebook.foreground_codewords) == 117
    assert codebook.label_to_codeword[5].hbc_code == "100000100"  # liver
    assert codebook.label_to_codeword[115].hbc_code == "110101011"


def test_decode_valid_invalid_and_background_patterns(codebook) -> None:
    assert codebook.decode_pattern_string("100000100") == 5
    assert codebook.decode_pattern_string("011111111") == 0
    # Published audit table: reserved-group pattern repairs globally with low-ID tie rule.
    assert codebook.decode_pattern_string("111111111") == 32


def test_vectorized_encode_decode_round_trip(codebook) -> None:
    labels = np.arange(118, dtype=np.int16).reshape(2, 59)
    bits = codebook.encode_label_array(labels)
    decoded = codebook.decode_bit_array(bits)
    np.testing.assert_array_equal(decoded, labels)


def test_published_code_space_audit(codebook) -> None:
    audit = codebook.audit()
    assert audit.valid_foreground_codewords == 117
    assert audit.unassigned_foreground_patterns == 139
    assert audit.minimum_pairwise_hamming_distance == 1
    assert np.isclose(audit.mean_pairwise_hamming_distance, 3.7170645446507518)
    assert np.isclose(audit.mean_within_group_hamming_distance, 1.9235668789808917)
    assert np.isclose(audit.mean_between_group_hamming_distance, 3.85083135391924)
    assert np.isclose(audit.single_bit_valid_to_valid_rate_all_bits, 0.6229819563152896)
    assert np.isclose(
        audit.single_bit_valid_to_valid_rate_hierarchy_bits,
        0.7008547008547008,
    )
    assert audit.equal_distance_invalid_pattern_ties == 48


def test_exported_pattern_table_matches_runtime(codebook, repository_root) -> None:
    import csv

    path = repository_root / "artifacts/codebooks/totalseg117_pattern_to_label.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 512
    for row in rows:
        pattern_int = int(row["pattern_int"])
        assert row["bits"] == format(pattern_int, "09b")
        assert int(row["label_id"]) == int(codebook.pattern_to_label_table[pattern_int])
