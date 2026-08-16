"""Ordinary-binary Hierarchical Binary Codebook utilities.

The normative TotalSegmentator-v2 instance contains one foreground bit,
four ordinary-binary group bits, and four ordinary-binary leaf bits.  The
canonical CSV digest is fixed by the manuscript and supplementary material.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

TOTALSEG117_CANONICAL_SHA256 = (
    "24e36426c215e5102652a1347abba52ed68e2ec3493647c8aa99ca6906c2a42f"
)
CANONICAL_FIELDS = (
    "label_id",
    "anatomical_label",
    "group_id",
    "leaf_id",
    "group_bits",
    "leaf_bits",
    "hbc_code",
)


class CodebookValidationError(ValueError):
    """Raised when a codebook violates the manuscript contract."""


@dataclass(frozen=True, slots=True)
class Codeword:
    """One semantic label and its fixed-width HBC representation."""

    label_id: int
    name: str
    group_id: int | None
    leaf_id: int | None
    group_bits: str
    leaf_bits: str
    hbc_code: str

    @property
    def bits(self) -> tuple[int, ...]:
        return tuple(int(value) for value in self.hbc_code)


@dataclass(frozen=True, slots=True)
class CodebookAudit:
    """Finite code-space diagnostics reported in the supplement."""

    valid_foreground_codewords: int
    unassigned_foreground_patterns: int
    minimum_pairwise_hamming_distance: int
    mean_pairwise_hamming_distance: float
    mean_within_group_hamming_distance: float
    mean_between_group_hamming_distance: float
    single_bit_valid_to_valid_rate_all_bits: float
    single_bit_valid_to_valid_rate_hierarchy_bits: float
    equal_distance_invalid_pattern_ties: int

    def to_dict(self) -> dict[str, int | float]:
        return {
            "valid_foreground_codewords": self.valid_foreground_codewords,
            "unassigned_foreground_patterns": self.unassigned_foreground_patterns,
            "minimum_pairwise_hamming_distance": self.minimum_pairwise_hamming_distance,
            "mean_pairwise_hamming_distance": self.mean_pairwise_hamming_distance,
            "mean_within_group_hamming_distance": self.mean_within_group_hamming_distance,
            "mean_between_group_hamming_distance": self.mean_between_group_hamming_distance,
            "single_bit_valid_to_valid_rate_all_bits": (
                self.single_bit_valid_to_valid_rate_all_bits
            ),
            "single_bit_valid_to_valid_rate_hierarchy_bits": (
                self.single_bit_valid_to_valid_rate_hierarchy_bits
            ),
            "equal_distance_invalid_pattern_ties": (
                self.equal_distance_invalid_pattern_ties
            ),
        }


def _ordinary_bits(value: int, width: int) -> str:
    if value < 0 or value >= 2**width:
        raise CodebookValidationError(
            f"Value {value} cannot be represented with {width} unsigned bits"
        )
    return format(value, f"0{width}b")


def _hamming(a: str, b: str) -> int:
    if len(a) != len(b):
        raise ValueError("Hamming distance requires equal-length strings")
    return sum(left != right for left, right in zip(a, b, strict=True))


def canonical_csv_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    """Return the manuscript-defined canonical UTF-8/LF CSV byte stream."""

    normalized = sorted(rows, key=lambda row: int(row["label_id"]))
    buffer = StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(CANONICAL_FIELDS),
        lineterminator="\n",
        extrasaction="ignore",
    )
    writer.writeheader()
    for row in normalized:
        writer.writerow({field: row.get(field, "") for field in CANONICAL_FIELDS})
    return buffer.getvalue().encode("utf-8")


def canonical_csv_sha256(rows: Iterable[Mapping[str, Any]]) -> str:
    return hashlib.sha256(canonical_csv_bytes(rows)).hexdigest()


class HBCCodebook:
    """Validated fixed-width root--group--leaf codebook.

    Background is represented by the all-zero code.  During semantic decoding,
    any thresholded pattern with foreground bit zero maps to background.  A
    valid foreground pattern is decoded by direct lookup.  An unassigned
    foreground pattern is repaired by the manuscript's group-prioritized
    constrained Hamming rule with a lower-label-ID tie break.
    """

    def __init__(
        self,
        codewords: Sequence[Codeword],
        *,
        canonical_digest: str | None = None,
    ) -> None:
        if not codewords:
            raise CodebookValidationError("A codebook cannot be empty")
        ordered = tuple(sorted(codewords, key=lambda item: item.label_id))
        self.codewords = ordered
        self.canonical_digest = canonical_digest

        background = [item for item in ordered if item.label_id == 0]
        if len(background) != 1:
            raise CodebookValidationError("Exactly one label_id=0 row is required")
        self.background = background[0]
        self.num_total_bits = len(self.background.hbc_code)
        self.num_group_bits = len(self.background.group_bits)
        self.num_leaf_bits = len(self.background.leaf_bits)
        if self.num_total_bits != 1 + self.num_group_bits + self.num_leaf_bits:
            raise CodebookValidationError("Code width must be 1 + group bits + leaf bits")

        self.label_to_codeword = {item.label_id: item for item in ordered}
        if len(self.label_to_codeword) != len(ordered):
            raise CodebookValidationError("Duplicate label IDs")
        self.code_to_label = {item.hbc_code: item.label_id for item in ordered}
        if len(self.code_to_label) != len(ordered):
            raise CodebookValidationError("Duplicate codewords")

        foreground = tuple(item for item in ordered if item.label_id > 0)
        self.foreground_codewords = foreground
        self.groups: dict[int, tuple[Codeword, ...]] = {}
        for group_id in sorted({item.group_id for item in foreground}):
            if group_id is None:
                raise CodebookValidationError("Foreground rows require a group ID")
            self.groups[group_id] = tuple(
                item for item in foreground if item.group_id == group_id
            )
        self.assigned_group_ids = frozenset(self.groups)
        self.max_label_id = max(self.label_to_codeword)

        label_bits = np.zeros(
            (self.max_label_id + 1, self.num_total_bits), dtype=np.uint8
        )
        for item in ordered:
            label_bits[item.label_id] = np.fromiter(
                (int(value) for value in item.hbc_code),
                dtype=np.uint8,
                count=self.num_total_bits,
            )
        self.label_bits = label_bits
        self._pattern_to_label = self._build_pattern_to_label_table()
        self._validate_contract()

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        expected_sha256: str | None = None,
    ) -> "HBCCodebook":
        csv_path = Path(path)
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != CANONICAL_FIELDS:
                raise CodebookValidationError(
                    f"Unexpected CSV header {reader.fieldnames}; expected {CANONICAL_FIELDS}"
                )
            rows = list(reader)

        digest = canonical_csv_sha256(rows)
        if expected_sha256 is not None and digest != expected_sha256:
            raise CodebookValidationError(
                f"Canonical CSV SHA-256 mismatch: got {digest}, expected {expected_sha256}"
            )

        codewords: list[Codeword] = []
        for row in rows:
            label_id = int(row["label_id"])
            group_id = int(row["group_id"]) if row["group_id"] != "" else None
            leaf_id = int(row["leaf_id"]) if row["leaf_id"] != "" else None
            codewords.append(
                Codeword(
                    label_id=label_id,
                    name=row["anatomical_label"],
                    group_id=group_id,
                    leaf_id=leaf_id,
                    group_bits=row["group_bits"],
                    leaf_bits=row["leaf_bits"],
                    hbc_code=row["hbc_code"],
                )
            )
        return cls(codewords, canonical_digest=digest)

    @classmethod
    def from_json_and_csv(
        cls,
        json_path: str | Path,
        csv_path: str | Path,
        *,
        expected_sha256: str | None = None,
    ) -> "HBCCodebook":
        codebook = cls.from_csv(csv_path, expected_sha256=expected_sha256)
        payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
        codebook.assert_json_matches(payload)
        return codebook

    def _validate_contract(self) -> None:
        if self.background.hbc_code != "0" * self.num_total_bits:
            raise CodebookValidationError("Background must be the all-zero code")
        if self.background.label_id != 0:
            raise CodebookValidationError("Background label must be zero")

        expected_ids = set(range(self.max_label_id + 1))
        if set(self.label_to_codeword) != expected_ids:
            raise CodebookValidationError(
                "Label IDs must be contiguous from 0 through the maximum label"
            )

        for item in self.foreground_codewords:
            if item.group_id is None or item.leaf_id is None:
                raise CodebookValidationError(
                    f"Foreground label {item.label_id} lacks hierarchy coordinates"
                )
            expected_group = _ordinary_bits(item.group_id, self.num_group_bits)
            expected_leaf = _ordinary_bits(item.leaf_id, self.num_leaf_bits)
            expected_code = "1" + expected_group + expected_leaf
            if item.group_bits != expected_group:
                raise CodebookValidationError(
                    f"Label {item.label_id} has a non-ordinary group field"
                )
            if item.leaf_bits != expected_leaf:
                raise CodebookValidationError(
                    f"Label {item.label_id} has a non-ordinary leaf field"
                )
            if item.hbc_code != expected_code:
                raise CodebookValidationError(
                    f"Label {item.label_id} has an inconsistent HBC code"
                )

    def assert_json_matches(self, payload: Mapping[str, Any]) -> None:
        """Verify that a loader JSON describes exactly this CSV codebook."""

        checks = {
            "background_label": 0,
            "ignore_label": -1,
            "num_total_bits": self.num_total_bits,
            "num_group_bits": self.num_group_bits,
            "num_inner_bits": self.num_leaf_bits,
            "group_encoding": "binary",
            "inner_encoding": "binary",
        }
        for key, expected in checks.items():
            if payload.get(key) != expected:
                raise CodebookValidationError(
                    f"JSON field {key!r}={payload.get(key)!r}; expected {expected!r}"
                )
        if payload.get("canonical_csv_sha256") != self.canonical_digest:
            raise CodebookValidationError("JSON and CSV digest identifiers differ")

        raw_codes = payload.get("label_codes")
        if not isinstance(raw_codes, Mapping):
            raise CodebookValidationError("JSON label_codes must be a mapping")
        for item in self.codewords:
            record = raw_codes.get(str(item.label_id))
            if not isinstance(record, Mapping):
                raise CodebookValidationError(
                    f"JSON is missing label {item.label_id}"
                )
            if record.get("name") != item.name:
                raise CodebookValidationError(
                    f"JSON/CSV name mismatch for label {item.label_id}"
                )
            if item.label_id > 0:
                if int(record.get("group")) != item.group_id:
                    raise CodebookValidationError(
                        f"JSON/CSV group mismatch for label {item.label_id}"
                    )
                if int(record.get("inner")) != item.leaf_id:
                    raise CodebookValidationError(
                        f"JSON/CSV leaf mismatch for label {item.label_id}"
                    )

    def encode_label_array(self, labels: np.ndarray, *, ignore_label: int = -1) -> np.ndarray:
        """Encode an integer semantic array to channel-first HBC bits.

        Ignored voxels are filled with zeros.  The ignore mask should be kept
        separately by the caller when computing the foreground loss.
        """

        labels_array = np.asarray(labels)
        if not np.issubdtype(labels_array.dtype, np.integer):
            raise TypeError("Semantic labels must have an integer dtype")
        invalid = (labels_array != ignore_label) & (
            (labels_array < 0) | (labels_array > self.max_label_id)
        )
        if np.any(invalid):
            bad = int(labels_array[invalid][0])
            raise ValueError(f"Label {bad} is outside the codebook")
        safe = labels_array.copy()
        safe[safe == ignore_label] = 0
        encoded_last = self.label_bits[safe]
        return np.moveaxis(encoded_last, -1, 0)

    def _build_pattern_to_label_table(self) -> np.ndarray:
        table = np.zeros(2**self.num_total_bits, dtype=np.int16)
        for pattern_int in range(2**self.num_total_bits):
            pattern = format(pattern_int, f"0{self.num_total_bits}b")
            table[pattern_int] = self.decode_pattern_string(pattern)
        return table

    @property
    def pattern_to_label_table(self) -> np.ndarray:
        return self._pattern_to_label.copy()

    def decode_pattern_string(self, pattern: str) -> int:
        if len(pattern) != self.num_total_bits or set(pattern) - {"0", "1"}:
            raise ValueError(
                f"Expected a {self.num_total_bits}-character binary pattern"
            )
        if pattern[0] == "0":
            return 0
        valid = self.code_to_label.get(pattern)
        if valid is not None:
            return valid

        group_end = 1 + self.num_group_bits
        group_id = int(pattern[1:group_end], 2)
        candidates = self.groups.get(group_id, self.foreground_codewords)
        distances = [
            (_hamming(pattern, item.hbc_code), item.label_id) for item in candidates
        ]
        best_distance = min(distance for distance, _ in distances)
        return min(label for distance, label in distances if distance == best_distance)

    def decode_bit_array(self, bits: np.ndarray, *, channel_axis: int = 0) -> np.ndarray:
        """Decode a binary array to semantic labels using the 512-entry table."""

        bit_array = np.asarray(bits)
        bit_array = np.moveaxis(bit_array, channel_axis, 0)
        if bit_array.shape[0] != self.num_total_bits:
            raise ValueError(
                f"Expected {self.num_total_bits} bit channels; got {bit_array.shape[0]}"
            )
        if np.any((bit_array != 0) & (bit_array != 1)):
            raise ValueError("Bit array must contain only 0 and 1")
        weights = (1 << np.arange(self.num_total_bits - 1, -1, -1)).reshape(
            (self.num_total_bits,) + (1,) * (bit_array.ndim - 1)
        )
        pattern_int = np.sum(bit_array.astype(np.int64) * weights, axis=0)
        return self._pattern_to_label[pattern_int]

    def audit(self) -> CodebookAudit:
        foreground = self.foreground_codewords
        pairs = tuple(itertools.combinations(foreground, 2))
        pair_distances = [_hamming(a.hbc_code, b.hbc_code) for a, b in pairs]
        within = [
            _hamming(a.hbc_code, b.hbc_code)
            for a, b in pairs
            if a.group_id == b.group_id
        ]
        between = [
            _hamming(a.hbc_code, b.hbc_code)
            for a, b in pairs
            if a.group_id != b.group_id
        ]
        valid_foreground = {item.hbc_code for item in foreground}

        transitions_all = 0
        transitions_hierarchy = 0
        for item in foreground:
            for bit_index in range(self.num_total_bits):
                flipped = list(item.hbc_code)
                flipped[bit_index] = "1" if flipped[bit_index] == "0" else "0"
                if "".join(flipped) in valid_foreground:
                    transitions_all += 1
                    if bit_index > 0:
                        transitions_hierarchy += 1

        invalid_foreground: list[str] = []
        tie_count = 0
        for pattern_int in range(2 ** (self.num_total_bits - 1)):
            pattern = "1" + format(pattern_int, f"0{self.num_total_bits - 1}b")
            if pattern in valid_foreground:
                continue
            invalid_foreground.append(pattern)
            group_id = int(pattern[1 : 1 + self.num_group_bits], 2)
            candidates = self.groups.get(group_id, foreground)
            distances = [
                (_hamming(pattern, item.hbc_code), item.label_id)
                for item in candidates
            ]
            best = min(distance for distance, _ in distances)
            tie_count += int(sum(distance == best for distance, _ in distances) > 1)

        return CodebookAudit(
            valid_foreground_codewords=len(foreground),
            unassigned_foreground_patterns=len(invalid_foreground),
            minimum_pairwise_hamming_distance=min(pair_distances),
            mean_pairwise_hamming_distance=float(np.mean(pair_distances)),
            mean_within_group_hamming_distance=float(np.mean(within)),
            mean_between_group_hamming_distance=float(np.mean(between)),
            single_bit_valid_to_valid_rate_all_bits=(
                transitions_all / (len(foreground) * self.num_total_bits)
            ),
            single_bit_valid_to_valid_rate_hierarchy_bits=(
                transitions_hierarchy
                / (len(foreground) * (self.num_total_bits - 1))
            ),
            equal_distance_invalid_pattern_ties=tie_count,
        )

    def label_names(self) -> dict[int, str]:
        return {item.label_id: item.name for item in self.codewords}

    def to_summary(self) -> dict[str, Any]:
        return {
            "num_labels_including_background": len(self.codewords),
            "num_foreground_labels": len(self.foreground_codewords),
            "num_total_bits": self.num_total_bits,
            "num_group_bits": self.num_group_bits,
            "num_leaf_bits": self.num_leaf_bits,
            "assigned_group_ids": sorted(self.assigned_group_ids),
            "canonical_csv_sha256": self.canonical_digest,
            "audit": self.audit().to_dict(),
        }
