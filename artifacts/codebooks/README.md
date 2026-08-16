# Normative TotalSegmentator-v2 codebook

The active codebook is ordinary binary, MSB first, with layout `1+4+4`.

```text
hbc_codebook_totalseg117_binary.csv
totalseg117_semantic9_ordinary_codebook.json
codebook_audit_binary.json
```

Canonical CSV SHA-256:

```text
24e36426c215e5102652a1347abba52ed68e2ec3493647c8aa99ca6906c2a42f
```

Run `python scripts/verify_codebook.py` after any file operation. A codebook change defines a different method instance and must not reuse the paper's results.
