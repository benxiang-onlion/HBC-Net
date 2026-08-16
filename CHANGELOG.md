# Changelog

## 0.1.0 — clean paper-aligned release candidate

- established ordinary-binary 1+4+4 as the sole active TotalSegmentator-v2 codebook;
- added canonical codebook checksum and finite-space audit;
- implemented HBC target conversion, exact masked Dice–BCE, gated-affine modulation, three-branch decoder, and progressive optimizer controller;
- separated bit-validation `p>0.5` from semantic-decoder `p>=0.5`;
- implemented deterministic lookup/repair and semantic connected-component filtering;
- added present-reference Dice evaluator and execution manifests;
- added paper/config/artifact verifier and test suite;
- isolated incomplete categorical-reference and AMOS22 records instead of inventing metadata;
- added GitHub Actions, documentation, migration guide, and release checklist.
