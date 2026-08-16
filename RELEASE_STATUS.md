# Release status

## Core repository verification

```text
37 checks passed
1 author-verification warning
0 failures
20 unit tests passed
```

The warning concerns the explicit TotalSegmentator-v2 label-to-component-category mapping. The threshold functions are manuscript-aligned, but the mapping must be compared with the historical table-generating decoder before every row is marked `VERIFIED`.

## Strict reproducibility blockers

The strict guard is expected to fail until the authors add the historical execution artifacts:

- `artifacts/splits/fold0.json`;
- `artifacts/plans/nnUNetPlans.json`;
- `artifacts/checkpoints/checkpoint_final.pth` or an immutable external record;
- `artifacts/results/totalseg117_execution_manifest.json`;
- completed `configs/categorical_umamba/baseline.yaml`;
- completed `configs/amos22_ct/author_record.yaml`;
- real checksums replacing `AUTHOR_REQUIRED` in the TotalSegmentator-v2 configuration;
- `VERIFIED` category-map status after comparison with the executed decoder.

Run:

```bash
python scripts/verify_repository.py --strict
```

A public software release can be uploaded before large weights are included, but the reported experimental results should not be called independently reproducible until this strict check passes or the manifest points to immutable external artifacts with verified checksums.
