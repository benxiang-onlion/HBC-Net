# Reproducibility record

A mathematical method description is not an executed experiment. For every reported result, archive one execution tuple:

```text
Ω = (
  source commit,
  split checksum,
  plan checksum,
  codebook checksum,
  checkpoint checksum,
  complete training configuration,
  complete decoding configuration
)
```

The release should also bind semantic predictions and the evaluator.

## TotalSegmentator-v2 minimum artifact set

```text
artifacts/splits/fold0.json
artifacts/plans/nnUNetPlans.json
artifacts/codebooks/hbc_codebook_totalseg117_binary.csv
artifacts/codebooks/totalseg117_semantic9_ordinary_codebook.json
artifacts/checkpoints/checkpoint_final.pth
configs/totalseg117/train.yaml
configs/totalseg117/decode.yaml
configs/totalseg117/evaluator.yaml
artifacts/results/totalseg117_execution_manifest.json
artifacts/results/per_case_per_class_unrounded.csv
```

Large checkpoints and predictions may be hosted in a release, Zenodo, or institutional storage instead of Git history. Their SHA-256 values and immutable URLs must still be present in the manifest.

## Required training evidence

- exact U-Mamba/nnU-Net source commit;
- clean diff or archived patch;
- exact Python/CUDA/PyTorch/nnU-Net dependency record;
- captured `HBC_` and `nnUNet_` environment variables;
- the ordinary-binary codebook path and hash used during target generation;
- complete stage-transition logs;
- checkpoint save record showing epoch 1000;
- random seed(s) and deterministic settings actually used.

## Required decoding evidence

The saved decoding configuration must state:

```yaml
thresholds: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
comparator: ge
invalid_strategy: group_prioritized_constrained_hamming
same_group_preference: true
tie_break: lower_label_id
decoded_cc: true
connectivity: 26
codebook_sha256: 24e36426c215e5102652a1347abba52ed68e2ec3493647c8aa99ca6906c2a42f
```

Record the exact command, source commit, label-category mapping, threshold file, and output checksums.

## Generating a manifest

Use `scripts/make_run_manifest.py` only with real files. Do not edit generated SHA-256 values manually.

## Strict guard

```bash
python scripts/verify_repository.py --strict
```

A failed strict check is not a software defect. It indicates that the public repository still lacks one or more historical execution artifacts required to substantiate the reported experiment.
